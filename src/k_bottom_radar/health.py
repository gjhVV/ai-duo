"""Read-only checks for the five persisted pipeline artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import math

from .exit_models import ExitSnapshot
from .health_models import HealthFileStatus, HealthReport, HealthStatus
from .lookup_models import StockLookupSnapshot
from .ml.ledger import load_ledger
from .ml_models import MLSnapshot
from .models import RadarSnapshot


_STATUS_ORDER: dict[str, int] = {"OK": 0, "WARN": 1, "ERROR": 2}


def _file_age_hours(path: Path, checked_at: datetime) -> float:
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    now = checked_at if checked_at.tzinfo else checked_at.replace(tzinfo=timezone.utc)
    return max(0.0, (now.astimezone(timezone.utc) - modified).total_seconds() / 3600)


def _base_status(
    name: str,
    label: str,
    path: Path,
    checked_at: datetime,
) -> HealthFileStatus:
    if not path.is_file():
        return HealthFileStatus(
            name=name, label=label, path=str(path), exists=False, status="WARN",
            size_bytes=0, note="파일이 없습니다.",
        )
    return HealthFileStatus(
        name=name, label=label, path=str(path), exists=True, status="OK",
        size_bytes=path.stat().st_size,
        age_hours=round(_file_age_hours(path, checked_at), 4),
    )


def _json_status(
    data_dir: Path,
    checked_at: datetime,
    max_age_hours: float,
    *,
    name: str,
    label: str,
    filename: str,
    model: type,
    missing_status: HealthStatus,
    invalid_status: HealthStatus,
    kind: str,
) -> HealthFileStatus:
    path = data_dir / filename
    if not path.is_file():
        return HealthFileStatus(
            name=name, label=label, path=str(path), exists=False,
            status=missing_status, size_bytes=0, note="파일이 없습니다.",
        )
    base = _base_status(name, label, path, checked_at)
    try:
        artifact = model.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return base.model_copy(update={
            "status": invalid_status,
            "note": f"JSON 또는 계약 검증 실패: {exc}",
        })

    meta = artifact.meta
    market_date = getattr(meta, "market_date", None)
    market_date_text = market_date.isoformat() if market_date is not None else None
    age = base.age_hours or 0.0
    status: HealthStatus = "OK"
    notes: list[str] = []
    if age > max_age_hours:
        status = "WARN"
        notes.append(f"마지막 수정 후 {age:.1f}시간 경과 (기준 {max_age_hours:g}시간)")
    if kind == "radar":
        count = int(meta.final_candidate_count)
        if meta.data_mode != "live":
            status = "WARN"
            notes.append(f"data_mode={meta.data_mode}")
        if count == 0:
            status = "WARN"
            notes.append("최종 후보가 없습니다.")
        notes.insert(0, f"{meta.data_mode} 모드 · 후보 {count}개")
    elif kind == "lookup":
        count = int(meta.total_stocks)
        if count < 2000:
            status = "WARN"
            notes.append("전체 상장종목 기준 2,000개 미만입니다.")
        notes.insert(0, f"인덱스 {count}개")
    elif kind == "exit":
        count = int(meta.total_positions)
        notes.insert(0, f"보유종목 {count}개")
    elif kind == "ml":
        count = int(artifact.ledger_stats.total_logged_picks)
        notes.insert(0, f"원장 표본 {count}개")
    else:
        raise ValueError(f"unsupported health artifact kind: {kind}")
    return base.model_copy(update={
        "status": status,
        "market_date": market_date_text,
        "record_count": count,
        "note": " · ".join(notes) if notes else "정상",
    })


def _ledger_status(data_dir: Path, checked_at: datetime) -> HealthFileStatus:
    path = data_dir / "history" / "picks_ledger.jsonl"
    if not path.is_file():
        return HealthFileStatus(
            name="picks_ledger", label="추천 원장", path=str(path), exists=False,
            status="WARN", size_bytes=0, note="파일이 없습니다.",
        )
    base = _base_status("picks_ledger", "추천 원장", path, checked_at)
    try:
        entries = load_ledger(path)
    except Exception as exc:
        return base.model_copy(update={"status": "ERROR", "note": f"JSONL 파싱 실패: {exc}"})
    if not entries:
        return base.model_copy(update={
            "status": "WARN", "record_count": 0, "note": "유효한 원장 행이 없습니다.",
        })
    evaluated = sum(entry.return_60d_pct is not None for entry in entries)
    latest = max(entry.market_date for entry in entries)
    return base.model_copy(update={
        "status": "OK",
        "market_date": latest.isoformat(),
        "record_count": len(entries),
        "note": f"유효 행 {len(entries)}개 · 60D 채점 {evaluated}건",
    })


def check_pipeline_health(
    data_dir: str | Path = "data",
    *,
    max_age_hours: float = 72.0,
    checked_at: datetime | None = None,
) -> HealthReport:
    """Validate the five expected files and summarize missing, stale, or bad data."""
    if not math.isfinite(max_age_hours) or max_age_hours < 0:
        raise ValueError("max_age_hours must be finite and non-negative")
    root = Path(data_dir)
    now = checked_at or datetime.now().astimezone()
    files = [
        _json_status(
            root, now, max_age_hours, name="radar_snapshot", label="발굴 후보 스냅샷",
            filename="radar_snapshot.json", model=RadarSnapshot,
            missing_status="ERROR", invalid_status="ERROR", kind="radar",
        ),
        _json_status(
            root, now, max_age_hours, name="stock_lookup", label="전 종목 조회 인덱스",
            filename="stock_lookup.json", model=StockLookupSnapshot,
            missing_status="WARN", invalid_status="WARN", kind="lookup",
        ),
        _json_status(
            root, now, max_age_hours, name="exit_snapshot", label="Exit Monitor 스냅샷",
            filename="exit_snapshot.json", model=ExitSnapshot,
            missing_status="WARN", invalid_status="ERROR", kind="exit",
        ),
        _json_status(
            root, now, max_age_hours, name="ml_snapshot", label="ML 스냅샷",
            filename="ml_snapshot.json", model=MLSnapshot,
            missing_status="WARN", invalid_status="ERROR", kind="ml",
        ),
        _ledger_status(root, now),
    ]
    overall: HealthStatus = max(
        (item.status for item in files), key=lambda status: _STATUS_ORDER[status]
    )
    errors = sum(item.status == "ERROR" for item in files)
    warnings = sum(item.status == "WARN" for item in files)
    latest_dates = [item.market_date for item in files if item.market_date]
    latest_date = max(latest_dates, default="자료 없음")
    summary = (
        f"5개 핵심 파이프라인 산출물 정상 (최신 거래일 {latest_date})"
        if overall == "OK"
        else f"5개 핵심 파이프라인 산출물 점검 필요 (오류 {errors}건 · 경고 {warnings}건, 최신 거래일 {latest_date})"
    )
    alerts = [f"{item.label}: {item.note}" for item in files if item.status != "OK"]
    return HealthReport(
        checked_at=now,
        overall_status=overall,
        summary=summary,
        files=files,
        alerts=alerts,
    )


def write_health_report(
    report: HealthReport,
    output_path: str | Path = "data/pipeline_health.json",
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
