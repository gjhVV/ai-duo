"""Network-free pipeline health contract and CLI regressions."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import pytest
from pydantic import ValidationError

from k_bottom_radar import cli
from k_bottom_radar.health import check_pipeline_health
from k_bottom_radar.health_models import HealthReport


ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_health_sample_validates_and_enforces_worst_status() -> None:
    sample = ROOT / "data/pipeline_health.sample.json"
    report = HealthReport.model_validate_json(sample.read_text(encoding="utf-8"))

    assert report.schema_version == "1.0.0"
    assert len(report.files) == 5
    assert report.overall_status == "WARN"
    broken = json.loads(sample.read_text(encoding="utf-8"))
    broken["overall_status"] = "OK"
    with pytest.raises(ValidationError, match="worst file status"):
        HealthReport.model_validate(broken)


def test_health_check_reports_all_five_artifacts_and_strict_error_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "radar_snapshot.json").write_text("{invalid", encoding="utf-8")
    output = tmp_path / "health.json"

    assert cli.main([
        "health", "--data-dir", str(data_dir), "--output", str(output),
    ]) == 0
    report = HealthReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.overall_status == "ERROR"
    assert [item.name for item in report.files] == [
        "radar_snapshot", "stock_lookup", "exit_snapshot", "ml_snapshot", "picks_ledger"
    ]
    assert report.files[0].status == "ERROR"
    assert all(item.status == "WARN" for item in report.files[1:])
    assert cli.main([
        "health", "--data-dir", str(data_dir), "--output", str(output), "--strict",
    ]) == 1
    assert "pipeline health written" in capsys.readouterr().out


def test_validate_health_cli_accepts_positional_path_and_age_cutoff(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    report = check_pipeline_health(
        data_dir,
        max_age_hours=72,
        checked_at=datetime.now(timezone.utc),
    )
    output = tmp_path / "pipeline_health.json"
    output.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    assert cli.main(["validate-health", str(output)]) == 0
    assert cli.main([
        "health", "--data-dir", str(data_dir), "--output", str(output),
        "--max-age-hours", "-1",
    ]) == 2
