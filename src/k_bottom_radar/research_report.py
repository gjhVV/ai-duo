"""Short Korean research digest and opt-in delivery through existing channels."""

from __future__ import annotations

import os
from typing import Mapping

import requests

from .exit_models import ExitSnapshot
from .models import RadarSnapshot


def _pct(value: float | None) -> str:
    return "자료 없음" if value is None else f"{value:+.2f}%"


def render_report(
    radar: RadarSnapshot, entry: dict, cases: dict, exits: ExitSnapshot | None,
) -> tuple[str, str]:
    """Return a Markdown report and a plain, bounded mobile version."""
    mode = "샘플" if radar.meta.data_mode == "sample" else "실전"
    title = f"K-Bottom Radar {entry['market_date']} · {mode} · {entry['market_regime'] or '국면 미확인'}"
    lines = [f"### {title}", ""]
    mobile = [title]
    validation = entry.get("validation")
    if validation:
        status = f"ML {entry['ml_status']} · {entry['ml_verdict']}"
        lines.append(f"- {status} · {entry['ml_model_version']} · {entry['ml_reason']}")
        scope = entry.get("prediction_scope") or "GLOBAL"
        mobile.append(f"{status} · 예측 {scope}")
        if validation.get("specialists"):
            lines.append(f"- 후보 예측 모델 {scope} · 전체 검증 성과는 통합 모델 기준")
        overall = validation.get("oos_performance")
        if overall:
            metrics = (
                f"검증 {overall['samples']}건 중 {overall['selected']}건 선택 · "
                f"Brier {overall['brier_score']:.4f} · 순수익 {_pct(overall['avg_net_return_pct'])} · "
                f"KOSPI 대비 {_pct(overall['avg_net_alpha_pct'])} ({overall['benchmark_pairs']}건)"
            )
            lines.extend([
                f"- 학습 {validation['train_samples']}건 · 기간 중첩 제외 {validation['purged_samples']}건 "
                f"· 왕복 비용 {validation['round_trip_cost_pct']:.2f}%",
                f"- {metrics}",
            ])
            mobile.append(metrics)
            for regime, stats in validation["by_regime"].items():
                lines.append(
                    f"- {regime} 검증 {stats['samples']}건 중 {stats['selected']}건 선택 · "
                    f"순수익 {_pct(stats['avg_net_return_pct'])} · KOSPI 대비 {_pct(stats['avg_net_alpha_pct'])}"
                )
        for regime, result in validation.get("specialists", {}).items():
            detail = (
                f"- {regime} 전용 모델 {result['verdict']} · 학습 {result['train_dates']}일 "
                f"({result['train_samples']}건) · 검증 {result['oos_dates']}일 ({result['oos_samples']}건)"
            )
            if result.get("performance"):
                detail += (
                    f" · Brier 통합 {result['global_performance']['brier_score']:.4f} "
                    f"→ 전용 {result['performance']['brier_score']:.4f}"
                )
            lines.append(f"{detail} · {result['reason']}")
    lines.append(
        f"- T0 60일 초과수익 {_pct(entry['t0_alpha_60d_pct'])} · "
        f"분할 매도 순수익 {_pct(entry['peak_artistic_net_pct'])}"
    )
    if exits:
        alerts = [f"{p.name}({p.status})" for p in exits.positions if p.status != "HOLD"]
        if alerts:
            text = "매도 점검 · " + ", ".join(alerts[:5])
            lines.append(f"- {text}")
            mobile.append(text)
    lines.extend(["", "#### 상위 후보와 유사했던 과거 60거래일 사례", "",
                  "상승 비율은 과거 사례 중 종가 수익률이 양수였던 비율입니다. 표본이 5건 미만이면 비율을 생략합니다.", ""])
    for candidate, match in zip(radar.candidates[:5], cases["items"]):
        stats = match["stats"]
        text = (
            f"{candidate.rank}. {candidate.name}({candidate.ticker}) {candidate.current_price:,}원 "
            f"({candidate.change_1d_pct:+.1f}%) · {candidate.total_score:.1f}점 · 유사 {stats['count']}건"
        )
        if stats["count"] >= 5:
            text += f" 중 상승 {stats['positive_rate_pct']:.1f}% · 평균 {_pct(stats['avg_return_pct'])}"
        mobile.append(text)
        lines.append(text)
        if stats["count"]:
            lines.append(
                f"   - 실전 {match['live_count']}건 · 평균 최저 수익률 {_pct(stats['avg_min_return_pct'])} · "
                f"동일 국면 {match['same_regime']['count']}건"
            )
        for label, key in (("상승", "gain"), ("비상승", "non_gain")):
            sample = match["examples"].get(key)
            if sample:
                lines.append(
                    f"   - {label} 사례 {sample['name']}({sample['ticker']}) "
                    f"{sample['market_date']} · {_pct(sample['return_60d_pct'])}"
                )
    if not radar.candidates:
        lines.append("해당 조건을 통과한 후보가 없습니다.")
        mobile.append("최종 후보 없음")
    return "\n".join(lines) + "\n", "\n".join(mobile)[:1900]


def send_digest(text: str, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Send only to configured channels, never logging URLs, credentials or response bodies."""
    env = os.environ if environ is None else environ
    token = env.get("TELEGRAM_BOT_TOKEN")
    chat = env.get("TELEGRAM_CHAT_ID")
    webhook = env.get("DISCORD_WEBHOOK_URL")
    channels = {}
    if token and chat:
        channels["telegram"] = (f"https://api.telegram.org/bot{token}/sendMessage",
                                {"chat_id": chat, "text": text})
    if webhook:
        channels["discord"] = (webhook, {"content": text, "allowed_mentions": {"parse": []}})
    results = {}
    for channel, (url, payload) in channels.items():
        try:
            response = requests.post(url, json=payload, timeout=10, allow_redirects=False)
            ok = 200 <= response.status_code < 300
            if ok and channel == "telegram":
                ok = response.json().get("ok") is True
            results[channel] = "sent" if ok else "failed"
        except (requests.RequestException, ValueError, AttributeError):
            results[channel] = "failed"
    return results
