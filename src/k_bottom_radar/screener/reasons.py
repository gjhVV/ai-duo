"""Korean evidence and risk note generation for scored candidates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .common import GateResult, StageResult, grade_for_score, number


def generate_evidence_reasons(stages: Sequence[StageResult]) -> list[str]:
    """Return three or four stage-specific Korean reasons, without duplicates."""
    selected: list[str] = []
    for stage in stages:
        if stage.evidence:
            selected.append(stage.evidence[0])
    for stage in stages:
        for reason in stage.evidence[1:]:
            if len(selected) >= 4:
                break
            if reason not in selected:
                selected.append(reason)
        if len(selected) >= 4:
            break
    return selected[:4]


def generate_risk_notes(
    stages: Sequence[StageResult], gate: GateResult | None = None
) -> list[str]:
    """Return at most two concise Korean risk notes."""
    notes: list[str] = list(gate.failed_reasons if gate is not None else ())
    for stage in stages:
        for risk in stage.risks:
            if risk not in notes:
                notes.append(risk)
            if len(notes) >= 2:
                return notes[:2]
    if not notes:
        notes.append("실적·수급·공시 변화에 따라 후보 점수와 위험도는 달라질 수 있습니다.")
    return notes[:2]


def analyze_candidate(
    stock: Mapping[str, Any],
    gate: GateResult,
    stage2: StageResult,
    stage3: StageResult,
    stage4: StageResult,
) -> dict[str, Any]:
    """Assemble validated score fields and Korean explanations for one stock."""
    stages = (stage2, stage3, stage4)
    total = round(sum(stage.score for stage in stages), 1) if gate.passed else 0.0
    stage_scores = {
        "stage2_price": round(stage2.score, 1) if gate.passed else 0.0,
        "stage3_flow": round(stage3.score, 1) if gate.passed else 0.0,
        "stage4_catalyst": round(stage4.score, 1) if gate.passed else 0.0,
    }
    evidence = generate_evidence_reasons(stages) if gate.passed else []
    if gate.passed and len(evidence) < 3:
        available = [
            f"{label} 점수는 {stage.score:.1f}/{stage.maximum:.0f}점입니다."
            for label, stage in zip(("가격·거래량", "수급", "업종·실적"), stages)
        ]
        evidence.extend(item for item in available if item not in evidence)
        evidence = evidence[:4]
    return {
        "passed": gate.passed,
        "stage1_checks": {
            key: gate.checks[key]
            for key in ("normal_listing", "liquidity_ok", "financial_safe", "debt_ok", "overhang_safe")
        },
        "scores": stage_scores,
        "total_score": total,
        "grade": grade_for_score(total),
        "evidence_reasons": evidence,
        "risk_notes": generate_risk_notes(stages, gate),
        "rebound_confirmed": stage2.details.get("rebound_confirmed"),
        "rebound_signals": list(stage2.details.get("rebound_signals", ())),
    }
