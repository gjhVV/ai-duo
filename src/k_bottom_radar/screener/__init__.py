"""Four-stage low-price rebound screening and candidate explanations."""

from collections.abc import Mapping
from typing import Any

from ..config import DEFAULT_CONFIG, RadarConfig
from .common import GateResult, StageResult, grade_for_score
from .reasons import analyze_candidate, generate_evidence_reasons, generate_risk_notes
from .stage1_filter import evaluate_stage1, filter_stage1
from .stage2_price import score_stage2
from .stage3_flow import score_stage3
from .stage4_catalyst import score_stage4


def score_candidate(
    stock: Mapping[str, Any], config: RadarConfig = DEFAULT_CONFIG
) -> dict[str, Any]:
    """Run the hard gate and all three score stages for one normalized stock."""
    gate = evaluate_stage1(stock, config)
    if not gate.passed:
        empty = StageResult(0.0, 30.0)
        return analyze_candidate(stock, gate, empty, StageResult(0.0, 35.0), StageResult(0.0, 35.0))
    return analyze_candidate(
        stock,
        gate,
        score_stage2(stock, config),
        score_stage3(stock, config),
        score_stage4(stock, config),
    )


__all__ = [
    "GateResult", "StageResult", "analyze_candidate", "evaluate_stage1",
    "filter_stage1", "generate_evidence_reasons", "generate_risk_notes",
    "grade_for_score", "score_candidate", "score_stage2", "score_stage3", "score_stage4",
]
