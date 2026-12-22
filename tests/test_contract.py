"""Contract validation tests for the sample snapshot and key invariants."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar.models import RadarSnapshot


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "radar_snapshot.sample.json"


def test_sample_snapshot_matches_contract() -> None:
    snapshot = RadarSnapshot.model_validate_json(SAMPLE_PATH.read_text(encoding="utf-8"))

    assert snapshot.schema_version == "1.0.0"
    assert len(snapshot.candidates) == snapshot.meta.final_candidate_count
    assert all(len(candidate.price_series) >= 10 for candidate in snapshot.candidates)


def test_contract_rejects_candidate_with_failed_stage1_gate() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][0]["stage1_checks"]["debt_ok"] = False

    with pytest.raises(ValidationError, match="required stage1 checks"):
        RadarSnapshot.model_validate(payload)


def test_contract_rejects_negative_counts() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["meta"]["universe_count"] = -1

    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        RadarSnapshot.model_validate(payload)


def test_contract_rejects_score_sum_mismatch() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][0]["scores"]["stage2_price"] += 1

    with pytest.raises(ValidationError, match="total_score must match"):
        RadarSnapshot.model_validate(payload)


def test_contract_rejects_short_price_series() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][0]["price_series"] = payload["candidates"][0]["price_series"][:9]

    with pytest.raises(ValidationError, match="at least 10 items"):
        RadarSnapshot.model_validate(payload)


def test_contract_rejects_nonconsecutive_ranks() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][1]["rank"] = 3

    with pytest.raises(ValidationError, match="ranks must be consecutive"):
        RadarSnapshot.model_validate(payload)


def test_contract_rejects_candidates_not_sorted_by_score() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][0], payload["candidates"][1] = (
        {**payload["candidates"][1], "rank": 1},
        {**payload["candidates"][0], "rank": 2},
    )

    # Ranks remain consecutive, so this exercises descending score order.
    with pytest.raises(ValidationError, match="sorted by total_score descending"):
        RadarSnapshot.model_validate(payload)
