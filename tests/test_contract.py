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


def test_contract_rejects_out_of_order_candidates() -> None:
    payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    payload["candidates"][0], payload["candidates"][1] = (
        {**payload["candidates"][1], "rank": 1},
        {**payload["candidates"][0], "rank": 2},
    )

    # Ranks remain consecutive, so this exercises descending score order.
    with pytest.raises(ValidationError, match="sorted by total_score descending"):
        RadarSnapshot.model_validate(payload)
