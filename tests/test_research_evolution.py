"""Regression checks for the historical evidence and reporting pipeline."""

from datetime import timedelta
import json
from pathlib import Path

from k_bottom_radar.ml.ledger import candidate_features
from k_bottom_radar.ml.similar_cases import build_similar_cases
from k_bottom_radar.ml_models import LedgerEntry
from k_bottom_radar.models import RadarSnapshot


DATA = Path(__file__).resolve().parents[1] / "data"


def _radar():
    return RadarSnapshot.model_validate_json((DATA / "radar_snapshot.sample.json").read_text())


def test_neighbours_use_only_prior_outcomes_and_one_match_per_instrument():
    radar = _radar()
    candidate = radar.candidates[0]
    day = radar.meta.market_date
    row = LedgerEntry(
        market_date=day - timedelta(days=100), ticker="000001", name="가",
        entry_price=10000, rule_score=77, grade="A", features=candidate_features(candidate),
        return_60d_pct=15, benchmark_return_60d_pct=5, min_return_60d_pct=-6,
        evaluated_60d_at=day - timedelta(days=1),
    )
    loss = row.model_copy(update={"ticker": "000002", "return_60d_pct": -9})
    history = [
        row.model_copy(update={"return_60d_pct": -70}),
        loss, loss.model_copy(update={"market_date": day - timedelta(days=99)}),
        row.model_copy(update={"ticker": "000003", "evaluated_60d_at": day}),
        row.model_copy(update={"ticker": "000004", "evaluated_60d_at": None}),
        row.model_copy(update={"ticker": "000005", "evaluated_60d_at": day + timedelta(days=1)}),
    ]
    before = radar.model_dump()
    result = build_similar_cases(radar, [row], history)
    assert result["history_count"] == 3
    match = result["items"][0]
    assert match["stats"] == {
        "count": 2, "positive_rate_pct": 50, "avg_return_pct": 3,
        "avg_min_return_pct": -6, "benchmark_pairs": 2, "avg_alpha_pct": -2,
    }
    assert match["examples"]["gain"]["source"] == "live"
    assert match["examples"]["non_gain"]["ticker"] == "000002"
    assert radar.model_dump() == before
    empty = build_similar_cases(radar, [], [])
    assert empty["items"][0]["stats"]["positive_rate_pct"] is None
    json.dumps(empty, allow_nan=False)
