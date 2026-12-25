from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from k_bottom_radar.analysis.ai_brief import enrich_candidates_with_ai_brief
from k_bottom_radar.cli import _build_snapshot
from k_bottom_radar.models import CandidateAIBrief, CandidateStock, RadarSnapshot


SAMPLE = Path(__file__).resolve().parents[1] / "data/radar_snapshot.sample.json"


def _candidates():
    snapshot = RadarSnapshot.model_validate_json(SAMPLE.read_text(encoding="utf-8"))
    return [candidate.model_copy(deep=True) for candidate in snapshot.candidates]


def test_ai_brief_skips_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(
        "k_bottom_radar.analysis.ai_brief.requests.post",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected request")),
    )
    candidates = _candidates()
    result = enrich_candidates_with_ai_brief(candidates)
    assert result is candidates
    assert all(candidate.ai_brief is None for candidate in candidates)


def test_ai_brief_parses_mock_gemini_json_for_top_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    candidates = _candidates()
    calls = []
    brief = {
        "bull_points": ["거래량이 개선됐습니다."],
        "bear_points": ["20일선 아래입니다."],
        "news_summary": ["최근 공시를 확인했습니다."],
        "action_plan": "거래량 회복 여부를 확인합니다.",
    }

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(brief, ensure_ascii=False)}]}}]}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr("k_bottom_radar.analysis.ai_brief.requests.post", fake_post)
    enrich_candidates_with_ai_brief(candidates, api_key="test-key", max_items=1)
    assert len(calls) == 1
    assert calls[0][1]["timeout"] == 12
    assert calls[0][1]["json"]["generationConfig"]["responseMimeType"] == "application/json"
    assert isinstance(candidates[0].ai_brief, CandidateAIBrief)
    assert candidates[0].ai_brief.model_name == "gemini-2.5-flash"
    validated = CandidateStock.model_validate(candidates[0].model_dump(mode="json"))
    assert validated.ai_brief == candidates[0].ai_brief
    assert candidates[1].ai_brief is None


def test_ai_brief_failure_keeps_candidate_without_brief(monkeypatch: pytest.MonkeyPatch) -> None:
    candidate = _candidates()[0]
    monkeypatch.setattr(
        "k_bottom_radar.analysis.ai_brief.requests.post",
        lambda *args, **kwargs: (_ for _ in ()).throw(requests.Timeout("offline")),
    )
    assert enrich_candidates_with_ai_brief([candidate], api_key="test-key") == [candidate]
    assert candidate.ai_brief is None


def test_snapshot_build_calls_ai_brief_only_for_live_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(
        "k_bottom_radar.cli.enrich_candidates_with_ai_brief",
        lambda candidates: calls.append(len(candidates)),
    )
    for mode in ("sample", "live"):
        _build_snapshot({"stocks": [], "data_mode": mode, "market_date": "2026-12-25"})
    assert calls == [0]
