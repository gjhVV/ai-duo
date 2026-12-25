"""Optional Gemini Bull/Bear notes for the highest-ranked live candidates."""

from __future__ import annotations

import json
import os
from typing import Sequence

import requests

from ..models import CandidateAIBrief, CandidateStock


GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"


def _candidate_prompt(candidate: CandidateStock) -> str:
    payload = {
        "name": candidate.name,
        "ticker": candidate.ticker,
        "sector": candidate.sector,
        "price": candidate.current_price,
        "score": candidate.total_score,
        "price_change_1d_pct": candidate.change_1d_pct,
        "relative_strength_20d_pct": candidate.relative_strength_20d_pct,
        "evidence": candidate.evidence_reasons,
        "risks": candidate.risk_notes,
        "quarterly_trend": [item.model_dump() for item in candidate.quarterly_trend],
        "recent_disclosures": [item.model_dump(mode="json") for item in candidate.recent_disclosures],
    }
    return (
        "다음 한국 주식 후보의 제공된 정보만 근거로 간결한 한국어 투자 브리프를 작성하세요. "
        "불확실하거나 입력에 없는 사실은 만들지 마세요. 매수 권유로 단정하지 말고 조건부 대응 계획을 쓰세요. "
        "반드시 JSON object만 출력하고 bull_points, bear_points, news_summary는 문자열 배열, "
        "action_plan과 model_name은 문자열로 작성하세요.\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def _response_payload(response: object) -> dict:
    payload = response.json()  # type: ignore[attr-defined]
    text = payload["candidates"][0]["content"]["parts"][0]["text"]
    if not isinstance(text, str):
        raise ValueError("Gemini response text is missing")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini response must be a JSON object")
    return parsed


def enrich_candidates_with_ai_brief(
    candidates: Sequence[CandidateStock], *, api_key: str | None = None, max_items: int = 5
) -> Sequence[CandidateStock]:
    """Add optional Gemini notes to at most the first five ranked candidates.

    Missing credentials and any provider/response failure leave the quantitative
    candidate intact with ``ai_brief=None``.
    """
    token = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
    if not token or not token.strip():
        return candidates
    limit = min(5, max(0, int(max_items)))
    for candidate in candidates[:limit]:
        candidate.ai_brief = None
        try:
            response = requests.post(
                GEMINI_URL,
                params={"key": token.strip()},
                json={
                    "contents": [{"role": "user", "parts": [{"text": _candidate_prompt(candidate)}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "temperature": 0.2,
                    },
                },
                timeout=12,
            )
            response.raise_for_status()
            parsed = _response_payload(response)
            parsed.setdefault("model_name", GEMINI_MODEL)
            candidate.ai_brief = CandidateAIBrief.model_validate(parsed)
        except Exception:
            candidate.ai_brief = None
    return candidates
