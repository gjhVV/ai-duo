"""OpenDART corporate code and disclosure collector."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from io import BytesIO
import logging
import threading
from typing import Any, Mapping
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from .cache import JsonCache, RateLimitedJsonClient, iso_week_cache_date


BASE_URL = "https://opendart.fss.or.kr/api"
CORP_CODE_URL = f"{BASE_URL}/corpCode.xml"
LIST_URL = f"{BASE_URL}/list.json"
LOGGER = logging.getLogger(__name__)

OVERHANG_KEYWORDS = (
    "유상증자",
    "제3자배정",
    "전환사채",
    "신주인수권부사채",
)
CATALYST_KEYWORDS = (
    "자기주식취득",
    "자기주식소각",
    "단일판매공급계약",
    "주식등의대량보유상황보고서",
    "임원주요주주특정증권등소유상황보고서",
)


class DartApiError(RuntimeError):
    """An OpenDART response had a non-empty, non-success status code."""


def _as_date(value: date | str | None) -> date:
    if value is None:
        return date.today()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text)


def _date_from_disclosure(row: Mapping[str, Any]) -> date | None:
    raw = row.get("rcept_dt", row.get("date"))
    if raw is None:
        return None
    try:
        return _as_date(str(raw))
    except (TypeError, ValueError):
        return None


def _normalized_title(value: Any) -> str:
    return "".join(str(value or "").split()).replace("ㆍ", "").replace("·", "").replace("∙", "")


def classify_disclosures(
    disclosures: list[Mapping[str, Any]],
    as_of_date: date | str,
    *,
    overhang_lookback_days: int = 365,
    overhang_max_events: int = 1,
    catalyst_lookback_days: int = 90,
) -> dict[str, Any]:
    """Classify dilution and positive catalyst disclosures within their windows."""
    as_of = _as_date(as_of_date)
    if overhang_lookback_days < 0 or catalyst_lookback_days < 0 or overhang_max_events < 0:
        raise ValueError("DART lookback windows and event limit must be non-negative")
    overhang_start = as_of - timedelta(days=overhang_lookback_days)
    catalyst_start = as_of - timedelta(days=catalyst_lookback_days)
    overhang_titles: list[str] = []
    catalyst_titles: list[str] = []
    classified_rows: list[dict[str, Any]] = []
    for row in disclosures:
        title = str(row.get("report_nm", row.get("report_name", "")) or "").strip()
        normalized = _normalized_title(title)
        report_day = _date_from_disclosure(row)
        if report_day is None or report_day > as_of or not title:
            continue
        is_overhang = overhang_start <= report_day <= as_of and any(
            keyword in normalized for keyword in OVERHANG_KEYWORDS
        )
        is_catalyst = catalyst_start <= report_day <= as_of and any(
            keyword in normalized for keyword in CATALYST_KEYWORDS
        )
        if is_overhang:
            overhang_titles.append(title)
        if is_catalyst:
            catalyst_titles.append(title)
        category = "overhang" if is_overhang else "catalyst" if is_catalyst else "general"
        receipt_no = str(row.get("rcept_no", "") or "").strip()
        classified_rows.append({
            "date": report_day.isoformat(),
            "title": title,
            "category": category,
            "url": (
                f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={receipt_no}"
                if receipt_no else None
            ),
            "_sort_date": report_day,
        })
    # Keep one count per disclosure row, while presenting distinct names to UI.
    distinct_catalysts = list(dict.fromkeys(catalyst_titles))
    priority_rows = sorted(
        (row for row in classified_rows if row["category"] in {"overhang", "catalyst"}),
        key=lambda row: row["_sort_date"], reverse=True,
    )
    general_rows = sorted(
        (row for row in classified_rows if row["category"] == "general"),
        key=lambda row: row["_sort_date"], reverse=True,
    )
    recent_rows = sorted(
        [*priority_rows[:5], *general_rows[:max(0, 5 - len(priority_rows[:5]))]],
        key=lambda row: row["_sort_date"], reverse=True,
    )[:5]
    recent_disclosures = [
        {key: value for key, value in row.items() if key != "_sort_date"}
        for row in recent_rows
    ]
    return {
        "overhang_event_count": len(overhang_titles),
        "overhang_safe": len(overhang_titles) <= overhang_max_events,
        "shareholder_event": bool(catalyst_titles),
        "shareholder_event_summary": "; ".join(distinct_catalysts[:3]),
        "shareholder_event_names": distinct_catalysts,
        "recent_disclosures": recent_disclosures,
    }


class DartCollector:
    """Fetch OpenDART corp codes and per-company disclosure events."""

    def __init__(
        self,
        api_key: str,
        client: RateLimitedJsonClient | Any | None = None,
        *,
        cache: JsonCache | None = None,
        base_url: str = BASE_URL,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("OpenDART api_key is required")
        self.api_key = api_key.strip()
        self.cache = cache or getattr(client, "cache", None) or JsonCache()
        self.client = client or RateLimitedJsonClient(cache=self.cache)
        self.base_url = base_url.rstrip("/")
        self.corp_code_url = f"{self.base_url}/corpCode.xml"
        self.list_url = f"{self.base_url}/list.json"
        self._corp_map_lock = threading.Lock()

    def get_corp_code_map(self, as_of_date: date | str | None = None) -> dict[str, str]:
        """Return the 6-digit stock-code to 8-digit DART corporation-code map."""
        with self._corp_map_lock:
            return self._load_corp_code_map(as_of_date)

    def _load_corp_code_map(self, as_of_date: date | str | None = None) -> dict[str, str]:
        cache_date = _as_date(as_of_date)
        weekly_date = iso_week_cache_date(cache_date)
        cached = self.cache.get("opendart-corp-map", "stock-to-corp", weekly_date)
        if isinstance(cached, dict):
            return {str(stock).zfill(6): str(corp) for stock, corp in cached.items()}
        payload = self.client.get_bytes(
            self.corp_code_url,
            params={"crtfc_key": self.api_key},
            namespace="opendart-corp-zip",
            cache_key="corpCode.xml",
            cache_date=weekly_date,
        )
        try:
            with ZipFile(BytesIO(payload)) as archive:
                xml_name = next(
                    (name for name in archive.namelist() if name.lower().endswith("corpcode.xml")),
                    None,
                )
                if xml_name is None:
                    raise ValueError("corpCode.xml was not found in the OpenDART archive")
                root = ElementTree.fromstring(archive.read(xml_name))
        except (BadZipFile, ElementTree.ParseError) as exc:
            raise ValueError("OpenDART corpCode.xml ZIP could not be parsed") from exc
        mapping: dict[str, str] = {}
        for item in root.findall(".//list"):
            stock_code = (item.findtext("stock_code") or "").strip()
            corp_code = (item.findtext("corp_code") or "").strip()
            if stock_code.isdigit() and corp_code.isdigit():
                mapping[stock_code.zfill(6)] = corp_code.zfill(8)
        self.cache.set("opendart-corp-map", "stock-to-corp", mapping, weekly_date)
        return mapping

    def get_corp_code(self, stock_code: str, as_of_date: date | str | None = None) -> str | None:
        ticker = str(stock_code).strip().zfill(6)
        return self.get_corp_code_map(as_of_date).get(ticker)

    def get_disclosures(
        self,
        stock_code: str,
        *,
        as_of_date: date | str | None = None,
        lookback_days: int = 365,
    ) -> list[dict[str, Any]]:
        """List up to all 100-row pages of disclosures for a KRX ticker."""
        if lookback_days < 0:
            raise ValueError("lookback_days must be non-negative")
        end_day = _as_date(as_of_date)
        corp_code = self.get_corp_code(stock_code, end_day)
        if corp_code is None:
            raise DartApiError(f"no OpenDART corp_code mapping for ticker {str(stock_code).zfill(6)}")
        start_day = end_day - timedelta(days=lookback_days)
        results: list[dict[str, Any]] = []
        page_no = 1
        total_page = 1
        while page_no <= total_page:
            payload = self.client.get_json(
                self.list_url,
                params={
                    "crtfc_key": self.api_key,
                    "corp_code": corp_code,
                    "bgn_de": start_day.strftime("%Y%m%d"),
                    "end_de": end_day.strftime("%Y%m%d"),
                    "page_no": page_no,
                    "page_count": 100,
                },
                namespace="opendart-list",
                cache_date=end_day,
            )
            if not isinstance(payload, Mapping):
                raise DartApiError("OpenDART list.json returned a non-object response")
            status = str(payload.get("status", "000"))
            if status == "013":
                return results
            if status != "000":
                message = str(payload.get("message", "unknown OpenDART error"))
                LOGGER.warning("OpenDART list request failed with status %s: %s", status, message)
                raise DartApiError(f"OpenDART list request failed with status {status}")
            rows = payload.get("list", [])
            if isinstance(rows, list):
                results.extend(dict(row) for row in rows if isinstance(row, Mapping))
            try:
                total_page = max(page_no, int(payload.get("total_page", page_no)))
            except (TypeError, ValueError):
                total_page = page_no
            page_no += 1
        return results

    def get_company_events(
        self,
        stock_code: str,
        *,
        as_of_date: date | str | None = None,
        overhang_lookback_days: int = 365,
        overhang_max_events: int = 1,
        catalyst_lookback_days: int = 90,
    ) -> dict[str, Any]:
        """Collect and classify one issuer's recent capital/catalyst reports."""
        disclosures = self.get_disclosures(
            stock_code,
            as_of_date=as_of_date,
            lookback_days=max(overhang_lookback_days, catalyst_lookback_days),
        )
        result = classify_disclosures(
            disclosures,
            as_of_date or date.today(),
            overhang_lookback_days=overhang_lookback_days,
            overhang_max_events=overhang_max_events,
            catalyst_lookback_days=catalyst_lookback_days,
        )
        result["available"] = True
        return result
