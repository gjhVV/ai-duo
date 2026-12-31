"""Naver mobile stock API client with tolerant field normalization."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from html import unescape
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

import requests

from .cache import JsonCache, RateLimitedJsonClient, iso_week_cache_date, pooled_session


DEFAULT_BASE_URL = "https://m.stock.naver.com/api"
DEFAULT_CHART_BASE_URL = "https://api.stock.naver.com/chart/domestic"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
WON_PER_EOK = 100_000_000

# Standard Naver WICS upjong codes used when its listing pages are blocked or
# omit the user's industry code. Keep these Korean labels as a no-network fallback.
WICS_UPJONG_NAMES = {
    "261": "제약",
    "262": "생물공학",
    "263": "건강관리업체와서비스",
    "264": "백화점과일반상점",
    "265": "전문소매",
    "266": "화장품",
    "267": "IT서비스",
    "268": "소프트웨어",
    "269": "디스플레이장비와부품",
    "270": "컴퓨터와주변기기",
    "271": "게임엔터테인먼트",
    "272": "화학",
    "273": "포장재",
    "274": "섬유,의류,신발,호화품",
    "275": "가정용품",
    "276": "레저용품",
    "277": "교육서비스",
    "278": "반도체와반도체장비",
    "279": "건설",
    "280": "건축제품",
    "281": "건강관리장비와용품",
    "282": "전자장비와기기",
    "283": "전기제품",
    "284": "전기장비",
    "285": "복합기업",
    "286": "가스유틸리티",
    "287": "전기유틸리티",
    "288": "건강관리기술",
    "289": "생명과학도구및서비스",
    "290": "다각화된통신서비스",
    "291": "무선통신서비스",
    "292": "핸드셋",
    "293": "전자제품",
    "294": "통신장비",
    "295": "항공우주와국방",
    "296": "항공화물운송과물류",
    "297": "항공사",
    "298": "해운사",
    "299": "기계",
    "300": "조선",
    "301": "항공우주와국방",
    "302": "자동차",
    "303": "자동차부품",
    "304": "자동차",
    "305": "도로와철도운송",
    "306": "운송인프라",
    "307": "항공화물운송과물류",
    "308": "항공사",
    "309": "해운사",
    "310": "무역회사와판매업체",
    "311": "복합기업",
    "312": "건축제품",
    "313": "석유와가스",
    "314": "에너지장비및서비스",
    "315": "석탄및연료",
    "316": "금속및광업",
    "317": "철강",
    "318": "종이와목재",
    "319": "용기와포장",
    "320": "생명보험",
    "321": "손해보험",
    "322": "은행",
    "323": "증권",
    "324": "상업서비스와공급품",
    "325": "자본시장",
    "326": "부동산",
    "327": "인터넷과카탈로그소매",
    "328": "호텔,레스토랑,레저",
    "329": "상업서비스와공급품",
    "330": "미디어",
    "331": "광고",
    "332": "방송과엔터테인먼트",
    "333": "출판",
    "334": "무역회사와판매업체",
    "335": "식품",
    "336": "음료",
    "337": "담배",
    "338": "식품과기본식료품소매",
    "339": "식품과기본식료품소매",
}


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9가-힣]", "", str(value).lower())


def _walk(value: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        yield value
        for nested in value.values():
            yield from _walk(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk(nested)


def _find(value: Any, aliases: tuple[str, ...]) -> Any | None:
    wanted = {_key(alias) for alias in aliases}
    for mapping in _walk(value):
        for key, item in mapping.items():
            if _key(key) in wanted:
                if isinstance(item, Mapping):
                    for child_key in ("value", "text", "rawValue", "displayValue"):
                        if child_key in item:
                            return item[child_key]
                return item
        # Naver integration responses often encode metrics as {code, value} rows.
        label = next(
            (mapping[k] for k in ("code", "key", "name", "title", "label") if k in mapping),
            None,
        )
        if label is not None and _key(label) in wanted:
            for value_key in ("value", "text", "rawValue", "displayValue"):
                if value_key in mapping:
                    return mapping[value_key]
    return None


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("%", "").replace("−", "-")
    if not text or text in {"-", "N/A", "—", "없음"}:
        return None
    # Naver may render market-cap values in Korean large-number units.
    if "조" in text or "억" in text:
        total = 0.0
        trillion = re.search(r"(-?\d+(?:\.\d+)?)\s*조", text)
        eok = re.search(r"(-?\d+(?:\.\d+)?)\s*억", text)
        if trillion:
            total += float(trillion.group(1)) * 10_000
        if eok:
            total += float(eok.group(1))
        if total:
            return total
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) >= 8 and text[:8].isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text.replace(".", "-")[:10])


def _date_from_row(value: Any) -> date | None:
    if value is None:
        return None
    try:
        return _as_date(value)
    except (TypeError, ValueError):
        return None


def _direct_value(row: Mapping[str, Any], aliases: tuple[str, ...]) -> Any | None:
    wanted = {_key(alias) for alias in aliases}
    for key, value in row.items():
        if _key(key) in wanted:
            if isinstance(value, Mapping):
                for child_key in ("value", "text", "rawValue", "displayValue"):
                    if child_key in value:
                        return value[child_key]
            return value
    return None


def _dated_rows(payload: Any, date_aliases: tuple[str, ...]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    seen: set[int] = set()
    for mapping in _walk(payload):
        marker = id(mapping)
        if marker in seen or _date_from_row(_direct_value(mapping, date_aliases)) is None:
            continue
        seen.add(marker)
        rows.append(mapping)
    return rows


def _market_cap_won(value: Any) -> float | None:
    amount = _number(value)
    if amount is None:
        return None
    text = str(value)
    if "조" in text or "억" in text:
        return amount * WON_PER_EOK
    # Naver's list API uses 억 for compact numeric values and won on some feeds.
    return amount if abs(amount) >= WON_PER_EOK else amount * WON_PER_EOK


def _money_amount_won(value: Any) -> float | None:
    amount = _number(value)
    if amount is None:
        return None
    text = str(value)
    return amount * WON_PER_EOK if "조" in text or "억" in text else amount


def _investor_net_won(row: Mapping[str, Any], kind: str, close: float) -> float:
    names = {
        "foreign": ("foreign", "foreigner", "외국인"),
        "institutional": ("institutional", "institution", "organ", "기관"),
        "individual": ("individual", "retail", "개인"),
    }[kind]
    direct_aliases: list[str] = []
    quantity_aliases: list[str] = []
    buy_aliases: list[str] = []
    sell_aliases: list[str] = []
    for name in names:
        direct_aliases.extend(
            (
                f"{name}NetBuyAmount", f"{name}NetBuyValue", f"{name}NetPurchaseAmount",
                f"{name}NetPurchaseValue", f"{name}NetAmount", f"{name}순매수금액", f"{name}순매수대금",
            )
        )
        quantity_aliases.extend(
            (
                f"{name}NetBuyQuantity", f"{name}NetBuyVolume", f"{name}NetBuy",
                f"{name}NetPurchaseQuantity", f"{name}NetPurchaseVolume", f"{name}NetPurchase",
                f"{name}PureBuyQuant", f"{name}PureBuyQuantity",
                f"{name}순매수수량", f"{name}순매수량", f"{name}순매수",
            )
        )
        buy_aliases.extend((f"{name}BuyVolume", f"{name}BuyQuantity", f"{name}Buy", f"{name}매수수량", f"{name}매수"))
        sell_aliases.extend((f"{name}SellVolume", f"{name}SellQuantity", f"{name}Sell", f"{name}매도수량", f"{name}매도"))
    direct = _direct_value(row, tuple(direct_aliases))
    if direct is not None:
        return _money_amount_won(direct) or 0.0
    quantity = _direct_value(row, tuple(quantity_aliases))
    parsed_quantity = _number(quantity)
    if parsed_quantity is not None:
        return parsed_quantity * close
    buy = _number(_direct_value(row, tuple(buy_aliases)))
    sell = _number(_direct_value(row, tuple(sell_aliases)))
    if buy is not None or sell is not None:
        return ((buy or 0.0) - (sell or 0.0)) * close
    return 0.0


def _finance_label(value: Any) -> str:
    if isinstance(value, Mapping):
        label = _direct_value(
            value, ("title", "label", "name", "period", "date", "value", "key", "code")
        )
        return str(label or "").strip()
    return str(value or "").strip()


def _finance_period_key(label: str) -> tuple[int, int] | None:
    match = re.search(r"(?<!\d)(20\d{2})(?!\d)", label)
    if not match:
        return None
    remainder = label[match.end():]
    month_match = re.search(r"(?:[./-]\s*(0?[1-9]|1[0-2])\b|\b(0?[1-9]|1[0-2])\s*월)", remainder)
    quarter_match = re.search(r"\bQ\s*([1-4])|([1-4])\s*분기", remainder, re.IGNORECASE)
    month = int(next((value for value in month_match.groups() if value), 0)) if month_match else 0
    if quarter_match and not month:
        quarter = int(next(value for value in quarter_match.groups() if value))
        month = quarter * 3
    return int(match.group(1)), month


def _finance_is_estimate(value: Any, label: str) -> bool:
    if isinstance(value, Mapping):
        flag = _direct_value(
            value, ("isEstimate", "isForecast", "isConsensus", "estimated", "forecast")
        )
        if isinstance(flag, bool):
            return flag
        if flag is not None and str(flag).strip().lower() in {
            "1", "true", "yes", "y", "예상", "추정", "estimated", "forecast"
        }:
            return True
    return bool(re.search(r"\(\s*E\s*\)|\bE\b|예상|추정|전망", label, re.IGNORECASE))


def _finance_columns(finance_info: Mapping[str, Any]) -> tuple[list[str], list[str], list[int]]:
    raw_titles = _direct_value(finance_info, ("trTitleList", "titleList", "periodList"))
    if not isinstance(raw_titles, list):
        return [], [], []
    titles = [_finance_label(value) for value in raw_titles]
    keys = [
        str(_direct_value(value, ("key", "columnKey")) or title).strip()
        if isinstance(value, Mapping) else title
        for value, title in zip(raw_titles, titles)
    ]
    actual_indices = [
        index for index, (raw, label) in enumerate(zip(raw_titles, titles))
        if label and not _finance_is_estimate(raw, label)
    ]
    if any(_finance_period_key(titles[index]) is not None for index in actual_indices):
        actual_indices.sort(
            key=lambda index: (_finance_period_key(titles[index]) or (-1, -1), index)
        )
    return titles, keys, actual_indices


def _finance_row_value(
    row: Mapping[str, Any],
    titles: list[str],
    index: int,
    column_keys: Sequence[str] | None = None,
) -> Any | None:
    cell_source = _direct_value(
        row, ("columns", "dataList", "valueList", "values", "cells", "data", "items")
    )
    targets = {_key(titles[index])} if index < len(titles) else set()
    if column_keys is not None and index < len(column_keys):
        targets.add(_key(column_keys[index]))

    def cell_value(value: Any) -> Any | None:
        if isinstance(value, Mapping):
            return _find(value, ("value", "text", "rawValue", "displayValue", "amount", "data"))
        return value

    if isinstance(cell_source, list):
        mapped: dict[str, Any] = {}
        for cell in cell_source:
            if not isinstance(cell, Mapping):
                continue
            label = _finance_label(cell)
            value = cell_value(cell)
            if label and value is not None:
                mapped[_key(label)] = value
        for target in targets:
            if target in mapped:
                return mapped[target]
        if index < len(cell_source):
            return cell_value(cell_source[index])
        return None
    if isinstance(cell_source, Mapping):
        for label, value in cell_source.items():
            if _key(label) in targets:
                return cell_value(value)
    if targets:
        for label, value in row.items():
            if _key(label) in targets:
                return cell_value(value)
    return None


def _finance_metrics(payload: Any) -> dict[str, Any]:
    finance_info = _find(payload, ("financeInfo",))
    if not isinstance(finance_info, Mapping):
        return {}
    titles, column_keys, actual_indices = _finance_columns(finance_info)
    row_list = _direct_value(finance_info, ("rowList", "rows", "financeRows"))
    if not isinstance(row_list, list) or not actual_indices:
        return {}

    rows: dict[str, Mapping[str, Any]] = {}
    for row in row_list:
        if not isinstance(row, Mapping):
            continue
        label = _finance_label(_direct_value(row, ("title", "label", "name", "itemName", "code")))
        normalized = _key(label)
        if "부채비율" in normalized or "debtratio" in normalized:
            rows["debt_ratio_pct"] = row
        elif normalized == "roe" or "자기자본이익률" in normalized or "returnonequity" in normalized:
            rows["roe_pct"] = row
        elif "영업이익률" in normalized or "operatingprofitmargin" in normalized:
            rows["op_margin_pct"] = row
        elif (
            ("영업이익" in normalized or "operatingprofit" in normalized)
            and "률" not in normalized and "margin" not in normalized
        ):
            rows["operating_profit"] = row

    values: dict[str, Any] = {}
    latest_index = actual_indices[-1]
    for field in ("debt_ratio_pct", "roe_pct", "op_margin_pct"):
        row = rows.get(field)
        values[field] = (
            _number(_finance_row_value(row, titles, latest_index, column_keys)) if row else None
        )

    profit_row = rows.get("operating_profit")
    profit_values = [
        _number(_finance_row_value(profit_row, titles, index, column_keys)) if profit_row else None
        for index in actual_indices
    ]
    latest_profit = profit_values[-1] if profit_values else None
    prior_profit = profit_values[-2] if len(profit_values) >= 2 else None
    values["earnings_turnaround"] = bool(
        latest_profit is not None and prior_profit is not None and latest_profit > 0 and prior_profit < 0
    )
    values["yoy_op_profit_growth_pct"] = (
        round((latest_profit - prior_profit) / abs(prior_profit) * 100, 4)
        if latest_profit is not None and prior_profit not in (None, 0)
        else None
    )
    consecutive_losses = 0
    for profit in reversed(profit_values[-3:]):
        if profit is None or profit >= 0:
            break
        consecutive_losses += 1
    values["consecutive_operating_loss_years"] = consecutive_losses
    return values


def _quarter_finance_metrics(payload: Any) -> dict[str, Any]:
    """Extract recent quarterly trend and confirmed-quarter profit-turn metrics."""
    finance_info = _find(payload, ("financeInfo",))
    if not isinstance(finance_info, Mapping):
        return {}
    titles, column_keys, actual_indices = _finance_columns(finance_info)
    row_list = _direct_value(finance_info, ("rowList", "rows", "financeRows"))
    if not isinstance(row_list, list) or not titles:
        return {}
    margin_row: Mapping[str, Any] | None = None
    profit_row: Mapping[str, Any] | None = None
    revenue_row: Mapping[str, Any] | None = None
    for row in row_list:
        if not isinstance(row, Mapping):
            continue
        label = _key(_finance_label(_direct_value(row, ("title", "label", "name", "itemName", "code"))))
        if "영업이익률" in label or "operatingprofitmargin" in label:
            margin_row = row
        elif (
            ("영업이익" in label or "operatingprofit" in label)
            and "률" not in label and "margin" not in label
        ):
            profit_row = row
        elif any(alias in label for alias in ("매출액", "매출", "revenue", "sales")):
            revenue_row = row

    raw_titles = _direct_value(finance_info, ("trTitleList", "titleList", "periodList"))
    raw_titles = raw_titles if isinstance(raw_titles, list) else []
    trend_indices = [
        index for index, title in enumerate(titles) if title and index < len(titles)
    ]
    trend_indices.sort(
        key=lambda index: (_finance_period_key(titles[index]) or (-1, -1), index)
    )
    trend_indices = trend_indices[-4:]
    quarterly_trend: list[dict[str, Any]] = []
    for index in trend_indices:
        period_key = _finance_period_key(titles[index])
        period = (
            f"{period_key[0]}.{period_key[1]:02d}"
            if period_key is not None and period_key[1] > 0
            else titles[index]
        )
        raw_title = raw_titles[index] if index < len(raw_titles) else titles[index]
        quarterly_trend.append({
            "period": period,
            "revenue_eok": (
                _number(_finance_row_value(revenue_row, titles, index, column_keys))
                if revenue_row else None
            ),
            "op_profit_eok": (
                _number(_finance_row_value(profit_row, titles, index, column_keys))
                if profit_row else None
            ),
            "op_margin_pct": (
                _number(_finance_row_value(margin_row, titles, index, column_keys))
                if margin_row else None
            ),
            "is_consensus": _finance_is_estimate(raw_title, titles[index]),
        })

    if len(actual_indices) < 2:
        return {"quarterly_trend": quarterly_trend}
    prior_index, latest_index = actual_indices[-2:]
    prior_margin = (
        _number(_finance_row_value(margin_row, titles, prior_index, column_keys))
        if margin_row else None
    )
    latest_margin = (
        _number(_finance_row_value(margin_row, titles, latest_index, column_keys))
        if margin_row else None
    )
    prior_profit = (
        _number(_finance_row_value(profit_row, titles, prior_index, column_keys))
        if profit_row else None
    )
    latest_profit = (
        _number(_finance_row_value(profit_row, titles, latest_index, column_keys))
        if profit_row else None
    )
    return {
        "quarterly_trend": quarterly_trend,
        "op_margin_change_qoq_pct": (
            round(latest_margin - prior_margin, 4)
            if latest_margin is not None and prior_margin is not None else None
        ),
        "quarterly_turnaround": bool(
            latest_profit is not None and prior_profit is not None
            and latest_profit > 0 and prior_profit < 0
        ),
    }


def _sector_name(payload: Any) -> Any | None:
    stock_info = _find(payload, ("stockInfo",))
    compare_info = _find(payload, ("industryCompareInfo", "industryInfo"))
    aliases = (
        "industryName", "wicsIndustryName", "sectorName", "industry", "sector",
        "industryGroupName", "industryNameText", "industryCodeName", "wicsSectorName",
        "업종명", "업종",
    )
    for source in (stock_info, compare_info, payload):
        if source is None:
            continue
        sector = _find(source, aliases)
        if sector is not None and not isinstance(sector, (Mapping, list)) and str(sector).strip():
            return sector
        code_info = _find(source, ("industryCode", "wicsIndustryCode"))
        if isinstance(code_info, Mapping):
            sector = _find(code_info, ("industryName", "name", "text", "displayName"))
            if sector is not None and not isinstance(sector, (Mapping, list)) and str(sector).strip():
                return sector
    if isinstance(compare_info, Mapping):
        sector = _find(compare_info, ("name", "value"))
        if sector is not None and not isinstance(sector, (Mapping, list)):
            return sector
    return None


def _industry_code(payload: Any) -> str | None:
    for mapping in _walk(payload):
        for alias in ("industryCode", "wicsIndustryCode", "upjongCode", "industryCd"):
            value = _direct_value(mapping, (alias,))
            if isinstance(value, Mapping):
                value = _find(value, ("code", "id", "value", "industryCode"))
            if value is not None and str(value).strip():
                return str(value).strip()
    return None


def _industry_map(payload: Any) -> dict[str, str]:
    code_aliases = ("industryCode", "wicsIndustryCode", "upjongCode", "industryCd", "itemCode", "code")
    name_aliases = (
        "industryName", "wicsIndustryName", "upjongName", "sectorName", "codeName",
        "industry", "itemName", "name",
    )
    result: dict[str, str] = {}
    for row in _walk(payload):
        code = next(
            (value for alias in code_aliases if (value := _direct_value(row, (alias,))) is not None),
            None,
        )
        name = next(
            (value for alias in name_aliases if (value := _direct_value(row, (alias,))) is not None),
            None,
        )
        if isinstance(code, Mapping):
            code_info = code
            code = _find(code, ("code", "id", "value", "industryCode"))
            if name is None:
                name = _find(code_info, name_aliases)
        if isinstance(name, Mapping):
            name = _find(name, ("name", "text", "value", "displayName"))
        if code is None or name is None:
            continue
        code_text, name_text = str(code).strip(), str(name).strip()
        if code_text and name_text:
            result[code_text] = name_text
    return result


def _industry_map_with_wics_fallback(mapping: Mapping[str, str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for code, name in WICS_UPJONG_NAMES.items():
        result[code] = name
        result[code.zfill(4)] = name
    for raw_code, raw_name in mapping.items():
        code, name = str(raw_code).strip(), str(raw_name).strip()
        if not code or not name:
            continue
        result[code] = name
        if code.isdigit():
            result[code.lstrip("0") or "0"] = name
            result[code.zfill(4)] = name
    return result


def _html_industry_map(payload: bytes) -> dict[str, str]:
    """Parse Naver Finance's legacy upjong table into code/name pairs."""
    if not payload:
        return {}
    declared = re.search(rb"charset\s*=\s*['\"]?([A-Za-z0-9._-]+)", payload[:4096], re.IGNORECASE)
    encodings = ([declared.group(1).decode("ascii", "ignore")] if declared else [])
    encodings.extend(("cp949", "euc-kr", "utf-8-sig", "utf-8"))
    decoded: list[str] = []
    for encoding in dict.fromkeys(encodings):
        try:
            decoded.append(payload.decode(encoding))
        except (LookupError, UnicodeDecodeError):
            continue
    if not decoded:
        decoded.append(payload.decode("utf-8", errors="replace"))
    # Prefer the candidate that preserves the most Hangul; cp949 can decode
    # arbitrary UTF-8 bytes without raising, so successful decoding alone is
    # not enough to identify the source encoding.
    document = max(
        decoded,
        key=lambda value: sum("\uac00" <= char <= "\ud7a3" for char in value)
        - value.count("\ufffd"),
    )
    result: dict[str, str] = {}
    for anchor in re.finditer(r"<a\b([^>]*)>(.*?)</a\s*>", document, re.IGNORECASE | re.DOTALL):
        href_match = re.search(r"\bhref\s*=\s*(['\"])(.*?)\1", anchor.group(1), re.IGNORECASE | re.DOTALL)
        if href_match is None:
            continue
        href = unescape(href_match.group(2))
        query = parse_qs(urlparse(href).query)
        if query.get("type", [""])[0].lower() != "upjong":
            continue
        code = query.get("no", [""])[0].strip()
        if not code.isdigit():
            continue
        name = unescape(re.sub(r"<[^>]*>", " ", anchor.group(2)))
        name = re.sub(r"\s+", " ", name).strip()
        if name:
            result[code] = name
            normalized_code = code.lstrip("0") or "0"
            result[normalized_code] = name
            result[code.zfill(4)] = name
    return result


def _stock_rows(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, Mapping)]
    for mapping in _walk(payload):
        for key in ("stocks", "items", "stockList", "resultList"):
            rows = mapping.get(key)
            if isinstance(rows, list):
                return [item for item in rows if isinstance(item, Mapping)]
    return []


class NaverCollector:
    """Collect Naver listing pages and normalize per-stock profile metrics."""

    def __init__(
        self,
        client: RateLimitedJsonClient | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        chart_base_url: str = DEFAULT_CHART_BASE_URL,
        cache: JsonCache | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chart_base_url = chart_base_url.rstrip("/")
        self.cache = cache or getattr(client, "cache", None) or JsonCache()
        if client is None:
            session = pooled_session()
            session.headers.update(
                {
                    "User-Agent": DEFAULT_USER_AGENT,
                    "Accept": "application/json, text/plain, */*",
                    "Referer": "https://m.stock.naver.com/",
                }
            )
            self.client = RateLimitedJsonClient(cache=self.cache, session=session, min_interval=0.15)
        else:
            self.client = client

    def get_market_stocks(
        self,
        market: str,
        *,
        page_size: int = 100,
        cache_date: date | None = None,
        max_pages: int = 1000,
    ) -> list[dict[str, Any]]:
        market = market.upper()
        if market not in {"KOSPI", "KOSDAQ"}:
            raise ValueError("market must be KOSPI or KOSDAQ")
        if page_size < 1 or max_pages < 1:
            raise ValueError("page_size and max_pages must be positive")

        normalized: list[dict[str, Any]] = []
        total_count: int | None = None
        for page in range(1, max_pages + 1):
            params = {"page": page, "pageSize": page_size}
            payload = self.client.get_json(
                f"{self.base_url}/stocks/marketValue/{market}",
                params=params,
                namespace="naver-market",
                cache_date=cache_date,
            )
            rows = _stock_rows(payload)
            if not rows:
                break
            if total_count is None:
                count = _find(payload, ("totalCount", "total_count", "totalItems"))
                count_number = _number(count)
                total_count = int(count_number) if count_number is not None else None
            for row in rows:
                ticker = _find(row, ("itemCode", "stockCode", "code", "ticker"))
                name = _find(row, ("stockName", "itemName", "name"))
                if ticker is None or name is None:
                    continue
                normalized.append(
                    {
                        "ticker": str(ticker).zfill(6),
                        "name": str(name),
                        "market": market,
                        "sector": _find(row, ("industryName", "sectorName", "industry", "sector")),
                        "current_price": _number(_find(row, ("closePrice", "currentPrice", "close"))),
                        "market_cap": _market_cap_won(_find(row, ("marketValue", "marketCap", "market_cap", "시가총액"))),
                        "change_1d_pct": _number(
                            _find(row, ("fluctuationsRatio", "changeRate", "change1dPct"))
                        ),
                    }
                )
            if len(rows) < page_size or (total_count is not None and page * page_size >= total_count):
                break
        return normalized

    def get_market_master(
        self,
        market_date: date | datetime | str,
        markets: Iterable[str] = ("KOSPI", "KOSDAQ"),
        *,
        max_pages: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return Naver listings in the common KRX master row shape.

        Market capitalization is normalized to raw won; the shared pipeline
        converts it to 억 for screening just as it does for KRX responses.
        """
        if max_pages < 1:
            raise ValueError("max_pages must be positive")
        cache_day = _as_date(market_date)
        rows: list[dict[str, Any]] = []
        selected_markets = (markets,) if isinstance(markets, str) else markets
        for market_value in selected_markets:
            market = str(market_value).upper()
            for stock in self.get_market_stocks(
                market, cache_date=cache_day, max_pages=max_pages
            ):
                cap = _market_cap_won(stock.get("market_cap"))
                rows.append(
                    {
                        "ticker": str(stock["ticker"]).zfill(6),
                        "name": str(stock["name"]),
                        "market": market,
                        "market_cap": cap,
                        "sector": stock.get("sector"),
                        "current_price": stock.get("current_price"),
                        "change_1d_pct": stock.get("change_1d_pct"),
                    }
                )
        return rows

    def get_industry_map(self, cache_date: date | None = None) -> dict[str, str]:
        """Load the Naver industry code/name table once per ISO week."""
        weekly_date = iso_week_cache_date(cache_date)
        for endpoint in ("stocks/upjong", "stocks/industry", "stocks/industry/all"):
            try:
                payload = self.client.get_json(
                    f"{self.base_url}/{endpoint}",
                    namespace="naver-upjong",
                    cache_date=weekly_date,
                )
            except Exception:
                continue
            mapped = _industry_map(payload)
            if mapped:
                return _industry_map_with_wics_fallback(mapped)
        get_bytes = getattr(self.client, "get_bytes", None)
        if callable(get_bytes):
            try:
                payload = get_bytes(
                    "https://finance.naver.com/sise/sise_group.naver?type=upjong",
                    namespace="naver-upjong-html",
                    cache_date=weekly_date,
                )
            except Exception:
                return _industry_map_with_wics_fallback({})
            if isinstance(payload, bytes):
                return _industry_map_with_wics_fallback(_html_industry_map(payload))
        return _industry_map_with_wics_fallback({})

    def get_daily_market_data(
        self,
        ticker: str,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
    ) -> list[dict[str, Any]]:
        """Fetch and normalize Naver daily OHLCV for one stock."""
        start_day, end_day = _as_date(start_date), _as_date(end_date)
        code = str(ticker).zfill(6)
        payload = self.client.get_json(
            f"{self.chart_base_url}/item/{code}/day",
            params={
                "startDateTime": start_day.strftime("%Y%m%d") + "0000",
                "endDateTime": end_day.strftime("%Y%m%d") + "0000",
            },
            namespace="naver-daily",
            cache_date=end_day,
        )
        rows: list[dict[str, Any]] = []
        for raw in _dated_rows(payload, ("localDate", "date", "businessDay", "tradingDate")):
            day = _date_from_row(_direct_value(raw, ("localDate", "date", "businessDay", "tradingDate")))
            close = _number(_direct_value(raw, ("closePrice", "close", "종가")))
            if day is None or close is None or close <= 0 or not start_day <= day <= end_day:
                continue
            volume = _number(
                _direct_value(
                    raw,
                    ("accumulatedTradingVolume", "tradingVolume", "volume", "거래량"),
                )
            ) or 0.0
            opening = _number(_direct_value(raw, ("openPrice", "open", "시가"))) or close
            high = _number(_direct_value(raw, ("highPrice", "high", "고가"))) or close
            low = _number(_direct_value(raw, ("lowPrice", "low", "저가"))) or close
            trading_value = _money_amount_won(
                _direct_value(
                    raw,
                    ("accumulatedTradingValue", "tradingValue", "trading_value", "거래대금"),
                )
            )
            market_cap = _market_cap_won(
                _direct_value(raw, ("marketValue", "marketCap", "market_cap", "시가총액"))
            )
            rows.append(
                {
                    "date": day.isoformat(),
                    "ticker": code,
                    "open": int(round(opening)),
                    "high": int(round(high)),
                    "low": int(round(low)),
                    "close": int(round(close)),
                    "volume": int(round(volume)),
                    "trading_value": int(round(trading_value if trading_value is not None else close * volume)),
                    "market_cap": market_cap,
                }
            )
        rows.sort(key=lambda row: row["date"])
        return rows

    def get_investor_trading_value(
        self,
        ticker: str,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
        *,
        page_size: int = 60,
        max_pages: int = 1,
        bizdate: date | datetime | str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch Naver investor trend and estimate net-buy value in won.

        ``bizdate`` starts at a past session instead of paging back from today.

        Explicit net-buy amount fields are used directly. Share-quantity fields
        are multiplied by that day's close price to estimate KRW value.
        """
        start_day, end_day = _as_date(start_date), _as_date(end_date)
        if page_size < 1 or max_pages < 1:
            raise ValueError("page_size and max_pages must be positive")
        code = str(ticker).zfill(6)
        rows: list[dict[str, Any]] = []
        seen_dates: set[date] = set()
        previous_oldest_date: date | None = None
        cursor_date = _as_date(bizdate) if bizdate is not None else None
        for page in range(1, max_pages + 1):
            params = {"pageSize": page_size, "page": page}
            if previous_oldest_date is not None:
                cursor_date = previous_oldest_date - timedelta(days=1)
            if cursor_date is not None:
                params["bizdate"] = cursor_date.strftime("%Y%m%d")
            payload = self.client.get_json(
                f"{self.base_url}/stock/{code}/trend",
                params=params,
                namespace="naver-investor",
                cache_date=end_day,
            )
            date_aliases = ("localDate", "date", "businessDay", "tradingDate", "bizdate", "bizDate")
            page_rows = _dated_rows(payload, date_aliases)
            parsed_days = [
                _date_from_row(_direct_value(row, date_aliases))
                for row in page_rows
            ]
            page_rows_with_dates = [
                (row, day) for row, day in zip(page_rows, parsed_days) if day is not None
            ]
            if not page_rows_with_dates:
                break
            page_dates = {day for _, day in page_rows_with_dates}
            if not page_dates.difference(seen_dates):
                break
            oldest_page_date = min(page_dates)
            for raw, day in page_rows_with_dates:
                if not start_day <= day <= end_day:
                    continue
                close = _number(_direct_value(raw, ("closePrice", "close", "종가")))
                if close is None or close <= 0:
                    continue
                rows.append(
                    {
                        "date": day.isoformat(),
                        "ticker": code,
                        "foreign": _investor_net_won(raw, "foreign", close),
                        "institutional": _investor_net_won(raw, "institutional", close),
                        "individual": _investor_net_won(raw, "individual", close),
                    }
                )
            seen_dates.update(page_dates)
            if previous_oldest_date is not None and oldest_page_date >= previous_oldest_date:
                break
            if len(page_rows) < page_size or oldest_page_date <= start_day:
                break
            previous_oldest_date = oldest_page_date
        rows.sort(key=lambda row: row["date"])
        return list({row["date"]: row for row in rows}.values())

    def get_index_daily_market_data(
        self,
        market: str,
        start_date: date | datetime | str,
        end_date: date | datetime | str,
    ) -> list[dict[str, Any]]:
        """Fetch Naver KOSPI or KOSDAQ daily index closes for benchmarks."""
        normalized_market = market.upper()
        if normalized_market not in {"KOSPI", "KOSDAQ"}:
            raise ValueError("market must be KOSPI or KOSDAQ")
        start_day, end_day = _as_date(start_date), _as_date(end_date)
        payload = self.client.get_json(
            f"{self.chart_base_url}/index/{normalized_market}/day",
            params={
                "startDateTime": start_day.strftime("%Y%m%d") + "0000",
                "endDateTime": end_day.strftime("%Y%m%d") + "0000",
            },
            namespace="naver-index",
            cache_date=end_day,
        )
        rows: list[dict[str, Any]] = []
        for raw in _dated_rows(payload, ("localDate", "date", "businessDay", "tradingDate")):
            day = _date_from_row(_direct_value(raw, ("localDate", "date", "businessDay", "tradingDate")))
            close = _number(_direct_value(raw, ("closePrice", "close", "종가", "indexValue")))
            if day is not None and close is not None and close > 0 and start_day <= day <= end_day:
                rows.append({"date": day.isoformat(), "close": close})
        rows.sort(key=lambda row: row["date"])
        return list({row["date"]: row for row in rows}.values())

    def get_stock_profile(
        self, ticker: str, *, cache_date: date | None = None, include_finance: bool = True
    ) -> dict[str, Any]:
        code = str(ticker).zfill(6)
        payload = self.client.get_json(
            f"{self.base_url}/stock/{code}/integration",
            namespace="naver-stock",
            cache_date=cache_date,
        )
        finance_payload = None
        if include_finance:
            try:
                finance_payload = self.client.get_json(
                    f"{self.base_url}/stock/{code}/finance/annual",
                    namespace="naver-finance-annual",
                    cache_date=iso_week_cache_date(cache_date),
                )
            except Exception:
                # The finance endpoint is an enrichment source; retain the
                # integration profile if annual statements are temporarily absent.
                pass
        finance = _finance_metrics(finance_payload)
        integration_roe = _number(_find(payload, ("roe", "ROE", "자기자본이익률")))
        integration_debt = _number(_find(payload, ("debtRatio", "debtRatioPct", "부채비율")))
        integration_op_margin = _number(
            _find(payload, ("operatingProfitMargin", "opMargin", "영업이익률"))
        )
        sector = _sector_name(payload)
        return {
            "ticker": code,
            "name": _find(payload, ("stockName", "itemName", "name")),
            "sector": sector,
            "industry_code": _industry_code(payload),
            "week52_high": _number(
                _find(payload, ("highPriceOf52Weeks", "high52Week", "52주 최고가", "52주 최고"))
            ),
            "week52_low": _number(
                _find(payload, ("lowPriceOf52Weeks", "low52Week", "52주 최저가", "52주 최저"))
            ),
            "per": _number(_find(payload, ("per", "PER", "주가수익비율"))),
            "pbr": _number(_find(payload, ("pbr", "PBR", "주가순자산비율"))),
            "roe_pct": finance.get("roe_pct") if finance.get("roe_pct") is not None else integration_roe,
            "debt_ratio_pct": (
                finance.get("debt_ratio_pct")
                if finance.get("debt_ratio_pct") is not None else integration_debt
            ),
            "op_margin_pct": (
                finance.get("op_margin_pct")
                if finance.get("op_margin_pct") is not None else integration_op_margin
            ),
            "earnings_turnaround": bool(finance.get("earnings_turnaround", False)),
            "yoy_op_profit_growth_pct": finance.get("yoy_op_profit_growth_pct"),
            "consecutive_operating_loss_years": int(
                finance.get("consecutive_operating_loss_years", 0)
            ),
            "market_cap": _market_cap_won(
                _find(payload, ("marketValue", "marketCap", "시가총액"))
            ),
        }

    def get_quarterly_financial_metrics(
        self, ticker: str, *, cache_date: date | None = None
    ) -> dict[str, Any]:
        """Fetch weekly-cached quarterly operating margin and turnaround data."""
        code = str(ticker).zfill(6)
        payload = self.client.get_json(
            f"{self.base_url}/stock/{code}/finance/quarter",
            namespace="naver-finance-quarter",
            cache_date=iso_week_cache_date(cache_date),
        )
        return _quarter_finance_metrics(payload)
