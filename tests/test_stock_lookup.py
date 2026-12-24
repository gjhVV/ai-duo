"""Network-free contract, classification, and stock inspection regressions."""

from copy import deepcopy
from datetime import date, timedelta
import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from k_bottom_radar import cli, pipeline
from k_bottom_radar.config import RadarConfig
from k_bottom_radar.exit_models import ExitSnapshot, WatchlistPosition
from k_bottom_radar.exit_monitor import resolve_ticker_query
from k_bottom_radar.lookup_models import StockLookupSnapshot
from k_bottom_radar.ml_models import CandidatePrediction, LedgerEntry, MLFeatureVector
from k_bottom_radar.models import CandidateStock, RadarSnapshot
from k_bottom_radar.pipeline import build_lookup_snapshot, inspect_stock

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/stock_lookup.sample.json"
RADAR_SAMPLE = ROOT / "data/radar_snapshot.sample.json"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("stock lookup tests must not contact the network")
    monkeypatch.setattr("requests.sessions.Session.request", fail)


def test_sample_contract():
    lookup = StockLookupSnapshot.model_validate_json(SAMPLE.read_text(encoding="utf-8"))
    assert lookup.meta.total_stocks == 3
    assert lookup.stocks[1].rank == 1
    assert lookup.stocks[0].rebound_confirmed is None
    assert lookup.stocks[0].rebound_signals == []
    assert lookup.stocks[0].quarterly_trend == []
    assert lookup.stocks[0].recent_disclosures == []
    radar = RadarSnapshot.model_validate_json(RADAR_SAMPLE.read_text(encoding="utf-8"))
    assert radar.candidates[0].rebound_confirmed is None
    assert radar.candidates[0].quarterly_trend == []


def test_alphanumeric_tickers_normalize_across_contract_models():
    lookup_payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    lookup_payload["stocks"][0]["ticker"] = " 0008z0 "
    lookup = StockLookupSnapshot.model_validate(lookup_payload)
    assert lookup.stocks[0].ticker == "0008Z0"

    radar_payload = json.loads(RADAR_SAMPLE.read_text(encoding="utf-8"))
    candidate_payload = radar_payload["candidates"][0]
    candidate_payload["ticker"] = " 0008z0 "
    candidate_payload["sector_context"]["leader_ticker"] = " 0008z0 "
    candidate = CandidateStock.model_validate(candidate_payload)
    assert candidate.ticker == candidate.sector_context.leader_ticker == "0008Z0"

    holding = WatchlistPosition(
        ticker=" 0008z0 ", avg_buy_price=100, buy_date=date(2026, 1, 2)
    )
    assert holding.ticker == "0008Z0"
    exit_payload = json.loads((ROOT / "data/exit_snapshot.sample.json").read_text(encoding="utf-8"))
    exit_payload["positions"][0]["ticker"] = " 0008z0 "
    exit_snapshot = ExitSnapshot.model_validate(exit_payload)
    assert exit_snapshot.positions[0].ticker == "0008Z0"

    features = MLFeatureVector(
        dist_from_52w_low_pct=10, dist_from_52w_high_pct=-20, volume_ratio_20d=1,
        smart_money_mcap_pct=1, twin_buy_days=2, divergence_detected=0,
        catchup_gap_pct=10, leader_dist_52w_high_pct=-5,
    )
    ledger = LedgerEntry(
        market_date=date(2026, 1, 2), ticker=" 0008z0 ", name="신규종목",
        entry_price=100, rule_score=50, grade="B", features=features,
    )
    prediction = CandidatePrediction(
        ticker=" 0008z0 ", name="신규종목", win_prob_60d_pct=50,
        confidence="LOW", top_drivers=[],
    )
    assert ledger.ticker == prediction.ticker == "0008Z0"


def test_build_lookup_and_ticker_resolver_accept_mixed_code():
    bundle = make_bundle()
    bundle["stocks"][0]["ticker"] = "0008z0"
    radar = cli._build_snapshot(bundle, config=RadarConfig(max_candidates_per_sector=3))
    lookup = build_lookup_snapshot(bundle, radar, config=RadarConfig(max_candidates_per_sector=3))

    assert any(item.ticker == "0008Z0" for item in radar.candidates)
    assert any(item.ticker == "0008Z0" for item in lookup.stocks)
    assert resolve_ticker_query(
        "0008Z0", [{"ticker": "0008z0", "name": "신규종목"}]
    ) == ("0008Z0", "신규종목")


def test_lookup_clamps_scores_normalizes_summary_and_sanitizes_numeric_fields():
    stock = make_stock("0008Z0", "테스트업종")
    stock.update(
        market_cap_eok=-25,
        avg_value_20d_eok=float("nan"),
        volume_ratio_20d=float("inf"),
        ma20=-5,
        price_series=[
            {"date": "12-01", "close": -1},
            {"date": "12-02", "close": 0},
            {"date": "12-03", "close": 101},
        ],
    )
    config = RadarConfig()
    analysis = pipeline.score_candidate(stock, config)
    gate = pipeline.evaluate_stage1(stock, config)
    item = pipeline._lookup_item(
        stock, analysis, gate,
        {"stage2_price": 1000, "stage3_flow": -10, "stage4_catalyst": float("nan")},
        100.1, "CUTOFF_SCORE", "  점수\n 상한\r\n 정규화 ",
    )

    assert item.total_score == 100
    assert item.scores.stage2_price == 100
    assert item.scores.stage3_flow == item.scores.stage4_catalyst == 0
    assert item.selection_summary == "점수 상한 정규화"
    assert item.market_cap_eok == 0
    assert item.avg_value_20d_eok == item.volume_ratio_20d == item.ma20 == 0
    assert item.recent_closes == [101]


def test_lookup_skips_one_invalid_item_and_keeps_snapshot_invariants(caplog):
    bundle = make_bundle()
    radar = cli._build_snapshot(bundle, config=RadarConfig())
    invalid_ticker = bundle["stocks"][-1]["ticker"]
    bundle["stocks"][-1]["market"] = "NASDAQ"

    with caplog.at_level(logging.WARNING, logger="k_bottom_radar.pipeline"):
        lookup = build_lookup_snapshot(bundle, radar, config=RadarConfig())

    assert lookup.meta.total_stocks == len(bundle["stocks"]) - 1
    assert invalid_ticker not in {item.ticker for item in lookup.stocks}
    assert f"Skipping lookup item {invalid_ticker}" in caplog.text
    assert [(-item.market_cap_eok, item.ticker) for item in lookup.stocks] == sorted(
        (-item.market_cap_eok, item.ticker) for item in lookup.stocks
    )


def test_lookup_merges_lookup_only_stocks_and_deduplicates_tickers():
    bundle = make_bundle()
    duplicate = bundle["stocks"][0]
    bundle["lookup_only_stocks"] = [
        {
            "ticker": duplicate["ticker"], "name": "중복 행", "market": "KOSPI",
            "current_price": 150, "market_cap_eok": 500,
            "stage1_failed_reasons": ["중복 ticker는 기존 상세 행을 유지"],
        },
        {
            "ticker": "900001", "name": "마이크로캡", "market": "KOSDAQ",
            "current_price": 120, "market_cap_eok": 90,
            "stage1_failed_reasons": ["시가총액 기준 미달"],
        },
    ]
    radar = cli._build_snapshot(bundle, config=RadarConfig())

    lookup = build_lookup_snapshot(bundle, radar, config=RadarConfig())
    by_ticker = {item.ticker: item for item in lookup.stocks}

    assert lookup.meta.total_stocks == len(bundle["stocks"]) + 1
    assert len(by_ticker) == lookup.meta.total_stocks
    assert by_ticker["900001"].selection_status == "STAGE1_FAILED"
    assert by_ticker["900001"].current_price == 120
    assert by_ticker[duplicate["ticker"]].name == duplicate["name"]
    assert [(-item.market_cap_eok, item.ticker) for item in lookup.stocks] == sorted(
        (-item.market_cap_eok, item.ticker) for item in lookup.stocks
    )


def test_rs_cutoff_is_reported_in_lookup_and_excludes_candidate():
    bundle = make_bundle()
    bundle["stocks"][0]["relative_strength_20d_pct"] = -15.1
    config = RadarConfig(require_positive_smart_flow=False, max_candidates_per_sector=0)
    radar = cli._build_snapshot(bundle, config=config, min_score=0)

    lookup = build_lookup_snapshot(bundle, radar, config=config)
    item = next(stock for stock in lookup.stocks if stock.ticker == "000001")

    assert "000001" not in {candidate.ticker for candidate in radar.candidates}
    assert item.selection_status == "CUTOFF_RS"
    assert "상대강도" in item.selection_summary


def test_lookup_uses_compact_json_for_more_than_fifty_stocks(tmp_path):
    bundle = make_bundle()
    bundle["lookup_only_stocks"] = [
        {
            "ticker": f"7{index:05d}", "name": f"조회전용{index}", "market": "KOSPI",
            "current_price": 100 + index, "market_cap_eok": 10 + index,
            "stage1_failed_reasons": ["전 종목 인덱스 회귀 테스트"],
        }
        for index in range(60)
    ]
    config = RadarConfig()
    radar = cli._build_snapshot(bundle, config=config)
    lookup = build_lookup_snapshot(bundle, radar, config=config)
    output = tmp_path / "stock_lookup.json"

    pipeline.write_lookup_snapshot(lookup, output)

    text = output.read_text(encoding="utf-8")
    expected = json.dumps(
        lookup.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
    ) + "\n"
    assert len(lookup.stocks) > 50
    assert text == expected
    assert StockLookupSnapshot.model_validate_json(text).meta.total_stocks == len(lookup.stocks)


@pytest.mark.parametrize("mutation", [
    lambda x: x["meta"].update(total_stocks=4),
    lambda x: x["stocks"].reverse(),
    lambda x: x["stocks"][0].update(rank=1),
    lambda x: x["stocks"][1].update(rank=None),
    lambda x: x["stocks"][1].update(rank=0),
    lambda x: x["stocks"][1].update(recent_closes=[1] * 21),
    lambda x: x["stocks"][1].update(recent_closes=[0]),
    lambda x: x["stocks"][1].update(recent_closes=[1.5]),
    lambda x: x["stocks"][1].update(recent_closes=["1"]),
    lambda x: x["stocks"][1].update(selection_status="UNKNOWN"),
    lambda x: x["stocks"][1].update(extra=True),
    lambda x: x["stocks"][1]["flow_20d"].update(retail_eok=1),
    lambda x: x["stocks"][1]["sector_context"].update(leader_ticker="000001"),
    lambda x: x["stocks"][1].update(market_cap_eok=x["stocks"][0]["market_cap_eok"], ticker="000001"),
])
def test_invalid_contract(mutation):
    payload = json.loads(SAMPLE.read_text(encoding="utf-8"))
    mutation(payload)
    with pytest.raises(ValidationError):
        StockLookupSnapshot.model_validate(payload)


def make_stock(ticker, sector):
    stock = deepcopy(json.loads(RADAR_SAMPLE.read_text(encoding="utf-8"))["candidates"][0])
    stock.update(
        ticker=ticker, name=f"종목{ticker}", sector=sector, market_cap_eok=2000,
        normal_listing=True, is_common_stock=True, debt_ratio_pct=90,
        consecutive_operating_loss_years=0, capital_impaired=False, overhang_safe=True,
        avg_value_20d_eok=20, dist_from_52w_low_pct=15, dist_from_52w_high_pct=-35,
        volume_ratio_20d=3, change_1d_pct=4, ma20=100, ma20_slope_positive=True,
        volume_std_20d=1, volume_std_60d=3, current_price=110,
        smart_money_5d_eok=25, prior_foreign_20d_eok=-20, prior_inst_20d_eok=-20,
        earnings_turnaround=True, shareholder_event=True,
    )
    stock["flow_20d"].update(foreign_eok=35, inst_eok=20, smart_money_mcap_pct=2.75, twin_buy_days=8)
    stock["sector_context"].update(leader_dist_52w_high_pct=-2, catchup_gap_pct=35, sector_high_count=2)
    stock["fundamentals"].update(pbr=0.8, roe_pct=8)
    stock["price_series"] = [
        {"date": f"11-{i+1:02}", "close": 85+i, "cum_smart_flow_eok": i*4}
        for i in range(26)
    ]
    return stock


def make_bundle():
    # A strong, score-tied population tests the stable input ranking and cap
    # before the global Top 20, including a capped sector outside the Top 20.
    stocks = [make_stock(f"{i:06}", "공통업종" if i <= 4 else f"업종{i}") for i in range(1, 25)]
    stocks[23]["sector"] = stocks[22]["sector"]  # one sector entirely below Top 20
    stage1 = make_stock("100001", "실패")
    stage1.update(overhang_safe=False, dist_from_52w_low_pct=70)
    price = make_stock("100002", "가격")
    price.update(dist_from_52w_low_pct=36)
    flow = make_stock("100003", "수급")
    flow.update(smart_money_5d_eok=-1)
    flow["flow_20d"].update(foreign_eok=-2, inst_eok=-1, smart_money_mcap_pct=-0.15)
    score = make_stock("100004", "점수")
    score.update(
        ma20=200, ma20_slope_positive=False, above_ma60=False, ma60=200,
        change_1d_pct=0, volume_ratio_20d=0, new_52w_low=True,
        earnings_turnaround=False, shareholder_event=False, smart_money_5d_eok=1,
        yoy_op_profit_growth_pct=0, op_margin_change_qoq_pct=0,
    )
    score["sector_context"].update(leader_dist_52w_high_pct=-30, catchup_gap_pct=0, sector_high_count=0)
    score["flow_20d"].update(foreign_eok=1, inst_eok=0, smart_money_mcap_pct=.05, twin_buy_days=0)
    score["fundamentals"].update(pbr=5, roe_pct=-5)
    score["price_series"] = [
        {"date": f"11-{i+1:02}", "close": 110, "cum_smart_flow_eok": 0} for i in range(20)
    ]
    return {"stocks": stocks + [stage1, price, flow, score], "market_date": "2026-12-24", "data_mode": "live", "market_regime": "BEAR"}


def test_seven_selection_statuses_and_actual_candidate_scores():
    bundle = make_bundle()
    bundle["stocks"][0]["quarterly_trend"] = [{
        "period": "2026.09", "revenue_eok": 1300,
        "op_profit_eok": 120, "op_margin_pct": 9.2, "is_consensus": False,
    }]
    bundle["stocks"][0]["recent_disclosures"] = [{
        "date": "2026-12-20", "title": "공급계약 체결", "category": "catalyst",
        "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261220000001",
    }]
    config = RadarConfig(max_candidates_per_sector=3)
    snapshot = cli._build_snapshot(bundle, config=config)
    lookup = build_lookup_snapshot(bundle, snapshot, config=config)
    items = {stock.ticker: stock for stock in lookup.stocks}
    assert lookup.meta.effective_min_score == 55
    assert len(items) == len(bundle["stocks"])
    assert items["000001"].selection_status == "TOP_CANDIDATE"
    assert items["000004"].selection_status == "SECTOR_CAPPED"
    assert items["100001"].selection_status == "STAGE1_FAILED"
    assert items["100001"].stage1_failed_reasons
    assert not items["100001"].stage1_passed
    assert items["100001"].rank is None
    assert items["100001"].total_score > 0
    assert items["100001"].rebound_confirmed is not None
    assert any(score > 0 for score in items["100001"].scores.model_dump().values())
    assert items["100001"].evidence_reasons
    assert items["100002"].selection_status == "CUTOFF_LOW_HIGH"
    assert items["100003"].selection_status == "CUTOFF_FLOW"
    assert items["100004"].selection_status == "CUTOFF_SCORE"
    assert items["000024"].selection_status == "RANK_OUTSIDE_TOP20"
    assert {item.selection_status for item in items.values()} == {
        "TOP_CANDIDATE", "STAGE1_FAILED", "CUTOFF_LOW_HIGH", "CUTOFF_FLOW",
        "CUTOFF_SCORE", "SECTOR_CAPPED", "RANK_OUTSIDE_TOP20",
    }
    for candidate in snapshot.candidates:
        item = items[candidate.ticker]
        assert item.rank == candidate.rank
        assert item.total_score == candidate.total_score
        assert item.scores == candidate.scores
        assert item.evidence_reasons == candidate.evidence_reasons
    candidate = next(row for row in snapshot.candidates if row.ticker == "000001")
    assert candidate.rebound_confirmed is True
    assert candidate.quarterly_trend[0].period == "2026.09"
    assert candidate.recent_disclosures[0].category == "catalyst"
    assert items["000001"].quarterly_trend == candidate.quarterly_trend
    assert items["000001"].recent_disclosures == candidate.recent_disclosures
    assert [stock.ticker for stock in lookup.stocks] == sorted(items)
    assert items["000001"].recent_closes == list(range(91, 111))
    assert all(item.selection_summary and "\n" not in item.selection_summary for item in items.values())


def test_lookup_respects_config_overrides():
    bundle = make_bundle()
    config = RadarConfig(max_candidates_per_sector=0, require_positive_smart_flow=False)
    snapshot = cli._build_snapshot(bundle, config=config, min_score=0)
    lookup = build_lookup_snapshot(bundle, snapshot, config=config)
    items = {item.ticker: item for item in lookup.stocks}
    assert lookup.meta.effective_min_score == 0
    assert items["000004"].selection_status == "TOP_CANDIDATE"
    assert items["100003"].selection_status != "CUTOFF_FLOW"
    assert items["100004"].selection_status != "CUTOFF_SCORE"


def test_lookup_run_and_validate_cli(tmp_path, monkeypatch):
    calls = []
    def collect(**kwargs):
        calls.append(kwargs)
        return make_bundle()
    monkeypatch.setattr(cli, "build_live_bundle", collect)
    radar = tmp_path / "radar.json"
    lookup_path = tmp_path / "lookup.json"
    assert cli.main(["run", "--live", "--output", str(radar), "--lookup-output", str(lookup_path)]) == 0
    assert len(calls) == 1
    lookup = StockLookupSnapshot.model_validate_json(lookup_path.read_text())
    snapshot = RadarSnapshot.model_validate_json(radar.read_text())
    assert lookup.meta.market_date == snapshot.meta.market_date
    assert lookup.meta.total_stocks == len(make_bundle()["stocks"])
    assert cli.main(["validate-lookup", "--input", str(lookup_path)]) == 0
    lookup_path.write_text('{"invalid": true}')
    assert cli.main(["validate-lookup", "--input", str(lookup_path)]) == 2
    assert cli.main(["run", "--live", "--output", str(radar), "--lookup-output", str(radar)]) == 2
    assert len(calls) == 1


def test_prepared_bundle_lookup_and_optional_output(tmp_path):
    source = tmp_path / "bundle.json"
    source.write_text(json.dumps(make_bundle(), ensure_ascii=False), encoding="utf-8")
    radar, lookup = tmp_path / "radar.json", tmp_path / "lookup.json"
    assert cli.main(["run", "--input", str(source), "--output", str(radar)]) == 0
    assert not lookup.exists()
    assert cli.main(["run", "--input", str(source), "--output", str(radar), "--lookup-output", str(lookup)]) == 0
    assert cli.main(["validate-lookup", "--input", str(lookup)]) == 0
    assert cli.main(["run", "--output", str(radar), "--lookup-output", str(lookup)]) == 2


class MockNaver:
    def __init__(self):
        self.calls = []

    def get_market_master(self, day, markets):
        assert markets == ("KOSPI", "KOSDAQ")
        return [{"ticker": "000123", "name": "검증전자", "market": "KOSDAQ", "market_cap_eok": 100}]

    def get_stock_profile(self, ticker, *, cache_date):
        self.calls.append(("profile", ticker))
        return {"industry_code": "0010", "debt_ratio_pct": 100, "week52_low": 1000,
                "week52_high": 2000, "per": 8, "pbr": 0.7, "roe_pct": 10}

    def get_industry_map(self, day):
        return {"10": "전자"}

    def get_daily_market_data(self, ticker, start, day):
        self.calls.append(("daily", ticker))
        return [{"date": day - timedelta(days=69-i), "close": 1100+i, "open": 1100+i,
                 "high": 2000, "low": 1000, "volume": 10000, "trading_value": 1_000_000_000}
                for i in range(70)]

    def get_investor_trading_value(self, ticker, start, day, *, max_pages):
        self.calls.append(("flow", ticker))
        return [{"date": day - timedelta(days=i), "foreign": 100_000_000,
                 "institutional": 100_000_000} for i in range(20)]

    def get_quarterly_financial_metrics(self, ticker, *, cache_date):
        self.calls.append(("quarter", ticker))
        return {
            "quarterly_turnaround": True,
            "op_margin_change_qoq_pct": 3,
            "quarterly_trend": [{
                "period": "2026.09", "revenue_eok": 1200,
                "op_profit_eok": 90, "op_margin_pct": 7.5, "is_consensus": False,
            }],
        }

    def get_index_daily_market_data(self, market, start, day):
        self.calls.append(("index", market))
        return [{"date": day - timedelta(days=69-i), "close": 2000-i} for i in range(70)]


class MockDart:
    def __init__(self):
        self.calls = []

    def get_company_events(self, ticker, **kwargs):
        self.calls.append(ticker)
        return {
            "available": True, "overhang_safe": False, "shareholder_event": True,
            "recent_disclosures": [{
                "date": "2026-12-20", "title": "전환사채 발행 결정", "category": "overhang",
                "url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261220000001",
            }],
        }


def test_inspect_single_stock_and_disable_dart(tmp_path):
    naver, dart = MockNaver(), MockDart()
    config = RadarConfig(min_market_cap_eok=0, min_candidate_score=0)
    item = inspect_stock("검증", market_date=date(2026, 12, 24), cache_dir=tmp_path,
                         naver_collector=naver, dart_collector=dart, config=config)
    assert item.ticker == "000123"
    assert item.sector == "전자"
    assert item.sector_context.catchup_gap_pct == 0
    assert item.relative_strength_20d_pct is not None
    assert item.selection_status == "STAGE1_FAILED"
    assert any("오버행" in reason for reason in item.stage1_failed_reasons)
    assert not item.stage1_passed
    assert item.rank is None
    assert item.total_score > 0
    assert any(score > 0 for score in item.scores.model_dump().values())
    assert item.evidence_reasons
    assert item.rebound_confirmed is not None
    assert item.quarterly_trend[0].period == "2026.09"
    assert item.recent_disclosures[0].category == "overhang"
    assert dart.calls == ["000123"]
    item = inspect_stock("000123", market_date=date(2026, 12, 24), cache_dir=tmp_path,
                         naver_collector=naver, dart_collector=dart, disable_dart=True, config=config)
    assert item.stage1_passed
    assert item.rank is None
    assert item.selection_status == "RANK_OUTSIDE_TOP20"
    assert "확인할 수 없습니다" in item.selection_summary
    assert item.quarterly_trend[0].op_profit_eok == 90
    assert item.recent_disclosures == []
    assert dart.calls == ["000123"]
    assert set(naver.calls) == {("profile", "000123"), ("daily", "000123"), ("flow", "000123"),
                               ("quarter", "000123"), ("index", "KOSPI"), ("index", "KOSDAQ")}
    assert len(item.recent_closes) == 20


def test_inspect_cli_mock(tmp_path, monkeypatch, capsys):
    naver = MockNaver()
    monkeypatch.setattr(pipeline, "NaverCollector", lambda **kwargs: naver)
    monkeypatch.setattr("k_bottom_radar.config.RadarConfig.from_env", classmethod(lambda cls: RadarConfig()))
    lookup = tmp_path / "inspect.json"
    assert cli.main(["inspect", "--query", "검증전자", "--date", "2026-12-24",
                     "--cache-dir", str(tmp_path), "--disable-dart", "--output", str(lookup)]) == 0
    stdout = capsys.readouterr().out
    assert "검증전자 (000123)" in stdout
    assert "STAGE1_FAILED" in stdout  # a microcap must be diagnosed, not skipped
    snapshot = StockLookupSnapshot.model_validate_json(lookup.read_text())
    assert snapshot.meta.total_stocks == 1
    assert snapshot.meta.market_regime == "BEAR"
    assert snapshot.meta.effective_min_score == 55
    assert snapshot.stocks[0].rank is None
    assert cli.main(["validate-lookup", "--input", str(lookup)]) == 0
    assert cli.main(["inspect", "--query", "없는종목", "--disable-dart"]) == 2


def test_cap_applies_even_to_sectors_outside_top_20():
    bundle = make_bundle()
    # Add a pair of equally strong stocks in a late sector; neither can enter
    # the Top 20, but one passes the cap and the other is actually capped.
    bundle["stocks"].extend([make_stock("100005", "후순위"), make_stock("100006", "후순위")])
    config = RadarConfig(max_candidates_per_sector=1)
    snapshot = cli._build_snapshot(bundle, config=config)
    lookup = build_lookup_snapshot(bundle, snapshot, config=config)
    items = {item.ticker: item for item in lookup.stocks}
    # The shared sector near the end of the first population also checks cap
    # handling even when its representative failed the global rank cutoff.
    assert items["100005"].selection_status == "RANK_OUTSIDE_TOP20"
    assert items["100006"].selection_status == "SECTOR_CAPPED"


def test_inspect_refreshes_today_but_keeps_finance_and_historical_cache(tmp_path):
    cache = pipeline._InspectCache(tmp_path)
    today = date.today()
    yesterday = today - timedelta(days=1)
    for namespace in ("naver-daily", "naver-market", "naver-stock", "naver-index", "naver-investor"):
        cache.set(namespace, "key", {"stale": True}, today)
        cache.set(namespace, "key", {"historical": True}, yesterday)
        assert cache.get(namespace, "key", today) is None
        assert cache.get(namespace, "key", yesterday) == {"historical": True}
    cache.set("naver-finance-annual", "key", {"cached": True}, today)
    assert cache.get("naver-finance-annual", "key", today) == {"cached": True}
