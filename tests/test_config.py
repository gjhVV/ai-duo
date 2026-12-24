from pathlib import Path

from k_bottom_radar.config import RadarConfig


def test_candidate_cutoff_defaults() -> None:
    config = RadarConfig()

    assert config.min_market_cap_eok == 800
    assert config.min_price_won == 0
    assert config.min_candidate_score == 50.0
    assert config.min_candidate_rs_20d_pct == -15.0
    assert config.max_candidate_low_distance_pct == 35.0
    assert config.max_candidate_high_distance_pct == -15.0
    assert config.require_positive_smart_flow is True


def test_config_reads_threshold_and_cache_overrides(monkeypatch) -> None:
    monkeypatch.setenv("RADAR_MIN_MARKET_CAP_EOK", "750")
    monkeypatch.setenv("RADAR_MIN_PRICE_WON", "1000")
    monkeypatch.setenv("RADAR_STAGE3_TWIN_BUY_DAYS_MIN", "5")
    monkeypatch.setenv("RADAR_CACHE_DIR", "tmp/radar-cache")
    monkeypatch.setenv("RADAR_MIN_CANDIDATE_SCORE", "62.5")
    monkeypatch.setenv("RADAR_MAX_CANDIDATE_LOW_DISTANCE_PCT", "32")
    monkeypatch.setenv("RADAR_MAX_CANDIDATE_HIGH_DISTANCE_PCT", "-20")
    monkeypatch.setenv("RADAR_MIN_CANDIDATE_RS_20D_PCT", "-12.5")

    config = RadarConfig.from_env()

    assert config.min_market_cap_eok == 750
    assert config.min_price_won == 1000
    assert config.stage3_twin_buy_days_min == 5
    assert config.cache_dir == Path("tmp/radar-cache")
    assert config.min_candidate_score == 62.5
    assert config.max_candidate_low_distance_pct == 32
    assert config.max_candidate_high_distance_pct == -20
    assert config.min_candidate_rs_20d_pct == -12.5


def test_rs_cutoff_can_be_disabled_by_environment(monkeypatch) -> None:
    monkeypatch.setenv("RADAR_MIN_CANDIDATE_RS_20D_PCT", "none")

    assert RadarConfig.from_env().min_candidate_rs_20d_pct is None


def test_positive_smart_flow_setting_can_be_disabled_by_environment(monkeypatch) -> None:
    monkeypatch.setenv("RADAR_REQUIRE_POSITIVE_SMART_FLOW", "false")

    assert RadarConfig.from_env().require_positive_smart_flow is False
