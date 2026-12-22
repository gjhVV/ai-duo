from pathlib import Path

from k_bottom_radar.config import RadarConfig


def test_config_reads_threshold_and_cache_overrides(monkeypatch) -> None:
    monkeypatch.setenv("RADAR_MIN_MARKET_CAP_EOK", "750")
    monkeypatch.setenv("RADAR_STAGE3_TWIN_BUY_DAYS_MIN", "5")
    monkeypatch.setenv("RADAR_CACHE_DIR", "tmp/radar-cache")

    config = RadarConfig.from_env()

    assert config.min_market_cap_eok == 750
    assert config.stage3_twin_buy_days_min == 5
    assert config.cache_dir == Path("tmp/radar-cache")
