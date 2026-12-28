"""Regression checks for the historical evidence and reporting pipeline."""

from datetime import timedelta
import json
from pathlib import Path

from k_bottom_radar import cli, research_report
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


def test_reports_deduplicate_and_send_only_changed_live_snapshots(tmp_path, monkeypatch):
    radar = _radar()
    source = tmp_path / "radar.json"
    journal = tmp_path / "research.jsonl"
    sent = []
    monkeypatch.setattr(cli, "send_digest", lambda text: sent.append(text))
    args = [
        "research-cycle", "--force", "--skip-train", "--notify", "--cycle-type", "post_close",
        "--radar", str(source), "--ledger", str(tmp_path / "empty.jsonl"),
        "--bootstrap-ledger", str(tmp_path / "history.jsonl"), "--journal", str(journal),
        "--t0", str(tmp_path / "t0.json"), "--peak", str(tmp_path / "peak.json"),
        "--ml-output", str(tmp_path / "ml.json"), "--model", str(tmp_path / "model.json"),
        "--snapshot-output", str(tmp_path / "research.json"),
        "--exit", str(DATA / "exit_snapshot.sample.json"),
    ]
    source.write_text(radar.model_dump_json())
    assert cli.main(args) == 0 and not sent
    radar.meta.data_mode = "live"
    source.write_text(radar.model_dump_json())
    assert cli.main(args) == 0 and len(sent) == 1
    radar.meta.generated_at += timedelta(minutes=15)
    source.write_text(radar.model_dump_json())
    assert cli.main(args) == 0 and len(sent) == 1
    assert "매도 점검" not in sent[0]
    assert radar.candidates[0].ticker in sent[0]
    assert (tmp_path / "similar_cases.json").exists()
    assert "유사" in (tmp_path / "research_report.md").read_text()
    assert len(journal.read_text().splitlines()) == 2
    radar.meta.market_regime = "BEAR"
    source.write_text(radar.model_dump_json())
    assert cli.main(args) == 0 and len(sent) == 2


def test_digest_channels_fail_independently_without_secret_output(monkeypatch, capsys):
    calls = []

    def send(url, **kwargs):
        calls.append(kwargs)
        if "telegram" in url:
            raise research_report.requests.Timeout("secret URL")
        return type("Response", (), {"status_code": 204})()

    monkeypatch.setattr(research_report.requests, "post", send)
    assert research_report.send_digest("내용", {}) == {}
    assert not calls
    result = research_report.send_digest("내용", {
        "TELEGRAM_BOT_TOKEN": "secret", "TELEGRAM_CHAT_ID": "demo",
        "DISCORD_WEBHOOK_URL": "https://example.invalid",
    })
    assert result == {"telegram": "failed", "discord": "sent"}
    assert len(calls) == 2 and not calls[-1]["allow_redirects"]
    assert "secret" not in str(capsys.readouterr())


def test_weekend_cycle_reuses_only_matching_validation_output(tmp_path, monkeypatch):
    radar = _radar()
    radar.meta.data_mode = "live"
    source = tmp_path / "radar.json"
    source.write_text(radar.model_dump_json())
    ml = tmp_path / "ml.json"
    runs = []
    monkeypatch.setattr(cli, "track_command", lambda *args, **kwargs: None)
    original = cli.ml_train_command

    def train(*args, **kwargs):
        runs.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(cli, "ml_train_command", train)
    opts = dict(
        cycle_type="weekend", force=True, radar_path=source, t0_path=tmp_path / "t0.json",
        peak_path=tmp_path / "peak.json", ledger_path=tmp_path / "picks.jsonl",
        bootstrap_ledger_path=tmp_path / "history.jsonl", model_path=tmp_path / "model.json",
        ml_output_path=ml, journal_path=tmp_path / "journal.jsonl",
        snapshot_output_path=tmp_path / "research.json",
    )
    assert cli.research_cycle_command(**opts)["status"] == "RECORDED"
    assert cli.research_cycle_command(**opts)["status"] == "UNCHANGED"
    assert len(runs) == 1
    ml.write_text((DATA / "ml_snapshot.sample.json").read_text())
    assert cli.research_cycle_command(**opts)["status"] == "UNCHANGED"
    assert len(runs) == 2
