import json

import pytest

from src import budget
from src.config import load_config


def test_record_cost_job_and_call():
    cfg = load_config()
    assert budget.record_cost({"cost_usd": 0.5, "billed_cost_usd": 0.4}, cfg) == (0.5, 0.4)
    c, _ = budget.record_cost({"model_requested": cfg["models"]["small"], "input_tokens": 1_000_000,
                               "output_tokens": 0, "reasoning_tokens": 0}, cfg)
    assert c == pytest.approx(cfg["prices"]["groq"][cfg["models"]["small"]]["input"])
    assert budget.record_cost({"note": "no tokens"}, cfg) == (0.0, 0.0)


def test_check_room_refuses(tmp_path, monkeypatch):
    cfg = load_config()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "p2_x.jsonl").write_text(json.dumps({"cost_usd": 29.0}) + "\n")
    (tmp_path / "logs" / "main_x.jsonl").write_text(json.dumps({"cost_usd": 99.0}) + "\n")
    monkeypatch.setattr(budget, "ROOT", tmp_path)
    assert budget.ledger(cfg)["spent_usd"] == pytest.approx(29.0)     # Phase 1 log not counted
    with pytest.raises(SystemExit):
        budget.check_room(None, cfg)                                   # no per-run cap
    with pytest.raises(SystemExit):
        budget.check_room(1.5, cfg)                                    # 29 + 1.5 > 30
    assert budget.check_room(0.5, cfg)["left_usd"] == pytest.approx(1.0)
