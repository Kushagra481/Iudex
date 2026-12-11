import json
import pytest

from bench.budget import Budget, BudgetExceeded


PRICES = {"m": {"input_per_million": 1.0, "output_per_million": 2.0}}


def test_records_and_costs(tmp_path):
    b = Budget(max_usd=10, prices=PRICES, path=tmp_path / "u.jsonl")
    b.record(model="m", input_tokens=1_000_000, output_tokens=500_000, purpose="caller", conv_id="c1")
    assert b.spent_usd == pytest.approx(2.0)
    row = json.loads((tmp_path / "u.jsonl").read_text().splitlines()[0])
    assert row["input_tokens"] == 1_000_000 and row["purpose"] == "caller" and row["usd"] == pytest.approx(2.0)


def test_resumes_spend_from_ledger(tmp_path):
    p = tmp_path / "u.jsonl"
    Budget(max_usd=10, prices=PRICES, path=p).record(model="m", input_tokens=2_000_000, output_tokens=0)
    assert Budget(max_usd=10, prices=PRICES, path=p).spent_usd == pytest.approx(2.0)


def test_check_raises_at_cap(tmp_path):
    b = Budget(max_usd=1, prices=PRICES, path=tmp_path / "u.jsonl")
    b.check()
    b.record(model="m", input_tokens=1_000_000, output_tokens=0)
    with pytest.raises(BudgetExceeded):
        b.check()


def test_unknown_model_is_flagged_not_free(tmp_path):
    b = Budget(max_usd=1, prices=PRICES, path=tmp_path / "u.jsonl")
    b.record(model="other", input_tokens=10, output_tokens=10)
    assert b.unpriced_calls == 1


def test_missing_usage_counts_as_unmetered(tmp_path):
    b = Budget(max_usd=1, prices=PRICES, path=tmp_path / "u.jsonl")
    b.record(model="m", input_tokens=None, output_tokens=None)
    assert b.unmetered_calls == 1
