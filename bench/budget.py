"""Spend guard: every LLM call is appended to a JSONL ledger; the ledger is the source of truth on resume."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


def load_prices(path: str | Path = "config/prices.json") -> dict:
    data = json.loads(Path(path).read_text())
    return data["models"]


class Budget:
    def __init__(self, max_usd: float, prices: dict, path: str | Path):
        self.max_usd = float(max_usd)
        self.prices = prices
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.spent_usd = 0.0
        self.unpriced_calls = 0
        self.unmetered_calls = 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self._tally(json.loads(line))

    def _tally(self, row: dict) -> None:
        if row.get("usd") is not None:
            self.spent_usd += row["usd"]
        if row.get("unpriced"):
            self.unpriced_calls += 1
        if row.get("input_tokens") is None:
            self.unmetered_calls += 1

    def cost(self, model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
        p = self.prices.get(model)
        if p is None or input_tokens is None:
            return None
        return (input_tokens * p["input_per_million"] + (output_tokens or 0) * p["output_per_million"]) / 1e6

    def record(self, *, model: str, input_tokens: int | None, output_tokens: int | None,
               purpose: str = "", conv_id: str = "", latency_ms: float | None = None) -> dict:
        usd = self.cost(model, input_tokens, output_tokens)
        row = {"ts": time.time(), "model": model, "purpose": purpose, "conv_id": conv_id,
               "input_tokens": input_tokens, "output_tokens": output_tokens, "usd": usd,
               "unpriced": model not in self.prices, "latency_ms": latency_ms}
        with self._lock:
            with self.path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            self._tally(row)
        return row

    def check(self) -> None:
        if self.spent_usd >= self.max_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.4f} of ${self.max_usd:.2f} cap")
