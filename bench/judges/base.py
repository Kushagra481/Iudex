from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from bench.export import render

RUBRIC = (Path(__file__).resolve().parents[1] / "rubric_v1.txt").read_text()

__all__ = ["RUBRIC", "Verdict", "Judge", "render"]


@dataclass
class Verdict:
    id: str
    judge: str
    loop: int | None  # None = unparseable or failed; counted, never treated as 0
    confidence: float | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Judge(Protocol):
    name: str

    async def judge(self, transcript: list[dict]) -> Verdict: ...
