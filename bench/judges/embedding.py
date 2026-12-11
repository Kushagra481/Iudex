"""Cross-lingual repeat judge: the heuristic's rule (an agent turn with 2+ earlier near-duplicates) on multilingual
sentence embeddings instead of character 3-grams, so "Aapki income kitni hai?" and "What is your income?" match.
Threshold tuned by 5-fold cross-validation, like the heuristic."""
from __future__ import annotations

import math
import time

from bench.judges.base import Verdict
from bench.judges.heuristic import counted_agent_turns, score_from_sim


def cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class EmbeddingRepeatJudge:
    def __init__(self, embedder, model: str, threshold: float = 0.75):
        self.embedder, self.model, self.threshold = embedder, model, threshold
        self.name = f"embed:{model}"

    async def score(self, turns: list[dict]) -> tuple[float, float, int | None]:
        items = counted_agent_turns(turns)
        if len(items) < 3:
            return 0.0, 0.0, 0
        vecs, latency, tokens = await self.embedder.embed(self.model, items)
        idx = list(range(len(vecs)))
        return score_from_sim(idx, lambda i, k: cosine(vecs[i], vecs[k])), latency, tokens

    async def judge(self, turns: list[dict]) -> Verdict:
        t0 = time.perf_counter()
        try:
            s, _, tokens = await self.score(turns)
        except Exception as e:  # noqa: BLE001
            return Verdict(id="", judge=self.name, loop=None, latency_ms=(time.perf_counter() - t0) * 1000,
                           error=f"{type(e).__name__}: {str(e)[:300]}")
        return Verdict(id="", judge=self.name, loop=int(s >= self.threshold), confidence=round(s, 4),
                       latency_ms=(time.perf_counter() - t0) * 1000, input_tokens=tokens, output_tokens=0)
