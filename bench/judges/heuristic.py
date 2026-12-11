"""Baseline: an agent turn with 2+ earlier near-duplicate agent turns (character 3-gram cosine) is a loop.

Agent turns that answer a caller's request to repeat are ignored, so "kya? kya?" is not an agent loop.
It cannot see that a Hindi question and its English translation are the same question.
"""
from __future__ import annotations

import math
import random
import re
import time
from collections import Counter

from bench.judges.base import Verdict

_REPEAT_PHRASES = re.compile(
    r"phir se|fir se|dobara|repeat|samajh nahi|samjha nahi|samjhi nahi|sunai nahi|awaaz|aawaz|clear nahi|"
    r"puriyala|puriyalai|puriyale|thirumba|marupadi|again|pardon|come again|kekkala|ketkala", re.I)
_SHORT_QUERY = re.compile(r"\b(kya|kyaa|what|enna|hello|huh|sorry|haan\?|ji\?)\b", re.I)


def is_repeat_request(text: str) -> bool:
    t = text.strip()
    return bool(_REPEAT_PHRASES.search(t)) or (len(t.split()) <= 5 and bool(_SHORT_QUERY.search(t)))


def _grams(text: str, n: int = 3) -> Counter:
    t = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()
    return Counter(t[i:i + n] for i in range(max(0, len(t) - n + 1)))


def char_ngram_cosine(a: str, b: str) -> float:
    ga, gb = _grams(a), _grams(b)
    dot = sum(v * gb.get(k, 0) for k, v in ga.items())
    na, nb = math.sqrt(sum(v * v for v in ga.values())), math.sqrt(sum(v * v for v in gb.values()))
    return dot / (na * nb) if na and nb else 0.0


def counted_agent_turns(turns: list[dict]) -> list[str]:
    """Agent turns in order, minus those answering a caller's request to repeat."""
    out, prev_caller = [], ""
    for t in turns:
        if t["role"] == "user":
            prev_caller = t["content"]
        elif t["role"] == "assistant":
            if not (prev_caller and is_repeat_request(prev_caller)):
                out.append(t["content"])
            prev_caller = ""
    return out


def score_from_sim(items: list, sim) -> float:
    """Max over items of the 2nd-highest similarity to an earlier item.
    loop  <=>  score >= threshold  (i.e. some agent turn has >= 2 earlier turns above threshold)."""
    best = 0.0
    for i in range(2, len(items)):
        sims = sorted((sim(items[i], items[k]) for k in range(i)), reverse=True)
        best = max(best, sims[1])
    return best


def loop_score(turns: list[dict]) -> float:
    return score_from_sim(counted_agent_turns(turns), char_ngram_cosine)


def tune_threshold(transcripts: list[list[dict]], labels: list[int], grid=None, scores=None) -> float:
    from bench.stats import kappa

    scores = scores if scores is not None else [loop_score(t) for t in transcripts]
    grid = grid or [round(0.30 + 0.02 * i, 2) for i in range(36)]  # 0.30 .. 1.00
    best, best_k = 0.8, -2.0
    for th in grid:
        k = kappa(labels, [int(s >= th) for s in scores])
        if not math.isnan(k) and k > best_k:
            best, best_k = th, k
    return best


def cross_val_predict(transcripts: list[list[dict]], labels: list[int], k: int = 5, seed: int = 0, scores=None):
    """Out-of-fold predictions, so the heuristic is never scored on calls it was tuned on.
    Pass precomputed `scores` to tune any score-based judge (e.g. the embedding judge) the same way."""
    scores = scores if scores is not None else [loop_score(t) for t in transcripts]
    idx = list(range(len(transcripts)))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    preds, thresholds = [None] * len(idx), []
    for f in folds:
        train = [i for i in idx if i not in set(f)]
        th = tune_threshold([], [labels[i] for i in train], scores=[scores[i] for i in train])
        thresholds.append(th)
        for i in f:
            preds[i] = int(scores[i] >= th)
    return preds, thresholds


class HeuristicJudge:
    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold
        self.name = "heuristic"

    def predict(self, turns: list[dict]) -> int:
        return int(loop_score(turns) >= self.threshold)

    async def judge(self, turns: list[dict]) -> Verdict:
        t0 = time.perf_counter()
        loop = self.predict(turns)
        return Verdict(id="", judge=self.name, loop=loop, confidence=None,
                       latency_ms=(time.perf_counter() - t0) * 1000, input_tokens=0, output_tokens=0)
