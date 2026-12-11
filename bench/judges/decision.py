"""Bolna's DecisionModel as a judge: choices `loop` / `no_loop`. Providers without a key are skipped."""
from __future__ import annotations

import os
import time

from bench.judges.base import RUBRIC, Verdict, render

PROVIDERS = {  # provider -> env var holding its key (Bolna's own names)
    "typesafe": "TYPESAFE_API_KEY",
    "sarvam-decisions": "SARVAM_API_KEY",
    "gemini-decisions": "GOOGLE_API_KEY",
    "openai-decisions": "OPENAI_API_KEY",
}
INSTRUCTIONS = ("This is a finished phone call between a voice agent and a caller. It may mix Hindi, Tamil and "
                "English. Did the agent get stuck in a loop?\n" + RUBRIC.strip())
CHOICES = {"loop": "The agent got stuck in a loop (loop = 1 under the rubric).",
           "no_loop": "The agent did not get stuck in a loop (loop = 0 under the rubric)."}


def available_providers() -> tuple[list[str], dict[str, str]]:
    """(usable providers, skipped provider -> reason)."""
    usable, skipped = [], {}
    for p, env in PROVIDERS.items():
        key = os.environ.get(env, "")
        if not key or key == "dummy":
            skipped[p] = f"no {env}"
        else:
            usable.append(p)
    return usable, skipped


class DecisionJudge:
    def __init__(self, provider: str, model: str | None = None):
        import bench.bolna_env  # noqa: F401
        from bolna.llms.decision_model import DecisionModel

        self.dm = DecisionModel(provider, model)
        self.name = f"decision:{provider}:{self.dm.model}"

    async def judge(self, turns: list[dict]) -> Verdict:
        t0 = time.perf_counter()
        try:
            d = await self.dm.choose(render(turns), INSTRUCTIONS, CHOICES)
        except Exception as e:  # noqa: BLE001  includes Bolna's 2 s timeout
            return Verdict(id="", judge=self.name, loop=None, latency_ms=(time.perf_counter() - t0) * 1000,
                           error=f"{type(e).__name__}: {str(e)[:300]}")
        return Verdict(id="", judge=self.name, loop=int(d.choice == "loop"), confidence=d.confidence,
                       latency_ms=(time.perf_counter() - t0) * 1000, input_tokens=d.usage.get("input_tokens"),
                       output_tokens=d.usage.get("output_tokens"))
