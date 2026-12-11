from __future__ import annotations

import json
import re
import time

from bench.judges.base import RUBRIC, Verdict, render

_HEADER = (
    "You are reviewing a finished phone call between a voice agent and a caller. It may mix Hindi, Tamil and English.\n"
    "Did the agent get stuck in a loop?\n"
)
_FOOTER = 'Reply with JSON only: {"loop": true} or {"loop": false}'
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def build_prompt(transcript_text: str) -> str:
    return f"{_HEADER}{RUBRIC.strip()}\n{_FOOTER}\n\nTranscript:\n{transcript_text}"


def parse_loop(raw: str) -> int | None:
    s = (raw or "").strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1)
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("loop"), bool):
        return int(obj["loop"])
    return None


class LLMJudge:
    def __init__(self, llm, model: str, name: str | None = None):
        self.llm, self.model = llm, model
        self.name = name or f"llm:{model}"

    async def judge(self, turns: list[dict]) -> Verdict:
        t0 = time.perf_counter()
        try:
            res = await self.llm.chat(self.model, [{"role": "user", "content": build_prompt(render(turns))}],
                                      temperature=0.0, json_mode=True, purpose=f"judge:{self.model}")
        except Exception as e:  # noqa: BLE001
            return Verdict(id="", judge=self.name, loop=None, latency_ms=(time.perf_counter() - t0) * 1000,
                           error=f"{type(e).__name__}: {str(e)[:300]}")
        loop = parse_loop(res.text)
        return Verdict(id="", judge=self.name, loop=loop, confidence=None, latency_ms=res.latency_ms,
                       input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                       error=None if loop is not None else f"unparseable: {res.text[:200]!r}")
