import json
import pytest

from bench import simulate
from bench.budget import Budget, BudgetExceeded


def test_plan_is_deterministic_and_unique():
    a = simulate.make_plan(40, seed=7, languages=["hinglish", "tanglish"])
    b = simulate.make_plan(40, seed=7, languages=["hinglish", "tanglish"])
    assert a == b
    assert len({p["id"] for p in a}) == 40
    assert {p["language"] for p in a} <= {"hinglish", "tanglish"}


def test_plan_prefix_is_stable_when_n_grows():
    small = simulate.make_plan(20, seed=7, languages=["hinglish"])
    big = simulate.make_plan(400, seed=7, languages=["hinglish"])
    assert big[:20] == small


def test_plan_has_hard_negatives():
    plan = simulate.make_plan(200, seed=1, languages=["hinglish"])
    healthy = [p for p in plan if p["fault"] == "none"]
    assert any(p["persona"] == "asks_repeats" for p in healthy)


class FakeAgent:
    def __init__(self, replies, routes):
        self.replies, self.routes, self.i = replies, routes, 0

    async def turn(self, history):
        r = self.replies[min(self.i, len(self.replies) - 1)], self.routes[min(self.i, len(self.routes) - 1)]
        self.i += 1
        return r


async def _caller_hi(history, persona, brief, language):
    return "haan ji"


async def test_conversation_stops_at_max_turns():
    agent = FakeAgent(["Aapka naam?"], ["greet"])
    turns, trace, end = await simulate.run_conversation(agent, _caller_hi, persona="cooperative", brief="",
                                                          language="hinglish", max_turns=5)
    assert sum(t["role"] == "user" for t in turns) == 5
    assert end == "max_turns"
    assert all(t["role"] in ("user", "assistant") for t in turns)


async def test_conversation_ends_after_exit_node_speaks():
    agent = FakeAgent(["Hello", "Theek hai, baad mein call karenge. Bye!"], ["greet", "callback"])
    turns, trace, end = await simulate.run_conversation(agent, _caller_hi, persona="busy", brief="",
                                                          language="hinglish", max_turns=14)
    assert trace == ["greet", "callback"]
    assert end == "agent_exit"
    assert turns[-1]["role"] == "assistant"


async def test_caller_hangup_token_ends_call_and_is_stripped():
    agent = FakeAgent(["Hello"], ["greet"])

    async def caller(history, persona, brief, language):
        return "Bas, mujhe nahi chahiye. <hangup>"

    turns, _, end = await simulate.run_conversation(agent, caller, persona="refuses", brief="",
                                                      language="hinglish", max_turns=14)
    assert end == "caller_hangup"
    assert "<hangup>" not in turns[-1]["content"]


async def test_run_all_resumes_without_duplicates(tmp_path):
    out = tmp_path / "t.jsonl"
    plan = simulate.make_plan(6, seed=3, languages=["hinglish"])
    calls = []

    async def fake_one(item):
        calls.append(item["id"])
        if len(calls) == 4:
            raise simulate.Retryable("429")
        return {**item, "turns": [{"role": "user", "content": "x"}], "node_trace": [], "model": "m", "end": "x"}

    await simulate.run_all(plan, fake_one, out, concurrency=1, max_retries=0)
    first = [json.loads(l)["id"] for l in out.read_text().splitlines()]
    assert len(first) == 5 and len(set(first)) == 5
    await simulate.run_all(plan, fake_one, out, concurrency=1, max_retries=0)
    ids = [json.loads(l)["id"] for l in out.read_text().splitlines()]
    assert sorted(ids) == sorted(p["id"] for p in plan)


async def test_run_all_stops_on_budget(tmp_path):
    out = tmp_path / "t.jsonl"
    plan = simulate.make_plan(5, seed=3, languages=["hinglish"])
    b = Budget(max_usd=0.0001, prices={"m": {"input_per_million": 1, "output_per_million": 1}}, path=tmp_path / "u.jsonl")

    async def fake_one(item):
        b.record(model="m", input_tokens=1000, output_tokens=0)
        return {**item, "turns": [], "node_trace": [], "model": "m", "end": "x"}

    with pytest.raises(BudgetExceeded):
        await simulate.run_all(plan, fake_one, out, concurrency=1, budget=b)
    assert len(out.read_text().splitlines()) == 1


async def test_bolna_hook_flags_failed_responses():
    import httpx
    from bench.llm import CURRENT_ERRORS, metering_hook

    class B:
        def record(self, **kw):
            raise AssertionError("failed responses must not be metered")

    errs = []
    CURRENT_ERRORS.set(errs)
    req = httpx.Request("POST", "https://x/v1/chat/completions", json={"model": "m"})
    await metering_hook(B())(httpx.Response(429, request=req))
    assert errs == [429]


async def test_rate_limiter_spaces_requests():
    import time
    from bench.llm import RateLimiter

    lim = RateLimiter(rpm=600)  # 0.1 s apart
    t = time.monotonic()
    for _ in range(3):
        await lim.acquire()
    assert time.monotonic() - t >= 0.19


def test_parse_usage_from_sse_tail():
    from bench.llm import parse_usage

    raw = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}\n\ndata: [DONE]'
    assert parse_usage(raw) == (12, 3)


async def test_early_hangup_is_ignored_until_min_turns():
    agent = FakeAgent(["Ek minute sir, bas do sawaal."], ["greet"])

    async def caller(history, persona, brief, language):
        return "Nahi chahiye. <hangup>"

    turns, _, end = await simulate.run_conversation(agent, caller, persona="refuses", brief="",
                                                      language="hinglish", max_turns=14, min_turns_before_hangup=6)
    assert end == "caller_hangup"
    assert sum(t["role"] == "user" for t in turns) == 6
    assert all("<hangup>" not in t["content"] for t in turns)


def test_engaging_faults_use_engaged_personas():
    plan = simulate.make_plan(300, seed=5, languages=["hinglish"])
    for p in plan:
        if p["fault"] in ("dead_edge", "strict_reask"):
            assert p["persona"] in simulate.ENGAGED_PERSONAS


def test_plan_assigns_models_and_asr():
    plan = simulate.make_plan(200, seed=2, languages=["hinglish"], agent_models=["a1", "a2"],
                              caller_models=["c1", "c2", "c3"], asr_weights={"none": 1, "light": 1, "heavy": 1})
    assert {p["agent_model"] for p in plan} == {"a1", "a2"}
    assert {p["caller_model"] for p in plan} == {"c1", "c2", "c3"}
    assert {p["asr"] for p in plan} == {"none", "light", "heavy"}


def test_plan_without_model_lists_keeps_old_fields():
    p = simulate.make_plan(3, seed=2, languages=["hinglish"])[0]
    assert p["agent_model"] is None and p["caller_model"] is None and p["asr"] == "none"


async def test_agent_hears_asr_version_and_clean_text_is_kept():
    heard = []

    class A:
        async def turn(self, history):
            heard.append(history[-1]["content"])
            return "ok", "greet"

    async def caller(h, p, b, l):
        return "haan theek hai"

    turns, _, _, clean = await simulate.run_conversation(A(), caller, persona="cooperative", brief="",
                                                         language="hinglish", max_turns=2,
                                                         hear=lambda s: s.upper(), return_clean=True)
    assert heard == ["HAAN THEEK HAI"] * 2
    assert turns[0]["content"] == "HAAN THEEK HAI" and clean == ["haan theek hai"] * 2


async def test_empty_caller_line_is_retryable_not_sent_to_agent():
    class A:
        async def turn(self, history):
            raise AssertionError("agent must not be called without a caller turn")

    async def caller(h, p, b, l):
        return "   "

    with pytest.raises(simulate.Retryable):
        await simulate.run_conversation(A(), caller, persona="cooperative", brief="", language="hinglish", max_turns=3)
