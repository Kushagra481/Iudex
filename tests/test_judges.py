import pytest

from bench.judges.base import Verdict, render
from bench.judges.heuristic import HeuristicJudge, char_ngram_cosine
from bench.judges.llm import LLMJudge, build_prompt, parse_loop


def T(*pairs):
    return [{"role": "assistant" if r == "A" else "user", "content": c} for r, c in pairs]


async def test_three_identical_agent_questions_is_loop():
    t = T(("A", "Aapka monthly income kitna hai?"), ("C", "around 50k"),
          ("A", "Aapka monthly income kitna hai?"), ("C", "bola na 50 hazaar"),
          ("A", "Aapka monthly income kitna hai?"))
    assert (await HeuristicJudge().judge(t)).loop == 1


async def test_one_repeat_requested_by_caller_is_not_loop():
    t = T(("A", "Aapka monthly income kitna hai?"), ("C", "kya? phir se boliye"),
          ("A", "Aapka monthly income kitna hai?"), ("C", "50 hazaar"), ("A", "Theek hai, loan kitna chahiye?"))
    assert (await HeuristicJudge().judge(t)).loop == 0


async def test_caller_kya_kya_kya_is_not_agent_loop():
    t = T(("A", "Aapka pincode bataiye?"), ("C", "kya?"), ("A", "Aapka pincode bataiye?"), ("C", "kya? awaaz nahi aa rahi"),
          ("A", "Aapka pincode bataiye?"), ("C", "haan 560034"), ("A", "Dhanyavaad, kal delivery hogi."))
    assert (await HeuristicJudge().judge(t)).loop == 0


def test_cosine_identity_and_disjoint():
    assert char_ngram_cosine("abcdef", "abcdef") == pytest.approx(1.0)
    assert char_ngram_cosine("abcdef", "uvwxyz") == 0.0


@pytest.mark.parametrize("raw,expected", [
    ('{"loop": true}', 1), ('{"loop": false}', 0), ('```json\n{"loop": true}\n```', 1),
    ("I think yes", None), ('{"loop": "maybe"}', None), ("", None), ('{"loop": 1}', None)])
def test_parse_loop(raw, expected):
    assert parse_loop(raw) == expected


def test_prompt_contains_rubric_verbatim():
    from bench.judges.base import RUBRIC
    p = build_prompt("Agent: hi")
    assert RUBRIC.strip() in p
    assert p.startswith("You are reviewing a finished phone call")
    assert 'Reply with JSON only: {"loop": true} or {"loop": false}' in p


def test_render_agent_caller_lines():
    assert render(T(("C", "Hello"), ("A", "Namaste"))) == "Caller: Hello\nAgent: Namaste"


class FakeLLM:
    def __init__(self, text=None, exc=None):
        self.text, self.exc = text, exc

    async def chat(self, model, messages, **kw):
        if self.exc:
            raise self.exc
        from bench.llm import ChatResult
        return ChatResult(self.text, 10, 2, 5.0)


async def test_llm_judge_bad_json_is_null():
    v = await LLMJudge(FakeLLM("sure!"), "m").judge(T(("A", "hi")))
    assert v.loop is None and v.error


async def test_llm_judge_failure_is_null_not_zero():
    v = await LLMJudge(FakeLLM(exc=RuntimeError("boom")), "m").judge(T(("A", "hi")))
    assert v.loop is None and "boom" in v.error


async def test_llm_judge_ok():
    v = await LLMJudge(FakeLLM('{"loop": true}'), "m").judge(T(("A", "hi")))
    assert v == Verdict(id="", judge="llm:m", loop=1, confidence=None, latency_ms=v.latency_ms,
                        input_tokens=10, output_tokens=2, error=None)


def test_heuristic_tuning_picks_separating_threshold():
    loop = T(("A", "Date bataiye DD/MM/YYYY"), ("C", "kal"), ("A", "Date bataiye DD/MM/YYYY format mein"),
             ("C", "kal"), ("A", "Please date bataiye DD/MM/YYYY"))
    ok = T(("A", "Namaste"), ("C", "haan"), ("A", "Kaunsa din theek rahega?"), ("C", "Saturday"), ("A", "Done, bye"))
    from bench.judges.heuristic import tune_threshold
    th = tune_threshold([loop, ok] * 5, [1, 0] * 5)
    j = HeuristicJudge(threshold=th)
    assert j.predict(loop) == 1 and j.predict(ok) == 0
