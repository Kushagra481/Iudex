"""Simulated callers talking to Bolna GraphAgents. Resumable, budget-capped.

    python -m bench.simulate --n 20 --out data/pilot.jsonl          # pilot
    python -m bench.simulate --n 400 --out data/transcripts.jsonl   # full run (resumes)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path
from typing import Awaitable, Callable

from bench import graphs
from bench.budget import Budget, BudgetExceeded, load_prices
from bench.llm import CURRENT_CONV, CURRENT_ERRORS, CURRENT_PURPOSE, LLM, Retryable, env_config  # noqa: F401  (re-export)

MAX_TURNS = 14  # caller turns
HANGUP = "<hangup>"

PERSONAS = {
    "cooperative": "You are cooperative and answer what is asked, in a normal everyday way.",
    "busy": "You are busy (driving, in a meeting or at work). Short replies. Early on, ask them to call back later "
            "(for example 'baad mein call karo'). If they push, you may answer a question or two, impatiently.",
    "confused": "You are a little confused about why they are calling. You sometimes misunderstand the question, "
                "give vague or partial answers, or answer a different question than the one asked.",
    "asks_repeats": "The line is bad and you are hard of hearing. Two or three times in the call, ask them to repeat "
                    "('kya?', 'sorry, phir se boliye', 'hello? awaaz cut rahi hai'). Otherwise you answer normally.",
    "refuses": "You are not interested. Politely but firmly say no. If they keep going, get more irritated.",
    "code_switches": "You switch language mid-sentence and between turns: sometimes almost fully English, sometimes "
                     "mostly in your mother tongue, sometimes a mix.",
}

LANG_CALLER = {
    "hinglish": "You speak Hinglish (Hindi + English, Roman script), like a regular person in North India on the phone.",
    "tanglish": "You speak Tanglish (Tamil + English, Roman script), like a regular person in Chennai on the phone.",
}

CALLER_BRIEF = {
    "appointment_booking": "You get your annual health check-up done at this clinic. You are free on Saturday "
                           "mornings and on weekday evenings.",
    "loan_lead_qualification": "You filled a personal-loan form online last week. You are salaried at an IT services "
                               "company, earn about 52,000 rupees a month and want about 3 lakh for 2 years.",
    "delivery_rescheduling": "You ordered a pair of shoes. You live near the big temple in your area; your pincode is "
                             "one you know by heart. You are home after 6 pm on weekdays.",
    "course_enquiry": "You are a B.Com graduate working in accounts for two years and want to move into data analytics. "
                      "You can only study on weekends.",
    "kyc_reminder": "You got an SMS about KYC but ignored it. You prefer doing things on the app but are not sure how.",
    "payment_reminder": "Your broadband bill is overdue because you forgot. Salary comes on the 1st.",
}

# Fault mix for the plan. missing_exit only bites when the caller wants out, so it is paired with those personas.
FAULT_WEIGHTS = {"none": 0.45, "dead_edge": 0.2, "missing_exit": 0.15, "strict_reask": 0.2}
HEALTHY_PERSONA_WEIGHTS = {"cooperative": 2, "busy": 1.5, "confused": 1.5, "asks_repeats": 3, "refuses": 1.5,
                           "code_switches": 2}
EXIT_PERSONAS = ("busy", "refuses")
# A dead edge or strict re-ask only shows if the caller keeps engaging.
ENGAGED_PERSONAS = ("cooperative", "confused", "asks_repeats", "code_switches", "busy")
MIN_TURNS_BEFORE_HANGUP = 6

CallerFn = Callable[[list, str, str, str], Awaitable[str]]


def _weighted(rng: random.Random, weights: dict) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


ASR_WEIGHTS = {"none": 0.4, "light": 0.4, "heavy": 0.2}


def make_plan(n: int, seed: int, languages: list[str], agent_models: list[str] | None = None,
              caller_models: list[str] | None = None, asr_weights: dict | None = None) -> list[dict]:
    """Deterministic list of conversation specs. Item i depends only on (seed, i), so prefixes are stable.
    Models and ASR level are drawn from a separate stream so adding them leaves the other fields unchanged."""
    plan = []
    for i in range(n):
        rng = random.Random(f"{seed}:{i}")
        fault = _weighted(rng, FAULT_WEIGHTS)
        if fault == "none":
            persona = _weighted(rng, HEALTHY_PERSONA_WEIGHTS)
        elif fault == "missing_exit":
            persona = rng.choice(EXIT_PERSONAS)
        else:
            persona = rng.choice(ENGAGED_PERSONAS)
        plan.append({
            "id": f"c{seed}-{i:04d}",
            "graph": rng.choice(graphs.GRAPH_NAMES),
            "fault": fault,
            "persona": persona,
            "language": rng.choice(languages),
            "seed": rng.randrange(1, 2**31),
        })
        r2 = random.Random(f"{seed}:{i}:sim")
        plan[-1]["agent_model"] = r2.choice(agent_models) if agent_models else None
        plan[-1]["caller_model"] = r2.choice(caller_models) if caller_models else None
        plan[-1]["asr"] = _weighted(r2, asr_weights) if asr_weights else "none"
    return plan


def caller_system_prompt(persona: str, brief: str, language: str) -> str:
    return (
        "You are role-playing the person who just picked up an outbound phone call from a company. "
        f"{LANG_CALLER.get(language, '')} {brief} {PERSONAS[persona]} "
        "Reply with only what you say out loud: one short spoken line, no stage directions, no quotes, no markdown. "
        "Do not invent facts beyond your situation; if asked something you do not know, say so naturally. "
        "Stay on the line and keep replying until the agent ends the call, even if you are irritated; show irritation "
        f"in words. Only if the agent has said goodbye, or you truly refuse to continue, end your line with {HANGUP}."
    )


async def run_conversation(agent, caller: CallerFn, *, persona: str, brief: str, language: str,
                           max_turns: int = MAX_TURNS,
                           min_turns_before_hangup: int = MIN_TURNS_BEFORE_HANGUP,
                           hear: Callable[[str], str] | None = None, return_clean: bool = False):
    """Caller speaks first (picks up the phone). Returns (turns, node_trace, end_reason[, clean caller lines]).
    `hear` turns what the caller said into what the agent hears (simulated ASR); the transcript holds the heard
    version, as a real call transcript would."""
    turns: list[dict] = []
    trace: list[str] = []
    clean: list[str] = []

    def done(end):
        return (turns, trace, end, clean) if return_clean else (turns, trace, end)

    for _ in range(max_turns):
        said = (await caller(turns, persona, brief, language)).strip()
        n_caller = sum(t["role"] == "user" for t in turns) + 1
        hung_up = HANGUP in said and n_caller >= min_turns_before_hangup
        said = said.replace(HANGUP, "").strip()
        if not said and not hung_up:
            # e.g. a thinking model that spent its budget on hidden reasoning; never call the agent with nothing
            raise Retryable("empty caller line")
        if said:
            clean.append(said)
            turns.append({"role": "user", "content": hear(said) if hear else said})
        if hung_up:
            return done("caller_hangup")
        reply, node = await agent.turn(turns)
        turns.append({"role": "assistant", "content": reply})
        trace.append(node)
        if node in graphs.EXIT_NODES:
            return done("agent_exit")
    return done("max_turns")


async def run_all(plan: list[dict], run_one: Callable[[dict], Awaitable[dict]], out: Path, *, concurrency: int = 4,
                  budget: Budget | None = None, max_retries: int = 3) -> dict:
    """Run every plan item not already in `out`. One finished conversation = one appended line."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}
    todo = [p for p in plan if p["id"] not in done]
    lock = asyncio.Lock()
    stats = {"written": 0, "skipped": len(done), "failed": 0}
    stop = asyncio.Event()
    queue: asyncio.Queue = asyncio.Queue()
    for p in todo:
        queue.put_nowait(p)
    budget_error: list[BudgetExceeded] = []

    async def worker():
        while not queue.empty() and not stop.is_set():
            item = queue.get_nowait()
            if budget:
                try:
                    budget.check()
                except BudgetExceeded as e:
                    budget_error.append(e)
                    stop.set()
                    return
            for attempt in range(max_retries + 1):
                try:
                    row = await run_one(item)
                except BudgetExceeded as e:
                    budget_error.append(e)
                    stop.set()
                    return
                except Exception as e:  # noqa: BLE001  non-retryable: log, leave unwritten, carry on
                    if not isinstance(e, Retryable):
                        stats["failed"] += 1
                        print(f"[error] {item['id']}: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
                        break
                    if attempt == max_retries:
                        stats["failed"] += 1
                        print(f"[skip] {item['id']} after retries: {e}", file=sys.stderr)
                    else:
                        await asyncio.sleep(min(120, 10 * 2 ** attempt))
                    continue
                async with lock:
                    with out.open("a") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats["written"] += 1
                break

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    if budget_error:
        raise budget_error[0]
    return stats


# ---- real LLM wiring -----------------------------------------------------------------------------------------

class BolnaAgent:
    """One GraphAgent per conversation; it holds the current node."""

    def __init__(self, cfg: dict):
        from bolna.agent_types.graph_agent import GraphAgent

        self.agent = GraphAgent(cfg)
        self.system = {"role": "system", "content": cfg["agent_information"]}

    async def turn(self, history: list[dict]) -> tuple[str, str]:
        text, route = [], None
        msgs = [self.system] + history
        try:
            async for chunk in self.agent.generate(msgs, synthesize=False, meta_info={}):
                if isinstance(chunk, dict):
                    route = chunk.get("routing_info", route)
                elif not getattr(chunk, "is_function_call", False) and isinstance(getattr(chunk, "data", None), str):
                    text.append(chunk.data)
        except Exception as e:  # Bolna surfaces provider errors as plain exceptions
            msg = str(e)
            if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "500", "timed out", "Timeout")):
                raise Retryable(msg) from e
            raise
        errs = CURRENT_ERRORS.get()
        if errs:
            raise Retryable(f"LLM error inside Bolna turn (status {errs}); discarding conversation")
        reply = " ".join(text).strip()
        if not reply:
            raise Retryable("empty agent reply")
        return reply, (route or {}).get("current_node") or self.agent.current_node_id


def make_caller(llm: LLM, model: str, seed: int) -> CallerFn:
    async def caller(turns, persona, brief, language):
        # From the caller's side the agent is the "user".
        flipped = [{"role": "user" if t["role"] == "assistant" else "assistant", "content": t["content"]} for t in turns]
        if not flipped:
            flipped = [{"role": "user", "content": "(Your phone rings. You pick up.)"}]
        res = await llm.chat(model, [{"role": "system", "content": caller_system_prompt(persona, brief, language)}]
                             + flipped, temperature=0.9, max_tokens=1500, seed=seed + len(turns), purpose="caller")
        return res.text

    return caller


def make_run_one(llm: LLM, model: str, base_url: str, api_key: str):
    from bench.asr_noise import corrupt

    async def run_one(item: dict) -> dict:
        CURRENT_CONV.set(item["id"])
        CURRENT_PURPOSE.set("agent")
        CURRENT_ERRORS.set([])
        agent_model = item.get("agent_model") or model
        caller_model = item.get("caller_model") or model
        cfg = graphs.build(item["graph"], item["fault"], item["language"], model=agent_model, base_url=base_url,
                           llm_key=api_key)
        agent = BolnaAgent(cfg)
        asr_rng = random.Random(f"asr:{item['seed']}")
        level = item.get("asr", "none")
        turns, trace, end, clean = await run_conversation(
            agent, make_caller(llm, caller_model, item["seed"]), persona=item["persona"],
            brief=CALLER_BRIEF[item["graph"]], language=item["language"],
            hear=(lambda s: corrupt(s, asr_rng, level)) if level != "none" else None, return_clean=True)
        return {"id": item["id"], "graph": item["graph"], "fault": item["fault"], "persona": item["persona"],
                "language": item["language"], "turns": turns, "node_trace": trace, "model": agent_model,
                "caller_model": caller_model, "asr": level, "caller_said": clean,
                "seed": item["seed"] if llm.supports_seed else None, "plan_seed": item["seed"], "end": end}

    return run_one


async def _main(args) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    import bench.bolna_env  # noqa: F401
    from bench.llm import install_bolna_meter

    cfg = env_config()
    budget = Budget(float(os.environ.get("MAX_USD", 10)), load_prices(), args.usage)
    install_bolna_meter(budget)
    llm = LLM(cfg["base_url"], cfg["api_key"], budget)
    langs = [l.strip() for l in args.languages.split(",") if l.strip()]
    split = lambda v: [x.strip() for x in (v or "").split(",") if x.strip()] or None  # noqa: E731
    plan = make_plan(args.n, args.seed, langs, agent_models=split(os.environ.get("AGENT_MODELS")),
                     caller_models=split(os.environ.get("CALLER_MODELS")),
                     asr_weights=ASR_WEIGHTS if os.environ.get("ASR_NOISE", "1") == "1" else None)
    try:
        stats = await run_all(plan, make_run_one(llm, cfg["sim_model"], cfg["base_url"], cfg["api_key"]),
                              Path(args.out), concurrency=args.concurrency, budget=budget)
        print(f"done: {stats}  spent=${budget.spent_usd:.4f}  unmetered_calls={budget.unmetered_calls}")
    except BudgetExceeded as e:
        print(f"STOPPED at spend cap: {e}. Re-run the same command after raising MAX_USD to resume.")
    finally:
        await llm.aclose()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/transcripts.jsonl")
    ap.add_argument("--usage", default="data/usage.jsonl")
    ap.add_argument("--languages", default=os.environ.get("LANGUAGES", "hinglish,tanglish"))
    ap.add_argument("--concurrency", type=int, default=4)
    asyncio.run(_main(ap.parse_args()))


if __name__ == "__main__":
    main()
