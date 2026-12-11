"""Run every configured judge over the labelled calls. Resumable: (id, judge) pairs already in verdicts.jsonl
are skipped. Judges see the transcript only.

    python -m bench.run_judges                 # labelled calls
    python -m bench.run_judges --ids-from data/labelstudio/pilot.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from bench.budget import Budget, BudgetExceeded, load_prices
from bench.judges.heuristic import HeuristicJudge, cross_val_predict
from bench.judges.llm import LLMJudge
from bench.llm import LLM, env_config


def _load_jsonl(p) -> list[dict]:
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def build_judges(llm: LLM) -> tuple[list, dict]:
    from bench.judges import decision

    judges = [LLMJudge(llm, m.strip()) for m in os.environ.get("JUDGE_MODELS", "").split(",") if m.strip()]
    if os.environ.get("OPENAI_API_KEY", "dummy") not in ("", "dummy"):
        openai = LLM("https://api.openai.com/v1/", os.environ["OPENAI_API_KEY"], llm.budget)
        judges.append(LLMJudge(openai, "gpt-5.4-mini"))
    usable, skipped = decision.available_providers()
    judges += [decision.DecisionJudge(p) for p in usable]
    return judges, skipped


async def run(args) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    import bench.bolna_env  # noqa: F401
    from bench.llm import install_bolna_meter
    from bench.stats import adjudicated_labels

    trans = {t["id"]: t for t in _load_jsonl(args.transcripts)}
    if args.ids_from:
        ids = [t["data"]["call_id"] for t in json.loads(Path(args.ids_from).read_text())]
        gold = {}
    else:
        gold = adjudicated_labels(args.labels)
        ids = sorted(gold)
    ids = [i for i in ids if i in trans]
    out = Path(args.out)
    latest = {(v["id"], v["judge"]): v for v in _load_jsonl(out)}
    done = {k for k, v in latest.items()
            if not (args.retry_transient and v["loop"] is None and (v.get("error") or "").startswith("Retryable"))}

    rows = []
    # Heuristic: out-of-fold predictions when labels exist, so it is never scored on what it was tuned on.
    if gold:
        preds, ths = cross_val_predict([trans[i]["turns"] for i in ids], [gold[i] for i in ids], k=5)
        print(f"heuristic 5-fold thresholds: {ths}")
        for i, p in zip(ids, preds):
            if (i, "heuristic") not in done:
                v = await HeuristicJudge().judge(trans[i]["turns"])
                v.id, v.loop = i, p
                rows.append(v.to_dict())
    else:
        for i in ids:
            if (i, "heuristic") not in done:
                v = await HeuristicJudge().judge(trans[i]["turns"])
                v.id = i
                rows.append(v.to_dict())
    with out.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cfg = env_config()
    budget = Budget(float(os.environ.get("MAX_USD", 10)), load_prices(), args.usage)
    install_bolna_meter(budget)
    llm = LLM(cfg["base_url"], cfg["api_key"], budget)
    judges, skipped = build_judges(llm)
    for p, why in skipped.items():
        print(f"[skip] decision judge {p}: {why}")
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)

    async def one(judge, i):
        async with sem:
            budget.check()
            v = await judge.judge(trans[i]["turns"])
            v.id = i
            async with lock:
                with out.open("a") as f:
                    f.write(json.dumps(v.to_dict(), ensure_ascii=False) + "\n")

    try:
        for judge in judges:
            todo = [i for i in ids if (i, judge.name) not in done]
            print(f"{judge.name}: {len(todo)} to run")
            await asyncio.gather(*(one(judge, i) for i in todo))
    except BudgetExceeded as e:
        print(f"STOPPED at spend cap: {e}. Raise MAX_USD and re-run to resume.")
    finally:
        await llm.aclose()
    print(f"spent=${budget.spent_usd:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", default="data/transcripts.jsonl")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--ids-from", default=None)
    ap.add_argument("--out", default="data/verdicts.jsonl")
    ap.add_argument("--usage", default="data/usage.jsonl")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--retry-transient", action="store_true",
                    help="re-run verdicts that failed on rate limits/timeouts (the newest verdict wins in reports)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
