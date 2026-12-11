"""Run every configured judge over the labelled calls. Resumable: (id, judge, run) already in verdicts.jsonl are
skipped. Judges see the transcript only. Every verdict records where it was measured (BENCH_LOCATION).

    python -m bench.run_judges --runs 3                  # labelled calls, 3 runs per LLM/decision judge
    python -m bench.run_judges --ids-from data/labelstudio/pilot.json
    BENCH_LOCATION=github-actions python -m bench.run_judges --latency-only 50
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
from pathlib import Path

from bench.budget import Budget, BudgetExceeded, load_prices
from bench.judges.embedding import EmbeddingRepeatJudge
from bench.judges.heuristic import HeuristicJudge, cross_val_predict, loop_score
from bench.judges.llm import LLMJudge
from bench.llm import LLM, env_config


def _load_jsonl(p) -> list[dict]:
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def location() -> str:
    return os.environ.get("BENCH_LOCATION") or f"local:{platform.node()[:20]}"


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
    gold = {}
    if args.ids_from:
        ids = [t["data"]["call_id"] for t in json.loads(Path(args.ids_from).read_text())]
    else:
        gold = adjudicated_labels(args.labels)
        ids = sorted(gold)
    ids = [i for i in ids if i in trans]
    if args.latency_only:
        ids = ids[: args.latency_only]
    out = Path(args.out)
    loc = location()
    latest = {(v["id"], v["judge"], v.get("run", 0), v.get("location", loc)): v for v in _load_jsonl(out)}
    done = {k for k, v in latest.items()
            if not (args.retry_transient and v["loop"] is None and (v.get("error") or "").startswith("Retryable"))}
    lock = asyncio.Lock()

    async def write(rows):
        async with lock:
            with out.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def tag(v, i, run=0):
        v.id = i
        d = v.to_dict()
        d.update({"run": run, "location": loc})
        return d

    cfg = env_config()
    budget = Budget(float(os.environ.get("MAX_USD", 10)), load_prices(), args.usage)
    install_bolna_meter(budget)
    llm = LLM(cfg["base_url"], cfg["api_key"], budget)

    try:
        # Score-based judges: out-of-fold predictions when labels exist, so neither is scored on what it was tuned on.
        if not args.latency_only:
            rows = []
            hj = HeuristicJudge()
            todo = [i for i in ids if (i, "heuristic", 0, loc) not in done]
            if todo:
                preds = (cross_val_predict([trans[i]["turns"] for i in ids], [gold[i] for i in ids], k=5)[0]
                         if gold else [hj.predict(trans[i]["turns"]) for i in ids])
                for i, p in zip(ids, preds):
                    if i in todo:
                        v = await hj.judge(trans[i]["turns"])
                        v.loop = p
                        v.confidence = round(loop_score(trans[i]["turns"]), 4)
                        rows.append(tag(v, i))
            await write(rows)

            emb_model = os.environ.get("EMBED_MODEL", "")
            if emb_model:
                ej = EmbeddingRepeatJudge(llm, emb_model)
                todo = [i for i in ids if (i, ej.name, 0, loc) not in done]
                if todo:
                    print(f"{ej.name}: scoring {len(ids)} calls")
                    scored = {}
                    for i in ids:
                        budget.check()
                        scored[i] = await ej.judge(trans[i]["turns"])  # confidence holds the raw score
                    ok = [i for i in ids if scored[i].loop is not None]
                    if gold and ok:
                        preds, ths = cross_val_predict([], [gold[i] for i in ok], k=5,
                                                       scores=[scored[i].confidence for i in ok])
                        print(f"{ej.name} 5-fold thresholds: {ths}")
                        for i, p in zip(ok, preds):
                            scored[i].loop = p
                    await write([tag(scored[i], i) for i in todo])

        judges, skipped = build_judges(llm)
        for p, why in skipped.items():
            print(f"[skip] decision judge {p}: {why}")
        sem = asyncio.Semaphore(args.concurrency)

        async def one(judge, i, run):
            async with sem:
                budget.check()
                v = await judge.judge(trans[i]["turns"])
                await write([tag(v, i, run)])

        for run_i in range(args.runs):
            for judge in judges:
                todo = [i for i in ids if (i, judge.name, run_i, loc) not in done]
                print(f"{judge.name} run {run_i}: {len(todo)} to run")
                await asyncio.gather(*(one(judge, i, run_i) for i in todo))
    except BudgetExceeded as e:
        print(f"STOPPED at spend cap: {e}. Raise MAX_USD and re-run to resume.")
    finally:
        await llm.aclose()
    print(f"spent=${budget.spent_usd:.4f}  location={loc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", default="data/transcripts.jsonl")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--ids-from", default=None)
    ap.add_argument("--out", default="data/verdicts.jsonl")
    ap.add_argument("--usage", default="data/usage.jsonl")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--runs", type=int, default=3, help="independent runs per LLM/decision judge")
    ap.add_argument("--latency-only", type=int, default=0,
                    help="only run LLM/decision judges on the first N calls (latency probe from another machine)")
    ap.add_argument("--retry-transient", action="store_true",
                    help="re-run verdicts that failed on rate limits/timeouts (the newest verdict wins in reports)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
