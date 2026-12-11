"""Transcripts -> blind Label Studio tasks, and Label Studio exports -> labels.csv.

    python -m bench.export split --src data/transcripts.jsonl          # writes data/labelstudio/*.json
    python -m bench.export import --ls export_A.json --rater A         # appends to data/labels.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

ROLE_NAME = {"assistant": "Agent", "user": "Caller"}


def render(turns: list[dict]) -> str:
    return "\n".join(f"{ROLE_NAME[t['role']]}: {t['content']}" for t in turns if t["role"] in ROLE_NAME)


def to_tasks(rows: list[dict]) -> list[dict]:
    """Only the transcript text and an opaque id. No fault, trace, graph, persona or verdicts."""
    return [{"data": {"transcript": render(r["turns"]), "call_id": r["id"]}} for r in rows]


def split(rows: list[dict], n_main: int = 300, n_double: int = 100, n_pilot: int = 30, seed: int = 7,
          extra_raters: tuple[str, ...] = ("B",)) -> dict:
    """Rater A labels all n_main; every extra rater labels the same n_double overlap, alone, in their own order."""
    rows = list(rows)
    if len(rows) < n_main + n_pilot:
        raise ValueError(f"need {n_main + n_pilot} transcripts, have {len(rows)}")
    rng = random.Random(seed)
    rng.shuffle(rows)
    pilot, main = rows[:n_pilot], rows[n_pilot:n_pilot + n_main]
    double = rng.sample(main, n_double)
    out = {"pilot": pilot, "rater_a": main}
    for r in extra_raters:
        order = list(double)
        random.Random(f"{seed}:{r}").shuffle(order)  # each rater sees their own order
        out[f"rater_{r.lower()}"] = order
    return out


def labels_from_ls(export: list[dict], rater: str) -> list[dict]:
    out = []
    for task in export:
        for ann in task.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            loop, note = None, ""
            for res in ann.get("result", []):
                if res.get("from_name") == "loop":
                    loop = int(res["value"]["choices"][0])
                elif res.get("from_name") == "note":
                    note = " ".join(res["value"].get("text", []))
            if loop is not None:
                out.append({"id": task["data"]["call_id"], "rater": rater, "loop": loop, "note": note})
    return out


def _load(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--src", default="data/transcripts.jsonl")
    s.add_argument("--out", default="data/labelstudio")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--raters", default="B", help="extra raters for the 100-call overlap, e.g. B,C,D")
    i = sub.add_parser("import")
    i.add_argument("--ls", required=True)
    i.add_argument("--rater", required=True)
    i.add_argument("--out", default="data/labels.csv")
    a = ap.parse_args()
    if a.cmd == "split":
        parts = split(_load(a.src), seed=a.seed, extra_raters=tuple(x.strip() for x in a.raters.split(",") if x.strip()))
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for name, rows in parts.items():
            Path(a.out, f"{name}.json").write_text(json.dumps(to_tasks(rows), ensure_ascii=False, indent=1))
            print(f"{name}: {len(rows)} tasks -> {a.out}/{name}.json")
    else:
        rows = labels_from_ls(json.loads(Path(a.ls).read_text()), a.rater)
        new = not Path(a.out).exists()
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "rater", "loop", "note"])
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"appended {len(rows)} labels from rater {a.rater}")


if __name__ == "__main__":
    main()
