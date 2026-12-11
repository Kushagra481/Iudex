"""Agreement statistics, bootstrap intervals and sample-size estimates.

    python -m bench.stats   # reads data/, writes results/summary.csv, results/curves.csv, results/human.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

Z_ALPHA, Z_POWER = 1.96, 0.84  # two-sided 5%, 80% power
N_GRID = (100, 200, 300, 600, 1200, 2400)


def kappa(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1:
        return float("nan")
    return (po - pe) / (1 - pe)


def precision_recall(human, judge) -> tuple[float, float]:
    h, j = np.asarray(human), np.asarray(judge)
    tp = int(((h == 1) & (j == 1)).sum())
    p = tp / int((j == 1).sum()) if (j == 1).any() else float("nan")
    r = tp / int((h == 1).sum()) if (h == 1).any() else float("nan")
    return p, r


def _boot_idx(n: int, n_boot: int, seed: int, size: int | None = None) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, size or n))


def bootstrap_ci(a, b, fn=kappa, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    a, b = np.asarray(a), np.asarray(b)
    vals = np.array([fn(a[i], b[i]) for i in _boot_idx(len(a), n_boot, seed)])
    vals = vals[~np.isnan(vals)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_kappa_diff(human, j1, j2, n_boot: int = 2000, seed: int = 0):
    """kappa(h, j1) - kappa(h, j2) on the same calls. Returns (diff, lo, hi, sd of bootstrap diffs)."""
    h, a, b = map(np.asarray, (human, j1, j2))
    d = kappa(h, a) - kappa(h, b)
    diffs = np.array([kappa(h[i], a[i]) - kappa(h[i], b[i]) for i in _boot_idx(len(h), n_boot, seed)])
    diffs = diffs[~np.isnan(diffs)]
    return (float(d), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)), float(diffs.std(ddof=1)))


def ci_width_curve(human, judge, ns=N_GRID, n_boot: int = 2000, seed: int = 0) -> dict[int, float]:
    """Width of the 95% kappa interval if we had N labels drawn like these (resampled with replacement)."""
    h, j = np.asarray(human), np.asarray(judge)
    out = {}
    for n in ns:
        vals = np.array([kappa(h[i], j[i]) for i in _boot_idx(len(h), n_boot, seed + n, size=n)])
        vals = vals[~np.isnan(vals)]
        out[n] = float(np.quantile(vals, 0.975) - np.quantile(vals, 0.025))
    return out


def sd_diff_at(human, j1, j2, n: int, n_boot: int = 2000, seed: int = 0) -> float:
    h, a, b = map(np.asarray, (human, j1, j2))
    diffs = np.array([kappa(h[i], a[i]) - kappa(h[i], b[i]) for i in _boot_idx(len(h), n_boot, seed, size=n)])
    return float(np.nanstd(diffs, ddof=1))


def labels_needed(n: int, sd_diff: float, d: float) -> float:
    """Labels to detect a kappa gap d with 80% power, scaling the paired SD observed at n labels."""
    return n * ((Z_ALPHA + Z_POWER) * sd_diff / d) ** 2


def latency_percentiles(lat) -> tuple[float, float]:
    x = np.asarray([v for v in lat if v is not None], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(x, 50)), float(np.percentile(x, 95))


def judge_metrics(human, judge, n_boot: int = 2000, seed: int = 0) -> dict:
    """Nulls (failed / unparseable verdicts) are counted and excluded, never scored as 0."""
    keep = [i for i, v in enumerate(judge) if v is not None]
    h = np.asarray([human[i] for i in keep])
    j = np.asarray([judge[i] for i in keep])
    k = kappa(h, j)
    lo, hi = bootstrap_ci(h, j, kappa, n_boot, seed) if len(h) else (float("nan"), float("nan"))
    p, r = precision_recall(h, j)
    return {"n": len(keep), "n_null": len(judge) - len(keep), "kappa": k, "kappa_lo": lo, "kappa_hi": hi,
            "precision": p, "recall": r}


# ---- report ---------------------------------------------------------------------------------------------------

def _load_jsonl(p) -> list[dict]:
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def adjudicated_labels(labels_csv) -> "dict[str, int]":
    """Final label per call: rater `final` (settled by discussion) if present, else rater A."""
    import pandas as pd

    df = pd.read_csv(labels_csv)
    out = {}
    for rater in ("A", "final"):
        for r in df[df.rater == rater].itertuples():
            out[r.id] = int(r.loop)
    return out


def report(data: Path, results: Path, prices_path: Path, n_boot: int = 2000) -> None:
    import pandas as pd

    results.mkdir(parents=True, exist_ok=True)
    trans = {t["id"]: t for t in _load_jsonl(data / "transcripts.jsonl")}
    labels_df = pd.read_csv(data / "labels.csv")
    gold = adjudicated_labels(data / "labels.csv")
    verdicts = pd.DataFrame(_load_jsonl(data / "verdicts.jsonl"))
    prices = json.loads(prices_path.read_text())["models"]

    # human-human agreement on the double-labelled calls
    wide = labels_df[labels_df.rater.isin(["A", "B"])].pivot_table(index="id", columns="rater", values="loop")
    wide = wide.dropna()
    human = {"n_double": int(len(wide)), "n_boot": n_boot}
    if len(wide):
        human["kappa"] = kappa(wide["A"], wide["B"])
        human["kappa_lo"], human["kappa_hi"] = bootstrap_ci(wide["A"].values, wide["B"].values, kappa, n_boot)
        human["raw_agreement"] = float((wide["A"] == wide["B"]).mean())
    human["n_labelled"] = len(gold)
    human["loop_rate"] = float(np.mean(list(gold.values()))) if gold else float("nan")
    (results / "human.json").write_text(json.dumps(human, indent=2))

    rows, curve_rows = [], []
    ids = sorted(gold)
    judges = sorted(verdicts.judge.unique()) if len(verdicts) else []
    by_judge = {}
    for name in judges:
        v = verdicts[verdicts.judge == name].drop_duplicates("id", keep="last").set_index("id")
        jv = [None if pd.isna(v.loop.get(i)) else int(v.loop.get(i)) if i in v.index else None for i in ids]
        by_judge[name] = jv
        h = [gold[i] for i in ids]
        for lang in [None] + sorted({trans[i]["language"] for i in ids if i in trans}):
            sel = [k for k, i in enumerate(ids) if lang is None or trans.get(i, {}).get("language") == lang]
            m = judge_metrics([h[k] for k in sel], [jv[k] for k in sel], n_boot=n_boot)
            row = {"judge": name, "language": lang or "all", **m}
            if lang is None:
                lat = v.latency_ms.dropna().tolist()
                row["p50_ms"], row["p95_ms"] = latency_percentiles(lat)
                model = name.split(":", 1)[1] if name.startswith("llm:") else None
                p = prices.get(model) if model else None
                if name == "heuristic":
                    row["usd_per_1k"] = 0.0
                elif p and v.input_tokens.notna().any():
                    tin, tout = v.input_tokens.dropna().mean(), v.output_tokens.fillna(0).mean()
                    row["usd_per_1k"] = 1000 * (tin * p["input_per_million"] + tout * p["output_per_million"]) / 1e6
                else:
                    row["usd_per_1k"] = float("nan")
                row["mean_input_tokens"] = float(v.input_tokens.dropna().mean()) if "input_tokens" in v else float("nan")
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(results / "summary.csv", index=False)

    # CI width vs N for each judge; labels needed for the top two judges
    h_all = [gold[i] for i in ids]
    for name, jv in by_judge.items():
        keep = [k for k, x in enumerate(jv) if x is not None]
        hh, jj = np.asarray([h_all[k] for k in keep]), np.asarray([jv[k] for k in keep])
        for n, w in ci_width_curve(hh, jj, n_boot=n_boot).items():
            curve_rows.append({"judge": name, "kind": "ci_width", "n": n, "value": w})
    overall = summary[summary.language == "all"].sort_values("kappa", ascending=False) if len(summary) else summary
    if len(overall) >= 2:
        pairs = []
        top = overall.judge.tolist()
        for a, b in [(top[0], top[1])] + [(top[0], "heuristic")] * ("heuristic" in top[1:]):
            keep = [k for k in range(len(ids)) if by_judge[a][k] is not None and by_judge[b][k] is not None]
            hh = np.asarray([h_all[k] for k in keep])
            ja, jb = np.asarray([by_judge[a][k] for k in keep]), np.asarray([by_judge[b][k] for k in keep])
            d, lo, hi, sd = paired_kappa_diff(hh, ja, jb, n_boot)
            pair = {"a": a, "b": b, "n": len(keep), "diff": d, "lo": lo, "hi": hi, "sd_diff": sd,
                    "separated": bool(lo > 0 or hi < 0)}
            for dd in (0.05, 0.10):
                pair[f"labels_needed_d{dd:.2f}"] = labels_needed(len(keep), sd, dd)
            for n in N_GRID:
                curve_rows.append({"judge": f"{a} - {b}", "kind": "paired_sd", "n": n,
                                   "value": sd_diff_at(hh, ja, jb, n, n_boot=min(n_boot, 1000))})
            pairs.append(pair)
        (results / "pairs.json").write_text(json.dumps(pairs, indent=2))
    pd.DataFrame(curve_rows).to_csv(results / "curves.csv", index=False)
    print(summary.to_string(index=False))
    print(json.dumps(human, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--prices", default="config/prices.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    report(Path(a.data), Path(a.results), Path(a.prices), a.n_boot)


if __name__ == "__main__":
    main()
