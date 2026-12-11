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


def pabak(a, b) -> float:
    """Prevalence-adjusted bias-adjusted kappa: 2 * observed agreement - 1. Does not depend on the loop rate."""
    a, b = np.asarray(a), np.asarray(b)
    return float(2 * np.mean(a == b) - 1) if len(a) else float("nan")


def f1(human, judge) -> float:
    p, r = precision_recall(human, judge)
    return float("nan") if math.isnan(p) or math.isnan(r) or p + r == 0 else 2 * p * r / (p + r)


def balanced_accuracy(human, judge) -> float:
    h, j = np.asarray(human), np.asarray(judge)
    if not (h == 1).any() or not (h == 0).any():
        return float("nan")
    return float((np.mean(j[h == 1] == 1) + np.mean(j[h == 0] == 0)) / 2)


def kappa_at_prevalence(sens: float, spec: float, p: float) -> float:
    """The kappa this judge would get, with the same sensitivity and specificity, on a set with loop rate p.
    Lets results be compared with benchmarks that have a different loop rate."""
    po = p * sens + (1 - p) * spec
    q = p * sens + (1 - p) * (1 - spec)
    pe = p * q + (1 - p) * (1 - q)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def krippendorff_alpha(items) -> float:
    """Nominal Krippendorff's alpha. `items`: one list of ratings per call (None = not rated). Any number of raters."""
    from collections import Counter

    o: Counter = Counter()
    for ratings in items:
        vals = [v for v in ratings if v is not None and not (isinstance(v, float) and math.isnan(v))]
        m = len(vals)
        if m < 2:
            continue
        for i, a in enumerate(vals):
            for k, b in enumerate(vals):
                if i != k:
                    o[(a, b)] += 1 / (m - 1)
    n_c: Counter = Counter()
    for (a, _), w in o.items():
        n_c[a] += w
    n = sum(n_c.values())
    disagree = sum(w for (a, b), w in o.items() if a != b)
    expected = sum(n_c[a] * n_c[b] for a in n_c for b in n_c if a != b)
    if expected == 0:
        return 1.0 if disagree == 0 else float("nan")
    return 1 - (n - 1) * disagree / expected


def run_stability(human, runs: list) -> dict:
    """Same judge, several runs over the same calls: spread of kappa, share of calls whose verdict flips."""
    R = np.asarray(runs, dtype=float)
    ks = [kappa(human, r) for r in R]
    flips = float(np.mean(np.any(R != R[0], axis=0)))
    majority = [int(v) for v in (R.mean(axis=0) > 0.5)]
    return {"n_runs": len(runs), "kappa_mean": float(np.nanmean(ks)),
            "kappa_sd": float(np.nanstd(ks, ddof=1)) if len(ks) > 1 else 0.0, "flip_rate": flips,
            "majority": majority}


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
    """Final label per call: rater `final` (settled by discussion) if present, else the majority of raters,
    with ties broken by rater A (who labels every call)."""
    import pandas as pd

    df = pd.read_csv(labels_csv)
    out = {}
    for cid, g in df.groupby("id"):
        fin = g[g.rater == "final"]
        if len(fin):
            out[cid] = int(fin.loop.iloc[-1])
            continue
        votes = g[g.rater != "final"].drop_duplicates("rater", keep="last")
        ones, zeros = int((votes.loop == 1).sum()), int((votes.loop == 0).sum())
        if ones != zeros:
            out[cid] = int(ones > zeros)
        else:
            a = votes[votes.rater == "A"]
            out[cid] = int(a.loop.iloc[0]) if len(a) else int(votes.loop.iloc[0])
    return out


def _human_agreement(labels_df, n_boot: int) -> dict:
    import itertools

    raters = sorted(r for r in labels_df.rater.unique() if r != "final")
    wide = labels_df[labels_df.rater != "final"].pivot_table(index="id", columns="rater", values="loop", aggfunc="last")
    multi = wide[wide.notna().sum(axis=1) >= 2]
    out = {"raters": raters, "n_raters": len(raters), "n_multi_rated": int(len(multi)), "n_boot": n_boot,
           "pairwise": []}
    for a, b in itertools.combinations(raters, 2):
        both = wide[[a, b]].dropna()
        if len(both) < 2:
            continue
        lo, hi = bootstrap_ci(both[a].values, both[b].values, kappa, n_boot)
        out["pairwise"].append({"a": a, "b": b, "n": int(len(both)), "kappa": kappa(both[a], both[b]),
                                "kappa_lo": lo, "kappa_hi": hi, "raw_agreement": float((both[a] == both[b]).mean())})
    if len(multi):
        out["alpha"] = krippendorff_alpha([[None if pd_isna(v) else int(v) for v in row] for row in multi.values])
    if out["pairwise"]:  # headline: the A-B pair if present (the protocol's double-labelled 100), else the first
        head = next((p for p in out["pairwise"] if (p["a"], p["b"]) == ("A", "B")), out["pairwise"][0])
        out.update({"kappa": head["kappa"], "kappa_lo": head["kappa_lo"], "kappa_hi": head["kappa_hi"],
                    "n_double": head["n"], "raw_agreement": head["raw_agreement"]})
    else:
        out["n_double"] = 0
    return out


def pd_isna(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


STANDARD_LOOP_RATES = (0.1, 0.2, 0.5)


def report(data: Path, results: Path, prices_path: Path, n_boot: int = 2000) -> None:
    import pandas as pd

    results.mkdir(parents=True, exist_ok=True)
    trans = {t["id"]: t for t in _load_jsonl(data / "transcripts.jsonl")}
    labels_df = pd.read_csv(data / "labels.csv")
    gold = adjudicated_labels(data / "labels.csv")
    verdicts = pd.DataFrame(_load_jsonl(data / "verdicts.jsonl"))
    if len(verdicts):
        for col, default in (("run", 0), ("location", "unknown")):
            if col not in verdicts:
                verdicts[col] = default
            verdicts[col] = verdicts[col].fillna(default)
    prices = json.loads(prices_path.read_text())["models"]

    human = _human_agreement(labels_df, n_boot)
    human["n_labelled"] = len(gold)
    human["loop_rate"] = float(np.mean(list(gold.values()))) if gold else float("nan")
    (results / "human.json").write_text(json.dumps(human, indent=2))

    rows, curve_rows, lat_rows = [], [], []
    ids = sorted(gold)
    h_all = [gold[i] for i in ids]
    judges = sorted(verdicts.judge.unique()) if len(verdicts) else []
    by_judge = {}

    def vec(df):
        d = df.drop_duplicates("id", keep="last").set_index("id")
        return [None if i not in d.index or pd.isna(d.loop.get(i)) else int(d.loop.get(i)) for i in ids], d

    for name in judges:
        allv = verdicts[verdicts.judge == name]
        jv, v = vec(allv[allv.run == allv.run.min()])  # primary = first run: what one deployment would see
        by_judge[name] = jv
        for lang in [None] + sorted({trans[i]["language"] for i in ids if i in trans}):
            sel = [k for k, i in enumerate(ids) if lang is None or trans.get(i, {}).get("language") == lang]
            m = judge_metrics([h_all[k] for k in sel], [jv[k] for k in sel], n_boot=n_boot)
            row = {"judge": name, "language": lang or "all", **m}
            if lang is None:
                keep = [k for k, x in enumerate(jv) if x is not None]
                hh, jj = [h_all[k] for k in keep], [jv[k] for k in keep]
                row.update({"f1": f1(hh, jj), "balanced_accuracy": balanced_accuracy(hh, jj), "pabak": pabak(hh, jj)})
                sens = row["recall"]
                spec = float(np.mean([j == 0 for h, j in zip(hh, jj) if h == 0])) if 0 in hh else float("nan")
                for p in STANDARD_LOOP_RATES:
                    row[f"kappa_at_{int(p * 100)}pct"] = kappa_at_prevalence(sens, spec, p)
                runs = sorted(allv.run.unique())
                if len(runs) > 1:
                    vecs = [vec(allv[allv.run == r])[0] for r in runs]
                    full = [k for k in range(len(ids)) if all(vv[k] is not None for vv in vecs)]
                    st_ = run_stability([h_all[k] for k in full], [[vv[k] for k in full] for vv in vecs])
                    row.update({"n_runs": st_["n_runs"], "kappa_run_mean": st_["kappa_mean"],
                                "kappa_run_sd": st_["kappa_sd"], "flip_rate": st_["flip_rate"],
                                "kappa_majority": kappa([h_all[k] for k in full], st_["majority"])})
                else:
                    row["n_runs"] = 1
                lat = allv.latency_ms.dropna().tolist()
                row["p50_ms"], row["p95_ms"] = latency_percentiles(lat)
                for loc, g in allv.groupby("location"):
                    p50, p95 = latency_percentiles(g.latency_ms.dropna().tolist())
                    lat_rows.append({"judge": name, "location": loc, "n": int(g.latency_ms.notna().sum()),
                                     "p50_ms": p50, "p95_ms": p95})
                model = name.split(":", 1)[1] if name.startswith("llm:") else None
                price = prices.get(model) if model else None
                if name.startswith("heuristic") and not allv.input_tokens.fillna(0).any():
                    row["usd_per_1k"] = 0.0
                elif price and allv.input_tokens.notna().any():
                    tin, tout = allv.input_tokens.dropna().mean(), allv.output_tokens.fillna(0).mean()
                    row["usd_per_1k"] = 1000 * (tin * price["input_per_million"] + tout * price["output_per_million"]) / 1e6
                else:
                    row["usd_per_1k"] = float("nan")
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(results / "summary.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(results / "latency.csv", index=False)

    for name, jv in by_judge.items():
        keep = [k for k, x in enumerate(jv) if x is not None]
        hh, jj = np.asarray([h_all[k] for k in keep]), np.asarray([jv[k] for k in keep])
        for n, w in ci_width_curve(hh, jj, n_boot=n_boot).items():
            curve_rows.append({"judge": name, "kind": "ci_width", "n": n, "value": w})
    overall = summary[summary.language == "all"].sort_values("kappa", ascending=False) if len(summary) else summary
    if len(overall) >= 2:
        pairs = []
        top = overall.judge.tolist()
        cands = [(top[0], top[1])] + [(top[0], "heuristic")] * ("heuristic" in top[1:] and top[1] != "heuristic")
        for a, b in cands:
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
