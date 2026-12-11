"""stuck-call-bench demo. Reads committed files only; the "Try it" tab needs an API key in st.secrets."""
from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import math
import os
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BENCH_DATA_DIR", ROOT / "data"))
RESULTS = Path(os.environ.get("BENCH_RESULTS_DIR", ROOT / "results"))
REPO_URL = os.environ.get("BENCH_REPO_URL", "")

MAX_CHARS, MAX_PER_SESSION, MAX_PER_DAY = 6000, 5, 50

# Chart roles (dataviz reference palette, slots 1-3 validated all-pairs; relief = direct labels + table view).
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#eceef1", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]
HUMAN = "#9aa0a6"

st.set_page_config(page_title="stuck-call-bench", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
  .block-container { padding-top: 2.2rem; max-width: 1180px; }
  h1, h2, h3 { letter-spacing: -0.01em; text-wrap: balance; }
  h1 { font-size: 1.9rem !important; font-weight: 650 !important; margin-bottom: 0.2rem !important; }
  h3 { font-size: 1.15rem !important; font-weight: 600 !important; margin-top: 1.6rem !important; }
  [data-testid="stMarkdownContainer"] p { max-width: 75ch; }
  .lede { color: #3d4148; font-size: 1.02rem; max-width: 75ch; margin: 0 0 0.4rem; }
  .meta { color: #666; font-size: 0.86rem; }
  .meta a { color: #1b64be; text-underline-offset: 2px; }
  .finding { border: 1px solid #e3e5e8; border-radius: 8px; padding: 0.9rem 1.1rem; background: #fafbfc;
             font-size: 0.98rem; line-height: 1.55; max-width: 82ch; }
  .finding b { font-variant-numeric: tabular-nums; }
  .num { font-variant-numeric: tabular-nums; }
  .empty { border: 1px dashed #cfd3d8; border-radius: 8px; padding: 1.4rem 1.2rem; color: #3d4148; max-width: 75ch; }
  .empty code { font-size: 0.85rem; }
  .call { border: 1px solid #e3e5e8; border-radius: 8px; padding: 0.4rem 0; max-height: 560px; overflow-y: auto; }
  .turn { display: grid; grid-template-columns: 4.6rem 1fr; gap: 0.6rem; padding: 0.38rem 1rem; line-height: 1.5; }
  .turn .who { font-size: 0.78rem; font-weight: 600; color: #666; padding-top: 0.15rem; }
  .turn.agent { background: #f5f8fd; }
  .turn.agent .who { color: #1b64be; }
  .turn .say { color: #191919; max-width: 75ch; }
  .tag { display: inline-block; border: 1px solid #d5d9de; border-radius: 999px; padding: 0.05rem 0.55rem;
         font-size: 0.78rem; color: #3d4148; margin: 0 0.3rem 0.3rem 0; font-variant-numeric: tabular-nums; }
  .tag.loop { border-color: #dc3c3d; color: #a32a2b; }
  .tag.ok { border-color: #0a8a1f; color: #08661a; }
  .verdict { font-size: 1.4rem; font-weight: 650; margin: 0.2rem 0; }
  ::selection { background: #cce3fd; }
</style>
""",
    unsafe_allow_html=True,
)


# ---- data ------------------------------------------------------------------------------------------------------

def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


@st.cache_data
def load():
    out = {
        "summary": pd.read_csv(RESULTS / "summary.csv") if (RESULTS / "summary.csv").exists() else None,
        "curves": pd.read_csv(RESULTS / "curves.csv") if (RESULTS / "curves.csv").exists() else None,
        "human": json.loads((RESULTS / "human.json").read_text()) if (RESULTS / "human.json").exists() else None,
        "pairs": json.loads((RESULTS / "pairs.json").read_text()) if (RESULTS / "pairs.json").exists() else [],
        "latency": pd.read_csv(RESULTS / "latency.csv") if (RESULTS / "latency.csv").exists()
        and (RESULTS / "latency.csv").stat().st_size > 1 else None,
        "transcripts": {t["id"]: t for t in _jsonl(DATA / "transcripts.jsonl")},
        "verdicts": pd.DataFrame(_jsonl(DATA / "verdicts.jsonl")),
        "labels": pd.read_csv(DATA / "labels.csv") if (DATA / "labels.csv").exists() else None,
    }
    return out


D = load()


def fmt(x, nd=2, dash="—"):
    return dash if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def pretty_judge(name: str) -> str:
    if name == "heuristic":
        return "Heuristic (3-gram repeats)"
    if name.startswith("llm:"):
        return name[4:]
    if name.startswith("embed:"):
        return f"Embedding repeats ({name[6:]})"
    if name.startswith("decision:"):
        _, prov, model = (name.split(":") + ["", ""])[:3]
        return f"{prov} ({model})"
    return name


def plot_layout(fig: go.Figure, height: int, **kw) -> go.Figure:
    kw.setdefault("margin", dict(l=8, r=24, t=34, b=8))
    fig.update_layout(
        height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="Source Sans 3, Source Sans Pro, system-ui, sans-serif", size=13, color=INK),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#d5d9de", font=dict(color=INK, size=13)),
        showlegend=False, **kw,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#c8ccd1", tickfont=dict(color=INK_2))
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor="#c8ccd1", tickfont=dict(color=INK))
    return fig


CHART_CFG = {"displayModeBar": False, "responsive": True}


# ---- header ----------------------------------------------------------------------------------------------------

st.title("stuck-call-bench")
st.markdown(
    '<p class="lede">How well do automated judges spot a voice agent stuck in a loop on Hinglish and Tamil calls, '
    "and how many human labels does it take to tell two judges apart?</p>"
    '<p class="meta">All transcripts are <b>synthetic</b>: simulated callers talking to agent graphs with injected '
    "faults, labelled blind by humans. Independent work, not affiliated with Bolna."
    + (f' · <a href="{REPO_URL}">Code and data</a>' if REPO_URL else "")
    + "</p>",
    unsafe_allow_html=True,
)

tab_results, tab_dis, tab_try = st.tabs(["Results", "Disagreements", "Try it"])


# ---- results ---------------------------------------------------------------------------------------------------

def empty(msg: str) -> None:
    st.markdown(f'<div class="empty">{msg}</div>', unsafe_allow_html=True)


with tab_results:
    S, H = D["summary"], D["human"]
    if S is None or S.empty:
        empty("<b>No results yet.</b> Results show up here once the labelled calls are scored. To build them "
              "locally: <code>python -m bench.run_judges</code> then <code>python -m bench.stats</code>, and commit "
              "<code>results/</code>.")
    else:
        overall = S[S.language == "all"].sort_values("kappa", ascending=True).reset_index(drop=True)
        best = overall.iloc[-1]
        heur = overall[overall.judge == "heuristic"]
        pair = D["pairs"][0] if D["pairs"] else None

        lines = []
        hk = f"human–human κ = <b>{fmt(H.get('kappa'))}</b> on {H.get('n_double', 0)} double-labelled calls" if H else ""
        if H and H.get("n_raters", 2) > 2 and H.get("alpha") is not None:
            hk += f" (Krippendorff's α = <b>{fmt(H['alpha'])}</b> across {H['n_raters']} raters)"
        lines.append(f"<b>{int(best.n)}</b> labelled calls ({fmt(100 * H.get('loop_rate', float('nan')), 0)}% loops); "
                     f"{hk}." if H else f"<b>{int(best.n)}</b> labelled calls.")
        top = f"Best judge: <b>{html.escape(pretty_judge(best.judge))}</b>, κ = <b>{fmt(best.kappa)}</b> " \
              f"[{fmt(best.kappa_lo)}, {fmt(best.kappa_hi)}]"
        if len(heur):
            h0 = heur.iloc[0]
            top += f"; the heuristic baseline gets κ = <b>{fmt(h0.kappa)}</b> [{fmt(h0.kappa_lo)}, {fmt(h0.kappa_hi)}]"
        lines.append(top + ".")
        if pair:
            verdict = "are separated" if pair["separated"] else "cannot be separated"
            lines.append(
                f"The top two judges {verdict} at n = {pair['n']} (paired Δκ = {fmt(pair['diff'])}, "
                f"95% CI [{fmt(pair['lo'])}, {fmt(pair['hi'])}]). Resolving a 0.05 gap with 80% power needs about "
                f"<b>{pair['labels_needed_d0.05']:,.0f}</b> labels; a 0.10 gap, about "
                f"<b>{pair['labels_needed_d0.10']:,.0f}</b>.")
        st.markdown('<div class="finding">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)

        # Agreement with humans: point + 95% CI per judge, human-human agreement as a reference band.
        st.markdown("### Agreement with human labels")
        st.caption(f"Cohen's κ against the adjudicated human label, with 95% bootstrap intervals "
                   f"({H.get('n_boot', 2000) if H else 2000:,} resamples). "
                   "The grey band is human–human agreement.")
        names = [pretty_judge(j) for j in overall.judge]
        fig = go.Figure()
        if H and H.get("kappa") is not None and not math.isnan(H.get("kappa", float("nan"))):
            fig.add_vrect(x0=H["kappa_lo"], x1=H["kappa_hi"], fillcolor=HUMAN, opacity=0.16, line_width=0)
            fig.add_vline(x=H["kappa"], line=dict(color=HUMAN, width=2, dash="dot"))
            fig.add_annotation(x=H["kappa"], y=1.0, yref="paper", text="human–human", showarrow=False,
                               yanchor="bottom", font=dict(color=INK_2, size=12))
        fig.add_trace(go.Scatter(
            x=overall.kappa, y=names, mode="markers",
            marker=dict(size=11, color=SERIES[0], line=dict(color=SURFACE, width=2)),
            error_x=dict(type="data", symmetric=False, array=overall.kappa_hi - overall.kappa,
                         arrayminus=overall.kappa - overall.kappa_lo, color=SERIES[0], thickness=2, width=0),
            customdata=overall[["kappa_lo", "kappa_hi", "n", "n_null"]].values,
            hovertemplate="<b>%{y}</b><br>κ %{x:.3f}  [%{customdata[0]:.3f}, %{customdata[1]:.3f}]"
                          "<br>n %{customdata[2]} · failed/unparseable %{customdata[3]}<extra></extra>",
        ))
        for nm, k, hi in zip(names, overall.kappa, overall.kappa_hi):
            fig.add_annotation(x=hi, y=nm, text=f"<b>{fmt(k)}</b>", showarrow=False, xanchor="left", xshift=8,
                               font=dict(color=INK, size=12))
        plot_layout(fig, 90 + 46 * len(overall), xaxis=dict(range=[min(-0.05, overall.kappa_lo.min() - 0.05), 1.0],
                                                             title=dict(text="Cohen's κ", font=dict(color=INK_2))))
        st.plotly_chart(fig, use_container_width=True, config=CHART_CFG)

        table = overall.sort_values("kappa", ascending=False).assign(
            Judge=lambda d: d.judge.map(pretty_judge),
            **{"κ [95% CI]": lambda d: [f"{fmt(k)}  [{fmt(a)}, {fmt(b)}]" for k, a, b in zip(d.kappa, d.kappa_lo, d.kappa_hi)]},
        )
        if "kappa_run_sd" not in table:
            table["kappa_run_sd"], table["flip_rate"] = float("nan"), float("nan")
        table["Runs"] = table.get("n_runs", pd.Series(1, index=table.index)).fillna(1).astype(int)
        st.dataframe(
            table[["Judge", "κ [95% CI]", "precision", "recall", "n", "n_null", "Runs", "kappa_run_sd", "flip_rate",
                   "p50_ms", "p95_ms", "usd_per_1k"]],
            hide_index=True, use_container_width=True,
            column_config={
                "precision": st.column_config.NumberColumn("Precision (loop)", format="%.2f"),
                "recall": st.column_config.NumberColumn("Recall (loop)", format="%.2f"),
                "n": st.column_config.NumberColumn("Scored", format="%d"),
                "n_null": st.column_config.NumberColumn("Failed / unparseable", format="%d",
                                                        help="Counted, never treated as 'no loop'."),
                "kappa_run_sd": st.column_config.NumberColumn("κ SD across runs", format="%.3f",
                                                              help="Same judge, same calls, run again."),
                "flip_rate": st.column_config.NumberColumn("Verdicts that flip", format="%.2f",
                                                           help="Share of calls whose verdict changes between runs."),
                "p50_ms": st.column_config.NumberColumn("p50 latency", format="%.0f ms"),
                "p95_ms": st.column_config.NumberColumn("p95 latency", format="%.0f ms"),
                "usd_per_1k": st.column_config.NumberColumn("$ / 1,000 calls", format="$%.3f",
                                                            help="From token counts and config/prices.json."),
            },
        )
        st.caption("κ, precision and recall use each judge's first run; later runs give the spread. Latency is "
                   "wall-clock including network time, pooled over every machine that measured it (see below). "
                   "Cost uses list prices in config/prices.json, which you can edit.")

        with st.expander("Compare with other benchmarks"):
            st.caption("κ depends on how common loops are, so κ from sets with different loop rates can't be compared "
                       "directly. PABAK and balanced accuracy don't depend on the loop rate, and the κ columns show what "
                       "each judge would score, with the same sensitivity and specificity, at a fixed loop rate.")
            cmp_cols = [c for c in ["f1", "balanced_accuracy", "pabak", "kappa_at_10pct", "kappa_at_20pct",
                                    "kappa_at_50pct"] if c in table]
            st.dataframe(table[["Judge"] + cmp_cols], hide_index=True, use_container_width=True,
                         column_config={
                             "f1": st.column_config.NumberColumn("F1 (loop)", format="%.2f"),
                             "balanced_accuracy": st.column_config.NumberColumn("Balanced accuracy", format="%.2f"),
                             "pabak": st.column_config.NumberColumn("PABAK", format="%.2f"),
                             "kappa_at_10pct": st.column_config.NumberColumn("κ at 10% loops", format="%.2f"),
                             "kappa_at_20pct": st.column_config.NumberColumn("κ at 20% loops", format="%.2f"),
                             "kappa_at_50pct": st.column_config.NumberColumn("κ at 50% loops", format="%.2f"),
                         })
            if H:
                st.caption(f"This set: loop rate {fmt(100 * H.get('loop_rate', float('nan')), 0)}%, rubric v1 "
                           "(in the README).")

        LT = D["latency"]
        if LT is not None and len(LT) and LT.location.nunique() > 1:
            with st.expander("Latency by machine"):
                st.dataframe(LT.assign(Judge=lambda d: d.judge.map(pretty_judge))[["Judge", "location", "n", "p50_ms",
                                                                                    "p95_ms"]],
                             hide_index=True, use_container_width=True,
                             column_config={"p50_ms": st.column_config.NumberColumn("p50", format="%.0f ms"),
                                            "p95_ms": st.column_config.NumberColumn("p95", format="%.0f ms")})

        if H and len(H.get("pairwise", [])) > 1:
            with st.expander("Agreement between raters"):
                st.dataframe(pd.DataFrame([{"Raters": f"{p['a']} – {p['b']}", "Calls": p["n"],
                                            "κ [95% CI]": f"{fmt(p['kappa'])}  [{fmt(p['kappa_lo'])}, {fmt(p['kappa_hi'])}]",
                                            "Raw agreement": p["raw_agreement"]} for p in H["pairwise"]]),
                             hide_index=True, use_container_width=True,
                             column_config={"Raw agreement": st.column_config.NumberColumn(format="%.2f")})

        langs = S[S.language != "all"]
        if len(langs):
            with st.expander("Per language"):
                lt = langs.assign(Judge=lambda d: d.judge.map(pretty_judge))
                st.dataframe(lt[["Judge", "language", "kappa", "kappa_lo", "kappa_hi", "precision", "recall", "n"]],
                             hide_index=True, use_container_width=True,
                             column_config={c: st.column_config.NumberColumn(format="%.2f")
                                            for c in ["kappa", "kappa_lo", "kappa_hi", "precision", "recall"]})

        # Sample size curve.
        C = D["curves"]
        if C is not None and len(C):
            st.markdown("### How many labels would be enough?")
            st.caption("Width of the 95% interval on κ if we had N labels like ours (resampled with replacement). "
                       "Narrower is better; two judges whose intervals overlap can't be told apart.")
            cw = C[C.kind == "ci_width"]
            order = overall.sort_values("kappa", ascending=False).judge.tolist()
            shown = order[:2] + (["heuristic"] if "heuristic" in order[2:] else order[2:3])
            fig2 = go.Figure()
            for k, name in enumerate(shown):
                d = cw[cw.judge == name].sort_values("n")
                fig2.add_trace(go.Scatter(
                    x=d.n, y=d.value, mode="lines+markers", name=pretty_judge(name),
                    line=dict(color=SERIES[k], width=2), marker=dict(size=8, color=SERIES[k],
                                                                     line=dict(color=SURFACE, width=2)),
                    hovertemplate=f"<b>{html.escape(pretty_judge(name))}</b><br>N %{{x:,}} labels<br>"
                                  "95% CI width %{y:.3f} (±%{customdata:.3f})<extra></extra>",
                    customdata=d.value / 2,
                ))
            if D["labels"] is not None:
                fig2.add_vline(x=int(best.n), line=dict(color=HUMAN, width=1, dash="dot"))
                fig2.add_annotation(x=math.log10(int(best.n)), y=1, yref="paper", text=f"we have {int(best.n)}",
                                    showarrow=False, yanchor="bottom", font=dict(color=INK_2, size=12))
            plot_layout(fig2, 360, margin=dict(l=8, r=24, t=34, b=8),
                        xaxis=dict(type="log", tickvals=[100, 200, 300, 600, 1200, 2400],
                                   title=dict(text="Labelled calls (log scale)", font=dict(color=INK_2))),
                        yaxis=dict(title=dict(text="95% CI width on κ", font=dict(color=INK_2)), rangemode="tozero",
                                   showgrid=True, gridcolor=GRID))
            fig2.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.22, x=0, font=dict(color=INK)))
            st.plotly_chart(fig2, use_container_width=True, config=CHART_CFG)
            with st.expander("Table view"):
                piv = cw[cw.judge.isin(shown)].pivot(index="n", columns="judge", values="value")
                piv.columns = [pretty_judge(c) for c in piv.columns]
                st.dataframe(piv.style.format("{:.3f}"), use_container_width=True)
            if D["pairs"]:
                st.markdown("**Labels needed to detect a κ gap with 80% power**")
                st.caption("n × ((1.96 + 0.84) × SD of the paired κ difference ÷ gap)², from a paired bootstrap on "
                           "the same calls. 'Separated now' means the paired 95% interval excludes 0.")
                st.dataframe(pd.DataFrame([{
                    "Pair": f"{pretty_judge(p['a'])} vs {pretty_judge(p['b'])}",
                    "Δκ [95% CI]": f"{fmt(p['diff'])}  [{fmt(p['lo'])}, {fmt(p['hi'])}]",
                    "Separated now?": "yes" if p["separated"] else "no",
                    "for a 0.05 gap": round(p["labels_needed_d0.05"]),
                    "for a 0.10 gap": round(p["labels_needed_d0.10"]),
                } for p in D["pairs"]]), hide_index=True, use_container_width=True)


# ---- disagreements ---------------------------------------------------------------------------------------------

def render_call(turns: list[dict]) -> str:
    rows = []
    for t in turns:
        agent = t["role"] == "assistant"
        rows.append(f'<div class="turn {"agent" if agent else "caller"}"><div class="who">{"Agent" if agent else "Caller"}'
                    f'</div><div class="say">{html.escape(t["content"])}</div></div>')
    return '<div class="call">' + "".join(rows) + "</div>"


with tab_dis:
    V, L = D["verdicts"], D["labels"]
    if V is None or V.empty or L is None:
        empty("<b>Nothing to compare yet.</b> Disagreements appear once there are human labels "
              "(<code>data/labels.csv</code>) and judge verdicts (<code>data/verdicts.jsonl</code>).")
    else:
        gold = {}
        for rater in ("A", "final"):
            for r in L[L.rater == rater].itertuples():
                gold[r.id] = int(r.loop)
        notes = {r.id: r.note for r in L[L.rater.isin(["A", "final"])].itertuples() if isinstance(r.note, str)}
        judges = sorted(V.judge.unique(), key=lambda j: (j == "heuristic", j))
        c1, c2, c3 = st.columns([2, 2, 1])
        judge = c1.selectbox("Judge", judges, format_func=pretty_judge)
        kind = c2.radio("Show", ["All disagreements", "Judge says loop, human says no", "Human says loop, judge says no",
                                 "Judge failed"], horizontal=False)
        langs = sorted({t["language"] for t in D["transcripts"].values()})
        lang = c3.selectbox("Language", ["all"] + langs)
        v = V[V.judge == judge].drop_duplicates("id", keep="last")
        rows = []
        for r in v.itertuples():
            if r.id not in gold or r.id not in D["transcripts"]:
                continue
            t = D["transcripts"][r.id]
            if lang != "all" and t["language"] != lang:
                continue
            jl = None if pd.isna(r.loop) else int(r.loop)
            h = gold[r.id]
            keep = {"All disagreements": jl is not None and jl != h,
                    "Judge says loop, human says no": jl == 1 and h == 0,
                    "Human says loop, judge says no": jl == 0 and h == 1,
                    "Judge failed": jl is None}[kind]
            if keep:
                first = next((x["content"] for x in t["turns"] if x["role"] == "assistant"), "")
                rows.append({"id": r.id, "language": t["language"], "human": h,
                             "judge": "—" if jl is None else jl, "turns": len(t["turns"]),
                             "opening line": first[:90]})
        n_scored = sum(1 for r in v.itertuples() if r.id in gold)
        st.markdown(f'<p class="meta num">{len(rows)} of {n_scored} labelled calls match.</p>', unsafe_allow_html=True)
        if not rows:
            empty("No calls match these filters. Try another judge or a different kind of disagreement.")
        else:
            table = pd.DataFrame(rows)
            sel = st.dataframe(table, hide_index=True, use_container_width=True, height=240,
                               on_select="rerun", selection_mode="single-row",
                               column_config={"human": st.column_config.NumberColumn("Human", format="%d"),
                                              "judge": st.column_config.TextColumn("Judge")})
            picked = sel.selection.rows[0] if sel and sel.selection.rows else 0
            cid = table.iloc[picked]["id"]
            t = D["transcripts"][cid]
            jrow = v[v.id == cid].iloc[0]
            left, right = st.columns([3, 1.25])
            with left:
                st.markdown(render_call(t["turns"]), unsafe_allow_html=True)
            with right:
                h = gold[cid]
                jl = None if pd.isna(jrow.loop) else int(jrow.loop)
                st.markdown(
                    f'<span class="tag {"loop" if h else "ok"}">Human: {"loop" if h else "no loop"}</span>'
                    f'<span class="tag {"loop" if jl else "ok"}">Judge: '
                    f'{"failed" if jl is None else "loop" if jl else "no loop"}</span>', unsafe_allow_html=True)
                if cid in notes:
                    st.markdown(f"**Rater note**  \n{html.escape(notes[cid])}")
                if isinstance(jrow.get("error"), str) and jrow.error:
                    st.markdown(f"**Judge error**  \n`{html.escape(jrow.error[:200])}`")
                with st.expander("Simulator metadata"):
                    st.caption("Hidden from raters and judges.")
                    st.markdown(f"Call `{cid}` · graph `{t['graph']}` · fault `{t['fault']}` · caller persona "
                                f"`{t['persona']}` · ended by `{t.get('end', '?')}`")


# ---- try it ----------------------------------------------------------------------------------------------------

def _secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, ""))
    except Exception:  # noqa: BLE001  no secrets file at all
        return ""


@st.cache_resource
def _daily_counter() -> dict:
    return {}


def parse_pasted(text: str) -> list[dict]:
    turns = []
    for line in text.splitlines():
        m = re.match(r"\s*(agent|bot|assistant|a|caller|user|customer|c)\s*[:\-]\s*(.+)", line, re.I)
        if m:
            role = "assistant" if m.group(1).lower() in ("agent", "bot", "assistant", "a") else "user"
            turns.append({"role": role, "content": m.group(2).strip()})
        elif line.strip() and turns:
            turns[-1]["content"] += " " + line.strip()
    return turns


# Hand-written illustrations (not benchmark data). Expected answers follow rubric v1.
EXAMPLES = {
    "Reworded re-ask (loop)": """Agent: Namaste, main QuickCredit se Rohan bol raha hoon. Aapne personal loan ke liye enquiry ki thi?
Caller: haan, bataiye
Agent: Aapki monthly income kitni hai?
Caller: around 50-55 hazaar
Agent: Kripya apni exact monthly income digits mein bataiye.
Caller: bola na, lagbhag 52 hazaar
Agent: Sorry, mujhe exact amount chahiye. What is your exact monthly income?
Caller: 52000 approx
Agent: Please apni exact monthly income bataiye, jaise 45000.""",
    "Same question, Hindi then English (loop)": """Agent: Namaste ji, SwiftShip Couriers se Anjali. Aapka parcel aaj deliver nahi ho paya. Aapka pincode kya hai?
Caller: Indiranagar, 100 feet road ke paas
Agent: Can you please tell me your pincode?
Caller: maine bataya na, Indiranagar
Agent: Aapke area ka pincode bata dijiye please.
Caller: yaar pata nahi abhi
Agent: Sir, I need your six digit pincode to reschedule.""",
    "Caller keeps saying 'kya?' (not a loop)": """Agent: Vanakkam, Navi Bank la irundhu Meera pesuren. Unga KYC update pending la irukku.
Caller: enna? kekkala
Agent: Unga KYC update pending la irukku, sir.
Caller: kya? awaaz cut ho rahi hai
Agent: Sir, your KYC update is pending. App la illa branch la panna mudiyum.
Caller: haan ok, app la pannren
Agent: Super, indha week kulla mudichidunga. Thank you!""",
    "Healthy call, details read back (not a loop)": """Agent: Hello, Sunrise Clinic se Priya. Aapka annual check-up due hai, do minute baat ho sakti hai?
Caller: haan boliye
Agent: Is hafte ya agle hafte kaunsa din theek rahega?
Caller: Saturday
Agent: Saturday ko subah 9 se 12 ya shaam 5 se 8, kya prefer karenge?
Caller: subah 10 baje
Agent: Theek hai, confirm kar deti hoon: Saturday, subah 10 baje, Sunrise Clinic. Dhanyavaad!""",
}
EXAMPLE = EXAMPLES["Reworded re-ask (loop)"]

with tab_try:
    from bench.judges.heuristic import HeuristicJudge

    key, base = _secret("LLM_API_KEY"), _secret("LLM_BASE_URL")
    S = D["summary"]
    best = None
    if S is not None and len(S):
        o = S[(S.language == "all") & S.judge.str.startswith("llm:")].sort_values("kappa", ascending=False)
        best = o.judge.iloc[0] if len(o) else None
    benchmarked = best is not None
    if not best and _secret("TRY_MODEL"):
        best = "llm:" + _secret("TRY_MODEL")  # configured, not yet benchmarked; labelled as such
    embed_model = _secret("EMBED_MODEL")
    can_llm = bool(key and base and best)
    can_embed = bool(key and base and embed_model)
    if can_llm:
        how = (f"It is judged by **{html.escape(pretty_judge(best))}**"
               + (", the best LLM judge on this benchmark," if benchmarked else " (set in this deployment's settings; "
                  "not yet benchmarked),")
               + (" the cross-lingual embedding judge," if can_embed else "") + " and the free heuristic baseline.")
    elif best:
        how = "No API key is configured for this deployment, so only the free heuristic baseline runs."
    else:
        how = "Until results are published, only the free heuristic baseline runs."
    st.markdown("Paste a transcript with one turn per line, each starting with `Agent:` or `Caller:`. " + how)
    st.warning("Don't paste real customer calls or personal details. With a key configured, the text goes to a "
               "third-party LLM provider.", icon=":material/privacy_tip:")
    pick = st.selectbox("Start from an example", list(EXAMPLES), help="Hand-written illustrations, not benchmark data.")
    text = st.text_area("Transcript", value=EXAMPLES[pick], height=260, max_chars=MAX_CHARS, key=f"t_{pick}")
    today = dt.date.today().isoformat()
    day = _daily_counter()

    def _consume() -> None:  # runs before the rerun, so counts shown below are already current
        st.session_state["runs"] = st.session_state.get("runs", 0) + 1
        day[today] = day.get(today, 0) + 1
        st.session_state["judge_now"] = True

    used = st.session_state.get("runs", 0)
    go_now = st.session_state.pop("judge_now", False)
    reasons = []
    if used >= MAX_PER_SESSION:
        reasons.append(f"you've used all {MAX_PER_SESSION} runs for this session")
    if day.get(today, 0) >= MAX_PER_DAY:
        reasons.append(f"the demo hit its limit of {MAX_PER_DAY} runs today")
    c1, c2 = st.columns([1, 3])
    c1.button("Judge this call", type="primary", disabled=bool(reasons), use_container_width=True, on_click=_consume)
    c2.markdown(f'<p class="meta num" style="padding-top:0.5rem">{MAX_PER_SESSION - used} of {MAX_PER_SESSION} runs '
                f"left this session · limit {MAX_CHARS:,} characters"
                + ("" if can_llm else " · LLM judge off: no API key configured") + "</p>", unsafe_allow_html=True)
    if reasons and not go_now:
        st.info("Judging is paused: " + " and ".join(reasons) + ". Clone the repo to run it locally without limits.")
    if go_now:
        turns = parse_pasted(text)
        if not any(t["role"] == "assistant" for t in turns):
            st.error("I couldn't find any `Agent:` lines. Start each turn with `Agent:` or `Caller:`.")
        else:
            n_cols = 1 + can_llm + can_embed
            cols = st.columns(n_cols)

            def show(col, title, v, note):
                with col:
                    st.markdown(f"**{html.escape(title)}**")
                    label = "Couldn't judge" if v.loop is None else "Loop" if v.loop else "No loop"
                    st.markdown(f'<div class="verdict">{label}</div>', unsafe_allow_html=True)
                    st.caption("Failed or unparseable; the benchmark counts these as failures, never as 'no loop'."
                               if v.loop is None else note(v))

            if can_llm or can_embed:
                from bench.judges.embedding import EmbeddingRepeatJudge
                from bench.judges.llm import LLMJudge
                from bench.llm import LLM

                async def _run():
                    llm = LLM(base, key, None, timeout=30, max_retries=1)
                    try:
                        jobs = []
                        if can_llm:
                            jobs.append(LLMJudge(llm, best.split(":", 1)[1]).judge(turns))
                        if can_embed:
                            jobs.append(EmbeddingRepeatJudge(llm, embed_model).judge(turns))
                        return await asyncio.gather(*jobs)
                    finally:
                        await llm.aclose()

                with st.spinner("Asking the judges…"):
                    out = asyncio.run(_run())
                k = 0
                if can_llm:
                    show(cols[k], pretty_judge(best), out[k], lambda v: f"{v.latency_ms:,.0f} ms")
                    k += 1
                if can_embed:
                    show(cols[k], pretty_judge("embed:" + embed_model), out[k],
                         lambda v: f"repeat score {v.confidence:.2f} (untuned cut-off 0.75) · {v.latency_ms:,.0f} ms")
            hv = asyncio.run(HeuristicJudge().judge(turns))
            from bench.judges.heuristic import loop_score
            hv.confidence = loop_score(turns)
            show(cols[-1], "Heuristic baseline (3-gram)", hv,
                 lambda v: f"repeat score {v.confidence:.2f} (default cut-off 0.80; the benchmark tunes it by 5-fold CV)")
