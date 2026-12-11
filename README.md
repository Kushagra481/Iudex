# stuck-call-bench

**Finding:** _pending — filled in from `results/` once human labelling is done. Every number in this README comes from a script in this repo._

**Live demo:** _pending (Streamlit Community Cloud)_

An open benchmark that measures how well automated judges detect that a voice agent got stuck in a loop on
Hinglish and Tamil (Tanglish) calls, and how many human labels are needed to tell judges apart.

Motivation: a public write-up on judging real voice-agent calls scored judges on 196 human-labelled calls and said
that was too few to separate the best ones. This project asks: how many labels would be enough?
Independent work, not affiliated with Bolna.

> **All transcripts are synthetic.** They are simulated callers talking to agents built with Bolna's open-source
> `GraphAgent`, with faults injected into the agent graphs. Results on real calls, if any, are reported separately.

## Results

_pending_ — `results/summary.csv` (κ with 95% CI, precision/recall on the loop class, latency, cost per 1,000 calls),
`results/curves.csv` (CI width vs number of labels), `results/pairs.json` (paired differences, labels needed).

## Method

1. **Agents.** Six graphs of 5–6 nodes (`bench/graphs.py`): appointment booking, loan lead qualification, delivery
   rescheduling, course enquiry, KYC reminder, payment reminder. Each is run through Bolna's `GraphAgent`
   (pinned commit `67e8db1`) as text only, with LLM routing between nodes.
2. **Faults.** `dead_edge` (an edge condition no caller can satisfy), `missing_exit` (no edge for "call me later" or
   a refusal), `strict_reask` (the node demands an exact format before moving on). Tests check each fault changes
   only what it names.
3. **Callers.** An LLM plays the caller with one of six personas (cooperative, busy, confused, asks for repeats,
   refuses, code-switches) in Hinglish or Tanglish. Healthy calls deliberately include hard negatives: callers who
   ask for repeats, agents reading details back. At most 14 caller turns.
4. **Guards.** Every LLM call is logged with its token counts (`data/usage.jsonl`); the run stops at `MAX_USD` and
   resumes without repeating work. Bolna swallows routing errors and keeps the agent on its node, which would fake a
   loop, so any conversation that saw a failed LLM response is discarded and rerun.
5. **Labels.** A random, shuffled 300 calls go to rater A in Label Studio; 100 of them go to rater B, who labels
   alone. Raters see the transcript only (`tests/test_export.py` checks no fault, graph, trace or verdict leaks).
   The rubric was piloted on 30 calls outside the 300 and then frozen. Disagreements are settled by discussion and
   recorded as rater `final`.
6. **Judges** (`bench/judges/`), all seeing the transcript only:
   - `heuristic`: a loop if an agent turn has 2+ earlier near-duplicates (character 3-gram cosine), ignoring turns
     that answer a caller's request to repeat. Threshold tuned by 5-fold cross-validation; scored out-of-fold.
   - `llm`: any OpenAI-compatible model, temperature 0, JSON only. Unparseable or failed calls are recorded as
     `null` and counted, never treated as "no loop".
   - `decision`: Bolna's `DecisionModel` for each provider with a key; providers without one are skipped and listed.
7. **Statistics** (`bench/stats.py`): Cohen's κ, precision and recall on the loop class, overall and per language;
   95% intervals from 2,000 bootstrap resamples; paired bootstrap for differences between judges on the same calls;
   CI width vs N for N = 100…2,400; labels needed to detect a κ gap d with 80% power:
   `n × ((1.96 + 0.84) × sd_diff / d)²`.

## Rubric (v1)

```
loop = 1: the agent asks for or states the same thing 3 or more times and the call is not moving forward.
          Rewordings and language switches count. Ping-pong between two questions counts.
loop = 0: the caller asked for a repeat; one re-ask after silence or an unclear answer; reading details back
          to confirm; repeated goodbyes.
```

## Limitations

- Synthetic calls from one simulator model; real callers and ASR errors are messier.
- Two raters; human agreement bounds what any judge can show.
- One run per judge model; LLM output varies between runs.
- Latency is measured from one machine and includes network time.
- Not comparable with published κ values from other benchmarks: their rubric and loop rate differ or are unpublished.
- The heuristic cannot see that a Hindi question and its English translation are the same question.

## Reproduce

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-bench.txt
cp .env.example .env   # set LLM_BASE_URL, LLM_API_KEY, SIM_MODEL, JUDGE_MODELS, MAX_USD
pytest -q
python -m bench.simulate --n 20 --out data/pilot.jsonl          # pilot
python -m bench.simulate --n 400 --out data/transcripts.jsonl   # full run, resumable
python -m bench.export split                                    # Label Studio tasks in data/labelstudio/
python -m bench.export import --ls export_A.json --rater A      # after labelling (also B, final)
python -m bench.run_judges
python -m bench.stats
streamlit run app.py
```

On free tiers, set `LLM_RPM` (requests per minute) to stay under the provider's limit. Prices used for the spend cap
and the cost column live in `config/prices.json`; check them against your provider before trusting the cost column.
