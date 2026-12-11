# Product: stuck-call-bench

Assumptions taken from the build brief (no design interview was run); edit freely.

- **What it is:** an open benchmark measuring how well automated judges detect a voice agent stuck in a loop on
  Hinglish/Tamil calls, and how many human labels are needed to tell judges apart.
- **Who uses the demo:** voice-AI engineers and eval researchers, on a laptop, reading results before deciding
  which judge to trust or how many labels to buy. Some arrive from an outreach note; they give it ~2 minutes.
- **The one thing to take away:** at a few hundred labels the confidence intervals overlap; here is how many labels
  it would take to separate judges.
- **Tone:** a lab notebook, not a product launch. Plain, exact, honest about uncertainty. No hype, no brand marks.
- **Constraints:** Streamlit Community Cloud; must load with no secrets; synthetic data stated plainly; never shows
  numbers that a script in the repo did not produce. Not affiliated with Bolna; no Bolna branding.
- **Surface mode:** Operate/Read. Restrained colour, one sans family, tabular numerals, colour only for data.
