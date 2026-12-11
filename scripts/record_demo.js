// Records the 'Try it' tab judging the built-in examples. Run the app first: streamlit run app.py --server.port 8504
// (with LLM_API_KEY, LLM_BASE_URL, TRY_MODEL, EMBED_MODEL in .streamlit/secrets.toml). Videos land in vid/raw/.
const { chromium } = require('playwright');
const examples = ["Reworded re-ask (loop)", "Same question, Hindi then English (loop)",
                  "Caller keeps saying 'kya?' (not a loop)", "Healthy call, details read back (not a loop)"];
(async () => {
  const b = await chromium.launch();
  for (const [i, ex] of examples.entries()) {
    const ctx = await b.newContext({ viewport: { width: 1200, height: 860 }, recordVideo: { dir: 'vid/raw', size: { width: 1200, height: 860 } } });
    const p = await ctx.newPage();
    await p.goto('http://localhost:8504'); await p.waitForSelector('h1'); await p.waitForTimeout(1500);
    await p.getByRole('tab', { name: 'Try it' }).click(); await p.waitForTimeout(1200);
    await p.locator('[data-testid="stSelectbox"]').first().click(); await p.waitForTimeout(600);
    await p.getByRole('option', { name: ex }).click(); await p.waitForTimeout(1800);
    await p.mouse.wheel(0, 380); await p.waitForTimeout(800);
    await p.getByRole('button', { name: 'Judge this call' }).click();
    await p.locator('.verdict').first().waitFor({ timeout: 90000 });
    await p.waitForFunction(() => !document.querySelector('[data-testid="stSpinner"]'), null, { timeout: 90000 });
    await p.mouse.wheel(0, 500); await p.waitForTimeout(3500);
    const verdicts = await p.locator('.verdict').allInnerTexts();
    const heads = await p.locator('.verdict').evaluateAll(els => els.map(e => e.parentElement.closest('[data-testid="stColumn"]')?.innerText.split('\n')[0]));
    console.log(JSON.stringify({ i, ex, verdicts, heads }));
    const v = await p.video().path(); await ctx.close();
    require('fs').renameSync(v, `vid/raw/${i}.webm`);
  }
  await b.close();
})();
