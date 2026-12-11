"""OpenAI-compatible chat client with retries, plus token metering for Bolna's own HTTP calls."""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import random
import re
import time
from dataclasses import dataclass

import httpx

from bench.budget import Budget


class Retryable(RuntimeError):
    """Rate limit, timeout or server error that outlasted our retries. The item can be retried later."""


# Set by the simulator / judges so metered calls know what they belong to.
CURRENT_PURPOSE: contextvars.ContextVar[str] = contextvars.ContextVar("purpose", default="")
CURRENT_CONV: contextvars.ContextVar[str] = contextvars.ContextVar("conv", default="")
# A list the current conversation owns; any failed LLM response is appended. Bolna swallows routing errors and
# keeps the agent on its node, which would fake a loop, so a conversation with any entry here is discarded.
CURRENT_ERRORS: contextvars.ContextVar[list | None] = contextvars.ContextVar("errors", default=None)


class RateLimiter:
    """Spaces requests at least 60/rpm seconds apart across every client in the process. rpm<=0 disables."""

    def __init__(self, rpm: float = 0):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            await asyncio.sleep(wait)


_LIMITERS: dict[str, RateLimiter] = {}


def limiter_for(model: str) -> RateLimiter:
    """Free tiers limit requests per minute per model, so each model gets its own limiter (LLM_RPM each)."""
    if model not in _LIMITERS:
        _LIMITERS[model] = RateLimiter(float(os.environ.get("LLM_RPM", "0") or 0))
    return _LIMITERS[model]


_THOUGHT = re.compile(r"<thought>.*?(</thought>|$)", re.S | re.I)


def strip_thoughts(text: str) -> str:
    """Some open models (e.g. Gemma) put visible reasoning in <thought> tags; it is never part of what is said."""
    return _THOUGHT.sub("", text or "").strip()

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class ChatResult:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float


def env_config() -> dict:
    return {
        "base_url": os.environ.get("LLM_BASE_URL", "").rstrip("/") + "/",
        "api_key": os.environ.get("LLM_API_KEY", ""),
        "sim_model": os.environ.get("SIM_MODEL", ""),
    }


class LLM:
    def __init__(self, base_url: str, api_key: str, budget: Budget | None = None, *, timeout: float = 60,
                 max_retries: int = 6, client: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/") + "/"
        self.api_key = api_key
        self.budget = budget
        self.max_retries = max_retries
        self.client = client or httpx.AsyncClient(timeout=timeout)
        self.supports_seed = True  # turned off the first time the endpoint rejects the field
        self.no_json_mode: set[str] = set()  # models that reject response_format

    async def chat(self, model: str, messages: list[dict], *, temperature: float = 0.0, max_tokens: int | None = None,
                   seed: int | None = None, json_mode: bool = False, purpose: str = "", conv_id: str = "") -> ChatResult:
        body: dict = {"model": model, "messages": messages, "temperature": temperature}
        if max_tokens:
            body["max_tokens"] = max_tokens
        if seed is not None and self.supports_seed:
            body["seed"] = seed
        if json_mode and model not in self.no_json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last = ""
        for attempt in range(self.max_retries + 1):
            await limiter_for(model).acquire()
            t0 = time.perf_counter()
            try:
                r = await self.client.post(self.base_url + "chat/completions", json=body, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                latency = (time.perf_counter() - t0) * 1000
                if r.status_code == 200:
                    data = r.json()
                    usage = data.get("usage") or {}
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    res = ChatResult(strip_thoughts(msg.get("content") or ""), usage.get("prompt_tokens"),
                                     usage.get("completion_tokens"), latency)
                    if self.budget:
                        self.budget.record(model=model, input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                                           purpose=purpose or CURRENT_PURPOSE.get(), conv_id=conv_id or CURRENT_CONV.get(),
                                           latency_ms=latency)
                    return res
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code == 400 and "seed" in body and "seed" in r.text:
                    self.supports_seed = False
                    body.pop("seed")
                    continue
                if r.status_code == 400 and "response_format" in body and (
                        "response_format" in r.text or "JSON mode" in r.text or "mime" in r.text.lower()):
                    self.no_json_mode.add(model)
                    body.pop("response_format")
                    continue
                if r.status_code not in RETRY_STATUS:
                    raise RuntimeError(last)
                ra = r.headers.get("retry-after")
                if ra and ra.isdigit():
                    await asyncio.sleep(min(float(ra), 60))
                    continue
            if attempt < self.max_retries:
                await asyncio.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
        raise Retryable(last)

    async def embed(self, model: str, texts: list[str], *, purpose: str = "embed") -> tuple[list, float, int | None]:
        """OpenAI-compatible /embeddings. Returns (vectors, latency_ms, input tokens if reported)."""
        last = ""
        for attempt in range(self.max_retries + 1):
            await limiter_for(model).acquire()
            t0 = time.perf_counter()
            try:
                r = await self.client.post(self.base_url + "embeddings", json={"model": model, "input": texts},
                                           headers={"Authorization": f"Bearer {self.api_key}"})
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = f"{type(e).__name__}: {e}"
            else:
                latency = (time.perf_counter() - t0) * 1000
                if r.status_code == 200:
                    data = r.json()
                    vecs = [d["embedding"] for d in sorted(data["data"], key=lambda d: d.get("index", 0))]
                    tokens = (data.get("usage") or {}).get("prompt_tokens")
                    if self.budget:
                        self.budget.record(model=model, input_tokens=tokens, output_tokens=0, purpose=purpose,
                                           conv_id=CURRENT_CONV.get(), latency_ms=latency)
                    return vecs, latency, tokens
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in RETRY_STATUS:
                    raise RuntimeError(last)
            if attempt < self.max_retries:
                await asyncio.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
        raise Retryable(last)

    async def aclose(self) -> None:
        await self.client.aclose()


# ---- metering Bolna's internal calls -------------------------------------------------------------------------

_PROMPT_RE = re.compile(rb'"prompt_tokens"\s*:\s*(\d+)')
_COMPLETION_RE = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')


def parse_usage(raw: bytes) -> tuple[int | None, int | None]:
    """Last reported prompt/completion token counts in a JSON or SSE body."""
    p, c = _PROMPT_RE.findall(raw), _COMPLETION_RE.findall(raw)
    return (int(p[-1]) if p else None, int(c[-1]) if c else None)


class _TeeStream(httpx.AsyncByteStream):
    def __init__(self, inner, on_done, keep: int = 65536):
        self.inner, self.on_done, self.keep = inner, on_done, keep

    async def __aiter__(self):
        tail = bytearray()
        async for chunk in self.inner:
            tail += chunk
            if len(tail) > self.keep:
                del tail[: len(tail) - self.keep]
            yield chunk
        self.on_done(bytes(tail))

    async def aclose(self):
        await self.inner.aclose()


def metering_hook(budget: Budget):
    async def on_response(response: httpx.Response) -> None:
        req = response.request
        if not req.url.path.endswith("/chat/completions"):
            return
        if response.status_code != 200:
            errs = CURRENT_ERRORS.get()
            if errs is not None:
                errs.append(response.status_code)
            return
        try:
            model = json.loads(req.content or b"{}").get("model", "")
        except ValueError:
            model = ""
        t0 = time.perf_counter()
        purpose, conv = CURRENT_PURPOSE.get() or "bolna", CURRENT_CONV.get()

        def done(raw: bytes) -> None:
            pin, pout = parse_usage(raw)
            budget.record(model=model, input_tokens=pin, output_tokens=pout, purpose=purpose, conv_id=conv,
                          latency_ms=(time.perf_counter() - t0) * 1000)

        response.stream = _TeeStream(response.stream, done)

    return on_response


def install_bolna_meter(budget: Budget) -> None:
    """Every httpx client Bolna creates from now on reports token usage to `budget`."""
    import sys

    import bolna.llms.http_client_pool as pool

    base = pool.get_shared_http_client
    hook = metering_hook(budget)

    async def throttle(request: httpx.Request) -> None:
        if request.url.path.endswith("/chat/completions"):
            try:
                model = json.loads(request.content or b"{}").get("model", "")
            except ValueError:
                model = ""
            await limiter_for(model).acquire()

    def metered(base_url=None, http2=True, guarded=False):
        client = base(base_url=base_url, http2=http2, guarded=guarded)
        if hook not in client.event_hooks["response"]:
            client.event_hooks["response"].append(hook)
            client.event_hooks["request"].append(throttle)
        return client

    pool.get_shared_http_client = metered
    for name in ("bolna.llms.openai_llm", "bolna.llms.decision_model", "bolna.llms.azure_llm"):
        mod = sys.modules.get(name) or __import__(name, fromlist=["_"])
        mod.get_shared_http_client = metered
