"""Import Bolna for text-only use. Import this before anything from `bolna`."""
import os

_DUMMIES = {
    # GraphAgent builds an Azure client even for text use and raises without an endpoint.
    "AZURE_OPENAI_ENDPOINT": "https://dummy.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "dummy",
    "OPENAI_API_KEY": "dummy",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
}
for _k, _v in _DUMMIES.items():
    os.environ.setdefault(_k, _v)

if os.getenv("BENCH_PROXY_HTTP") == "1":
    # Bolna's SSRF-guarded transport dials IPs directly and ignores HTTPS_PROXY. Behind a proxy that
    # injects the API key (cloud sandboxes) that drops the key. Bolna still validates base_url itself.
    import httpx
    import bolna.llms.http_client_pool as _pool

    _orig = _pool.get_shared_http_client

    def _proxy_aware(base_url=None, http2=True, guarded=False):
        return _orig(base_url=base_url, http2=False, guarded=False)

    _pool.get_shared_http_client = _proxy_aware
    for _mod in ("bolna.llms.openai_llm", "bolna.llms.decision_model"):
        __import__(_mod)
        import sys
        sys.modules[_mod].get_shared_http_client = _proxy_aware
