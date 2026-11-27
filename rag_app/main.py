"""HTTP layer only: CORS, body parsing that never 4xx/5xx's a probe, and the /query route."""
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import answer, config, llm
from .retrieve import get_index

app = FastAPI(title="RAG Colosseum", docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)


class _CORS:
    """Pure-ASGI CORS: `Access-Control-Allow-Origin: *` on EVERY response (also when the caller sends no Origin header,
    which Starlette's CORSMiddleware would skip), and an empty 200 answer to preflight requests."""

    HEADERS = [
        (b"access-control-allow-origin", b"*"),
        (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
        (b"access-control-allow-headers", b"*"),
        (b"access-control-expose-headers", b"*"),
        (b"access-control-max-age", b"86400"),
    ]

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope["method"] == "OPTIONS":
            await send({"type": "http.response.start", "status": 200, "headers": self.HEADERS + [(b"content-length", b"0")]})
            await send({"type": "http.response.body", "body": b""})
            return

        async def _send(msg):
            if msg["type"] == "http.response.start":
                have = {k.lower() for k, _ in msg.get("headers", [])}
                msg = dict(msg, headers=list(msg.get("headers", [])) + [h for h in self.HEADERS if h[0] not in have])
            await send(msg)

        await self.app(scope, receive, _send)


app.add_middleware(_CORS)

SAFE = {"answer": None, "sources": [], "scores": [], "confidence": 0.05}


async def _body(request: Request) -> dict:
    try:
        raw = await request.body()
        data = json.loads(raw.decode("utf-8", "replace")) if raw else {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@app.post("/query")
@app.post("/query/")
async def query(request: Request):
    t0 = time.monotonic()
    data = await _body(request)
    q = data.get("question")
    if q is None:
        q = data.get("query", data.get("q"))
    try:
        res = await answer.run(q, data.get("top_k", 3))
    except Exception:
        res = dict(SAFE)
    try:  # one greppable line per probe: "RAG_Q {...}" in the Vercel logs
        print("RAG_Q " + json.dumps({
            "q": q if isinstance(q, str) else repr(q), "k": data.get("top_k"), "keys": sorted(data.keys()),
            "path": answer.PATH.get(), "ans": res.get("answer"), "src": res.get("sources"), "sc": res.get("scores"),
            "conf": res.get("confidence"), "hits": answer.DEBUG.get(), "ms": int((time.monotonic() - t0) * 1000),
        }, ensure_ascii=False)[:3000], flush=True)
    except Exception:
        pass
    return JSONResponse(res, headers={"Cache-Control": "no-store", "X-RAG-Path": answer.PATH.get()})


@app.get("/")
@app.get("/health")
async def health():
    idx = get_index()
    return {
        "ok": True,
        "passages": idx.n,
        "dense": bool(idx.vectors),
        "embedding_model": idx.model or None,
        "llm": llm.available(),
        "llm_model": config.LLM_MODEL if llm.available() else None,
    }
