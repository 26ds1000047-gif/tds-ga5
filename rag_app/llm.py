"""The only module that talks to a model: one embeddings call and one chat call per request, both time-boxed."""
import asyncio
import json
import re
import time

import httpx

from . import config

TRANSPORT = None  # tests inject an httpx.MockTransport here
_sem = None
_sem_loop = None


def _client(timeout: float) -> httpx.AsyncClient:
    kw = {"timeout": timeout}
    if TRANSPORT is not None:
        kw["transport"] = TRANSPORT
    return httpx.AsyncClient(**kw)


def available() -> bool:
    """A chat model can be reached (primary or secondary provider)."""
    return (bool(config.LLM_API_KEY) or bool(config.LLM2_API_KEY and config.LLM2_MODEL and config.LLM2_BASE_URL)) and config.LLM_ENABLED


def embed_available() -> bool:
    return bool(config.LLM_API_KEY) and config.LLM_ENABLED and config.EMBED_ENABLED


def _semaphore():
    global _sem, _sem_loop
    loop = asyncio.get_running_loop()
    if _sem is None or _sem_loop is not loop:
        _sem, _sem_loop = asyncio.Semaphore(config.LLM_CONCURRENCY), loop
    return _sem


def _headers(key: str = ""):
    return {"Authorization": f"Bearer {key or config.LLM_API_KEY}", "Content-Type": "application/json"}


async def embed(text_: str, model: str, dimensions: int, timeout: float):
    """Embedding vector for one query string, or None on any failure."""
    if not (embed_available() and model):
        return None
    body = {"model": model, "input": text_}
    if dimensions:
        body["dimensions"] = dimensions
    try:
        async def _call():
            async with _client(timeout) as c:
                return await c.post(f"{config.LLM_BASE_URL}/embeddings", headers=_headers(), json=body)

        r = await asyncio.wait_for(_call(), timeout=timeout + 0.2)  # hard wall-clock cap, whatever the transport does
        if r.status_code != 200:
            return None
        vec = r.json()["data"][0]["embedding"]
        return vec if isinstance(vec, list) and vec else None
    except Exception:
        return None


_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_json(content: str):
    if not isinstance(content, str):
        return None
    s = content.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    for cand in (s, (_JSON_BLOCK.search(s) or [None])[0] if _JSON_BLOCK.search(s) else None):
        if not cand:
            continue
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except Exception:
            continue
    return None


async def _attempt(prov: tuple, system: str, user: str, timeout: float):
    """One chat completion with one (base_url, key, model, extra_body) provider entry; parsed JSON object or None."""
    base, key, model, extra = prov
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": config.LLM_MAX_TOKENS,
    }
    if config.LLM_JSON_MODE:
        body["response_format"] = {"type": "json_object"}
    body.update(extra)
    try:
        async def _call():
            async with _client(timeout) as c:
                return await c.post(f"{base}/chat/completions", headers=_headers(key), json=body)

        r = await asyncio.wait_for(_call(), timeout=timeout + 0.2)  # hard wall-clock cap
        if r.status_code == 200:
            return parse_json(r.json()["choices"][0]["message"]["content"])
        print(f"LLM_FAIL {model} status={r.status_code}", flush=True)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"LLM_FAIL {model} {type(e).__name__}", flush=True)
    return None


async def chat_json(system: str, user: str, deadline: float):
    """One answer parsed as a JSON object, or None. The main model starts first; the next backup model is started
    (a) immediately when the previous attempt FAILED, or (b) after HEDGE_DELAY when it is merely SLOW. The first valid
    result wins and the rest are cancelled. Everything stays inside `deadline` (a monotonic timestamp)."""
    if not available():
        return None
    try:
        await asyncio.wait_for(_semaphore().acquire(), timeout=1.5)
    except Exception:
        return None
    pending, nxt, result = set(), 0, None
    provs = []
    if config.LLM_API_KEY:
        provs = [(config.LLM_BASE_URL, config.LLM_API_KEY, m, config.LLM_EXTRA_BODY) for m in [config.LLM_MODEL] + config.LLM_FALLBACK_MODELS]
    if config.LLM2_API_KEY and config.LLM2_MODEL and config.LLM2_BASE_URL:
        provs.append((config.LLM2_BASE_URL, config.LLM2_API_KEY, config.LLM2_MODEL, config.LLM2_EXTRA_BODY))
    models = provs
    try:
        def launch() -> bool:
            nonlocal nxt
            remaining = deadline - time.monotonic()
            if nxt >= len(models) or remaining < 0.8:
                return False
            pending.add(asyncio.ensure_future(_attempt(models[nxt], system, user, min(config.LLM_TIMEOUT, remaining))))
            nxt += 1
            return True

        if not launch():
            return None
        while pending:
            wait = config.HEDGE_DELAY if nxt < len(models) else None
            done, _ = await asyncio.wait(pending, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
            for d in done:
                pending.discard(d)
                if result is None and d.result() is not None:
                    result = d.result()
            if result is not None:
                break
            if not done or not pending:  # hedge timer fired, or every attempt so far failed
                if not launch() and not pending:
                    break
        return result
    finally:
        for t in pending:
            t.cancel()
        _semaphore().release()
