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
    return bool(config.LLM_API_KEY) and config.LLM_ENABLED


def _semaphore():
    global _sem, _sem_loop
    loop = asyncio.get_running_loop()
    if _sem is None or _sem_loop is not loop:
        _sem, _sem_loop = asyncio.Semaphore(config.LLM_CONCURRENCY), loop
    return _sem


def _headers():
    return {"Authorization": f"Bearer {config.LLM_API_KEY}", "Content-Type": "application/json"}


async def embed(text_: str, model: str, dimensions: int, timeout: float):
    """Embedding vector for one query string, or None on any failure."""
    if not (available() and config.EMBED_ENABLED and model):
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


async def chat_json(system: str, user: str, deadline: float):
    """One chat completion parsed as a JSON object, or None. Tries the main model, then fallbacks, within the deadline
    (a monotonic timestamp)."""
    if not available():
        return None
    try:
        await asyncio.wait_for(_semaphore().acquire(), timeout=1.5)
    except Exception:
        return None
    try:
        for model in [config.LLM_MODEL] + config.LLM_FALLBACK_MODELS:
            remaining = deadline - time.monotonic()
            if remaining < 0.8:
                return None
            timeout = min(config.LLM_TIMEOUT, remaining)
            body = {
                "model": model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0,
                "max_tokens": config.LLM_MAX_TOKENS,
            }
            if config.LLM_JSON_MODE:
                body["response_format"] = {"type": "json_object"}
            body.update(config.LLM_EXTRA_BODY)
            try:
                async def _call():
                    async with _client(timeout) as c:
                        return await c.post(f"{config.LLM_BASE_URL}/chat/completions", headers=_headers(), json=body)

                r = await asyncio.wait_for(_call(), timeout=timeout + 0.2)
                if r.status_code == 200:
                    msg = r.json()["choices"][0]["message"]["content"]
                    parsed = parse_json(msg)
                    if parsed is not None:
                        return parsed
                # 4xx/5xx/garbage: try the next model while time remains
            except Exception:
                pass
        return None
    finally:
        _semaphore().release()
