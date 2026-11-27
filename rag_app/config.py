"""All settings come from environment variables (Vercel: Project -> Settings -> Environment Variables)."""
import json
import os


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _bool(name: str, default: bool) -> bool:
    v = _env(name)
    return default if not v else v.lower() in ("1", "true", "yes", "on")


# --- Model: any OpenAI-compatible endpoint (default: Google AI Studio) -------
LLM_BASE_URL = _env("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/")
LLM_API_KEY = _env("LLM_API_KEY")
LLM_MODEL = _env("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_FALLBACK_MODELS = [m.strip() for m in _env("LLM_FALLBACK_MODELS", "gemini-3.8-flash").split(",") if m.strip()]
LLM_EXTRA_BODY = json.loads(_env("LLM_EXTRA_BODY", '{"reasoning_effort":"none"}') or "{}")
LLM_JSON_MODE = _bool("LLM_JSON_MODE", True)
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "400"))
LLM_ENABLED = _bool("LLM_ENABLED", True)  # set false to force the deterministic extractive path

# --- Embeddings (query side; passage vectors are precomputed in kb_vectors.py) ---
EMBED_MODEL = _env("EMBED_MODEL")  # empty -> use the model recorded in kb_vectors.py
EMBED_ENABLED = _bool("EMBED_ENABLED", True)

# --- Time budget (the grader allows 8 s per request) -------------------------
DEADLINE_SECONDS = float(_env("DEADLINE_SECONDS", "5.6"))
EMBED_TIMEOUT = float(_env("EMBED_TIMEOUT", "2.0"))
LLM_TIMEOUT = float(_env("LLM_TIMEOUT", "3.0"))
HEDGE_DELAY = float(_env("HEDGE_DELAY", "1.6"))  # start the backup model if the first has not answered by then
LLM_CONCURRENCY = int(_env("LLM_CONCURRENCY", "16"))  # simultaneous model calls per instance

# --- Retrieval / decision knobs (tune against the grader's feedback) ---------
DENSE_LO = float(_env("DENSE_LO", "0.45"))   # cosine at/below this counts as 0 relevance
DENSE_HI = float(_env("DENSE_HI", "0.85"))   # cosine at/above this counts as 1 relevance
ABSTAIN_HARD = float(_env("ABSTAIN_HARD", "0.30"))  # top-passage query coverage below this -> abstain without asking the model
ABSTAIN_SOFT = float(_env("ABSTAIN_SOFT", "0.57"))  # same, when no model is available
MAX_QUESTION_CHARS = int(_env("MAX_QUESTION_CHARS", "2000"))
CACHE_SIZE = int(_env("CACHE_SIZE", "256"))
