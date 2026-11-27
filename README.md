# RAG Colosseum: `POST /query` on Vercel

FastAPI on Vercel's Python runtime. No database: the knowledge base (50 passages) and its embeddings ship inside the code.

| File | Job | Calls the model? |
|---|---|---|
| `rag_app/main.py` | HTTP: CORS on every response, tolerant body parsing, `/query` | never |
| `rag_app/answer.py` | Pipeline: strip injections -> retrieve -> answer or abstain -> shape response | via `llm.py` |
| `rag_app/retrieve.py` | Hybrid ranking: dense cosine + BM25/coverage/entity boost | never |
| `rag_app/llm.py` | One query-embedding call + one chat call, both hard time-boxed | only here |
| `rag_app/text.py` | Tokenising, abbreviation expansion, prompt-injection stripping | never |
| `rag_app/kb_data.py` / `kb_vectors.py` | The passages / their precomputed embeddings | no |

If the model or embeddings are down, `/query` still answers from lexical retrieval and sentence extraction. It never errors.

## Deploy

1. **Put it on GitHub** (new repo), then Vercel -> Add New -> Project -> import it. Do not change build settings.
2. **Environment variables** (Production): `LLM_API_KEY` = your Google AI Studio key. Optional: `LLM_MODEL`, `LLM_FALLBACK_MODELS`.
3. **Make the embeddings once** (on your own computer, needs internet):
   ```
   export LLM_API_KEY=your_key
   python3 scripts/build_embeddings.py
   ```
   It rewrites `rag_app/kb_vectors.py` and prints calibration numbers. Commit and push.
4. **Check it:**
   ```
   curl -s https://<project>.vercel.app/health
   curl -s https://<project>.vercel.app/query -H 'content-type: application/json' -d '{"question":"What port does PostgreSQL listen on?","top_k":3}'
   python3 scripts/rag_rehearsal.py https://<project>.vercel.app
   ```
   `/health` shows `"dense": true` once the embeddings are deployed and `"llm": true` once the key is set.

Optional second model provider (a separate free quota, used when Gemini returns 429): set `LLM2_BASE_URL`, `LLM2_API_KEY`, `LLM2_MODEL`
(for example Groq: `https://api.groq.com/openai/v1` and a Llama model name from your Groq console).

Submit `https://<project>.vercel.app/query`. Turn off Vercel Deployment Protection (Settings -> Deployment Protection) so the grader is not blocked.

## Local tests (free, no key, no network)

```
pip install -r requirements.txt pytest && python3 test_rag.py
```
