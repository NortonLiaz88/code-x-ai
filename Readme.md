# CodeX tutor

FastAPI service that answers students' programming questions for [CodeX](https://github.com/NortonLiaz88/code-x-node-api). The API forwards each chat message to `POST /response` with `{session_id, message}` and gets back `{messages: [{answer, tooltip, topic, provider, model}]}`, where `tooltip` holds the quick replies and `provider`/`model` name what answered (the API keeps them for its tutor metrics).

`POST /response/stream` takes the same body and answers with server-sent events: `delta` events carry answer text as the model writes it, then one `done` event carries `{answer, tooltip, topic, provider, model}` (or an `error` event). The session is saved the same way as `/response`. Sessions are stored in MongoDB (database `codex`, collection `sessions`).

## Model provider

The tutor talks to one model, picked by environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `ollama` for a local model, `groq` for Groq's hosted API |
| `LLM_MODEL` | `qwen2.5:7b` (ollama), `llama-3.3-70b-versatile` (groq) | Model name for that provider |
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama listens |
| `API_KEY` | | Groq API key, only for `LLM_PROVIDER=groq` |

The initial project runs on a local model through Ollama. `qwen2.5:7b` at 4-bit uses about 5 GB, so it fits an 8 GB GPU such as a GTX 1070 Ti. Pull it once with `ollama pull qwen2.5:7b`. With Ollama the model is asked for JSON output, which keeps small models on the reply format.

## Run

The easiest way is the full stack in `code-x-node-api` (`docker compose up`), which builds this repo and starts Ollama. To run only the tutor:

```bash
cp .env.example .env    # adjust if needed
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Checks

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```
