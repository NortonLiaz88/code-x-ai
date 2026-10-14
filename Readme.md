# CodeX tutor

FastAPI service that answers students' programming questions for [CodeX](https://github.com/NortonLiaz88/code-x-node-api). The API forwards each chat message to `POST /response` with `{session_id, message, scenario?, subject?}` and gets back `{messages: [{answer, tooltip, topic, scenario, subject, suggested_subject, provider, model}]}`, where `tooltip` holds the quick replies and `provider`/`model` name what answered (the API keeps them for its tutor metrics).

`POST /response/stream` takes the same body and answers with server-sent events: `delta` events carry answer text as the model writes it, then one `done` event carries the same reply fields (or an `error` event). The session is saved the same way as `/response`. Sessions are stored in MongoDB (database `codex`, collection `sessions`).

## Scenarios

The tutor is built around the situations where beginners struggle most, each with its own rules added to the prompt (`src/infra/llm/scenarios.py`):

| `scenario` | The student wants to | The tutor |
| --- | --- | --- |
| `concept` | understand a concept | explains one idea with a short example, then asks a check question |
| `read_code` | understand a piece of code | walks through it in run order with variable values, without rewriting it |
| `fix_error` | fix an error | explains the message, then climbs the hint ladder |
| `plan` | plan the solution of an exercise | splits it into steps, then climbs the hint ladder |
| `practice` | practise | gives a short exercise on the topic and checks the answer |
| `general` | ask anything else about programming | answers briefly |

The app sends `scenario` when the student picks one. Without it, the first message is classified by keywords (no model call). A specific scenario then stays for the conversation, while `general` is re-read from each message. Picking a different scenario restarts the ladder.

The hint ladder has 4 levels and goes up one level for each message the student sends in the scenario: a guiding question, then what is wrong and where, then one corrected line (or a skeleton with gaps), and the full code only at level 4.

The reasoning and the papers behind it are in the proposal doc: https://claude.ai/code/artifact/c65442e9-4bfa-4534-98a8-5e116d587996

## Subject agents

The tutor is split into four agents by subject (`src/infra/llm/subjects.py`). Each one teaches only its own scope and watches for the mistakes beginners typically make there, taken from the computing education research cited in that file. The scenarios above run inside every agent.

| `subject` | Agent | Teaches |
| --- | --- | --- |
| `fundamentals` | Fundamentos | variables, conditionals, loops, functions, strings, lists, dictionaries |
| `data_structures` | Estruturas de dados | stacks, queues, linked lists, trees, heaps, graphs, hash tables |
| `algorithms` | Algoritmos | searching, sorting, divide and conquer, greedy, complexity |
| `recursion_dp` | Recursão e programação dinâmica | recursion, base case, memoization, tabulation, classic DP problems |

The app sends `subject` when the student opens an agent. Without it, the subject is read from keywords once a message names exactly one subject, and then it stays. A question that plainly belongs to another agent gets a one-sentence pointer with no model call, and the reply carries `suggested_subject` so the app can open that agent.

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

## Benchmark

`benchmark/questions.json` holds 55 questions in Portuguese about programming basics, algorithms and data structures. Each one lists the ideas a good answer must contain. Four are generic questions, where the tutor should ask which part to explain first. Eight are help questions asked in a scenario (`fix_error`, `plan`, `read_code`); in Fix an error and Plan a solution, a first answer with more than 2 lines of code counts as an early solution. To compare models on them:

```bash
cp benchmark/models.example.json benchmark/models.json   # list the models, add hosted prices
python -m benchmark.run                                  # --limit 5 for a quick try, --out results.json to keep every answer
```

It asks each question with the production prompt and prints one row per model:
- **Quality, out of 100:** 70% content (share of expected ideas found) and 30% the prompt's rules kept (at most 80 words, at most 8 lines of code, simple Markdown only, quick replies and topic within limits).
- **Speed and length:** median and p95 latency, and median answer length.
- **Failures:** parse failures and errors.
- **Cost per conversation,** for models with prices.

Below the table it prints each model's quality per scenario, so a weak scenario doesn't hide in the average.

Ollama models must already be pulled. Groq models need `API_KEY`. A model that can't be built or reached is listed as skipped.
