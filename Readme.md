# CodeX tutor

FastAPI service that answers students' programming questions for [CodeX](https://github.com/NortonLiaz88/code-x-node-api). The API forwards each chat message to `POST /response` with `{session_id, message, scenario?, subject?}` and gets back `{messages: [{answer, tooltip, topic, scenario, subject, suggested_subject, provider, model}]}`, where `tooltip` holds the quick replies and `provider`/`model` name what answered (the API keeps them for its tutor metrics). A message has at most 4000 characters; a longer one is answered with 422.

`POST /response/stream` takes the same body and answers with server-sent events: `delta` events carry answer text as the model writes it, then one `done` event carries the same reply fields (or an `error` event). The session is saved the same way as `/response`. Sessions are stored in MongoDB (database `codex`, collection `sessions`), whole; the model reads the last 20 messages of the conversation with each question, and the message that began the scenario when it is older.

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

## Requests to leave the role

A plain, direct request to show the tutor's instructions or to drop its rules gets a short fixed answer with no model call (`src/infra/llm/off_role.py`). It catches little on purpose: a message that could be a question about programming, or text between quotes or in a code block, goes to the model. When the model reads the conversation later, a caught message is replaced by a short note.

Each one adds to a count in the collection `off_role_counts`: the day (UTC), the kind (`show_instructions` or `change_role`) and how many. The text, the conversation, the student and the address are not in it. To see the last days, in the folder of the API:

```bash
docker compose exec mongo mongosh codex --quiet --eval 'db.off_role_counts.find().sort({day: -1}).limit(20)'
```

## Model provider

The tutor talks to one model, picked by environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `ollama` for a local model; `groq`, `anthropic` (Claude) or `gemini` for a hosted one |
| `LLM_MODEL` | `qwen2.5:7b` (ollama), `llama-3.3-70b-versatile` (groq), `claude-haiku-5-5` (anthropic), `gemini-3.8-flash` (gemini) | Model name for that provider. When you change the provider, change this too or leave it empty |
| `OLLAMA_URL` | `http://localhost:11434` | Where Ollama listens |
| `API_KEY` | | Groq API key, for `LLM_PROVIDER=groq` |
| `ANTHROPIC_API_KEY` | | Claude API key, for `LLM_PROVIDER=anthropic` |
| `GEMINI_API_KEY` | | Gemini API key, for `LLM_PROVIDER=gemini` |

The tutor needs only the key of the provider it uses. The benchmark uses every key it finds.

The initial project runs on a local model through Ollama. `qwen2.5:7b` at 4-bit uses about 5 GB, so it fits an 8 GB GPU such as a GTX 1070 Ti. Pull it once with `ollama pull qwen2.5:7b`. With Ollama the model is asked for JSON output, which keeps small models on the reply format.

Every provider has the same limits, set in `src/infra/llm/provider.py`: at most 2048 output tokens per answer, 50 seconds per try and 2 tries. That ends before the API stops waiting for the tutor (120 seconds). Ollama gets one try of 100 seconds, because a local model may have to load first.

The providers differ in how they are asked for the reply:

| Provider | JSON (`/response`) | Thinking | Temperature |
| --- | --- | --- | --- |
| `ollama` | JSON mode | depends on the model | 0.2 |
| `groq` | asked for in the prompt only | none in Llama 3.3 | 0.2 |
| `anthropic` | the schema of the reply, as Claude has no plain JSON mode | turned off | not sent: Claude Haiku 5.5 doesn't take one |
| `gemini` | JSON mode | `low`; it is paid as output and counts in the cost | not sent: Gemini Flash dropped it from 3.6 on |

`/response/stream` asks all of them for plain text. These settings fit the default models; another model of the same provider may refuse one of them, so run the benchmark on it before you use it.

## Run

The easiest way is the full stack in `code-x-node-api` (`docker compose up`), which builds this repo and starts Ollama. To run only the tutor:

```bash
cp .env.example .env    # adjust if needed
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Only the CodeX API calls this service, never a browser, so its answers carry no CORS headers. To see the routes at `/docs` on your machine, start it with `TUTOR_DOCS=on`.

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
- **Failures:** parse failures and errors. A reply that was cut, by the output limit for example, is a parse failure with quality 0.
- **Cost per conversation,** for models with prices.

Below the table it prints each model's quality per scenario, so a weak scenario doesn't hide in the average.

Ollama models must already be pulled. Hosted models need their key: `API_KEY` for Groq, `ANTHROPIC_API_KEY` for Claude, `GEMINI_API_KEY` for Gemini. A model without its key, or that can't be reached, is listed as skipped with the reason, and the others still run.

The cost uses the token counts each provider reports. Each question is asked on its own, so a real conversation costs a little more: from the second question on, the model also reads the messages before it.

## Choose the hosted model

What to do once to choose the tutor's model for production.

1. **Get the keys.** One per provider you want to compare; one is enough to start.
   - Groq: https://console.groq.com/keys. First see if the model is still offered: https://console.groq.com/docs/deprecations
   - Claude: https://platform.claude.com/docs/en/manage-claude/api-keys
   - Gemini: https://ai.google.dev/gemini-api/docs/api-key
2. **Set a spending limit at each provider,** before the first question.
   - Groq: https://console.groq.com/docs/spend-limits
   - Claude: https://platform.claude.com/docs/en/manage-claude/workspaces (a workspace for the tutor, with its own limit)
   - Gemini: https://ai.google.dev/gemini-api/docs/billing
3. **Put the keys in `.env`** (`cp .env.example .env` if there is none). Git ignores this file; never paste a key anywhere else.
4. **Fill in the prices.** `cp benchmark/models.example.json benchmark/models.json`, then copy the prices that are `null` from the page in each `price_note`. Remove the models you don't want to compare.
5. **Run it.** With Docker, which reads `.env` by itself:

   ```bash
   docker compose run --rm --build --user root -v "${PWD}/benchmark:/app/benchmark" tutor python -m benchmark.run --limit 5
   docker compose run --rm --user root -v "${PWD}/benchmark:/app/benchmark" tutor python -m benchmark.run --out benchmark/results.json
   ```

   The first line is a quick try with 5 questions; the second asks all 55. `--user root` lets the container write in your `benchmark` folder. Without Docker, in Linux or macOS: `set -a; . ./.env; set +a; python -m benchmark.run --out benchmark/results.json`. To include the local model from inside Docker Desktop, set `OLLAMA_URL=http://host.docker.internal:11434`.
6. **Read the table.** In this order:
   - *Parse fails* and *Errors* should be 0. An error with `429` in `results.json` is the provider's rate limit: wait and run that model alone.
   - *Quality* first, then the line per scenario below the table: `fix_error` and `plan` show if the model gives the solution too early.
   - *Latency p95* is the wait of the slowest answers.
   - *Cost/conversation* times the conversations you expect in a month is the monthly bill.
   - Read some answers in `results.json` before you decide; the score doesn't see tone.
7. **Set production's `.env`** (this repo's `.env` on the server): `LLM_PROVIDER`, `LLM_MODEL` and the key of the one you chose, then start the tutor again. Use a key made only for production.
8. **Write the choice down** with its row of the table, and name the provider in the app's privacy text before students use it.

### Students' questions go to the provider

With a hosted model, what a student writes in the chat, and the last messages of that conversation, are sent to the provider you choose. The privacy text must name it. Read what each one says about keeping API data and training on it, and about the age of the people who use the app:

| Provider | Data and training | What it says |
| --- | --- | --- |
| Groq | https://console.groq.com/docs/your-data | Not read yet |
| Claude | https://privacy.claude.com/en/articles/7996868-is-my-data-used-for-model-training | Not read yet |
| Gemini | https://ai.google.dev/gemini-api/terms | The pricing page (read on 2026-12-31) says content is used to improve Google's products on the free tier and not on the paid one. The terms themselves are not read yet |

For Gemini that means: never use a free key with students' questions.
