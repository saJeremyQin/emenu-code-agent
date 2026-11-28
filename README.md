# eMenu code agent

A Q&A agent over the eMenu codebase (backend, admin site, waiter app): ask a question, get an
answer that cites the files and lines it came from, and measure answer quality with evals.

## Steps

| Step | What | Status |
|---|---|---|
| 1 | Chunk the repos, keyword search (BM25, plain Python) | done |
| 2 | RAG: send the top chunks + question to Claude, answer with file and line citations | done |
| 3 | Agent: the LLM calls tools (`search_code`, `read_file`, `grep`) in a loop | |
| 4 | Evals: 20-30 questions with expected facts and sources; score retrieval, correctness, faithfulness, cost | |
| 5 | Experiments measured by the evals: embeddings vs BM25, chunking, prompts, models (incl. Azure OpenAI) | |

## Run

Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env            # then put your Anthropic API key in .env

.venv/bin/python -m agent.cli index                                   # -> data/chunks.json
.venv/bin/python -m agent.cli search "how does a new user become boss"
.venv/bin/python -m agent.cli ask "how does a new user become boss"
.venv/bin/python -m agent.cli ask "where are Lambda zips stored?" -k 5 --show-context
```

<!-- Example answer: paste a real `ask` output here once you have run it. -->

## How it works

```
question ─▶ BM25 retrieval ─▶ top-k chunks ─▶ Claude (one document per chunk, citations on)
                                                   │
                     answer + cited character spans ◀┘ ─▶ mapped back to file:line
```

- **Chunking** (`agent/chunking.py`): only git-tracked files (no `node_modules`, no `.env`), split
  into 60-line chunks with 15 lines of overlap. Each chunk keeps its repo, path and line range.
- **Retrieval** (`agent/bm25.py`): BM25 ranking with a code-aware tokenizer
  (`postConfirmation` / `post_confirmation` -> `post`, `confirmation`, plus the whole name).
- **Answering** (`agent/rag.py`): each retrieved chunk is sent to Claude (`claude-opus-5-5`) as a
  plain-text document with citations enabled. The system prompt limits the answer to those
  documents, and to say what is missing rather than guess.
- **Citations you can trust**: the API returns the exact characters each claim relied on. The
  code converts those positions back to file line numbers, so every `[n]` points at real code;
  line numbers are never typed by the model.
- **Cost**: each answer prints its input and output tokens and the cost in US$ (Opus 5.5 at
  $4 / $20 per million tokens). A question with 8 chunks costs a few cents.
- **Refusals**: server-side fallbacks are on (`fallbacks="default"`), so if the model declines on a
  safety policy the API retries on another model; a final refusal is reported, not hidden.
