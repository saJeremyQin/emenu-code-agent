# eMenu code agent

A Q&A agent over the eMenu codebase (backend, admin, waiter app): ask a question, get an
answer that cites the files and lines it came from, and measure answer quality with evals.

## Steps

| Step | What | Status |
|---|---|---|
| 1 | Chunk the repos, keyword search (BM25, plain Python) | done |
| 2 | RAG: send the top chunks + question to an LLM, answer with citations | |
| 3 | Agent: the LLM calls tools (`search_code`, `read_file`, `grep`) in a loop | |
| 4 | Evals: 20-30 questions with expected facts and sources; score retrieval, correctness, faithfulness, cost | |
| 5 | Experiments measured by the evals: embeddings vs BM25, chunking, prompts, models (incl. Azure OpenAI) | |

## Run

Python 3.10+, no packages needed yet.

```bash
python3 -m agent.cli index                                   # -> data/chunks.json
python3 -m agent.cli search "how does a new user become boss"
python3 -m agent.cli search "lambda code bucket" -k 3 --lines 15
```

## How it works (so far)

- **Chunking** (`agent/chunking.py`): only git-tracked files (no `node_modules`, no `.env`), split
  into 60-line chunks with 15 lines of overlap. Each chunk keeps its repo, path and line range,
  so answers can cite `repo/path:start-end`.
- **Search** (`agent/bm25.py`): BM25 ranking with a code-aware tokenizer
  (`postConfirmation` / `post_confirmation` -> `post`, `confirmation`, plus the whole name).
