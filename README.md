# eMenu code agent

A Q&A agent over the eMenu codebase: ask a question, get an answer that cites the files and
lines it came from, and measure answer quality with evals.

## What it searches

The four eMenu repos, which must sit next to this one in the same parent folder:

| Folder | What it is |
|---|---|
| `emenu-backend` | AWS AppSync GraphQL API, Lambda resolvers (Node.js), Cognito, MongoDB models, Terraform |
| `emenu-admin` | React admin site for restaurant owners (menu, tables, waiters, settings) |
| `emenu-app` | React Native waiter app (tables, orders, bills, printing) |
| `emenu-web` | Next.js landing site at emenu.au, with its S3 + CloudFront Terraform |

```
emenu/
├── emenu-backend/
├── emenu-admin/
├── emenu-app/
├── emenu-web/
└── emenu-code-agent/   ← this repo
```

Only git-tracked files are read, so `node_modules`, build output and `.env` files are never
included.

## Steps

| Step | What | Status |
|---|---|---|
| 1 | Chunk the repos, keyword search (BM25, plain Python) | done |
| 2 | RAG: send the top chunks + question to Claude, answer with file and line citations | done |
| 3 | Agent: the LLM calls tools (`search_code`, `read_file`, `grep`) in a loop | done |
| 4 | MCP server: the same tools for Claude Code and any other MCP client | done |
| 5 | Evals: 20-30 questions with expected facts and sources; score retrieval, correctness, faithfulness, cost | |
| 6 | Search by meaning: embeddings (Voyage `voyage-code-4`) in Postgres + pgvector, and hybrid search with BM25 | built; step 5 will measure it |
| 7 | Experiments measured by the evals: BM25 vs vector vs hybrid, chunking, prompts, models (incl. Azure OpenAI) | |

## Run

Python 3.11+ (the MCP SDK needs it), and Docker for the database that search by meaning uses.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env            # then fill in the keys: Anthropic, Voyage, a Postgres password
docker compose up -d            # Postgres + pgvector on 127.0.0.1:5432 (step 6)

.venv/bin/python -m agent.cli index                  # -> data/chunks.json, and embeds the chunks
.venv/bin/python -m agent.cli search "how does a new user become boss"                  # BM25
.venv/bin/python -m agent.cli search "how does a new user become boss" --mode hybrid    # step 6
.venv/bin/python -m agent.cli ask "how does a new user become boss"
.venv/bin/python -m agent.cli ask "where are Lambda zips stored?" -k 5 --show-context
.venv/bin/python -m agent.cli agent "how does a new user become boss?"   # step 3, with a tool trace
```

Without Docker or a Voyage key, `index --no-embed` builds only `data/chunks.json`, and the tools
use keyword search (BM25).

Tests (no API key or database needed; they use a small fake repo and a fake vector search):

```bash
.venv/bin/python -m unittest discover -s tests -v
```

### Example (step 2, `ask`)

```
$ python -m agent.cli ask "how does a new user become boss"

A new user becomes boss by signing up through the admin website. The decision happens in the
Cognito post-confirmation Lambda (lambdas/emenu_post_confirmation/index.mjs). The handler starts
with `let assignedRole = "waiter"`[1]. It then compares the sign-up's client ID with the admin
site's client ID: if `event.callerContext.clientId === targetClientId`[2], it calls
AdminAddUserToGroupCommand with group "boss", and only then sets assignedRole = "boss"[3].

The target client ID is not hardcoded: Terraform writes it to the SSM parameter
/emenu/${var.environment}/web_client_id[4]. ...

Sources:
  [1] emenu-backend/lambdas/emenu_post_confirmation/index.mjs:72-86
  [2] emenu-backend/lambdas/emenu_post_confirmation/index.mjs:90-92
  [3] emenu-backend/lambdas/emenu_post_confirmation/index.mjs:92-105
  [4] emenu-backend/infra/main/ssm.tf:24-33
```

The first version sent the top 8 chunks. It found only the top of `index.mjs` (imports and
setup), because the handler ranked 13th, so Claude could only say the deciding code was missing.
Adding the next chunk of each hit's file brought the handler in at the same cost. Step 5 turns
checks like this into a measured eval.

### Agent example (step 3)

```
$ python -m agent.cli agent "how does a new user become boss?"
Steps:
  📖 read_file("emenu-backend/lambdas/emenu_post_confirmation/index.mjs", 1, 120)  → lines 1-120 of 181
  📖 read_file("emenu-backend/lambdas/emenu_post_confirmation/index.mjs", 120, 181)  → lines 120-181 of 181
  🔤 grep("WEB_CLIENT_ID_PARAM|web_client_id")  → 10 matches
  📖 read_file("emenu-backend/infra/main/ssm.tf", 18, 40)  → lines 18-33 of 33

A new user becomes a boss only by signing up through the admin website's Cognito app client. ...
it calls `AdminAddUserToGroupCommand` to put the user in the Cognito `boss` group and changes the
role to `"boss"` [1]. ... If that lookup fails, the Lambda assigns no role at all [4]. ...

Sources:
  [1] emenu-backend/lambdas/emenu_post_confirmation/index.mjs:79-110  ✓
  [3] emenu-backend/infra/main/ssm.tf:20-33  ✓
  ...

4 tool calls, 4 API calls, 17,112 input (10,862 from cache) + 1,147 output tokens, about US$0.056
```

Unlike step 2, the agent followed the trail by itself: it read the whole handler, then grepped
for the SSM parameter to find where Terraform writes it. It also found the failure path (no
role if the lookup fails), which step 2's fixed chunks did not include.

A harder question crosses two repos, the app and the backend: `agent "what happens when a waiter pays an order, from the
app to MongoDB?"` traces MenuScreen → `usePayOrder` hook → AppSync schema and VTL template →
Lambda handler → `payOrder` resolver → `order.save()`, with 12 citations, in 10-12 tool calls for
about US$0.10. Its first run showed a gap in the index: the AppSync `.vtl` templates were not
indexed, so the agent could not open one and said so instead of guessing. Adding `.vtl` to the
indexed file types fixed it.

### `ask` or `agent`?

| | `ask` (step 2) | `agent` (step 3) |
|---|---|---|
| Best for | questions answered by one or two places in the code | flows that cross files or repos |
| Cost and time | ~US$0.05, one API call | ~US$0.05-0.12, one API call per step |
| Citations | from the API, always exact | written by Claude, then checked (✓ ⚠ ✗) |

## Use the tools from Claude Code (MCP, step 4)

`agent/mcp_server.py` serves the same three tools over the Model Context Protocol, so Claude
Code (or Claude Desktop, Cursor, VS Code) can search the eMenu code with them while you work in
any repo. The client starts the server itself over stdio; register it once:

```bash
A=~/emenu/emenu-code-agent
claude mcp add --scope user emenu-code -e PYTHONPATH=$A -- $A/.venv/bin/python -m agent.mcp_server
claude mcp list                     # emenu-code ... ✓ Connected
```

Then ask Claude Code something like "use emenu-code to find where the waiter app sends an order
to the kitchen". It calls `search_code`, `read_file` and `grep` and cites `repo/path:lines`.
Edited files are read fresh on every call. After adding or deleting files, re-run
`python -m agent.cli index`; the server picks up the new index on its next call, without a
restart. `search_code` searches by meaning and keywords (step 6) while Postgres is running;
if it isn't, the result says so and uses keywords only.

To try the tools by hand, the MCP Inspector opens a small web page for calling them:

```bash
npx @modelcontextprotocol/inspector $A/.venv/bin/python -m agent.mcp_server
```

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
  $4 / $20 per million tokens). An `ask` costs about US$0.05.
- **Refusals**: server-side fallbacks are on (`fallbacks="default"`), so if the model declines on a
  safety policy the API retries on another model; a final refusal is reported, not hidden.

### Step 3: the agent

```
question ─▶ Claude ─▶ tool call? ─ yes ─▶ run it locally, send the result back ─┐
              ▲                    no ─▶ answer ─▶ citation check              │
              └─────────────────────────────────────────────────────────────────┘
```

- **Tools** (`agent/tools.py`): `search_code` (BM25 from step 1, previews only), `read_file`
  (numbered lines, at most 200 per call) and `grep` (regex, exact names). All three are
  read-only and see only the indexed files, so `.env` and anything outside the repos can't be
  read. Tool definitions use `strict: true`, so inputs always match the schema.
- **The loop** (`agent/agent.py`): written by hand on the Messages API, no framework. Each
  turn appends Claude's full reply and the tool results; earlier turns are never edited.
  Several tool calls in one turn are all answered in one message.
- **Limits**: at most 12 tool calls and US$0.50 per question (`--max-tools`, `--max-cost`).
  When a limit is hit, further calls get an error result asking Claude to answer with what it
  has, so it ends with an answer instead of being cut off.
- **Prompt caching**: every turn resends the whole conversation, so the repeated part is
  cached and billed at a fraction of the input price.
- **Citation check**: here Claude writes `[repo/path:a-b]` itself, so each citation is checked:
  the file and lines must exist (else ✗), and the agent must have seen those lines in a tool
  result (else ⚠). Step 5 will count these across the eval questions.

### Step 4: the MCP server

- **Same tools, new caller** (`agent/mcp_server.py`): each MCP tool calls the step 3
  `CodeTools`, with the same descriptions, so the agent loop and MCP clients see one wording and
  one set of rules (read-only, indexed files only, 200 lines per read, 40 grep matches).
- **Who decides**: in step 3 the loop in `agent.py` sends the tools to Claude and runs its calls;
  over MCP the client's own model decides, and the server only answers `tools/list` and
  `tools/call`.
- **Errors the model can fix** (unknown path, bad regex, missing argument) come back as error
  results with the reason, so the model can try again; they never crash the server.
- **Read-only hints**: every tool is marked `readOnlyHint` and `idempotentHint`, so clients can
  allow it without asking each time.
- **stdio**: the server speaks MCP on stdin/stdout and logs to stderr, so nothing may print to
  stdout. Built with the official Python SDK (`mcp` 2.x, `MCPServer`).

### Step 6: search by meaning

```
index:  chunk ─▶ Voyage voyage-code-4 (as a document) ─▶ 1024 numbers ─▶ Postgres (pgvector, HNSW)
search: question ─▶ Voyage (as a query) ─▶ nearest chunks by cosine distance ─┐
        question ─▶ BM25 ───────────────────────────────────────────────────────┴─▶ fuse by rank
```

- **Why**: BM25 only matches words that appear in the code. "How does a new user become boss"
  ranks the handler of `emenu_post_confirmation/index.mjs` 6th with BM25, because the code
  says `assignedRole` and `AdminAddUserToGroupCommand`; search by meaning ranks it 1st.
- **Embeddings** (`agent/vectors.py`): each chunk is embedded as its `repo/path` line plus its
  code, with `voyage-code-4` (trained on code). Voyage vectors have length 1, so cosine
  distance is used. The full index is about 210K tokens and takes about 20 seconds.
- **Storage**: a `chunks` table in Postgres with a `vector(1024)` column and an HNSW index
  (`docker-compose.yml`, bound to 127.0.0.1 only, password from `.env`).
- **Re-indexing pays only for changes**: each row stores a hash of the model and the embedded
  text. Unchanged chunks reuse their vector, even when their line range moved, and each batch
  is saved as it arrives, so an interrupted run continues where it stopped.
- **Hybrid search** (`agent/hybrid.py`): the top 20 of each list are fused with reciprocal rank
  fusion, `1 / (60 + rank)` per list. It uses ranks only, because BM25 scores and cosine
  similarities aren't on the same scale.
- **In the tools**: `search_code` uses hybrid by default; `EMENU_SEARCH_MODE=bm25|vector|hybrid`
  switches it, for comparing them in the evals. If Postgres or Voyage is unavailable, it says so
  in the result, uses BM25, and tries again after a minute.

First comparison, rank of the chunk that answers the question (6 questions, not yet an eval):

| Question | BM25 | Vector | Hybrid |
|---|---|---|---|
| how does a new user become boss | 6 | **1** | **1** |
| stop a free restaurant from adding more tables | 5 | **1** | 3 |
| what happens when the printer can't be reached | **1** | **1** | **1** |
| `getTableLimit` | **1** | **1** | **1** |
| `SendEmailCommand` | **1** | **1** | **1** |
| `WEB_CLIENT_ID_PARAM` | **2** | 3 | **2** |

Hybrid was never worse than the weaker of the two, and vector search did better on exact
names than expected. Step 5 turns this into a measured eval.
