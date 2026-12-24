"""Command line entry point.

    python -m agent.cli index                 # read the repos, save data/chunks.json
    python -m agent.cli search "question"     # show the best-matching chunks
    python -m agent.cli ask "question"        # answer with Claude, citing files and lines
    python -m agent.cli agent "question"      # let Claude search and read the code with tools
"""

import argparse
import json
import os
import sys
from pathlib import Path

from .chunking import chunk_repos

ROOT = Path(__file__).resolve().parent.parent          # emenu-code-agent/
REPO_NAMES = ("emenu-backend", "emenu-admin", "emenu-app", "emenu-web")
REPOS = [ROOT.parent / name for name in REPO_NAMES]
CHUNKS_FILE = ROOT / "data" / "chunks.json"


def cmd_index(_args):
    missing = [r.name for r in REPOS if not r.is_dir()]
    for name in missing:
        # A renamed or missing repo would otherwise drop out of the index without a word
        print(f"Warning: repo folder not found, skipped: {ROOT.parent / name}", file=sys.stderr)
    chunks = chunk_repos([r for r in REPOS if r.is_dir()])
    CHUNKS_FILE.parent.mkdir(exist_ok=True)
    CHUNKS_FILE.write_text(json.dumps([c.to_dict() for c in chunks], indent=1))
    files = {(c.repo, c.path) for c in chunks}
    print(f"Indexed {len(chunks)} chunks from {len(files)} files -> {CHUNKS_FILE.relative_to(ROOT)}")


def load_chunks() -> list[dict]:
    if not CHUNKS_FILE.exists():
        raise SystemExit("No index yet. Run: python -m agent.cli index")
    return json.loads(CHUNKS_FILE.read_text())


def cmd_search(args):
    from .rag import retrieve
    for rank, c in enumerate(retrieve(load_chunks(), args.query, k=args.k), 1):
        print(f"\n#{rank}  {c['id']}")
        preview = c["text"].strip("\n").splitlines()[: args.lines]
        print("\n".join("    " + line for line in preview))


def load_env():
    """Read KEY=value lines from .env (git-ignored) into the environment, without overriding."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def call_api(fn, *args, **kwargs):
    """Call fn, turning API problems into short messages instead of tracebacks."""
    import anthropic

    load_env()
    try:
        return fn(*args, **kwargs)
    except anthropic.AuthenticationError:
        sys.exit("Invalid API key. Put ANTHROPIC_API_KEY=... in .env (see README).")
    except anthropic.RateLimitError:
        sys.exit("Rate limited by the API. Wait a minute and try again.")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the API. Check the network connection.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
    except TypeError as e:
        # SDK 2.x raises TypeError (not an API error) when no credentials are configured.
        if "authentication method" not in str(e):
            raise
        sys.exit("No API key found. Put ANTHROPIC_API_KEY=... in .env (see README).")


def cmd_ask(args):
    from .rag import answer

    result = call_api(answer, args.question, load_chunks(), k=args.k)
    print(result.text)
    if result.sources:
        print("\nSources:")
        for s in result.sources:
            print(f"  [{s.number}] {s.label()}")
    if args.show_context:
        print("\nRetrieved chunks:")
        for chunk_id in result.retrieved:
            print(f"  {chunk_id}")
    print(f"\n{result.input_tokens:,} input + {result.output_tokens:,} output tokens, about US${result.cost_usd:.3f}")


def cmd_agent(args):
    from .agent import run

    marks = {"ok": "✓", "not read": "⚠ lines not read by the agent", "invalid": "✗ no such file or lines"}

    def on_step(step):
        print(f"  {step.label()}  → {step.summary}", flush=True)

    print("Steps:")
    result = call_api(run, args.question, load_chunks(), ROOT.parent,
                      max_tool_calls=args.max_tools, max_cost_usd=args.max_cost, on_step=on_step)
    print(f"\n{result.text}")
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(f"  [{c.number}] {c.label()}  {marks[c.status]}")
    tokens = result.input_tokens + result.cache_write_tokens + result.cache_read_tokens
    print(f"\n{len(result.steps)} tool calls, {result.turns} API calls, {tokens:,} input "
          f"({result.cache_read_tokens:,} from cache) + {result.output_tokens:,} output tokens, "
          f"about US${result.cost_usd:.3f}")


def main():
    parser = argparse.ArgumentParser(prog="agent")
    sub = parser.add_subparsers(required=True)
    sub.add_parser("index", help="chunk the eMenu repos").set_defaults(func=cmd_index)
    s = sub.add_parser("search", help="keyword search over the chunks")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5, help="number of results")
    s.add_argument("--lines", type=int, default=8, help="preview lines per result")
    s.set_defaults(func=cmd_search)
    a = sub.add_parser("ask", help="answer a question with Claude, citing the code")
    a.add_argument("question")
    a.add_argument("-k", type=int, default=5, help="top chunks to retrieve (each also brings the next chunk of its file)")
    a.add_argument("--show-context", action="store_true", help="also list the chunks that were sent")
    a.set_defaults(func=cmd_ask)
    g = sub.add_parser("agent", help="answer with Claude calling search/read/grep tools in a loop")
    g.add_argument("question")
    g.add_argument("--max-tools", type=int, default=12, help="most tool calls per question")
    g.add_argument("--max-cost", type=float, default=0.50, help="stop calling tools after this many US$")
    g.set_defaults(func=cmd_agent)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
