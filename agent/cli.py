"""Command line entry point.

    python -m agent.cli index                 # read the repos, save data/chunks.json
    python -m agent.cli search "question"     # show the best-matching chunks
"""

import argparse
import json
from pathlib import Path

from .bm25 import BM25
from .chunking import chunk_repos

ROOT = Path(__file__).resolve().parent.parent          # emenu-code-agent/
REPOS = [ROOT.parent / name for name in ("eMenu-backend", "eMenu-admin", "eMenuApp")]
CHUNKS_FILE = ROOT / "data" / "chunks.json"


def cmd_index(_args):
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
    chunks = load_chunks()
    index = BM25([f"{c['path']}\n{c['text']}" for c in chunks])   # path words help too ("cognito.tf")
    for rank, (i, score) in enumerate(index.search(args.query, k=args.k), 1):
        c = chunks[i]
        print(f"\n#{rank}  {c['id']}   (score {score:.2f})")
        preview = c["text"].splitlines()[: args.lines]
        print("\n".join("    " + line for line in preview))


def main():
    parser = argparse.ArgumentParser(prog="agent")
    sub = parser.add_subparsers(required=True)
    sub.add_parser("index", help="chunk the eMenu repos").set_defaults(func=cmd_index)
    s = sub.add_parser("search", help="keyword search over the chunks")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5, help="number of results")
    s.add_argument("--lines", type=int, default=8, help="preview lines per result")
    s.set_defaults(func=cmd_search)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
