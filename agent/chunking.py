"""Split the eMenu repos into chunks that search can return.

Only files tracked by git are read (`git ls-files`), so node_modules, build output,
.env files and other ignored files are never indexed.
"""

import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

# File types worth searching. Lock files and tests are skipped below.
EXTENSIONS = {".js", ".mjs", ".jsx", ".ts", ".tsx", ".tf", ".graphql", ".md", ".yml", ".yaml", ".hcl", ".sh", ".vtl"}
SKIP_NAMES = {"package-lock.json", ".terraform.lock.hcl"}
SKIP_PARTS = {"__tests__", "e2e", "test-results", "playwright-report"}
MAX_FILE_BYTES = 100_000

# Fixed-size chunks with overlap, so a function cut at a boundary still appears whole in one chunk.
# Simple on purpose: smarter (per-function) chunking is a later experiment, measured with evals.
CHUNK_LINES = 60
OVERLAP_LINES = 15


@dataclass
class Chunk:
    id: str        # "eMenu-backend/infra/main/ssm.tf:1-60"
    repo: str
    path: str      # path inside the repo
    start: int     # first line, 1-based
    end: int       # last line, inclusive
    text: str

    def to_dict(self):
        return asdict(self)


def tracked_files(repo_dir: Path) -> list[Path]:
    out = subprocess.run(["git", "-C", str(repo_dir), "ls-files"], capture_output=True, text=True, check=True)
    files = []
    for rel in out.stdout.splitlines():
        p = Path(rel)
        if p.suffix not in EXTENSIONS or p.name in SKIP_NAMES:
            continue
        if SKIP_PARTS & set(p.parts) or ".test." in p.name or ".spec." in p.name:
            continue
        full = repo_dir / p
        if full.is_file() and full.stat().st_size <= MAX_FILE_BYTES:
            files.append(p)
    return files


def chunk_file(repo: str, rel: Path, text: str) -> list[Chunk]:
    lines = text.splitlines()
    chunks = []
    step = CHUNK_LINES - OVERLAP_LINES
    for start in range(0, max(len(lines), 1), step):
        end = min(start + CHUNK_LINES, len(lines))
        # Not stripped: line i of the text must stay line start+i of the file, so a
        # citation's character position can be turned back into a file line number.
        body = "\n".join(lines[start:end])
        if body.strip():
            chunks.append(Chunk(f"{repo}/{rel}:{start + 1}-{end}", repo, str(rel), start + 1, end, body))
        if end >= len(lines):
            break
    return chunks


def chunk_repos(repo_dirs: list[Path]) -> list[Chunk]:
    chunks = []
    for repo_dir in repo_dirs:
        for rel in tracked_files(repo_dir):
            text = (repo_dir / rel).read_text(encoding="utf-8", errors="replace")
            chunks.extend(chunk_file(repo_dir.name, rel, text))
    return chunks
