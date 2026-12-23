"""Step 3: the read-only tools the agent can call.

Every tool works only on the files in the index (git-tracked, filtered in chunking.py),
so the agent can never read .env, node_modules or anything outside the indexed repos.
Each tool returns plain text, and records which file lines it showed, so a citation can
later be checked against what the agent really saw.
"""

import re
from collections import defaultdict
from pathlib import Path

from .bm25 import BM25

READ_MAX_LINES = 200     # longest slice read_file returns in one call
GREP_MAX_MATCHES = 40
SEARCH_RESULTS = 8

# Tool definitions sent to Claude. strict=True: the API guarantees the inputs match the schema.
TOOL_SPECS = [
    {
        "name": "search_code",
        "description": (
            "Keyword search (BM25) over the eMenu code, in 60-line chunks. Returns the best "
            f"{SEARCH_RESULTS} chunks as repo/path:first-last with their first lines. Use it to find "
            "where a topic lives; then read_file the lines that matter. Previews are not enough to answer from."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "words describing what to find"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "read_file",
        "description": (
            "Read numbered lines of one file. path is repo/path, e.g. "
            "eMenu-backend/lambdas/emenu_post_confirmation/index.mjs. "
            f"At most {READ_MAX_LINES} lines per call; the result says how long the file is."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer", "description": "first line, 1-based"},
                "end_line": {"type": "integer", "description": "last line, inclusive"},
            },
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "grep",
        "description": (
            "Exact search with a Python regular expression across all files. Returns matches as "
            f"repo/path:line: text (at most {GREP_MAX_MATCHES}). Best for exact names such as a function, "
            "variable, GraphQL field or env var, e.g. getTableLimit or WEB_CLIENT_ID_PARAM. "
            "Case-sensitive; start the pattern with (?i) to ignore case."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class ToolError(Exception):
    """A problem the model can fix (bad path, bad regex). Sent back as an error result."""


class CodeTools:
    def __init__(self, chunks: list[dict], repos_dir: Path):
        self.chunks = chunks
        self.repos_dir = repos_dir                    # folder that holds the indexed repos
        self.files = sorted({f"{c['repo']}/{c['path']}" for c in chunks})
        self._file_set = set(self.files)
        self._lines: dict[str, list[str]] = {}
        self._index: BM25 | None = None
        self.seen: dict[str, set[int]] = defaultdict(set)  # file -> line numbers shown to the model

    # --- helpers -------------------------------------------------------------

    def lines(self, path: str) -> list[str]:
        if path not in self._lines:
            text = (self.repos_dir / path).read_text(encoding="utf-8", errors="replace")
            self._lines[path] = text.splitlines()
        return self._lines[path]

    def resolve(self, path: str) -> str:
        """Accept repo/path exactly, or a unique path suffix like 'post_confirmation/index.mjs'."""
        path = path.strip().removeprefix("./")
        if path in self._file_set:
            return path
        matches = [f for f in self.files if f.endswith("/" + path)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ToolError(f"'{path}' matches several files: " + ", ".join(matches[:10]))
        raise ToolError(f"No indexed file '{path}'. Use search_code or grep to find the right path.")

    # --- tools ---------------------------------------------------------------

    def search_code(self, query: str) -> str:
        if self._index is None:
            self._index = BM25([f"{c['path']}\n{c['text']}" for c in self.chunks])
        hits = self._index.search(query, k=SEARCH_RESULTS)
        if not hits:
            return "No chunks matched. Try other words, or grep for an exact name."
        out = []
        for rank, (i, _score) in enumerate(hits, 1):
            chunk = self.chunks[i]
            preview = [l.strip() for l in chunk["text"].splitlines() if l.strip()][:2]
            out.append(f"{rank}. {chunk['id']}\n   " + "\n   ".join(p[:120] for p in preview))
        return "\n".join(out)

    def read_file(self, path: str, start_line: int, end_line: int) -> str:
        path = self.resolve(path)
        lines = self.lines(path)
        total = len(lines)
        if total == 0:
            return f"{path} is empty."
        start = min(max(start_line, 1), total)
        end = min(max(end_line, start), total, start + READ_MAX_LINES - 1)
        self.seen[path].update(range(start, end + 1))
        body = "\n".join(f"{n:>5}| {lines[n - 1]}" for n in range(start, end + 1))
        note = f" (capped at {READ_MAX_LINES} lines)" if end_line > end and end < total else ""
        return f"{path} lines {start}-{end} of {total}{note}\n{body}"

    def grep(self, pattern: str) -> str:
        try:
            regex = re.compile(pattern)
        except re.error as e:
            raise ToolError(f"Invalid regular expression: {e}")
        matches = []
        for path in self.files:
            for n, line in enumerate(self.lines(path), 1):
                if regex.search(line):
                    matches.append((path, n, line.strip()))
        if not matches:
            return f"No matches for {pattern!r}."
        shown = matches[:GREP_MAX_MATCHES]
        for path, n, _ in shown:
            self.seen[path].add(n)
        out = [f"{path}:{n}: {text[:200]}" for path, n, text in shown]
        if len(matches) > len(shown):
            out.append(f"... {len(matches) - len(shown)} more matches not shown; use a narrower pattern.")
        return "\n".join(out)

    def run(self, name: str, args: dict) -> str:
        """Run one tool call. Raises ToolError for problems the model should fix."""
        if name == "search_code":
            return self.search_code(args["query"])
        if name == "read_file":
            return self.read_file(args["path"], int(args["start_line"]), int(args["end_line"]))
        if name == "grep":
            return self.grep(args["pattern"])
        raise ToolError(f"Unknown tool {name}")
