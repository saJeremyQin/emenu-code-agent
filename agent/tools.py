"""Step 3: the read-only tools the agent can call.

Every tool works only on the files in the index (git-tracked, filtered in chunking.py),
so the agent can never read .env, node_modules or anything outside the indexed repos.
Each tool returns plain text, and records which file lines it showed, so a citation can
later be checked against what the agent really saw.

The tools stay correct in a long-running process (the MCP server): a file is re-read when it
changes on disk, the index is reloaded when chunks.json is rebuilt, files deleted since
indexing are reported instead of breaking grep, and grep has a time limit.
"""

import os
import sys
import time
from collections import defaultdict
from pathlib import Path

# The regex package instead of re: same syntax, but a search can be given a timeout, so a
# pattern like (a+)+$ can't hang the process with catastrophic backtracking
import regex

from .bm25 import BM25

READ_MAX_LINES = 200     # longest slice read_file returns in one call
GREP_MAX_MATCHES = 40
GREP_TIME_LIMIT_S = 2.0  # for the whole grep, across all files
GREP_MAX_PATTERN = 500   # characters
SEARCH_RESULTS = 8
# search_code ranking: bm25 = keywords, vector = embeddings, hybrid = both fused by rank.
# Set EMENU_SEARCH_MODE to compare them (step 5 evals); hybrid is the default.
SEARCH_MODES = ("bm25", "vector", "hybrid")
DEFAULT_SEARCH_MODE = "hybrid"
# After the vector search fails (Postgres down, Voyage unreachable), use keywords only for this
# long before trying again, so each search doesn't wait for a connection timeout
VECTOR_RETRY_S = 60
REINDEX_HINT = "Run: python -m agent.cli index"

# Tool definitions sent to Claude. strict=True: the API guarantees the inputs match the schema.
TOOL_SPECS = [
    {
        "name": "search_code",
        "description": (
            "Search the eMenu code by meaning and keywords, in 60-line chunks. Describe what you "
            "want in plain words (\"check that a free restaurant can't add tables\") or include "
            f"names you know. Returns the best {SEARCH_RESULTS} chunks as repo/path:first-last with "
            "their first lines. Use it to find where a topic lives; then read_file the lines that "
            "matter. Previews are not enough to answer from."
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
            "emenu-backend/lambdas/emenu_post_confirmation/index.mjs. "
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


def search_mode_from_env() -> str:
    mode = os.environ.get("EMENU_SEARCH_MODE", DEFAULT_SEARCH_MODE).strip().lower()
    if mode not in SEARCH_MODES:
        print(f"EMENU_SEARCH_MODE={mode!r} is not one of {', '.join(SEARCH_MODES)}; "
              f"using {DEFAULT_SEARCH_MODE}", file=sys.stderr)  # stderr: stdout may carry MCP
        return DEFAULT_SEARCH_MODE
    return mode


def _connect_vector_search():
    from .vectors import VectorSearch

    return VectorSearch()


class CodeTools:
    def __init__(self, chunks: list[dict], repos_dir: Path, chunks_file: Path | None = None,
                 search_mode: str | None = None, vector_factory=None):
        """chunks_file: where chunks came from. If given, the chunks are reloaded whenever the
        file changes (a re-index), so a long-running server needs no restart.
        search_mode: bm25, vector or hybrid (default: EMENU_SEARCH_MODE, else hybrid).
        vector_factory: makes the VectorSearch; tests pass a fake."""
        self.repos_dir = repos_dir                    # folder that holds the indexed repos
        self.search_mode = search_mode or search_mode_from_env()
        self._vector_factory = vector_factory or _connect_vector_search
        self._vector = None                           # VectorSearch, connected on first use
        self._vector_failed_at: float | None = None
        self.fallback_reason: str | None = None       # why the last search used keywords only
        self.chunks_file = chunks_file
        self._chunks_stamp = _stamp(chunks_file) if chunks_file else None
        # file -> ((mtime_ns, size), lines): re-read when the file's stamp changes
        self._lines: dict[str, tuple[tuple[int, int], list[str]]] = {}
        self.seen: dict[str, set[int]] = defaultdict(set)  # file -> line numbers shown to the model
        self._set_chunks(chunks)

    # --- helpers -------------------------------------------------------------

    def _set_chunks(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.files = sorted({f"{c['repo']}/{c['path']}" for c in chunks})
        self._file_set = set(self.files)
        self._index: BM25 | None = None               # rebuilt on the next search

    def refresh(self) -> None:
        """Reload the chunks if chunks.json was rebuilt since they were loaded."""
        if not self.chunks_file:
            return
        stamp = _stamp(self.chunks_file)
        if stamp is None or stamp == self._chunks_stamp:
            return
        import json

        try:
            chunks = json.loads(self.chunks_file.read_text())
        except (OSError, ValueError):
            return  # mid-write or unreadable: keep the current index, try again next call
        self._chunks_stamp = stamp
        self._set_chunks(chunks)

    def lines(self, path: str) -> list[str]:
        """The file's current lines. Raises ToolError if it was deleted since indexing."""
        full = self.repos_dir / path
        stamp = _stamp(full)
        cached = self._lines.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        try:
            if stamp is None:
                raise FileNotFoundError(path)
            text = full.read_text(encoding="utf-8", errors="replace")
        except (FileNotFoundError, NotADirectoryError):
            self._lines.pop(path, None)
            raise ToolError(f"{path} no longer exists; it was deleted or moved since indexing. {REINDEX_HINT}")
        if cached:
            self.seen.pop(path, None)  # lines seen were of the old version
        self._lines[path] = (stamp, text.splitlines())
        return self._lines[path][1]

    def resolve(self, path: str) -> str:
        """Accept repo/path exactly, or a unique path suffix like 'emenu_post_confirmation/index.mjs'."""
        path = path.strip().removeprefix("./")
        if path in self._file_set:
            return path
        matches = [f for f in self.files if f.endswith("/" + path)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ToolError(f"'{path}' matches several files: " + ", ".join(matches[:10]))
        raise ToolError(f"No indexed file '{path}'. Use search_code or grep to find the right path. "
                        f"(Files added since the last index appear after a re-index: {REINDEX_HINT})")

    # --- tools ---------------------------------------------------------------

    def _bm25(self) -> BM25:
        if self._index is None:
            self._index = BM25([f"{c['path']}\n{c['text']}" for c in self.chunks])
        return self._index

    def _vector_search(self):
        """The VectorSearch, or None while it's unavailable (retried every VECTOR_RETRY_S)."""
        from .vectors import VectorStoreError

        if self._vector is not None:
            return self._vector
        if self._vector_failed_at and time.monotonic() - self._vector_failed_at < VECTOR_RETRY_S:
            return None
        try:
            self._vector = self._vector_factory()
            self._vector_failed_at = None
        except VectorStoreError as e:
            self._vector_unavailable(e)
        return self._vector

    def _vector_unavailable(self, error: Exception) -> None:
        conn = getattr(self._vector, "conn", None)
        if conn is not None:
            try:
                conn.close()  # a broken connection: reconnect fresh on the next try
            except Exception:
                pass
        self._vector = None
        self._vector_failed_at = time.monotonic()
        self.fallback_reason = str(error).splitlines()[0]

    def ranked(self, query: str, k: int = SEARCH_RESULTS) -> list[int]:
        """Chunk positions for the query, best first, in the configured mode. Falls back to BM25
        (and sets fallback_reason) if the vector search can't be used."""
        from .hybrid import HybridSearch
        from .vectors import VectorStoreError

        self.fallback_reason = None
        if self.search_mode != "bm25":
            vector = self._vector_search()
            if vector is not None:
                try:
                    if self.search_mode == "hybrid":
                        return [h.index for h in HybridSearch(self.chunks, vector, self._bm25()).search(query, k)]
                    position = {c["id"]: i for i, c in enumerate(self.chunks)}
                    return [position[cid] for cid, _ in vector.search(query, k) if cid in position]
                except VectorStoreError as e:
                    self._vector_unavailable(e)
        return [i for i, _score in self._bm25().search(query, k=k)]

    def search_code(self, query: str) -> str:
        hits = self.ranked(query)
        out = []
        if self.fallback_reason:
            out.append(f"(Keyword search only; search by meaning is unavailable: {self.fallback_reason})")
        if not hits:
            out.append("No chunks matched. Try other words, or grep for an exact name.")
        for rank, i in enumerate(hits, 1):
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
        if len(pattern) > GREP_MAX_PATTERN:
            raise ToolError(f"Pattern is longer than {GREP_MAX_PATTERN} characters; use a shorter one.")
        try:
            compiled = regex.compile(pattern)
        except regex.error as e:
            raise ToolError(f"Invalid regular expression: {e}")
        deadline = time.monotonic() + GREP_TIME_LIMIT_S
        matches, missing = [], []
        for path in self.files:
            try:
                lines = self.lines(path)
            except ToolError:
                missing.append(path)  # deleted since indexing: skip it, report it below
                continue
            for n, line in enumerate(lines, 1):
                remaining = deadline - time.monotonic()
                try:
                    if remaining <= 0:
                        raise TimeoutError
                    found = compiled.search(line, timeout=remaining)
                except TimeoutError:
                    raise ToolError(
                        f"grep stopped after {GREP_TIME_LIMIT_S:g} s. The pattern is too slow, often "
                        "because of nested repeats like (a+)+ that backtrack; use a simpler pattern."
                    ) from None
                if found:
                    matches.append((path, n, line.strip()))
        shown = matches[:GREP_MAX_MATCHES]
        for path, n, _ in shown:
            self.seen[path].add(n)
        out = [f"{path}:{n}: {text[:200]}" for path, n, text in shown] or [f"No matches for {pattern!r}."]
        if len(matches) > len(shown):
            out.append(f"... {len(matches) - len(shown)} more matches not shown; use a narrower pattern.")
        if missing:
            out.append(f"({len(missing)} indexed file(s) no longer exist and were skipped, e.g. {missing[0]}. "
                       f"{REINDEX_HINT})")
        return "\n".join(out)

    def run(self, name: str, args: dict) -> str:
        """Run one tool call. Raises ToolError for problems the model should fix."""
        self.refresh()
        if name == "search_code":
            return self.search_code(args["query"])
        if name == "read_file":
            return self.read_file(args["path"], int(args["start_line"]), int(args["end_line"]))
        if name == "grep":
            return self.grep(args["pattern"])
        raise ToolError(f"Unknown tool {name}")


def _stamp(path: Path) -> tuple[int, int] | None:
    """(modification time, size) of a file, or None if it doesn't exist."""
    try:
        st = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return (st.st_mtime_ns, st.st_size)
