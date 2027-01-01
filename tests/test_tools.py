"""Tests for the code tools in a long-running process (the MCP server).

    .venv/bin/python -m unittest discover -s tests -v

Each test builds a small fake repo in a temporary folder, so the real repos are never touched.
"""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from agent.chunking import chunk_repos
from agent.tools import GREP_TIME_LIMIT_S, CodeTools, ToolError


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / "demo-repo"
        self.repo.mkdir()
        self.write("src/a.js", "const limit = 8;\nexport function getTableLimit() { return limit; }\n")
        self.write("src/b.js", "// waiter invites\nsendInvite();\n")
        self.chunks_file = self.root / "chunks.json"
        self.reindex()
        self.tools = CodeTools(self.load(), repos_dir=self.root, chunks_file=self.chunks_file)

    def tearDown(self):
        self.tmp.cleanup()

    # --- helpers -------------------------------------------------------------

    def write(self, rel: str, text: str):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def reindex(self):
        """What `python -m agent.cli index --no-embed` does, on the fake repo (files found by
        listing, since the fake repo isn't a git repo)."""
        import agent.chunking as chunking

        original = chunking.tracked_files
        chunking.tracked_files = lambda repo_dir: sorted(
            p.relative_to(repo_dir) for p in repo_dir.rglob("*.js")
        )
        try:
            chunks = [c.to_dict() for c in chunk_repos([self.repo])]
        finally:
            chunking.tracked_files = original
        self.chunks_file.write_text(json.dumps(chunks))
        # Make sure the file's stamp changes even on filesystems with coarse timestamps
        stamp = time.time_ns() + 1_000_000_000
        os.utime(self.chunks_file, ns=(stamp, stamp))

    def load(self):
        return json.loads(self.chunks_file.read_text())

    # --- 1. edited files are read fresh ----------------------------------------

    def test_read_file_sees_edits_without_restart(self):
        self.assertIn("const limit = 8;", self.tools.run("read_file", {"path": "demo-repo/src/a.js", "start_line": 1, "end_line": 5}))
        self.write("src/a.js", "const limit = 12;\nexport function getTableLimit() { return limit; }\n")
        out = self.tools.run("read_file", {"path": "demo-repo/src/a.js", "start_line": 1, "end_line": 5})
        self.assertIn("const limit = 12;", out)
        self.assertNotIn("const limit = 8;", out)

    def test_grep_sees_edits_without_restart(self):
        self.tools.run("grep", {"pattern": "limit = 8"})
        self.write("src/a.js", "const limit = 12;\n")
        self.assertIn("No matches", self.tools.run("grep", {"pattern": "limit = 8"}))
        self.assertIn("limit = 12", self.tools.run("grep", {"pattern": "limit = 12"}))

    def test_edit_forgets_lines_seen_in_the_old_version(self):
        self.tools.run("read_file", {"path": "demo-repo/src/a.js", "start_line": 1, "end_line": 2})
        self.assertEqual(self.tools.seen["demo-repo/src/a.js"], {1, 2})
        self.write("src/a.js", "// rewritten\nconst limit = 12;\n")
        self.tools.lines("demo-repo/src/a.js")
        self.assertEqual(self.tools.seen["demo-repo/src/a.js"], set())

    def test_reindex_is_picked_up_without_restart(self):
        self.write("src/c.js", "export const newFeature = true;\n")
        with self.assertRaises(ToolError):
            self.tools.run("read_file", {"path": "demo-repo/src/c.js", "start_line": 1, "end_line": 1})
        self.reindex()
        self.assertIn("newFeature", self.tools.run("read_file", {"path": "demo-repo/src/c.js", "start_line": 1, "end_line": 1}))
        self.assertIn("src/c.js", self.tools.run("search_code", {"query": "newFeature"}))

    # --- 2. grep can't hang -------------------------------------------------------

    def test_grep_handles_the_reported_pattern_fast(self):
        """(a+)+$ hung the old re-based grep. The regex package optimises it away."""
        self.write("src/slow.js", "a" * 40 + "!\n")
        self.reindex()
        started = time.monotonic()
        self.assertIn("No matches", self.tools.run("grep", {"pattern": "(a+)+$"}))
        self.assertLess(time.monotonic() - started, 1.0)

    def test_grep_stops_a_catastrophic_pattern(self):
        """(a|aa)+$ backtracks even in the regex package: the time limit must stop it."""
        self.write("src/slow.js", "a" * 40 + "!\n")
        self.reindex()
        started = time.monotonic()
        with self.assertRaises(ToolError) as caught:
            self.tools.run("grep", {"pattern": "(a|aa)+$"})
        self.assertLess(time.monotonic() - started, GREP_TIME_LIMIT_S + 1.5)
        self.assertIn("too slow", str(caught.exception))

    def test_grep_rejects_invalid_and_huge_patterns(self):
        with self.assertRaises(ToolError):
            self.tools.run("grep", {"pattern": "(unclosed"})
        with self.assertRaises(ToolError):
            self.tools.run("grep", {"pattern": "x" * 501})

    def test_grep_still_supports_ignore_case(self):
        self.assertIn("getTableLimit", self.tools.run("grep", {"pattern": "(?i)GETTABLELIMIT"}))

    # --- 3. deleted files don't break the tools -----------------------------------

    def test_grep_skips_deleted_files(self):
        (self.repo / "src/b.js").unlink()
        out = self.tools.run("grep", {"pattern": "getTableLimit"})
        self.assertIn("demo-repo/src/a.js:2:", out)
        self.assertIn("1 indexed file(s) no longer exist", out)

    def test_read_file_reports_a_deleted_file(self):
        self.tools.run("read_file", {"path": "demo-repo/src/b.js", "start_line": 1, "end_line": 2})
        (self.repo / "src/b.js").unlink()
        with self.assertRaises(ToolError) as caught:
            self.tools.run("read_file", {"path": "demo-repo/src/b.js", "start_line": 1, "end_line": 2})
        self.assertIn("no longer exists", str(caught.exception))

    def test_tools_without_chunks_file_keep_their_chunks(self):
        """The step 3 agent passes chunks directly; it must not try to reload anything."""
        tools = CodeTools(self.load(), repos_dir=self.root)
        self.write("src/c.js", "x\n")
        self.reindex()
        with self.assertRaises(ToolError):
            tools.run("read_file", {"path": "demo-repo/src/c.js", "start_line": 1, "end_line": 1})


if __name__ == "__main__":
    unittest.main()
