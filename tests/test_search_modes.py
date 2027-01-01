"""Tests for search_code's modes (bm25, vector, hybrid) and its fallback to BM25.

A fake vector search stands in for Postgres and Voyage, so no key or database is needed.
"""

import os
import unittest
from pathlib import Path
from unittest import mock

import agent.tools as tools_module
from agent.tools import CodeTools
from agent.vectors import VectorStoreError


def chunk(cid: str, text: str) -> dict:
    repo, rest = cid.split("/", 1)
    path = rest.split(":")[0]
    return {"id": cid, "repo": repo, "path": path, "start": 1, "end": 1, "text": text}


CHUNKS = [
    chunk("demo/orders.js:1-1", "function addOrder(table) { orders.push(table) }"),
    chunk("demo/limits.js:1-1", "if (plan === 'BASIC') throw new Error('limit reached')"),  # no query words
    chunk("demo/email.js:1-1", "await ses.send(new SendEmailCommand(invite))"),
]


class FakeVectorSearch:
    """Ranks limits.js first for any query: a result only search by meaning would find."""

    def __init__(self, fail_search=False):
        self.calls = 0
        self.fail_search = fail_search

    def search(self, query, k=5):
        self.calls += 1
        if self.fail_search:
            raise VectorStoreError("Postgres query failed (OperationalError). Is it running?")
        return [("demo/limits.js:1-1", 0.4), ("demo/gone.js:1-1", 0.3), ("demo/orders.js:1-1", 0.2)][:k]


def make(mode, factory):
    return CodeTools(CHUNKS, repos_dir=Path("."), search_mode=mode, vector_factory=factory)


def ids(tools, query):
    return [tools.chunks[i]["id"] for i in tools.ranked(query)]


class SearchModeTest(unittest.TestCase):
    def test_bm25_mode_never_touches_the_vector_search(self):
        factory = mock.Mock(side_effect=AssertionError("must not connect"))
        tools = make("bm25", factory)
        self.assertEqual(ids(tools, "order table")[:1], ["demo/orders.js:1-1"])
        factory.assert_not_called()

    def test_vector_mode_uses_vector_ranking_and_skips_unknown_ids(self):
        tools = make("vector", FakeVectorSearch)
        self.assertEqual(ids(tools, "order table"), ["demo/limits.js:1-1", "demo/orders.js:1-1"])

    def test_hybrid_mode_brings_in_the_vector_result(self):
        tools = make("hybrid", FakeVectorSearch)
        found = ids(tools, "order table")
        self.assertIn("demo/limits.js:1-1", found[:2])   # only the vector search ranks it
        self.assertIsNone(tools.fallback_reason)
        self.assertNotIn("Keyword search only", tools.search_code("order table"))

    def test_falls_back_to_bm25_when_it_cannot_connect(self):
        factory = mock.Mock(side_effect=VectorStoreError("Can't reach Postgres. Start it with: docker compose up -d"))
        tools = make("hybrid", factory)
        out = tools.search_code("order table")
        self.assertIn("(Keyword search only; search by meaning is unavailable: Can't reach Postgres", out)
        self.assertIn("1. demo/orders.js:1-1", out)

    def test_waits_before_reconnecting(self):
        factory = mock.Mock(side_effect=VectorStoreError("Can't reach Postgres."))
        tools = make("hybrid", factory)
        tools.search_code("a")
        tools.search_code("b")
        self.assertEqual(factory.call_count, 1)            # no second 5 s connect timeout
        with mock.patch.object(tools_module.time, "monotonic", return_value=tools._vector_failed_at + 61):
            factory.side_effect = None
            factory.return_value = FakeVectorSearch()
            tools.search_code("c")
        self.assertEqual(factory.call_count, 2)
        self.assertIsNone(tools.fallback_reason)

    def test_falls_back_when_a_search_fails_mid_session(self):
        tools = make("hybrid", lambda: FakeVectorSearch(fail_search=True))
        out = tools.search_code("order table")
        self.assertIn("Keyword search only", out)
        self.assertIn("Postgres query failed", out)
        self.assertIsNone(tools._vector)                   # dropped; reconnects after the wait

    def test_search_mode_from_env(self):
        with mock.patch.dict(os.environ, {"EMENU_SEARCH_MODE": "Vector"}):
            self.assertEqual(tools_module.search_mode_from_env(), "vector")
        with mock.patch.dict(os.environ, {"EMENU_SEARCH_MODE": "nonsense"}):
            self.assertEqual(tools_module.search_mode_from_env(), "hybrid")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(tools_module.search_mode_from_env(), "hybrid")


if __name__ == "__main__":
    unittest.main()
