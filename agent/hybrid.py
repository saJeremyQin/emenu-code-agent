"""Step 6: hybrid search, BM25 and embeddings combined with reciprocal rank fusion (RRF).

BM25 is strong on exact names (getTableLimit, WEB_CLIENT_ID_PARAM); embeddings are strong on
meaning ("stop a free restaurant adding tables" finds validateTableCount). Their scores can't
be added directly (BM25 scores are unbounded, cosine similarity is 0 to 1), so RRF uses only
each chunk's rank in each list:

    score(chunk) = sum over lists of 1 / (RRF_K + rank)      rank counted from 1

A chunk ranked high in either list scores well; one ranked well in both scores best.
RRF_K = 60 is the value from the original RRF paper (Cormack et al., 2009): it keeps one
list's #1 from outweighing a chunk that both lists rank a little lower.
"""

from dataclasses import dataclass

from .bm25 import BM25

RRF_K = 60
POOL = 20   # how deep to read each list before fusing


@dataclass
class Hit:
    index: int                  # position in chunks
    score: float                # RRF score
    bm25_rank: int | None       # 1-based rank in each list, None if outside the pool
    vector_rank: int | None

    def note(self) -> str:
        def show(rank):
            return f"#{rank}" if rank else "-"
        return f"bm25 {show(self.bm25_rank)}, vector {show(self.vector_rank)}"


def fuse(rankings: list[list[int]], k: int) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of several best-first lists of chunk positions."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]


class HybridSearch:
    """BM25 over the chunks in memory, plus VectorSearch over Postgres."""

    def __init__(self, chunks: list[dict], vector_search, bm25: BM25 | None = None):
        self.chunks = chunks
        self.vector = vector_search
        self.bm25 = bm25 or BM25([f"{c['path']}\n{c['text']}" for c in chunks])
        self._position = {c["id"]: i for i, c in enumerate(chunks)}

    def search(self, query: str, k: int = 8) -> list[Hit]:
        keyword = [i for i, _score in self.bm25.search(query, k=POOL)]
        # Vectors for chunks not in chunks.json (indexes out of step) are skipped
        meaning = [self._position[cid] for cid, _sim in self.vector.search(query, k=POOL) if cid in self._position]
        bm25_rank = {i: r for r, i in enumerate(keyword, 1)}
        vector_rank = {i: r for r, i in enumerate(meaning, 1)}
        return [Hit(i, score, bm25_rank.get(i), vector_rank.get(i)) for i, score in fuse([keyword, meaning], k)]
