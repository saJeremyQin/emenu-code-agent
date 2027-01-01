"""Step 6: embedding search with Voyage AI and Postgres + pgvector.

1. Embed: each chunk (its repo/path line, then its code) becomes a vector of 1024 numbers with
   voyage-code-4, as input_type="document". Chunks with similar meaning get nearby vectors.
2. Store: the vectors go into a Postgres table with a vector(1024) column and an HNSW index,
   so the nearest vectors are found without comparing against every row.
3. Search: the question is embedded as input_type="query", and the chunks with the smallest
   cosine distance to it are returned. Voyage vectors have length 1, so cosine distance
   is 1 - dot product.

Re-indexing only pays for chunks whose text changed: each row stores a hash of the model and
the embedded text, and rows whose hash is already in the table reuse its vector.
"""

import hashlib
import os
import sys
from dataclasses import dataclass

import numpy as np

EMBED_MODEL = "voyage-code-4"
DIMENSIONS = 1024                # the model's default output size
# Per request: at most 1,000 texts (Voyage's limit). The token limit for voyage-code-4 isn't
# published; 120K is the limit of voyage-code-3, so stay well under it. Tokens are estimated
# as characters / 3, which overestimates for code, so batches err on the small side.
BATCH_MAX_TEXTS = 128
BATCH_MAX_TOKENS = 80_000

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id           text PRIMARY KEY,          -- repo/path:first-last, as in data/chunks.json
    repo         text NOT NULL,
    path         text NOT NULL,
    start_line   int  NOT NULL,
    end_line     int  NOT NULL,
    content_hash text NOT NULL,             -- sha256 of model + embedded text
    embedding    vector({DIMENSIONS}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
"""


class VectorStoreError(Exception):
    """The database or the embedding API can't be used. The message says what to do."""


@dataclass
class IndexStats:
    chunks: int
    embedded: int      # chunks sent to Voyage this run
    reused: int        # chunks whose vector was already stored
    tokens: int        # Voyage tokens billed this run


def embed_text(chunk: dict) -> str:
    """What gets embedded: the path carries meaning too ("cognito.tf", "useRestaurant.ts")."""
    return f"{chunk['repo']}/{chunk['path']}\n{chunk['text']}"


def content_hash(chunk: dict) -> str:
    return hashlib.sha256(f"{EMBED_MODEL}\n{embed_text(chunk)}".encode()).hexdigest()


def batches(texts: list[str]) -> list[list[int]]:
    """Group text positions into requests that stay under the count and token limits."""
    groups: list[list[int]] = []
    current: list[int] = []
    tokens = 0
    for i, text in enumerate(texts):
        estimate = len(text) // 3 + 1
        if current and (len(current) >= BATCH_MAX_TEXTS or tokens + estimate > BATCH_MAX_TOKENS):
            groups.append(current)
            current, tokens = [], 0
        current.append(i)
        tokens += estimate
    if current:
        groups.append(current)
    return groups


# --- connections ---------------------------------------------------------------


def connect():
    """Connect to the local Postgres from docker-compose.yml, with pgvector types registered."""
    import psycopg
    from pgvector.psycopg import register_vector

    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise VectorStoreError("POSTGRES_PASSWORD is not set. Add it to .env (see .env.example).")
    try:
        conn = psycopg.connect(
            host=os.environ.get("POSTGRES_HOST", "127.0.0.1"),
            port=int(os.environ.get("POSTGRES_PORT", "5432")),
            dbname="emenu_code", user="emenu", password=password, connect_timeout=5,
        )
    except psycopg.OperationalError as e:
        raise VectorStoreError(
            "Can't reach Postgres. Start it with: docker compose up -d\n"
            f"({str(e).strip().splitlines()[0]})"
        ) from e
    # The vector type must exist before register_vector can look it up
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def voyage_client():
    import voyageai

    if not os.environ.get("VOYAGE_API_KEY"):
        raise VectorStoreError("VOYAGE_API_KEY is not set. Add it to .env (see .env.example).")
    # The client retries rate limits and server errors with backoff
    return voyageai.Client(max_retries=4, timeout=60)


def _embed(vo, texts: list[str], input_type: str):
    import voyageai.error as verr

    try:
        return vo.embed(texts, model=EMBED_MODEL, input_type=input_type, truncation=True)
    except verr.AuthenticationError as e:
        raise VectorStoreError("Voyage rejected the API key. Check VOYAGE_API_KEY in .env.") from e
    except verr.RateLimitError as e:
        raise VectorStoreError(
            "Voyage rate limit reached. Wait a minute and run it again; already stored chunks "
            "are kept. (Accounts without a payment method have much lower limits.)"
        ) from e
    except (verr.APIConnectionError, verr.Timeout) as e:
        raise VectorStoreError("Could not reach the Voyage API. Check the network connection.") from e
    except verr.VoyageError as e:
        raise VectorStoreError(f"Voyage API error: {e}") from e


# --- index and search ------------------------------------------------------------


def build_index(chunks: list[dict], conn=None, vo=None, log=None) -> IndexStats:
    """Make the chunks table match chunks exactly, embedding only chunks not stored yet."""
    log = log or (lambda msg: print(msg, file=sys.stderr))
    conn = conn or connect()
    conn.execute(SCHEMA)

    conn.commit()

    stored = dict(conn.execute("SELECT content_hash, embedding FROM chunks").fetchall())
    hashes = [content_hash(c) for c in chunks]
    todo = [i for i, h in enumerate(hashes) if h not in stored]

    tokens = 0
    if todo:
        vo = vo or voyage_client()
        texts = [embed_text(chunks[i]) for i in todo]
        groups = batches(texts)
        for n, group in enumerate(groups, 1):
            result = _embed(vo, [texts[j] for j in group], "document")
            tokens += result.total_tokens
            rows = []
            for j, vector in zip(group, result.embeddings):
                i = todo[j]
                stored[hashes[i]] = np.array(vector, dtype=np.float32)
                rows.append(_row(chunks[i], hashes[i], stored[hashes[i]]))
            # Saved per batch: if a later batch fails, a re-run embeds only what's still missing
            _upsert(conn, rows)
            log(f"  embedded batch {n}/{len(groups)}: {len(group)} chunks, {result.total_tokens:,} tokens")

    # Chunks whose text is unchanged but whose line range moved reuse their stored vector;
    # rows for chunks that no longer exist are removed
    _upsert(conn, [_row(c, h, stored[h]) for c, h in zip(chunks, hashes)])
    conn.execute("DELETE FROM chunks WHERE NOT (id = ANY(%s))", ([c["id"] for c in chunks],))
    conn.commit()
    return IndexStats(chunks=len(chunks), embedded=len(todo), reused=len(chunks) - len(todo), tokens=tokens)


def _row(chunk: dict, digest: str, vector) -> tuple:
    return (chunk["id"], chunk["repo"], chunk["path"], chunk["start"], chunk["end"], digest, vector)


def _upsert(conn, rows: list[tuple]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (id, repo, path, start_line, end_line, content_hash, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET repo = EXCLUDED.repo, path = EXCLUDED.path, "
            "start_line = EXCLUDED.start_line, end_line = EXCLUDED.end_line, "
            "content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding",
            rows,
        )
    conn.commit()


class VectorSearch:
    """Nearest chunks to a question. One connection and client, reused across searches."""

    def __init__(self, conn=None, vo=None):
        self.conn = conn or connect()
        self.vo = vo or voyage_client()
        exists = self.conn.execute("SELECT to_regclass('chunks') IS NOT NULL").fetchone()[0]
        if not exists:
            raise VectorStoreError("No embeddings yet. Run: python -m agent.cli index")
        self.tokens = 0  # Voyage tokens used by queries

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Top k (chunk id, cosine similarity) pairs, most similar first."""
        import psycopg

        result = _embed(self.vo, [query], "query")
        self.tokens += result.total_tokens
        vector = np.array(result.embeddings[0], dtype=np.float32)
        try:
            rows = self.conn.execute(
                "SELECT id, 1 - (embedding <=> %s) AS similarity FROM chunks "
                "ORDER BY embedding <=> %s LIMIT %s",
                (vector, vector, k),
            ).fetchall()
        except psycopg.Error as e:
            # e.g. Postgres restarted under a long-running server: the caller can reconnect
            raise VectorStoreError(f"Postgres query failed ({type(e).__name__}). Is it running? docker compose up -d") from e
        return [(chunk_id, float(similarity)) for chunk_id, similarity in rows]
