"""BM25 keyword search, the ranking classic search engines use. Plain Python, no packages.

score(doc, query) = sum over query terms t of
    idf(t) * tf(t, doc) * (k1 + 1) / (tf(t, doc) + k1 * (1 - b + b * len(doc) / avg_len))

- idf: rare terms ("post_confirmation") count more than common ones ("const").
- tf with saturation (k1): a term found 10 times is not 10x better than once.
- length normalisation (b): long chunks don't win just by containing more words.
"""

import math
import re
from collections import Counter

# Words too common in code and English to help ranking.
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "for", "on", "with", "as", "by", "be",
    "this", "that", "how", "what", "where", "which", "does", "do", "are", "from", "at", "we", "our",
    "const", "let", "var", "return", "function", "import", "export", "default", "if", "else", "true",
    "false", "null", "await", "async", "new",
}


def tokenize(text: str) -> list[str]:
    """Split code-aware: 'postConfirmation' and 'post_confirmation' both give post + confirmation.
    The whole identifier is kept too, so an exact name still matches strongly."""
    tokens = []
    for word in re.findall(r"[A-Za-z0-9_]+", text):
        parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", word.replace("_", " "))
        lowered = [p.lower() for p in parts]
        tokens.extend(lowered)
        if len(lowered) > 1:
            tokens.append(word.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tfs = [Counter(tokenize(d)) for d in docs]
        self.doc_lens = [sum(tf.values()) for tf in self.doc_tfs]
        self.avg_len = sum(self.doc_lens) / max(len(docs), 1)
        df = Counter(term for tf in self.doc_tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """Return the top k (doc index, score) pairs."""
        terms = tokenize(query)
        scores = []
        for i, tf in enumerate(self.doc_tfs):
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avg_len)
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((i, s))
        return sorted(scores, key=lambda x: x[1], reverse=True)[:k]
