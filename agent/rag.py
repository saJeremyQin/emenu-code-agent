"""Step 2: answer a question from the retrieved code, with citations (RAG).

1. Retrieve: BM25 finds the top-k chunks for the question (step 1).
2. Generate: each chunk is sent to Claude as a plain-text document with citations
   enabled, and Claude answers from those documents only.
3. Cite: the API returns, for each claim, the document and the exact characters it
   relied on. Those are turned back into file line numbers, so a citation always
   points at real code; it is never a line number the model typed.
"""

from dataclasses import dataclass, field

import anthropic

from .bm25 import BM25

MODEL = "claude-opus-5-5"
# USD per million tokens for Claude Opus 5.5, used to report the cost of each answer.
PRICE_INPUT_PER_MTOK = 4.00
PRICE_OUTPUT_PER_MTOK = 20.00

SYSTEM = """You answer questions about the eMenu codebase: a restaurant ordering SaaS with an AWS \
serverless backend (AppSync GraphQL, Lambda, Cognito, MongoDB, Terraform), a React admin site and a \
React Native waiter app.

Answer only from the code documents provided. Each document is a slice of one file; its title is \
repo/path:first-last line.

Write like you are explaining to a colleague: plain prose, 3 to 6 sentences, no headings and no \
bullet lists. Start with the direct answer, then add only the details needed to follow it, naming \
the key file or function. Leave out setup and side details the question did not ask about. If \
something essential is not in the documents, say so in one short sentence instead of guessing."""


@dataclass
class Source:
    number: int
    path: str  # repo/path
    first_line: int
    last_line: int

    def label(self) -> str:
        lines = f"{self.first_line}" if self.first_line == self.last_line else f"{self.first_line}-{self.last_line}"
        return f"{self.path}:{lines}"


@dataclass
class Answer:
    text: str  # answer with [n] markers after cited claims
    sources: list[Source] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)  # chunk ids sent to Claude
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_INPUT_PER_MTOK + self.output_tokens * PRICE_OUTPUT_PER_MTOK) / 1_000_000


def retrieve(chunks: list[dict], question: str, k: int, with_next: bool = False) -> list[dict]:
    """Top-k chunks for the question. with_next=True also adds the chunk that follows each hit
    in the same file: a file's top often matches the question (imports, comments) while the
    code that does the work sits just below it."""
    index = BM25([f"{c['path']}\n{c['text']}" for c in chunks])  # path words help too ("cognito.tf")
    picked: list[int] = []
    for i, _score in index.search(question, k=k):
        following = [i + 1] if with_next and i + 1 < len(chunks) else []
        for j in [i, *following]:
            same_file = chunks[j]["repo"] == chunks[i]["repo"] and chunks[j]["path"] == chunks[i]["path"]
            if same_file and j not in picked:
                picked.append(j)
    return [chunks[j] for j in picked]


def _document(chunk: dict) -> dict:
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": chunk["text"]},
        "title": chunk["id"],
        "citations": {"enabled": True},
    }


def _line_at(chunk: dict, char_index: int) -> int:
    """File line number of a character position inside a chunk's text."""
    return chunk["start"] + chunk["text"].count("\n", 0, max(char_index, 0))


def answer(question: str, chunks: list[dict], k: int = 5, client: anthropic.Anthropic | None = None) -> Answer:
    context = retrieve(chunks, question, k, with_next=True)  # up to 2k chunks
    result = Answer(text="", retrieved=[c["id"] for c in context])
    if not context:
        result.text = "No code matched the question, so there is nothing to answer from."
        return result

    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        output_config={"effort": "medium"},
        # If the model declines on a safety policy, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{
            "role": "user",
            "content": [*(_document(c) for c in context), {"type": "text", "text": question}],
        }],
    )
    result.input_tokens = response.usage.input_tokens
    result.output_tokens = response.usage.output_tokens
    result.stop_reason = response.stop_reason

    if response.stop_reason == "refusal":
        result.text = "The model declined to answer this question."
        return result

    # The answer arrives as several text blocks; cited ones carry the exact spans they used.
    numbers: dict[tuple[str, int, int], int] = {}
    parts = []
    for block in response.content:
        if block.type != "text":
            continue
        # Cited and uncited stretches arrive as separate blocks; keep a space between words.
        if parts and (parts[-1][-1:].isalnum() or parts[-1].endswith("]")) and block.text[:1].isalnum():
            parts.append(" ")
        parts.append(block.text)
        marks = []
        for cite in block.citations or []:
            if cite.type != "char_location":
                continue
            chunk = context[cite.document_index]
            first = _line_at(chunk, cite.start_char_index)
            last = _line_at(chunk, cite.end_char_index - 1)
            key = (f"{chunk['repo']}/{chunk['path']}", first, last)
            if key not in numbers:
                numbers[key] = len(numbers) + 1
                result.sources.append(Source(numbers[key], *key))
            if f"[{numbers[key]}]" not in marks:
                marks.append(f"[{numbers[key]}]")
        if marks:
            parts.append("".join(marks))
    result.text = "".join(parts).strip()
    if response.stop_reason == "max_tokens":
        result.text += "\n\n(The answer was cut off at the length limit.)"
    return result
