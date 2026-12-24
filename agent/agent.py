"""Step 3: an agent that decides for itself what code to look at.

The loop (written by hand on the Messages API, no framework):

    question ─▶ Claude ─▶ wants a tool? ─ yes ─▶ run it here, send the result back ─┐
                  ▲                       no ─▶ final answer                        │
                  └─────────────────────────────────────────────────────────────────┘

Limits keep it safe and cheap: at most `max_tool_calls` tool calls and `max_cost_usd` per
question. When a limit is hit, the next tool calls get an error result asking Claude to
answer with what it has, so the conversation is never cut off half-way.

In step 2 the API produced the citations. Here Claude writes them itself as
[repo/path:first-last], so check_citations() verifies each one: the file exists, the lines
exist, and the agent actually saw those lines in a tool result.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from .rag import MODEL, PRICE_INPUT_PER_MTOK, PRICE_OUTPUT_PER_MTOK
from .tools import TOOL_SPECS, CodeTools, ToolError

# Prompt caching: each turn resends the whole conversation, so the repeated part is cached.
PRICE_CACHE_WRITE_PER_MTOK = PRICE_INPUT_PER_MTOK * 1.25
PRICE_CACHE_READ_PER_MTOK = 0.20

SYSTEM = """You answer questions about the eMenu codebase: a restaurant ordering SaaS with an AWS \
serverless backend (AppSync GraphQL, Lambda, Cognito, MongoDB, Terraform) in emenu-backend, a React \
admin site in emenu-admin, a React Native waiter app in emenu-app and a Next.js landing site (with \
its S3 + CloudFront Terraform) in emenu-web.

You have read-only tools to search and read the code. Work like a careful engineer: find where the \
topic lives with search_code or grep, then read_file the code that does the work before you answer. \
Search previews are not enough to answer from. Follow a call into another file when the question \
needs it. Most questions need 2 to 6 tool calls; stop as soon as you can answer.

Write the answer like you are explaining to a colleague, in plain prose with no bullet lists. For a \
simple question, use 3 to 6 sentences. For a flow across several files, write one short paragraph per \
step, in order, each starting with a bold label such as **In the app:**. Start with the direct answer, \
then add only the details needed to follow it. \
After each claim that comes from the code, cite the lines in square brackets, one file per bracket, \
like [emenu-backend/infra/main/ssm.tf:24-33]. Cite only lines you saw in a tool result. If the code \
does not show something, say so in one short sentence instead of guessing."""

CITATION = re.compile(r"\[([^\[\]\s]+/[^\[\]\s]+?):(\d+)(?:-(\d+))?\]")

ICONS = {"search_code": "🔎", "read_file": "📖", "grep": "🔤"}


@dataclass
class Step:
    tool: str
    args: dict
    summary: str          # one line for the trace, e.g. "8 results" or "lines 70-110 of 160"
    is_error: bool = False

    def label(self) -> str:
        args = ", ".join(json.dumps(v) if isinstance(v, str) else str(v) for v in self.args.values())
        return f"{ICONS.get(self.tool, '•')} {self.tool}({args})"


@dataclass
class Citation:
    number: int
    path: str
    first_line: int
    last_line: int
    status: str           # "ok", "not read" (lines never shown to the agent) or "invalid"

    def label(self) -> str:
        lines = f"{self.first_line}" if self.first_line == self.last_line else f"{self.first_line}-{self.last_line}"
        return f"{self.path}:{lines}"


@dataclass
class AgentResult:
    text: str = ""
    citations: list[Citation] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    stop_reason: str | None = None

    @property
    def cost_usd(self) -> float:
        return (self.input_tokens * PRICE_INPUT_PER_MTOK
                + self.output_tokens * PRICE_OUTPUT_PER_MTOK
                + self.cache_write_tokens * PRICE_CACHE_WRITE_PER_MTOK
                + self.cache_read_tokens * PRICE_CACHE_READ_PER_MTOK) / 1_000_000

    def add_usage(self, usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cache_write_tokens += usage.cache_creation_input_tokens or 0
        self.cache_read_tokens += usage.cache_read_input_tokens or 0


def _summary(tool: str, output: str) -> str:
    if tool == "read_file":
        return output.splitlines()[0].split(" ", 1)[-1]          # "lines 70-110 of 160"
    if tool == "search_code":
        return f"{sum(1 for l in output.splitlines() if l[:1].isdigit())} results"
    if output.startswith("No matches"):
        return "no matches"
    return f"{sum(1 for l in output.splitlines() if not l.startswith('...'))} matches"


def check_citations(text: str, tools: CodeTools) -> tuple[str, list[Citation]]:
    """Replace each [repo/path:a-b] with [n] and check it against the files and the lines seen."""
    numbers: dict[tuple[str, int, int], Citation] = {}

    def replace(match: re.Match) -> str:
        path, first = match.group(1), int(match.group(2))
        last = int(match.group(3) or first)
        key = (path, first, last)
        if key not in numbers:
            try:
                real = tools.resolve(path)
                total = len(tools.lines(real))
                if not (1 <= first <= last <= total):
                    status = "invalid"
                elif set(range(first, last + 1)) <= tools.seen[real]:
                    status = "ok"
                else:
                    status = "not read"
                path = real
            except ToolError:
                status = "invalid"
            numbers[key] = Citation(len(numbers) + 1, path, first, last, status)
        return f"[{numbers[key].number}]"

    new_text = CITATION.sub(replace, text)
    new_text = re.sub(r"\](\s*)\[(\d+)\]", lambda m: f"][{m.group(2)}]", new_text)  # "[1] [2]" -> "[1][2]"
    return new_text, list(numbers.values())


def run(question: str, chunks: list[dict], repos_dir: Path, max_tool_calls: int = 12,
        max_cost_usd: float = 0.50, client: anthropic.Anthropic | None = None,
        on_step=None) -> AgentResult:
    """Answer a question by letting Claude call the tools in a loop.
    on_step(step) is called after each tool call, so the CLI can print a live trace."""
    client = client or anthropic.Anthropic()
    tools = CodeTools(chunks, repos_dir)
    result = AgentResult()
    messages = [{"role": "user", "content": question}]

    for _ in range(max_tool_calls + 3):                       # a few turns more than tool calls
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOL_SPECS,
            messages=messages,
            output_config={"effort": "medium"},
            cache_control={"type": "ephemeral"},             # cache the growing conversation
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        result.turns += 1
        result.add_usage(response.usage)
        result.stop_reason = response.stop_reason
        # Append the whole content (thinking blocks included), never edit earlier turns.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            result.text = "The model declined to answer this question."
            return result
        if response.stop_reason == "pause_turn":
            continue

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            text = ""
            for b in response.content:
                if b.type != "text":
                    continue
                # The answer can arrive as several text blocks; keep a space between words.
                if text[-1:].isalnum() and b.text[:1].isalnum():
                    text += " "
                text += b.text
            text = text.strip()
            if response.stop_reason == "max_tokens":
                text += "\n\n(The answer was cut off at the length limit.)"
            result.text, result.citations = check_citations(text, tools)
            return result

        # Run every requested tool and send all results back in one message.
        tool_results = []
        for block in tool_uses:
            if len(result.steps) >= max_tool_calls or result.cost_usd >= max_cost_usd:
                output, is_error = ("Tool budget used up. Answer now from what you have already read, "
                                    "and say what you could not check."), True
                summary = "skipped: budget used up"
            else:
                try:
                    output, is_error = tools.run(block.name, block.input), False
                    summary = _summary(block.name, output)
                except ToolError as e:
                    output, is_error, summary = str(e), True, f"error: {e}"
                except OSError as e:
                    output, is_error, summary = f"Could not read the file: {e}", True, "error: unreadable"
            step = Step(block.name, dict(block.input), summary, is_error)
            if not summary.startswith("skipped"):
                result.steps.append(step)
            if on_step:
                on_step(step)
            tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                 "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": tool_results})

    result.text = "Stopped: the agent did not finish within the turn limit."
    return result
