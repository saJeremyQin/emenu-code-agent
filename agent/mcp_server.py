"""MCP server: the agent's code tools, for any MCP client (Claude Code, Claude Desktop, Cursor...).

    python -m agent.mcp_server        # speaks MCP over stdio; a client starts it, you don't

The tools are the same CodeTools the step 3 agent uses (agent/tools.py): search_code, read_file
and grep, read-only and limited to the indexed files. Here the client's model decides when to
call them, instead of the loop in agent.py. Run `python -m agent.cli index` first. Edited files
are read fresh on every call; after adding or deleting files run index again, and the server
picks up the new index on its next call, without a restart.

search_code ranks by meaning and keywords (hybrid, step 6) when Postgres is running and
VOYAGE_API_KEY is set in .env; otherwise it says so in its result and uses keywords (BM25).
Set EMENU_SEARCH_MODE=bm25, vector or hybrid to choose.

stdout carries the MCP messages, so nothing in this process may print to it.
"""

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .cli import CHUNKS_FILE, REPO_NAMES, ROOT, load_chunks, load_env
from .tools import READ_MAX_LINES, TOOL_SPECS, CodeTools, ToolError

INSTRUCTIONS = f"""Read-only search over the eMenu codebase, a restaurant ordering SaaS: \
{", ".join(REPO_NAMES)}. Paths are repo/path, e.g. emenu-backend/infra/main/ssm.tf. Start with \
search_code (or grep for an exact name), then read_file the lines that matter before answering, \
and cite what you read as [repo/path:first-last]."""

# Same descriptions as the agent's tool definitions, so both callers see one wording
DESCRIPTIONS = {spec["name"]: spec["description"] for spec in TOOL_SPECS}

READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

server = MCPServer("emenu-code", instructions=INSTRUCTIONS)
load_env()  # POSTGRES_PASSWORD and VOYAGE_API_KEY, for search by meaning
# chunks_file: a re-index (python -m agent.cli index) is picked up without restarting the server
tools = CodeTools(load_chunks(), repos_dir=ROOT.parent, chunks_file=CHUNKS_FILE)


def _run(name: str, args: dict) -> str:
    """Run one CodeTools call; a mistake the model can fix comes back as an error result."""
    try:
        return tools.run(name, args)
    except ToolError as e:
        raise MCPToolError(str(e)) from e


@server.tool(title="Search the eMenu code", description=DESCRIPTIONS["search_code"], annotations=READ_ONLY)
def search_code(
    query: Annotated[str, Field(description="words describing what to find")],
) -> str:
    return _run("search_code", {"query": query})


@server.tool(title="Read lines of a file", description=DESCRIPTIONS["read_file"], annotations=READ_ONLY)
def read_file(
    path: Annotated[str, Field(description="repo/path, or a unique end of it like 'emenu_post_confirmation/index.mjs'")],
    start_line: Annotated[int, Field(description="first line, 1-based")] = 1,
    end_line: Annotated[int, Field(description="last line, inclusive")] = READ_MAX_LINES,
) -> str:
    return _run("read_file", {"path": path, "start_line": start_line, "end_line": end_line})


@server.tool(title="Grep the eMenu code", description=DESCRIPTIONS["grep"], annotations=READ_ONLY)
def grep(
    pattern: Annotated[str, Field(description="Python regular expression; (?i) at the start ignores case")],
) -> str:
    return _run("grep", {"pattern": pattern})


def main():
    server.run("stdio")


if __name__ == "__main__":
    main()
