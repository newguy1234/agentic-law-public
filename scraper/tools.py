"""LLM-callable tools over the paper DB, shared by the MCP server and the OpenAI-style client.

Kept deliberately small (three tools, one string argument each, short plain-text results)
so that tiny local models can use them reliably.
"""

import json

from scraper.db import PaperDB

MAX_CHARS = 700  # per result; keeps a small model's context from overflowing

_db: PaperDB | None = None


def get_db() -> PaperDB:
    global _db
    if _db is None:
        _db = PaperDB()
    return _db


def _format(results: list[dict]) -> str:
    if not results:
        return "No matching results."
    parts = []
    for r in results:
        where = f"page {r['page']}" if r.get("page") else f"part {r['position']}"
        text = r["text"] if r["kind"] == "figure" else r["text"][:MAX_CHARS]
        parts.append(f"[{r['kind']} from \"{r['title']}\", {where}]\n{text}")
    return "\n\n".join(parts)


def search_papers(query: str) -> str:
    """Search the text of the stored academic papers. Returns the most relevant passages."""
    return _format(get_db().search(query, k=3, kind="text"))


def search_figures(query: str) -> str:
    """Search the figures of the stored academic papers. Returns figure descriptions as Mermaid diagrams."""
    return _format(get_db().search(query, k=2, kind="figure"))


def list_papers() -> str:
    """List every paper stored in the database."""
    papers = get_db().list_papers()
    if not papers:
        return "The database is empty."
    return "\n".join(
        f"- {p['title']} ({p['url']}): {p['text_chunks'] or 0} passages, {p['figures'] or 0} figures"
        for p in papers
    )


FUNCTIONS = {f.__name__: f for f in (search_papers, search_figures, list_papers)}


def _query_tool(fn) -> dict:
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": fn.__doc__,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to search for"}},
                "required": ["query"],
            },
        },
    }


# OpenAI function-calling format (works with Ollama's /v1/chat/completions and ollama.chat)
OPENAI_TOOLS = [
    _query_tool(search_papers),
    _query_tool(search_figures),
    {
        "type": "function",
        "function": {
            "name": "list_papers",
            "description": list_papers.__doc__,
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def call_tool(name: str, arguments: str | dict | None) -> str:
    """Run a tool call from an LLM. Tolerates the malformed arguments small models often produce."""
    fn = FUNCTIONS.get(name)
    if fn is None:
        return f"Unknown tool '{name}'. Available tools: {', '.join(FUNCTIONS)}."
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            arguments = {"query": arguments}
    arguments = arguments or {}
    if name == "list_papers":
        return fn()
    query = arguments.get("query") or next((v for v in arguments.values() if isinstance(v, str)), "")
    if not query:
        return "Please provide a 'query' string."
    return fn(query)
