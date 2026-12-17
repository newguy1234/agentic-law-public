"""MCP server exposing the paper vector DB.

Run over stdio (for MCP clients such as Claude Desktop, Open WebUI's mcpo, ollmcp, etc.):
    .venv\\Scripts\\python.exe mcp_server.py
Or over HTTP:
    .venv\\Scripts\\python.exe mcp_server.py --http
"""

import sys

from mcp.server.mcpserver import MCPServer

from scraper.tools import list_papers, search_figures, search_papers

server = MCPServer(
    name="paper-db",
    log_level="WARNING",
    instructions="Search a database of academic papers. Use search_papers for text, "
                 "search_figures for diagrams (returned as Mermaid), list_papers to see what is stored.",
)

server.tool()(search_papers)
server.tool()(search_figures)
server.tool()(list_papers)


if __name__ == "__main__":
    server.run("streamable-http" if "--http" in sys.argv else "stdio")
