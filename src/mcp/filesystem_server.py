"""
MCP filesystem server for saving and reading research reports.
Serves tools over MCP stdio transport.
Run standalone: python -m src.mcp.filesystem_server
"""
import json
from pathlib import Path
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent


def save_report(filepath: str, content: str) -> str:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Report saved to {filepath}"


def read_report(filepath: str) -> str:
    path = Path(filepath)
    return path.read_text(encoding="utf-8")


def list_reports(directory: str) -> list[str]:
    path = Path(directory)
    return [str(f) for f in path.glob("*.md")]


def create_mcp_server() -> Server:
    server = Server("filesystem-reports")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(name="save_report", description="Save a research report as a markdown file",
                inputSchema={"type": "object", "properties": {"filepath": {"type": "string"}, "content": {"type": "string"}}, "required": ["filepath", "content"]}),
            Tool(name="read_report", description="Read a previously saved research report",
                inputSchema={"type": "object", "properties": {"filepath": {"type": "string"}}, "required": ["filepath"]}),
            Tool(name="list_reports", description="List all saved reports in a directory",
                inputSchema={"type": "object", "properties": {"directory": {"type": "string"}}, "required": ["directory"]}),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        match name:
            case "save_report":
                result = save_report(arguments["filepath"], arguments["content"])
            case "read_report":
                result = read_report(arguments["filepath"])
            case "list_reports":
                result = json.dumps(list_reports(arguments["directory"]))
            case _:
                raise ValueError(f"Unknown tool: {name}")
        return [TextContent(type="text", text=result)]

    return server


async def main():
    server = create_mcp_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
