"""A small synchronous wrapper around the MCP Python client.

It starts the CRM server as a subprocess once, keeps the connection open in a
background thread, and lets normal (non-async) code call tools with call().
"""
import asyncio
import json
import os
import sys
import threading
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).parent.parent / "mcp_servers" / "crm_server.py"


class ToolError(Exception):
    """Raised when an MCP tool refuses or fails (for example a role is not allowed)."""


class MCPClient:
    def __init__(self, server_path: Path = SERVER, env: dict | None = None):
        self._params = StdioServerParameters(
            command=sys.executable, args=[str(server_path)], env={**os.environ, **(env or {})})
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=30) or self._error:
            raise RuntimeError(f"Could not start MCP server: {self._error}")

    def _run(self):
        self._loop.run_until_complete(self._main())

    async def _main(self):
        self._stop = asyncio.Event()
        try:
            async with stdio_client(self._params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()
        except Exception as exc:  # startup problems are reported to the caller
            self._error = exc
            self._ready.set()

    def call(self, tool: str, **args) -> dict:
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(tool, args), self._loop)
        result = future.result(timeout=30)
        text = result.content[0].text if result.content else ""
        is_error = getattr(result, "is_error", getattr(result, "isError", False))  # mcp 2.x vs 1.x
        if is_error:
            raise ToolError(text.replace("Error executing tool " + tool + ": ", ""))
        return json.loads(text) if text else {}

    def close(self):
        if hasattr(self, "_stop"):
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(timeout=5)
