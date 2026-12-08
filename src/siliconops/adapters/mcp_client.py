"""Minimal MCP client used by the SiliconOps worker to call its own engineering server."""
from __future__ import annotations

import json
import os
import sys

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from siliconops.settings import settings


def server_params(token: str | None = None) -> StdioServerParameters:
    env = {k: v for k, v in os.environ.items() if k.startswith(("SILICONOPS_", "PATH", "HOME", "LANG", "LC_", "DOCKER_"))}
    env["SILICONOPS_MCP_TOKEN"] = token or os.environ.get("SILICONOPS_INTERNAL_TOKEN", "")
    env["PYTHONPATH"] = str(settings().root / "src")
    return StdioServerParameters(command=sys.executable, args=["-m", "siliconops.adapters.mcp_server"], env=env, cwd=str(settings().root))


async def list_tools(token: str | None = None) -> list[dict]:
    async with stdio_client(server_params(token)) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        res = await session.list_tools()
        return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in res.tools]


async def call_tool(name: str, arguments: dict, token: str | None = None) -> dict:
    async with stdio_client(server_params(token)) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        res = await session.call_tool(name, arguments, read_timeout_seconds=300)
        if getattr(res, "structured_content", None):
            return dict(res.structured_content)
        for c in getattr(res, "content", []) or []:
            if getattr(c, "type", "") == "text":
                return json.loads(c.text)
        return {"error": "empty MCP response"}
