"""SiliconOps engineering MCP server (stdio).

The same server is used by the SiliconOps agent (the worker spawns it for each tool call) and by
external MCP clients such as a coding assistant. Tools, schemas and authorization are identical
for both; only the principal differs:

  SILICONOPS_MCP_TOKEN = the internal token from .env        -> the SiliconOps agent (all projects)
  SILICONOPS_MCP_TOKEN = an API user's token                 -> that user's projects only

Every call names its project (and optionally an investigation). Applying a patch requires a
recorded human approval of that exact proposal; MCP access alone never authorizes it.

    python -m siliconops.adapters.mcp_server
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from siliconops.db.models import ApiUser, Investigation
from siliconops.db.session import session_scope
from siliconops.tools import REGISTRY, Principal, ToolContext, ToolError, run_tool

CONTROL_FIELDS = {
    "project_id": {"type": "string", "description": "project id, e.g. inferlab"},
    "investigation_id": {"type": "string", "description": "optional: scope the call to an investigation"},
}
EXTRA_TOOLS = {
    "apply_patch": {
        "description": "Apply an approved patch proposal to a disposable revision. Requires the approval id of a human "
                       "decision bound to this proposal's diff hash; returns the patched commit.",
        "schema": {"type": "object", "required": ["project_id", "investigation_id", "proposal_id", "approval_id"],
                   "properties": {**CONTROL_FIELDS, "proposal_id": {"type": "string"}, "approval_id": {"type": "string"}}},
    },
    "write_report": {
        "description": "Generate (or return) the investigation report artifact.",
        "schema": {"type": "object", "required": ["project_id", "investigation_id"], "properties": dict(CONTROL_FIELDS)},
    },
}


def principal_from_env() -> Principal:
    token = os.environ.get("SILICONOPS_MCP_TOKEN", "")
    internal = os.environ.get("SILICONOPS_INTERNAL_TOKEN", "")
    if not token:
        raise SystemExit("SILICONOPS_MCP_TOKEN is not set")
    if internal and hmac.compare_digest(token, internal):
        return Principal("siliconops-agent", {"agent"}, {"*"})
    digest = hashlib.sha256(token.encode()).hexdigest()
    with session_scope() as s:
        u = s.query(ApiUser).filter(ApiUser.token_sha256 == digest, ApiUser.active.is_(True)).one_or_none()
        if u is None:
            raise SystemExit("SILICONOPS_MCP_TOKEN does not match an active SiliconOps user")
        return Principal(u.id, set(u.roles), set(u.projects))


def tool_list() -> list[types.Tool]:
    out = []
    for t in REGISTRY.values():
        if not t.mcp:
            continue
        schema = t.args.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("properties", {}).update(CONTROL_FIELDS)
        schema["required"] = sorted(set(schema.get("required", [])) | {"project_id"})
        if t.needs_investigation:
            schema["required"] = sorted(set(schema["required"]) | {"investigation_id"})
        out.append(types.Tool(name=t.name, description=t.description, input_schema=schema,
                              annotations=types.ToolAnnotations(read_only_hint=t.side_effect == "read")))
    for name, spec in EXTRA_TOOLS.items():
        out.append(types.Tool(name=name, description=spec["description"], input_schema=spec["schema"]))
    return out


def handle(principal: Principal, name: str, arguments: dict[str, Any]) -> dict:
    args = dict(arguments or {})
    project_id = args.pop("project_id", None)
    investigation_id = args.pop("investigation_id", None)
    idem = args.pop("idempotency_key", None)
    if not project_id:
        raise ToolError("project_id is required")
    if not principal.can_access(project_id):
        raise ToolError(f"no access to project {project_id}")
    with session_scope() as s:
        inv = None
        if investigation_id:
            inv = s.get(Investigation, investigation_id)
            if inv is None or inv.project_id != project_id:
                raise ToolError("unknown investigation for this project")
        if name == "apply_patch":
            from siliconops import services

            if inv is None:
                raise ToolError("apply_patch requires investigation_id")
            return services.apply_approved_patch(s, inv.id, args.get("proposal_id", ""), args.get("approval_id", ""))
        if name == "write_report":
            from siliconops import report

            if inv is None:
                raise ToolError("write_report requires investigation_id")
            return report.write_report(s, inv.id)
        tool = REGISTRY.get(name)
        if tool is None or not tool.mcp:
            raise ToolError(f"unknown tool {name!r}")
        if name == "submit_validation" and idem is None:
            raise ToolError("submit_validation needs idempotency_key (reuse it to retry safely)")
        ctx = ToolContext(s, principal, project_id, inv, idempotency_key=idem if principal.id == "siliconops-agent" else
                          (f"mcp:{principal.id}:{idem}" if idem else None))
        if name == "submit_validation" and principal.id != "siliconops-agent":
            args["idempotency_key"] = None
        return run_tool(ctx, name, args)


def build_server(principal: Principal) -> Server:
    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tool_list())

    async def on_call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        try:
            payload = await anyio.to_thread.run_sync(handle, principal, params.name, params.arguments or {})
            is_error = False
        except ToolError as e:
            payload, is_error = {"error": str(e)}, True
        except Exception as e:  # noqa: BLE001
            payload, is_error = {"error": f"{type(e).__name__}: {str(e)[:400]}"}, True
        text = json.dumps(payload, default=str)
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)],
                                    structured_content=json.loads(text), is_error=is_error)

    return Server("siliconops-engineering", version="0.1.0",
                  instructions="Engineering tools for SiliconOps projects: search code/docs/logs, compare commits, "
                               "run registered validation profiles, compare runs, search reviewed memory, propose patches.",
                  on_list_tools=on_list_tools, on_call_tool=on_call_tool)


async def amain() -> None:
    principal = principal_from_env()
    server = build_server(principal)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> int:
    anyio.run(amain)
    return 0


if __name__ == "__main__":
    sys.exit(main())
