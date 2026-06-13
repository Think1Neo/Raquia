"""
mcp_server.py - Servidor MCP dinamico de Raquia.

Las tools expuestas salen de tools.registry. Para agregar una nueva tool,
registrala ahi y el servidor MCP la publicara sin duplicar codigo.
"""

from __future__ import annotations

import functools
import os
import sys
import traceback
from typing import Any

SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from mcp.server.fastmcp import FastMCP

import logs as L
from config import DEFAULT_USER_ID
from tools.registry import ToolSpec, build_specs


mcp = FastMCP("raquia")


def _make_mcp_tool(spec: ToolSpec):
    @functools.wraps(spec.fn)
    def wrapper(**kwargs: Any):
        L.inicio_tool(spec.name, kwargs)
        try:
            result = spec.fn(**kwargs)
            L.fin_tool(spec.name)
            return result
        except Exception as exc:
            L.error(f"{spec.name} fallo: {exc}")
            L.error(traceback.format_exc().splitlines()[-1])
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    wrapper.__name__ = spec.name
    wrapper.__doc__ = spec.description
    return wrapper


def register_dynamic_tools(user_id: str = DEFAULT_USER_ID) -> None:
    for spec in build_specs(user_id=user_id):
        mcp.tool()(_make_mcp_tool(spec))
        for alias in spec.aliases:
            alias_spec = ToolSpec(
                name=alias,
                aliases=(),
                description=f"Alias de {spec.name}. {spec.description}",
                fn=spec.fn,
            )
            mcp.tool()(_make_mcp_tool(alias_spec))
        L.ok(f"Tool MCP registrada: {spec.name}")


register_dynamic_tools()


if __name__ == "__main__":
    mcp.run()
