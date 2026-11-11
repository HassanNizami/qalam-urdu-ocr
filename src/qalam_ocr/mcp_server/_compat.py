"""MCP compat shim.

The MCP Python SDK renamed ``FastMCP`` to ``MCPServer`` in v2 (``mcp.server.mcpserver``).
This module imports whichever exists so one codebase supports both versions.
"""

from __future__ import annotations

try:  # MCP SDK v2+
    from mcp.server.mcpserver import Context  # type: ignore
    from mcp.server.mcpserver import MCPServer as _ServerBase

    SDK_MAJOR = 2
except ImportError:  # MCP SDK v1.x
    from mcp.server.fastmcp import Context  # type: ignore
    from mcp.server.fastmcp import FastMCP as _ServerBase

    SDK_MAJOR = 1

__all__ = ["_ServerBase", "Context", "SDK_MAJOR"]
