"""MCP Gateway client."""

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from app.core.config import (
    GATEWAY_URL,
    MCP_REQUEST_TIMEOUT,
    MCP_SSE_READ_TIMEOUT,
)


class MCPGatewayClient:
    """Client for the Zhiying Decision MCP Gateway."""

    def __init__(
        self,
        auth: httpx.Auth,
        gateway_url: str = GATEWAY_URL,
        httpx_client_factory: Any | None = None,
    ) -> None:
        if not gateway_url:
            raise ValueError("gateway_url is required")

        self.gateway_url = gateway_url
        self.auth = auth
        self.httpx_client_factory = httpx_client_factory

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[ClientSession]:
        """Connect to Gateway and initialize an MCP session."""
        client_options = {
            "url": self.gateway_url,
            "auth": self.auth,
            "timeout": MCP_REQUEST_TIMEOUT,
            "sse_read_timeout": MCP_SSE_READ_TIMEOUT,
            "terminate_on_close": False,
        }

        if self.httpx_client_factory is not None:
            client_options["httpx_client_factory"] = self.httpx_client_factory

        async with streamablehttp_client(
            **client_options,
        ) as (read_stream, write_stream, _get_session_id):
            async with ClientSession(
                read_stream,
                write_stream,
            ) as session:
                await session.initialize()
                yield session

    async def list_tools(self) -> list[Any]:
        """List tools exposed by the Gateway."""
        async with self.connect() as session:
            result = await session.list_tools()
            return result.tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        """Call a tool exposed by the Gateway."""
        if not name:
            raise ValueError("tool name is required")

        async with self.connect() as session:
            return await session.call_tool(
                name=name,
                arguments=arguments or {},
            )
