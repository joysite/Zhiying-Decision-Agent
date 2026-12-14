"""Direct MCP Runtime client using Bearer API Key authentication."""

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from app.core.config import (
    MCP_REQUEST_TIMEOUT,
    MCP_SSE_READ_TIMEOUT,
)


class RuntimeMCPClient:
    """Client for directly connecting to an AgentArts MCP Runtime."""

    def __init__(
        self,
        runtime_url: str | None = None,
        api_key: str | None = None,
        url_env: str = "ZHIYING_DATAPILOT_MCP_URL",
        api_key_env: str = "ZHIYING_DATAPILOT_MCP_API_KEY",
    ) -> None:
        self.runtime_url = (
            runtime_url
            if runtime_url is not None
            else os.getenv(url_env)
        )
        self.api_key = (
            api_key
            if api_key is not None
            else os.getenv(api_key_env)
        )

        if not self.runtime_url:
            raise RuntimeError(
                f"Missing Runtime URL environment variable: {url_env}"
            )

        if not self.runtime_url.startswith("https://"):
            raise ValueError("Runtime URL must use HTTPS")

        if not self.api_key:
            raise RuntimeError(
                f"Missing Runtime API Key environment variable: {api_key_env}"
            )

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[ClientSession]:
        """Connect to Runtime and initialize an MCP session."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
        }

        async with streamablehttp_client(
            url=self.runtime_url,
            headers=headers,
            timeout=MCP_REQUEST_TIMEOUT,
            sse_read_timeout=MCP_SSE_READ_TIMEOUT,
            terminate_on_close=False,
        ) as (read_stream, write_stream, _get_session_id):
            async with ClientSession(
                read_stream,
                write_stream,
            ) as session:
                await session.initialize()
                yield session

    async def list_tools(self) -> list[Any]:
        """List tools exposed by the Runtime."""
        async with self.connect() as session:
            result = await session.list_tools()
            return result.tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        """Call a tool exposed by the Runtime."""
        if not name:
            raise ValueError("tool name is required")

        async with self.connect() as session:
            return await session.call_tool(
                name=name,
                arguments=arguments or {},
            )
