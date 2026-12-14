"""Tests for direct MCP Runtime client."""

import unittest
from unittest.mock import patch

import anyio

from app.mcp.runtime_client import RuntimeMCPClient


class FakeResult:
    def __init__(self, tools=None, content=None):
        self.tools = tools or []
        self.content = content or []


class FakeSession:
    def __init__(self, read_stream, write_stream):
        self.initialized = False
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def initialize(self):
        self.initialized = True
        return {"protocolVersion": "2025-11-25"}

    async def list_tools(self):
        return FakeResult(tools=["get_order_summary"])

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return FakeResult(content=["GMV: 208618.33"])


class RuntimeClientTests(unittest.IsolatedAsyncioTestCase):

    async def test_configuration_validation(self):
        with self.assertRaisesRegex(RuntimeError, "URL"):
            RuntimeMCPClient(
                runtime_url="",
                api_key="TEST_KEY",
            )

        with self.assertRaisesRegex(RuntimeError, "API_KEY"):
            RuntimeMCPClient(
                runtime_url="https://runtime.example.com/mcp",
                api_key="",
            )

        print("PASS: Runtime configuration validation")

    async def test_initialize_and_list_tools(self):
        captured = {}

        class FakeTransport:
            async def __aenter__(self):
                return object(), object(), lambda: None

            async def __aexit__(self, *args):
                return None

        def fake_http_client(**kwargs):
            captured.update(kwargs)
            return FakeTransport()

        client = RuntimeMCPClient(
            runtime_url="https://runtime.example.com/mcp",
            api_key="TEST_RUNTIME_KEY",
        )

        with (
            patch(
                "app.mcp.runtime_client.streamablehttp_client",
                side_effect=fake_http_client,
            ),
            patch(
                "app.mcp.runtime_client.ClientSession",
                FakeSession,
            ),
        ):
            tools = await client.list_tools()

        self.assertEqual(tools, ["get_order_summary"])
        self.assertEqual(
            captured["headers"]["Authorization"],
            "Bearer TEST_RUNTIME_KEY",
        )
        self.assertFalse(captured["terminate_on_close"])

        print("PASS: Runtime initialize and tools/list")
        print("PASS: Bearer API Key header")

    async def test_knowledgeflow_environment_configuration(self):
        with patch.dict(
            "os.environ",
            {
                "ZHIYING_KNOWLEDGEFLOW_MCP_URL":
                    "https://knowledgeflow.example.com/mcp",
                "ZHIYING_KNOWLEDGEFLOW_MCP_API_KEY":
                    "TEST_KNOWLEDGEFLOW_KEY",
            },
            clear=True,
        ):
            client = RuntimeMCPClient(
                url_env="ZHIYING_KNOWLEDGEFLOW_MCP_URL",
                api_key_env="ZHIYING_KNOWLEDGEFLOW_MCP_API_KEY",
            )

        self.assertEqual(
            client.runtime_url,
            "https://knowledgeflow.example.com/mcp",
        )
        self.assertEqual(
            client.api_key,
            "TEST_KNOWLEDGEFLOW_KEY",
        )

        print("PASS: KnowledgeFlow environment configuration")

    async def test_call_tool(self):
        captured = {}

        class FakeTransport:
            async def __aenter__(self):
                return object(), object(), lambda: None

            async def __aexit__(self, *args):
                return None

        def fake_http_client(**kwargs):
            captured.update(kwargs)
            return FakeTransport()

        client = RuntimeMCPClient(
            runtime_url="https://runtime.example.com/mcp",
            api_key="TEST_RUNTIME_KEY",
        )

        with (
            patch(
                "app.mcp.runtime_client.streamablehttp_client",
                side_effect=fake_http_client,
            ),
            patch(
                "app.mcp.runtime_client.ClientSession",
                FakeSession,
            ),
        ):
            result = await client.call_tool(
                "get_order_summary",
                {"period": "2026-02"},
            )

        self.assertEqual(
            result.content,
            ["GMV: 208618.33"],
        )

        print("PASS: Runtime tools/call")

    async def test_empty_tool_name(self):
        client = RuntimeMCPClient(
            runtime_url="https://runtime.example.com/mcp",
            api_key="TEST_RUNTIME_KEY",
        )

        with self.assertRaises(ValueError):
            await client.call_tool("")

        print("PASS: Empty tool name validation")


if __name__ == "__main__":
    unittest.main()
