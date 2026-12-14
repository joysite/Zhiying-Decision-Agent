"""Tests for dynamic MCP tool loading."""

import unittest
from unittest.mock import AsyncMock, patch

from mcp.types import Tool

from app.tools.loader import load_default_registry


class ToolLoaderTests(unittest.IsolatedAsyncioTestCase):

    @patch("app.tools.loader.RuntimeMCPClient")
    async def test_load_tools_from_both_services(
        self,
        mock_client_class,
    ):
        datapilot = mock_client_class.return_value
        knowledgeflow = mock_client_class.return_value

        # Each RuntimeMCPClient construction returns a separate mock.
        datapilot = unittest.mock.Mock()
        knowledgeflow = unittest.mock.Mock()

        datapilot.list_tools = AsyncMock(return_value=[
            Tool(
                name="get_order_summary",
                description="Get order summary",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
            Tool(
                name="analyze_trend",
                description="Analyze trend",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
        ])

        knowledgeflow.list_tools = AsyncMock(return_value=[
            Tool(
                name="knowledge_search",
                description="Search knowledge",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "knowledge_base_id": {
                            "type": "integer"
                        },
                        "query": {
                            "type": "string"
                        },
                    },
                    "required": [
                        "knowledge_base_id",
                        "query",
                    ],
                },
            )
        ])

        mock_client_class.side_effect = [
            datapilot,
            knowledgeflow,
        ]

        registry = await load_default_registry()

        self.assertEqual(len(registry), 3)

        self.assertEqual(
            registry.get("get_order_summary").service,
            "datapilot",
        )

        self.assertEqual(
            registry.get("knowledge_search").service,
            "knowledgeflow",
        )

        datapilot.list_tools.assert_awaited_once()
        knowledgeflow.list_tools.assert_awaited_once()

        self.assertIs(
            registry.get("get_order_summary").client,
            datapilot,
        )

        self.assertIs(
            registry.get("knowledge_search").client,
            knowledgeflow,
        )

        self.assertEqual(mock_client_class.call_count, 2)

        calls = mock_client_class.call_args_list

        self.assertEqual(calls[0].args, ())
        self.assertEqual(calls[0].kwargs, {})

        self.assertEqual(calls[1].args, ())
        self.assertEqual(
            calls[1].kwargs,
            {
                "url_env": "ZHIYING_KNOWLEDGEFLOW_MCP_URL",
                "api_key_env": "ZHIYING_KNOWLEDGEFLOW_MCP_API_KEY",
            },
        )


if __name__ == "__main__":
    unittest.main()
