"""Tests for MCP tool dispatching."""

import unittest
from unittest.mock import AsyncMock, Mock

from mcp.types import CallToolResult, TextContent, Tool

from app.tools.registry import ToolRegistry
from app.tools.dispatcher import ToolDispatcher


class ToolDispatcherTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.registry = ToolRegistry()
        self.client = Mock()
        self.client.call_tool = AsyncMock()

        self.registry.register(
            "knowledgeflow",
            self.client,
            [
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
                            "top_k": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 20,
                            },
                        },
                        "required": [
                            "knowledge_base_id",
                            "query",
                        ],
                        "additionalProperties": False,
                    },
                )
            ],
        )

        self.dispatcher = ToolDispatcher(self.registry)

    async def test_valid_call(self):
        expected = CallToolResult(
            content=[
                TextContent(type="text", text="Search result")
            ],
            isError=False,
        )
        self.client.call_tool.return_value = expected

        result = await self.dispatcher.dispatch(
            "knowledge_search",
            {
                "knowledge_base_id": 4,
                "query": "GMV decline",
                "top_k": 5,
            },
        )

        self.assertIs(result, expected)
        self.client.call_tool.assert_awaited_once_with(
            name="knowledge_search",
            arguments={
                "knowledge_base_id": 4,
                "query": "GMV decline",
                "top_k": 5,
            },
        )

    async def test_missing_required_argument_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid arguments"):
            await self.dispatcher.dispatch(
                "knowledge_search",
                {"knowledge_base_id": 4},
            )

        self.client.call_tool.assert_not_awaited()

    async def test_wrong_argument_type_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid arguments"):
            await self.dispatcher.dispatch(
                "knowledge_search",
                {
                    "knowledge_base_id": "4",
                    "query": "GMV decline",
                },
            )

        self.client.call_tool.assert_not_awaited()

    async def test_extra_argument_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid arguments"):
            await self.dispatcher.dispatch(
                "knowledge_search",
                {
                    "knowledge_base_id": 4,
                    "query": "GMV decline",
                    "unexpected": True,
                },
            )

        self.client.call_tool.assert_not_awaited()

    async def test_unknown_tool_rejected(self):
        with self.assertRaisesRegex(KeyError, "not registered"):
            await self.dispatcher.dispatch("unknown_tool", {})

        self.client.call_tool.assert_not_awaited()

    async def test_non_object_arguments_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be an object"):
            await self.dispatcher.dispatch(
                "knowledge_search",
                ["invalid"],
            )

        self.client.call_tool.assert_not_awaited()

    async def test_empty_tool_name_rejected(self):
        with self.assertRaisesRegex(ValueError, "name is required"):
            await self.dispatcher.dispatch("", {})

        self.client.call_tool.assert_not_awaited()

    async def test_mcp_error_result_preserved(self):
        expected = CallToolResult(
            content=[
                TextContent(type="text", text="Backend error")
            ],
            isError=True,
        )
        self.client.call_tool.return_value = expected

        result = await self.dispatcher.dispatch(
            "knowledge_search",
            {
                "knowledge_base_id": 4,
                "query": "GMV decline",
            },
        )

        self.assertIs(result, expected)
        self.assertTrue(result.isError)

    async def test_runtime_exception_propagated(self):
        self.client.call_tool.side_effect = RuntimeError(
            "Runtime unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Runtime unavailable",
        ):
            await self.dispatcher.dispatch(
                "knowledge_search",
                {
                    "knowledge_base_id": 4,
                    "query": "GMV decline",
                },
            )


if __name__ == "__main__":
    unittest.main()
