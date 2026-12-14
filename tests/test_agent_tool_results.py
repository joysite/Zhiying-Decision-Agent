"""Tests for MCP tool result serialization."""

import json
import unittest

from mcp.types import (
    CallToolResult,
    TextContent,
)

from app.agent.tool_results import serialize_tool_result


class ToolResultTests(unittest.TestCase):

    def test_text_result(self):
        result = CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text="GMV decreased",
                )
            ],
            isError=False,
        )

        message = serialize_tool_result(
            "call_001",
            result,
        )

        self.assertEqual(message["role"], "tool")
        self.assertEqual(message["tool_call_id"], "call_001")

        payload = json.loads(message["content"])

        self.assertFalse(payload["isError"])
        self.assertEqual(
            payload["content"][0]["text"],
            "GMV decreased",
        )

    def test_error_result_preserved(self):
        result = CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text="Knowledge base unavailable",
                )
            ],
            isError=True,
        )

        message = serialize_tool_result(
            "call_002",
            result,
        )

        payload = json.loads(message["content"])

        self.assertTrue(payload["isError"])
        self.assertEqual(
            payload["content"][0]["text"],
            "Knowledge base unavailable",
        )

    def test_structured_content_preserved(self):
        result = CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text="Query completed",
                )
            ],
            structuredContent={
                "gmv": "208618.33",
                "valid_order_count": 261,
            },
            isError=False,
        )

        message = serialize_tool_result(
            "call_003",
            result,
        )

        payload = json.loads(message["content"])

        self.assertEqual(
            payload["structuredContent"]["gmv"],
            "208618.33",
        )

        self.assertEqual(
            payload["structuredContent"]["valid_order_count"],
            261,
        )

    def test_empty_content(self):
        result = CallToolResult(
            content=[],
            isError=False,
        )

        message = serialize_tool_result(
            "call_004",
            result,
        )

        payload = json.loads(message["content"])

        self.assertEqual(payload["content"], [])

    def test_invalid_tool_call_id(self):
        result = CallToolResult(
            content=[],
            isError=False,
        )

        with self.assertRaises(ValueError):
            serialize_tool_result("", result)


if __name__ == "__main__":
    unittest.main()