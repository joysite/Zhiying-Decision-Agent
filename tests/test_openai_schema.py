"""Tests for MCP to OpenAI tool schema conversion."""

import unittest
from unittest.mock import Mock

from app.tools.openai_schema import (
    registry_to_openai_tools,
    to_openai_tool,
)
from app.tools.registry import RegisteredTool, ToolRegistry


class OpenAISchemaTests(unittest.TestCase):

    def make_tool(self, name="get_order_summary"):
        return RegisteredTool(
            name=name,
            description="获取订单经营汇总",
            input_schema={
                "type": "object",
                "properties": {
                    "start_date": {"type": "string"},
                    "end_date": {"type": "string"},
                },
                "required": [],
                "additionalProperties": False,
            },
            output_schema=None,
            service="datapilot",
            client=Mock(),
        )

    def test_convert_single_tool(self):
        tool = self.make_tool()

        result = to_openai_tool(tool)

        self.assertEqual(result["type"], "function")
        self.assertEqual(
            result["function"]["name"],
            "get_order_summary",
        )
        self.assertEqual(
            result["function"]["description"],
            "获取订单经营汇总",
        )
        self.assertEqual(
            result["function"]["parameters"],
            tool.input_schema,
        )

    def test_schema_is_deep_copied(self):
        tool = self.make_tool()

        result = to_openai_tool(tool)
        result["function"]["parameters"]["properties"][
            "start_date"
        ]["type"] = "integer"

        self.assertEqual(
            tool.input_schema["properties"]["start_date"]["type"],
            "string",
        )

    def test_convert_registry(self):
        from mcp.types import Tool

        registry = ToolRegistry()
        client = Mock()

        registry.register(
            "datapilot",
            client,
            [
                Tool(
                    name="get_order_summary",
                    description="获取订单经营汇总",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "start_date": {"type": "string"},
                        },
                        "required": [],
                    },
                ),
                Tool(
                    name="analyze_trend",
                    description="分析经营趋势",
                    inputSchema={
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                ),
            ],
        )

        result = registry_to_openai_tools(registry)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            {item["function"]["name"] for item in result},
            {"get_order_summary", "analyze_trend"},
        )

    def test_empty_registry(self):
        result = registry_to_openai_tools(ToolRegistry())
        self.assertEqual(result, [])

    def test_invalid_schema(self):
        tool = self.make_tool()
        tool = RegisteredTool(
            name=tool.name,
            description=tool.description,
            input_schema={"type": "string"},
            output_schema=None,
            service=tool.service,
            client=tool.client,
        )

        with self.assertRaises(ValueError):
            to_openai_tool(tool)


if __name__ == "__main__":
    unittest.main()