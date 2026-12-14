"""Tests for the dynamic MCP tool registry."""

import unittest
from unittest.mock import Mock

from mcp.types import Tool

from app.tools.registry import ToolRegistry


def make_tool(
    name: str,
    schema: dict | None = None,
) -> Tool:
    return Tool(
        name=name,
        description=f"Test tool: {name}",
        inputSchema=schema or {
            "type": "object",
            "properties": {},
        },
    )


class ToolRegistryTests(unittest.TestCase):

    def setUp(self):
        self.registry = ToolRegistry()
        self.datapilot = Mock()
        self.knowledgeflow = Mock()

    def test_register_single_tool(self):
        tool = make_tool("get_order_summary")

        self.registry.register(
            "datapilot",
            self.datapilot,
            [tool],
        )

        registered = self.registry.get("get_order_summary")

        self.assertEqual(registered.service, "datapilot")
        self.assertIs(registered.client, self.datapilot)
        self.assertEqual(len(self.registry), 1)

    def test_register_multiple_services(self):
        self.registry.register(
            "datapilot",
            self.datapilot,
            [make_tool("get_order_summary")],
        )

        self.registry.register(
            "knowledgeflow",
            self.knowledgeflow,
            [make_tool("knowledge_rag")],
        )

        self.assertEqual(len(self.registry), 2)
        self.assertIs(
            self.registry.get("get_order_summary").client,
            self.datapilot,
        )
        self.assertIs(
            self.registry.get("knowledge_rag").client,
            self.knowledgeflow,
        )

    def test_duplicate_tool_name_rejected(self):
        self.registry.register(
            "datapilot",
            self.datapilot,
            [make_tool("shared_tool")],
        )

        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.registry.register(
                "knowledgeflow",
                self.knowledgeflow,
                [make_tool("shared_tool")],
            )

    def test_invalid_schema_rejected(self):
        invalid_tool = make_tool(
            "invalid_tool",
            {"type": "array"},
        )

        with self.assertRaisesRegex(ValueError, "object"):
            self.registry.register(
                "datapilot",
                self.datapilot,
                [invalid_tool],
            )

    def test_unknown_tool_rejected(self):
        with self.assertRaisesRegex(KeyError, "not registered"):
            self.registry.get("unknown_tool")

    def test_empty_service_rejected(self):
        with self.assertRaisesRegex(ValueError, "service"):
            self.registry.register(
                "",
                self.datapilot,
                [make_tool("test_tool")],
            )

    def test_registration_is_atomic(self):
        self.registry.register(
            "datapilot",
            self.datapilot,
            [make_tool("existing_tool")],
        )

        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.registry.register(
                "knowledgeflow",
                self.knowledgeflow,
                [
                    make_tool("new_tool"),
                    make_tool("existing_tool"),
                ],
            )

        self.assertEqual(len(self.registry), 1)

        with self.assertRaises(KeyError):
            self.registry.get("new_tool")

    def test_input_schema_is_isolated(self):
        schema = {
            "type": "object",
            "properties": {
                "query": {"type": "string"}
            }
        }
        tool = make_tool("search_tool", schema)

        self.registry.register(
            "knowledgeflow",
            self.knowledgeflow,
            [tool],
        )

        schema["properties"]["query"]["type"] = "integer"

        registered = self.registry.get("search_tool")

        self.assertEqual(
            registered.input_schema["properties"]["query"]["type"],
            "string",
        )

    def test_output_schema_is_isolated(self):
        tool = Tool(
            name="output_tool",
            inputSchema={"type": "object", "properties": {}},
            outputSchema={
                "type": "object",
                "properties": {
                    "result": {"type": "string"}
                }
            },
        )

        self.registry.register(
            "datapilot",
            self.datapilot,
            [tool],
        )

        tool.outputSchema["properties"]["result"]["type"] = "integer"

        registered = self.registry.get("output_tool")

        self.assertEqual(
            registered.output_schema["properties"]["result"]["type"],
            "string",
        )


if __name__ == "__main__":
    unittest.main()
