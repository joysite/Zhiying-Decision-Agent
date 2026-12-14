"""Tests for Agent tool argument normalization."""

import unittest

from app.agent.parameters import normalize_tool_arguments


class ToolParameterTests(unittest.TestCase):

    def test_inject_knowledge_base_id(self):
        result = normalize_tool_arguments(
            "knowledge_search",
            {
                "knowledge_base_id": 1,
                "query": "GMV 下降",
                "top_k": 5,
            },
            4,
        )

        self.assertEqual(result["knowledge_base_id"], 4)
        self.assertEqual(result["query"], "GMV 下降")
        self.assertEqual(result["top_k"], 5)

    def test_normalize_knowledge_rag(self):
        result = normalize_tool_arguments(
            "knowledge_rag",
            {"query": "经营诊断"},
            4,
        )

        self.assertEqual(result["knowledge_base_id"], 4)
        self.assertEqual(result["query"], "经营诊断")

    def test_other_tools_are_unchanged(self):
        arguments = {"table_name": "orders"}

        result = normalize_tool_arguments(
            "inspect_data",
            arguments,
            4,
        )

        self.assertEqual(result, arguments)
        self.assertNotIn("knowledge_base_id", result)

    def test_original_arguments_are_not_modified(self):
        arguments = {
            "knowledge_base_id": 1,
            "query": "GMV 下降",
        }

        normalize_tool_arguments(
            "knowledge_search",
            arguments,
            4,
        )

        self.assertEqual(arguments["knowledge_base_id"], 1)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            normalize_tool_arguments(
                "knowledge_search",
                [],
                4,
            )

    def test_invalid_knowledge_base_id(self):
        for value in (0, -1, "4", True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_tool_arguments(
                        "knowledge_search",
                        {"query": "test"},
                        value,
                    )


if __name__ == "__main__":
    unittest.main()