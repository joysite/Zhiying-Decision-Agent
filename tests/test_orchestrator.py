"""Tests for single tool-call orchestration."""

import json
import unittest
from unittest.mock import AsyncMock, Mock

from mcp.types import CallToolResult, TextContent

from app.agent.orchestrator import Orchestrator
from app.tools.registry import RegisteredTool


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.registry = Mock()
        self.dispatcher = Mock()
        self.dispatcher.dispatch = AsyncMock()

        self.orchestrator = Orchestrator(
            registry=self.registry,
            dispatcher=self.dispatcher,
            knowledge_base_id=4,
        )

        self.tool_call = {
            "id": "call_001",
            "type": "function",
            "function": {
                "name": "knowledge_search",
                "arguments": json.dumps({
                    "knowledge_base_id": 1,
                    "query": "GMV decline",
                    "top_k": 5,
                }),
            },
        }

    async def test_execute_tool_call(self):
        self.dispatcher.dispatch.return_value = CallToolResult(
            content=[
                TextContent(type="text", text="Search completed")
            ],
            isError=False,
        )

        message = await self.orchestrator.execute_tool_call(
            self.tool_call
        )

        self.registry.get.assert_called_once_with("knowledge_search")

        self.dispatcher.dispatch.assert_awaited_once_with(
            name="knowledge_search",
            arguments={
                "knowledge_base_id": 4,
                "query": "GMV decline",
                "top_k": 5,
            },
        )

        self.assertEqual(message["role"], "tool")
        self.assertEqual(message["tool_call_id"], "call_001")

        payload = json.loads(message["content"])
        self.assertFalse(payload["isError"])

    async def test_invalid_json_rejected(self):
        self.tool_call["function"]["arguments"] = "{invalid}"

        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            await self.orchestrator.execute_tool_call(
                self.tool_call
            )

        self.dispatcher.dispatch.assert_not_awaited()

    async def test_non_object_arguments_rejected(self):
        self.tool_call["function"]["arguments"] = '["invalid"]'

        with self.assertRaisesRegex(ValueError, "JSON object"):
            await self.orchestrator.execute_tool_call(
                self.tool_call
            )

        self.dispatcher.dispatch.assert_not_awaited()

    async def test_unknown_tool_rejected(self):
        self.registry.get.side_effect = KeyError(
            "Tool is not registered: unknown_tool"
        )

        self.tool_call["function"]["name"] = "unknown_tool"

        with self.assertRaises(KeyError):
            await self.orchestrator.execute_tool_call(
                self.tool_call
            )

        self.dispatcher.dispatch.assert_not_awaited()

    async def test_missing_tool_call_id_rejected(self):
        self.tool_call.pop("id")

        with self.assertRaisesRegex(ValueError, "id is required"):
            await self.orchestrator.execute_tool_call(
                self.tool_call
            )

        self.dispatcher.dispatch.assert_not_awaited()

    async def test_execute_multiple_tool_calls(self):
        second_call = {
            "id": "call_002",
            "type": "function",
            "function": {
                "name": "knowledge_rag",
                "arguments": json.dumps({
                    "knowledge_base_id": 1,
                    "query": "GMV decline analysis",
                }),
            },
        }

        assistant_message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                self.tool_call,
                second_call,
            ],
        }

        self.dispatcher.dispatch.side_effect = [
            CallToolResult(
                content=[
                    TextContent(type="text", text="Search result")
                ],
                isError=False,
            ),
            CallToolResult(
                content=[
                    TextContent(type="text", text="RAG result")
                ],
                isError=False,
            ),
        ]

        original_message, tool_messages = (
            await self.orchestrator.execute_tool_calls(
                assistant_message
            )
        )

        self.assertIs(original_message, assistant_message)
        self.assertEqual(len(tool_messages), 2)

        self.assertEqual(
            [message["tool_call_id"] for message in tool_messages],
            ["call_001", "call_002"],
        )

        self.assertEqual(
            self.dispatcher.dispatch.await_count,
            2,
        )

        calls = self.dispatcher.dispatch.await_args_list

        self.assertEqual(
            calls[0].kwargs["arguments"]["knowledge_base_id"],
            4,
        )
        self.assertEqual(
            calls[1].kwargs["arguments"]["knowledge_base_id"],
            4,
        )

    async def test_empty_tool_calls_rejected(self):
        with self.assertRaisesRegex(ValueError, "tool_calls"):
            await self.orchestrator.execute_tool_calls({
                "role": "assistant",
                "tool_calls": [],
            })

        self.dispatcher.dispatch.assert_not_awaited()

    async def test_invalid_batch_structure_rejected_before_execution(self):
        invalid_call = {
            "id": "call_002",
            "type": "invalid",
            "function": {
                "name": "knowledge_rag",
                "arguments": "{}",
            },
        }

        with self.assertRaisesRegex(ValueError, "unsupported"):
            await self.orchestrator.execute_tool_calls({
                "role": "assistant",
                "tool_calls": [
                    self.tool_call,
                    invalid_call,
                ],
            })

        self.dispatcher.dispatch.assert_not_awaited()

    async def test_run_returns_final_answer(self):
        llm = Mock()
        llm.chat_with_tools = AsyncMock(return_value={
            "role": "assistant",
            "content": "GMV 下降 37.14%。",
        })

        self.orchestrator.llm_client = llm

        # No tools are registered in this test.
        self.registry.list_tools.return_value = []

        answer = await self.orchestrator.run("分析 GMV 变化")

        self.assertEqual(answer, "GMV 下降 37.14%。")
        llm.chat_with_tools.assert_awaited_once()

    async def test_run_rejects_empty_final_response(self):
        llm = Mock()
        llm.chat_with_tools = AsyncMock(return_value={
            "role": "assistant",
            "content": "",
            "_finish_reason": "stop",
        })

        self.orchestrator.llm_client = llm
        self.registry.list_tools.return_value = []

        with self.assertRaisesRegex(
            RuntimeError,
            "empty final response.*finish_reason=stop",
        ):
            await self.orchestrator.run("联合诊断当前经营情况")

        llm.chat_with_tools.assert_awaited_once()
        self.dispatcher.dispatch.assert_not_awaited()

    async def test_run_executes_tool_then_returns_answer(self):
        from app.tools.registry import RegisteredTool

        registered_tool = RegisteredTool(
            name="knowledge_search",
            description="Search knowledge",
            input_schema={
                "type": "object",
                "properties": {
                    "knowledge_base_id": {"type": "integer"},
                    "query": {"type": "string"},
                },
                "required": ["knowledge_base_id", "query"],
            },
            output_schema=None,
            service="knowledgeflow",
            client=Mock(),
        )

        self.registry.list_tools.return_value = [registered_tool]

        llm = Mock()
        llm.chat_with_tools = AsyncMock(side_effect=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [self.tool_call],
            },
            {
                "role": "assistant",
                "content": "根据知识库检索结果，GMV 出现下降。",
            },
        ])

        self.orchestrator.llm_client = llm

        self.dispatcher.dispatch.return_value = CallToolResult(
            content=[
                TextContent(type="text", text="Historical GMV case")
            ],
            isError=False,
        )

        answer = await self.orchestrator.run("分析 GMV 下降原因")

        self.assertEqual(
            answer,
            "根据知识库检索结果，GMV 出现下降。",
        )

        self.assertEqual(llm.chat_with_tools.await_count, 2)
        self.dispatcher.dispatch.assert_awaited_once()

        second_request = llm.chat_with_tools.await_args_list[1]
        second_messages = second_request.kwargs["messages"]

        self.assertEqual(second_messages[0]["role"], "system")
        self.assertIn("已确认事实", second_messages[0]["content"])
        self.assertEqual(second_messages[1]["role"], "user")
        self.assertEqual(second_messages[2]["role"], "assistant")
        self.assertNotIn("_finish_reason", second_messages[2])
        self.assertNotIn("_usage", second_messages[2])
        self.assertEqual(second_messages[3]["role"], "tool")
        self.assertEqual(
            second_messages[3]["tool_call_id"],
            "call_001",
        )

    async def test_run_rejects_tool_call_limit_before_execution(self):
        self.orchestrator.max_tool_calls = 1
        self.registry.list_tools.return_value = []

        second_call = {
            "id": "call_002",
            "type": "function",
            "function": {
                "name": "knowledge_rag",
                "arguments": "{}",
            },
        }

        llm = Mock()
        llm.chat_with_tools = AsyncMock(return_value={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                self.tool_call,
                second_call,
            ],
        })

        self.orchestrator.llm_client = llm

        with self.assertRaisesRegex(
            RuntimeError,
            "tool call limit exceeded",
        ):
            await self.orchestrator.run("分析 GMV")

        self.dispatcher.dispatch.assert_not_awaited()

    async def test_run_requires_llm_client(self):
        with self.assertRaisesRegex(
            RuntimeError,
            "LLM client is not configured",
        ):
            await self.orchestrator.run("分析 GMV")

    async def test_run_rejects_empty_user_message(self):
        self.orchestrator.llm_client = Mock()

        with self.assertRaisesRegex(
            ValueError,
            "non-empty string",
        ):
            await self.orchestrator.run("  ")

    async def test_run_passes_mcp_error_result_back_to_llm(self):
        self.registry.list_tools.return_value = []

        llm = Mock()
        llm.chat_with_tools = AsyncMock(side_effect=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [self.tool_call],
            },
            {
                "role": "assistant",
                "content": "知识库查询失败，无法完成分析。",
            },
        ])

        self.orchestrator.llm_client = llm

        self.dispatcher.dispatch.return_value = CallToolResult(
            content=[
                TextContent(type="text", text="Knowledge service unavailable")
            ],
            isError=True,
        )

        answer = await self.orchestrator.run("分析 GMV 下降原因")

        self.assertEqual(
            answer,
            "知识库查询失败，无法完成分析。",
        )

        self.assertEqual(llm.chat_with_tools.await_count, 2)
        self.dispatcher.dispatch.assert_awaited_once()

        second_request = llm.chat_with_tools.await_args_list[1]
        tool_message = second_request.kwargs["messages"][3]

        self.assertEqual(tool_message["role"], "tool")

        tool_payload = json.loads(tool_message["content"])
        self.assertTrue(tool_payload["isError"])

    async def test_run_stops_at_max_rounds_before_executing_more_tools(self):
        self.orchestrator.max_rounds = 2
        self.registry.list_tools.return_value = []

        llm = Mock()
        llm.chat_with_tools = AsyncMock(return_value={
            "role": "assistant",
            "content": None,
            "tool_calls": [self.tool_call],
        })

        self.orchestrator.llm_client = llm

        self.dispatcher.dispatch.return_value = CallToolResult(
            content=[
                TextContent(type="text", text="Search result")
            ],
            isError=False,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Maximum model rounds reached",
        ):
            await self.orchestrator.run("分析 GMV")

        self.assertEqual(llm.chat_with_tools.await_count, 2)

        # First round executes; second round is rejected before execution.
        self.dispatcher.dispatch.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()