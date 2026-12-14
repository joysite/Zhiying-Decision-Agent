"""Tests for MaaS LLM client."""

import unittest

import httpx

from app.llm.client import MaaSClient


class MaaSClientTests(unittest.IsolatedAsyncioTestCase):

    async def test_chat_success(self):
        requests_seen = []

        async def handler(request):
            requests_seen.append(request)

            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "GMV下降37.14%",
                            }
                        }
                    ]
                },
            )

        transport = httpx.MockTransport(handler)

        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
            model="glm-5.3",
            transport=transport,
        )

        result = await client.chat(
            [{"role": "user", "content": "分析GMV变化"}]
        )

        self.assertEqual(result, "GMV下降37.14%")
        self.assertEqual(len(requests_seen), 1)

        request = requests_seen[0]

        self.assertEqual(
            str(request.url),
            "https://test.example.com/v1/chat/completions",
        )
        self.assertEqual(
            request.headers["Authorization"],
            "Bearer TEST_KEY",
        )

        payload = __import__("json").loads(request.content)

        self.assertEqual(payload["model"], "glm-5.3")
        self.assertFalse(payload["stream"])

        print("PASS: MaaS chat request and response")

    async def test_http_error(self):
        async def handler(request):
            return httpx.Response(401, json={"error": "unauthorized"})

        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
            transport=httpx.MockTransport(handler),
        )

        with self.assertRaises(httpx.HTTPStatusError):
            await client.chat(
                [{"role": "user", "content": "hello"}]
            )

        print("PASS: HTTP error handling")

    async def test_invalid_response(self):
        async def handler(request):
            return httpx.Response(
                200,
                json={"unexpected": "response"},
            )

        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
            transport=httpx.MockTransport(handler),
        )

        with self.assertRaises(ValueError):
            await client.chat(
                [{"role": "user", "content": "hello"}]
            )

        print("PASS: Invalid response handling")

    async def test_empty_messages(self):
        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
        )

        with self.assertRaises(ValueError):
            await client.chat([])

        print("PASS: Empty message validation")


    async def test_chat_with_tools_success(self):
        """Preserve the complete assistant tool-call message."""
        import json

        requests_seen = []

        expected_message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_test_001",
                    "type": "function",
                    "function": {
                        "name": "get_order_summary",
                        "arguments": "{}",
                    },
                }
            ],
        }

        async def handler(request):
            requests_seen.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": expected_message,
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 300,
                        "total_tokens": 1500,
                    },
                },
            )

        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
            model="glm-5.3",
            transport=httpx.MockTransport(handler),
        )

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_order_summary",
                    "description": "Get order summary",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                    },
                },
            }
        ]

        result = await client.chat_with_tools(
            messages=[
                {"role": "user", "content": "查询订单汇总"}
            ],
            tools=tools,
            tool_choice="auto",
        )

        self.assertEqual(
            {
                key: value
                for key, value in result.items()
                if key not in {"_finish_reason", "_usage"}
            },
            expected_message,
        )
        self.assertEqual(result["_finish_reason"], "tool_calls")
        self.assertEqual(
            result["_usage"],
            {
                "prompt_tokens": 1200,
                "completion_tokens": 300,
                "total_tokens": 1500,
            },
        )
        self.assertEqual(len(requests_seen), 1)

        payload = json.loads(requests_seen[0].content)

        self.assertEqual(payload["model"], "glm-5.3")
        self.assertEqual(payload["tools"], tools)
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertFalse(payload["stream"])

        print("PASS: MaaS Function Calling request and response")

    async def test_chat_with_tools_none(self):
        """Support disabling tool selection."""
        import json

        requests_seen = []

        async def handler(request):
            requests_seen.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "普通回答",
                            }
                        }
                    ]
                },
            )

        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
            transport=httpx.MockTransport(handler),
        )

        result = await client.chat_with_tools(
            messages=[
                {"role": "user", "content": "你好"}
            ],
            tools=[],
            tool_choice="none",
        )

        self.assertEqual(result["content"], "普通回答")

        payload = json.loads(requests_seen[0].content)
        self.assertEqual(payload["tool_choice"], "none")

        print("PASS: MaaS tool_choice none")

    async def test_chat_with_tools_invalid_response(self):
        """Reject malformed tool-call responses."""

        async def handler(request):
            return httpx.Response(
                200,
                json={"unexpected": "response"},
            )

        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
            transport=httpx.MockTransport(handler),
        )

        with self.assertRaises(ValueError):
            await client.chat_with_tools(
                messages=[
                    {"role": "user", "content": "查询订单"}
                ],
                tools=[],
            )

        print("PASS: Invalid Function Calling response")

    async def test_chat_with_tools_empty_messages(self):
        """Reject empty messages before sending a request."""
        client = MaaSClient(
            api_key="TEST_KEY",
            base_url="https://test.example.com/v1",
        )

        with self.assertRaises(ValueError):
            await client.chat_with_tools(
                messages=[],
                tools=[],
            )

        print("PASS: Empty Function Calling messages")



if __name__ == "__main__":
    unittest.main()
