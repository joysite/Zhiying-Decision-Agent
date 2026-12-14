"""Protocol-level tests for MCPGatewayClient."""

import asyncio
import json
import unittest

import httpx

from app.mcp.auth import HuaweiAPIGAuth
from app.mcp.client import MCPGatewayClient


class MockCredentialProvider:
    """Provides isolated credentials for MockTransport tests."""

    def get_credentials(self):
        return "TEST_AK", "TEST_SK", "TEST_TOKEN"


class MCPGatewayClientTests(unittest.IsolatedAsyncioTestCase):

    async def test_gateway_mcp_lifecycle(self):
        requests_seen = []
        session_id = "mock-session-001"

        def mock_gateway(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content) if request.content else None

            requests_seen.append({
                "method": request.method,
                "body": body,
                "headers": dict(request.headers),
            })

            # Every request must be signed.
            self.assertTrue(
                request.headers["authorization"].startswith(
                    "V11-HMAC-SHA256 "
                )
            )
            self.assertTrue(request.headers.get("x-sdk-date"))

            if request.method == "DELETE":
                self.assertEqual(
                    request.headers.get("mcp-session-id"),
                    session_id,
                )
                return httpx.Response(200)

            if request.method != "POST":
                return httpx.Response(405)

            self.assertEqual(
                request.headers.get("x-security-token"),
                "TEST_TOKEN",
            )

            method = body["method"]

            if method == "initialize":
                result = {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "zhiying-decision-gateway",
                        "version": "1.0.0",
                    },
                }

            elif method == "notifications/initialized":
                return httpx.Response(202)

            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": "get_order_summary",
                            "description": "Get order summary",
                            "inputSchema": {
                                "type": "object",
                                "properties": {},
                            },
                        },
                        {
                            "name": "knowledge_rag",
                            "description": "Search knowledge base",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "knowledge_base_id": {
                                        "type": "integer"
                                    },
                                },
                                "required": [
                                    "query",
                                    "knowledge_base_id",
                                ],
                            },
                        },
                    ]
                }

            elif method == "tools/call":
                self.assertEqual(
                    body["params"]["name"],
                    "get_order_summary",
                )
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                '{"gmv":208618.33,'
                                '"valid_orders":261}'
                            ),
                        }
                    ],
                    "isError": False,
                }

            else:
                return httpx.Response(400)

            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": result,
                },
                headers={
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": session_id,
                },
            )

        transport = httpx.MockTransport(mock_gateway)

        def client_factory(**kwargs):
            return httpx.AsyncClient(
                transport=transport,
                **kwargs,
            )

        client = MCPGatewayClient(
            auth=HuaweiAPIGAuth(
                credential_provider=MockCredentialProvider()
            ),
            gateway_url="https://example.com/mcp",
            httpx_client_factory=client_factory,
        )

        async with client.connect() as session:
            tools_result = await session.list_tools()
            tool_names = {
                tool.name for tool in tools_result.tools
            }

            self.assertIn("get_order_summary", tool_names)
            self.assertIn("knowledge_rag", tool_names)

            call_result = await session.call_tool(
                "get_order_summary",
                arguments={},
            )

            self.assertFalse(call_result.isError)
            self.assertIn(
                "208618.33",
                call_result.content[0].text,
            )

        methods = [
            item["body"]["method"]
            for item in requests_seen
            if item["body"] is not None
        ]

        self.assertIn("initialize", methods)
        self.assertIn("notifications/initialized", methods)
        self.assertIn("tools/list", methods)
        self.assertIn("tools/call", methods)

        self.assertFalse(
            any(item["method"] == "DELETE" for item in requests_seen)
        )

        print("PASS: initialize")
        print("PASS: notifications/initialized")
        print("PASS: tools/list")
        print("PASS: tools/call")
        print("PASS: session cleanup skipped as configured")
        print("PASS: APIG V11 signing")
        print("PASS: MCPGatewayClient complete lifecycle")


if __name__ == "__main__":
    unittest.main(verbosity=2)
