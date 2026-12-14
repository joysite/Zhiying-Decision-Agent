"""Verify real GLM-5.3 Function Calling support."""

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.llm.client import MaaSClient


async def main():
    client = MaaSClient()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_order_summary",
                "description": "获取电商订单经营汇总数据",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_date": {
                            "type": "string",
                            "description": "开始日期，YYYY-MM-DD",
                        },
                        "end_date": {
                            "type": "string",
                            "description": "结束日期，YYYY-MM-DD",
                        },
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        }
    ]

    print("========== REAL GLM-5.3 TOOL CALLING ==========")

    result = await client.chat_with_tools(
        messages=[
            {
                "role": "user",
                "content": "请查询当前全部订单的经营汇总数据。",
            }
        ],
        tools=tools,
        tool_choice="auto",
    )

    print("Role:", result.get("role"))
    print("Content:", result.get("content"))

    tool_calls = result.get("tool_calls", [])

    print("Tool calls:", len(tool_calls))

    for call in tool_calls:
        function = call.get("function", {})
        print("Tool name:", function.get("name"))

        arguments = function.get("arguments", "{}")
        parsed_arguments = json.loads(arguments)

        print(
            "Arguments:",
            json.dumps(
                parsed_arguments,
                ensure_ascii=False,
            ),
        )

        assert function.get("name") == "get_order_summary"

    if tool_calls:
        print("PASS: GLM-5.3 returned tool_calls")
    else:
        print("INFO: GLM-5.3 returned a normal assistant response")
        print("Function Calling capability not demonstrated in this request")


if __name__ == "__main__":
    asyncio.run(main())
