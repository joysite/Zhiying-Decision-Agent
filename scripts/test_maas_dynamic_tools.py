"""Test GLM-5.3 tool selection using all discovered MCP tools."""

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.llm.client import MaaSClient
from app.tools.loader import load_default_registry
from app.tools.openai_schema import registry_to_openai_tools


TEST_CASES = [
    {
        "question": "请查询当前全部订单的经营汇总数据。",
        "expected_tool": "get_order_summary",
    },
    {
        "question": (
            "请在电商经营诊断知识库中检索 GMV 下降的历史案例，"
            "并返回相关文档片段。"
        ),
        "expected_tool": "knowledge_search",
    },
    {
        "question": "请检查数据库中 orders 订单表的数据质量。",
        "expected_tool": "inspect_data",
    },
]


async def main():
    print("========== LOAD REAL MCP TOOLS ==========")

    registry = await load_default_registry()
    tools = registry_to_openai_tools(registry)

    print("Registered tools:", len(tools))

    assert len(tools) == 8, (
        f"Expected 8 tools, got {len(tools)}"
    )

    client = MaaSClient()
    passed = 0

    print("\n========== GLM-5.3 DYNAMIC TOOL SELECTION ==========")

    for index, case in enumerate(TEST_CASES, start=1):
        print(f"\n----- Test {index} -----")
        print("Question:", case["question"])

        result = await client.chat_with_tools(
            messages=[
                {
                    "role": "user",
                    "content": case["question"],
                }
            ],
            tools=tools,
            temperature=0.0,
            tool_choice="auto",
        )

        tool_calls = result.get("tool_calls") or []

        print("Returned tool calls:", len(tool_calls))

        if not tool_calls:
            print("FAIL: No tool call returned")
            print("Assistant content:", result.get("content"))
            continue

        selected_names = []

        for call in tool_calls:
            function = call.get("function", {})
            name = function.get("name")
            arguments = function.get("arguments", "{}")

            print("Selected tool:", name)

            try:
                parsed_arguments = json.loads(arguments)
            except (TypeError, json.JSONDecodeError) as exc:
                print("FAIL: Invalid arguments JSON:", exc)
                continue

            print(
                "Arguments:",
                json.dumps(parsed_arguments, ensure_ascii=False),
            )

            if not isinstance(parsed_arguments, dict):
                print("FAIL: Arguments must be a JSON object")
                continue

            selected_names.append(name)

        if case["expected_tool"] in selected_names:
            print("PASS: Expected tool selected")
            passed += 1
        else:
            print(
                "FAIL: Expected",
                case["expected_tool"],
                "but received",
                selected_names,
            )

    print("\n========== SUMMARY ==========")
    print(f"Passed: {passed}/{len(TEST_CASES)}")

    if passed == len(TEST_CASES):
        print("PASS: GLM-5.3 dynamic tool selection")
    else:
        print("FAIL: Some tool selections need investigation")


if __name__ == "__main__":
    asyncio.run(main())
