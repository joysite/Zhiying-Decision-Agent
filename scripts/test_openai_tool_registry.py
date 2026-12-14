"""Verify conversion of real MCP Runtime tools to OpenAI schemas."""

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.tools.loader import load_default_registry
from app.tools.openai_schema import registry_to_openai_tools


async def main():
    registry = await load_default_registry()
    tools = registry_to_openai_tools(registry)

    print("========== OPENAI TOOL REGISTRY ==========")
    print("Total tools:", len(tools))

    for tool in tools:
        function = tool["function"]
        parameters = function["parameters"]

        assert tool["type"] == "function"
        assert parameters["type"] == "object"

        print(
            f"\n[{function['name']}]"
            f"\nDescription: {function['description']}"
            f"\nProperties: "
            f"{list(parameters.get('properties', {}).keys())}"
            f"\nRequired: {parameters.get('required', [])}"
        )

    names = [item["function"]["name"] for item in tools]

    assert len(tools) == 8, f"Expected 8 tools, got {len(tools)}"
    assert len(names) == len(set(names)), "Duplicate tool names"

    serialized = json.dumps(tools, ensure_ascii=False)
    assert serialized

    print("\nPASS: All 8 MCP tools converted")
    print("PASS: Function schema structure valid")
    print("PASS: Tool names unique")
    print("PASS: JSON serialization successful")


if __name__ == "__main__":
    asyncio.run(main())