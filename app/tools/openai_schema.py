"""Convert registered MCP tools to OpenAI Function Calling schemas."""

from copy import deepcopy
from typing import Any

from app.tools.registry import RegisteredTool, ToolRegistry


def to_openai_tool(
    tool: RegisteredTool,
) -> dict[str, Any]:
    """Convert one registered MCP tool to OpenAI tool format."""

    if not tool.name:
        raise ValueError("tool name is required")

    if (
        not isinstance(tool.input_schema, dict)
        or tool.input_schema.get("type") != "object"
    ):
        raise ValueError(
            f"Tool schema must be an object: {tool.name}"
        )

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": deepcopy(tool.input_schema),
        },
    }


def registry_to_openai_tools(
    registry: ToolRegistry,
) -> list[dict[str, Any]]:
    """Convert all registered MCP tools to OpenAI tool format."""

    return [
        to_openai_tool(tool)
        for tool in registry.list_tools()
    ]