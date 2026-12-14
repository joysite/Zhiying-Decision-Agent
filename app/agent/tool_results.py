"""Serialize MCP tool results into OpenAI tool messages."""

import json
from typing import Any


def serialize_tool_result(
    tool_call_id: str,
    result: Any,
) -> dict[str, str]:
    """Convert an MCP CallToolResult into an OpenAI tool message."""

    if not isinstance(tool_call_id, str) or not tool_call_id:
        raise ValueError("tool_call_id is required")

    is_error = getattr(result, "isError", False)

    if not isinstance(is_error, bool):
        raise ValueError("MCP result isError must be a boolean")

    structured_content = getattr(
        result,
        "structuredContent",
        None,
    )

    content_blocks = getattr(result, "content", [])

    if not isinstance(content_blocks, list):
        raise ValueError("MCP result content must be a list")

    payload: dict[str, Any] = {
        "isError": is_error,
        "structuredContent": structured_content,
        "content": content_blocks,
    }

    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            default=lambda value: (
                value.model_dump(mode="json")
                if hasattr(value, "model_dump")
                else str(value)
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Unable to serialize MCP tool result"
        ) from exc

    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": serialized,
    }