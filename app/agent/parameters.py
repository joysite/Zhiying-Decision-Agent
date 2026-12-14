"""Normalize model-generated tool arguments using trusted configuration."""

from copy import deepcopy
from typing import Any


KNOWLEDGE_TOOLS = {
    "knowledge_search",
    "knowledge_rag",
}


def normalize_tool_arguments(
    name: str,
    arguments: dict[str, Any],
    knowledge_base_id: int,
) -> dict[str, Any]:
    """Normalize arguments before dispatching an MCP tool."""

    if not isinstance(name, str) or not name:
        raise ValueError("tool name is required")

    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")

    if (
        not isinstance(knowledge_base_id, int)
        or isinstance(knowledge_base_id, bool)
        or knowledge_base_id <= 0
    ):
        raise ValueError("knowledge_base_id must be a positive integer")

    normalized = deepcopy(arguments)

    if name in KNOWLEDGE_TOOLS:
        normalized["knowledge_base_id"] = knowledge_base_id

    return normalized