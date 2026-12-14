"""Dispatch validated tool calls to trusted MCP Runtime services."""

from typing import Any

from jsonschema import Draft202012Validator

from app.tools.registry import ToolRegistry


class ToolDispatcher:
    """Validate and dispatch calls to registered MCP tools."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    async def dispatch(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        """Validate arguments and execute a registered MCP tool."""

        if not isinstance(name, str) or not name:
            raise ValueError("tool name is required")

        if arguments is None:
            arguments = {}

        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")

        registered = self.registry.get(name)

        validator = Draft202012Validator(
            registered.input_schema
        )

        errors = sorted(
            validator.iter_errors(arguments),
            key=lambda error: list(error.path),
        )

        if errors:
            details = "; ".join(
                error.message for error in errors
            )
            raise ValueError(
                f"Invalid arguments for {name}: {details}"
            )

        return await registered.client.call_tool(
            name=name,
            arguments=arguments,
        )
