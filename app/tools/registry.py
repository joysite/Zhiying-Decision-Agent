"""Dynamic registry for tools discovered from MCP Runtime services."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from mcp.types import Tool

from app.mcp.runtime_client import RuntimeMCPClient


@dataclass(frozen=True)
class RegisteredTool:
    """A tool discovered from a trusted MCP Runtime."""

    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None
    service: str
    client: RuntimeMCPClient


class ToolRegistry:
    """Registry of tools exposed by trusted MCP Runtime services."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        service: str,
        client: RuntimeMCPClient,
        tools: list[Tool],
    ) -> None:
        """Register tools atomically from one Runtime."""

        if not service:
            raise ValueError("service name is required")

        pending: dict[str, RegisteredTool] = {}

        # Phase 1: validate the entire batch without mutating state.
        for tool in tools:
            if not tool.name:
                raise ValueError("tool name is required")

            if tool.name in self._tools or tool.name in pending:
                raise ValueError(
                    f"Duplicate tool name: {tool.name}"
                )

            schema = deepcopy(tool.inputSchema)

            if not isinstance(schema, dict):
                raise ValueError(
                    f"Invalid input schema: {tool.name}"
                )

            if schema.get("type") != "object":
                raise ValueError(
                    f"Tool schema must be an object: {tool.name}"
                )

            pending[tool.name] = RegisteredTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=schema,
                output_schema=deepcopy(tool.outputSchema),
                service=service,
                client=client,
            )

        # Phase 2: commit only after all tools pass validation.
        self._tools.update(pending)

    def get(self, name: str) -> RegisteredTool:
        """Get a registered tool by name."""

        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(
                f"Tool is not registered: {name}"
            ) from exc

    def list_tools(self) -> list[RegisteredTool]:
        """Return all registered tools."""

        return list(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
