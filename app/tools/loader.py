"""Load tool definitions from configured MCP Runtime services."""

from app.mcp.runtime_client import RuntimeMCPClient
from app.tools.registry import ToolRegistry


async def load_default_registry() -> ToolRegistry:
    """Discover and register tools from DataPilot and KnowledgeFlow."""

    datapilot = RuntimeMCPClient()

    knowledgeflow = RuntimeMCPClient(
        url_env="ZHIYING_KNOWLEDGEFLOW_MCP_URL",
        api_key_env="ZHIYING_KNOWLEDGEFLOW_MCP_API_KEY",
    )

    registry = ToolRegistry()

    # Discover DataPilot tools.
    datapilot_tools = await datapilot.list_tools()
    registry.register(
        service="datapilot",
        client=datapilot,
        tools=datapilot_tools,
    )

    # Discover KnowledgeFlow tools.
    knowledgeflow_tools = await knowledgeflow.list_tools()
    registry.register(
        service="knowledgeflow",
        client=knowledgeflow,
        tools=knowledgeflow_tools,
    )

    return registry
