"""Application configuration."""

from app.core.env import ENV_FILE  # noqa: F401

import os

GATEWAY_URL = os.getenv(
    "ZHIYING_GATEWAY_URL",
    "https://zhiying-decision-gw-defaultgw-hbstezdgmn.cn-southwest-2.huaweicloud-agentarts.com/mcp",
)

HUAWEICLOUD_REGION = os.getenv(
    "HUAWEICLOUD_REGION",
    "cn-southwest-2",
)

ZHIYING_KNOWLEDGE_BASE_ID = int(
    os.getenv("ZHIYING_KNOWLEDGE_BASE_ID", "4")
)

if ZHIYING_KNOWLEDGE_BASE_ID <= 0:
    raise ValueError(
        "ZHIYING_KNOWLEDGE_BASE_ID must be positive"
    )

MCP_PROTOCOL_VERSION = "2025-11-25"

MCP_REQUEST_TIMEOUT = float(
    os.getenv("MCP_REQUEST_TIMEOUT", "30")
)

MCP_SSE_READ_TIMEOUT = float(
    os.getenv("MCP_SSE_READ_TIMEOUT", "300")
)
