"""MaaS LLM configuration."""

from app.core.env import ENV_FILE  # noqa: F401

import os

MAAS_BASE_URL = os.getenv(
    "ZHIYING_MAAS_BASE_URL",
    "https://api.modelarts-maas.com/openai/v1",
)

MAAS_MODEL = os.getenv(
    "ZHIYING_MAAS_MODEL",
    "glm-5.3",
)

MAAS_API_KEY = os.getenv("ZHIYING_MAAS_API_KEY")

LLM_REQUEST_TIMEOUT = float(
    os.getenv("ZHIYING_LLM_REQUEST_TIMEOUT", "60")
)


def validate_llm_config() -> None:
    """Validate required MaaS configuration."""
    if not MAAS_BASE_URL.startswith("https://"):
        raise ValueError("MAAS_BASE_URL must use HTTPS")

    if not MAAS_MODEL:
        raise ValueError("MAAS_MODEL is required")

    if not MAAS_API_KEY:
        raise RuntimeError(
            "Missing environment variable: ZHIYING_MAAS_API_KEY"
        )

    if LLM_REQUEST_TIMEOUT <= 0:
        raise ValueError("LLM_REQUEST_TIMEOUT must be positive")
