
"""OpenAI-compatible MaaS chat client."""

from typing import Any

import httpx

from app.llm.config import (
    LLM_REQUEST_TIMEOUT,
    MAAS_API_KEY,
    MAAS_BASE_URL,
    MAAS_MODEL,
)


class MaaSClient:
    """Async client for Huawei Cloud MaaS."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = MAAS_BASE_URL,
        model: str = MAAS_MODEL,
        timeout: float = LLM_REQUEST_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key or MAAS_API_KEY
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.transport = transport

        if not self.api_key:
            raise RuntimeError("MaaS API key is required")

        if not self.base_url.startswith("https://"):
            raise ValueError("MaaS endpoint must use HTTPS")

        if not self.model:
            raise ValueError("MaaS model is required")

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        """Send a chat completion request."""
        if not messages:
            raise ValueError("messages cannot be empty")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        async with httpx.AsyncClient(
            transport=self.transport,
            timeout=self.timeout,
        ) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

            response.raise_for_status()
            data = response.json()

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                "Invalid MaaS chat completion response"
            ) from exc


    async def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """Send a chat completion request with function tools."""

        if not messages:
            raise ValueError("messages cannot be empty")

        if not isinstance(tools, list):
            raise ValueError("tools must be a list")

        if tool_choice not in ("auto", "none"):
            raise ValueError(
                "tool_choice must be 'auto' or 'none'"
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "tools": tools,
            "tool_choice": tool_choice,
        }

        async with httpx.AsyncClient(
            transport=self.transport,
            timeout=self.timeout,
        ) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

            response.raise_for_status()
            data = response.json()

        try:
            choice = data["choices"][0]
            message = choice["message"]

            if not isinstance(message, dict):
                raise TypeError("message must be an object")

            result = dict(message)
            result["_finish_reason"] = choice.get(
                "finish_reason", "unknown"
            )
            result["_usage"] = data.get("usage")

            content = message.get("content")
            reasoning_content = message.get("reasoning_content")

            if (
                not isinstance(content, str) or not content.strip()
            ) and not message.get("tool_calls"):
                print(
                    "[MAAS-RESPONSE-DIAG] "
                    f"message_keys={sorted(message.keys())} "
                    f"content_type={type(content).__name__} "
                    f"content_chars={len(content) if isinstance(content, str) else 'N/A'} "
                    f"reasoning_content_type={type(reasoning_content).__name__} "
                    f"reasoning_content_chars="
                    f"{len(reasoning_content) if isinstance(reasoning_content, str) else 'N/A'} "
                    f"finish_reason={result['_finish_reason']}"
                )

            return result

        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                "Invalid MaaS Function Calling response"
            ) from exc
