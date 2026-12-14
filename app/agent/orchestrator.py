"""Execute individual LLM-requested MCP tool calls."""

import json
import time
from typing import Any

from app.agent.parameters import normalize_tool_arguments
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tool_results import serialize_tool_result
from app.core.config import ZHIYING_KNOWLEDGE_BASE_ID
from app.tools.dispatcher import ToolDispatcher
from app.tools.registry import ToolRegistry
from app.tools.openai_schema import registry_to_openai_tools


class Orchestrator:
    """Coordinate a single LLM-requested tool execution."""

    def __init__(
        self,
        registry: ToolRegistry,
        dispatcher: ToolDispatcher,
        knowledge_base_id: int = ZHIYING_KNOWLEDGE_BASE_ID,
        llm_client: Any | None = None,
        max_rounds: int = 5,
        max_tool_calls: int = 8,
    ) -> None:
        if max_rounds <= 0:
            raise ValueError("max_rounds must be positive")

        if max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be positive")

        self.registry = registry
        self.dispatcher = dispatcher
        self.knowledge_base_id = knowledge_base_id
        self.llm_client = llm_client
        self.max_rounds = max_rounds
        self.max_tool_calls = max_tool_calls

    @staticmethod
    def _error_summary(exc: Exception) -> str:
        """Return a safe error summary without exposing exception details."""
        return type(exc).__name__

    def _log_tool_result(
        self,
        index: int,
        total: int | None,
        service: str,
        name: str,
        status: str,
        duration: float,
        error: str | None = None,
    ) -> None:
        label = (
            f"[TOOL {index}/{total}]"
            if total is not None
            else f"[TOOL {index}]"
        )
        print(
            f"{label} "
            f"service={service} "
            f"name={name} "
            f"status={status} "
            f"duration={duration:.2f}s"
        )
        if error:
            print(f"  error={error}")

    async def execute_tool_call(
        self,
        tool_call: dict[str, Any],
        *,
        stats: dict[str, int] | None = None,
        call_index: int = 1,
        call_total: int = 1,
    ) -> dict[str, str]:
        """Validate, execute and serialize one tool call."""

        started = time.perf_counter()
        name = "unknown"
        service = "unknown"
        status = "FAILED"
        error = None

        if stats is not None:
            stats["total"] += 1

        try:
            if not isinstance(tool_call, dict):
                raise ValueError("tool_call must be an object")

            tool_call_id = tool_call.get("id")
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise ValueError("tool_call id is required")

            if tool_call.get("type") != "function":
                raise ValueError("unsupported tool_call type")

            function = tool_call.get("function")
            if not isinstance(function, dict):
                raise ValueError("tool_call function must be an object")

            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("tool name is required")

            raw_arguments = function.get("arguments")
            if not isinstance(raw_arguments, str):
                raise ValueError("tool arguments must be a JSON string")

            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "tool arguments contain invalid JSON"
                ) from exc

            if not isinstance(arguments, dict):
                raise ValueError(
                    "tool arguments must be a JSON object"
                )

            # Reject unknown tools before normalization or execution.
            registered = self.registry.get(name)
            service_value = getattr(registered, "service", "unknown")
            if isinstance(service_value, str) and service_value:
                service = service_value

            normalized = normalize_tool_arguments(
                name=name,
                arguments=arguments,
                knowledge_base_id=self.knowledge_base_id,
            )

            result = await self.dispatcher.dispatch(
                name=name,
                arguments=normalized,
            )

            # MCP isError is a failed tool result, even though dispatch
            # itself completed normally. Preserve it for the LLM.
            if getattr(result, "isError", False) is True:
                error = "MCP tool returned isError=true"
            else:
                status = "SUCCESS"

            return serialize_tool_result(
                tool_call_id=tool_call_id,
                result=result,
            )

        except Exception as exc:
            error = self._error_summary(exc)
            raise

        finally:
            duration = time.perf_counter() - started

            if stats is not None:
                if status == "SUCCESS":
                    stats["success"] += 1
                else:
                    stats["failed"] += 1

            self._log_tool_result(
                index=call_index,
                total=call_total,
                service=service,
                name=name,
                status=status,
                duration=duration,
                error=error,
            )

    async def execute_tool_calls(
        self,
        assistant_message: dict[str, Any],
        *,
        stats: dict[str, int] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        """Execute all tool calls from one assistant message."""

        if not isinstance(assistant_message, dict):
            raise ValueError("assistant_message must be an object")

        if assistant_message.get("role") != "assistant":
            raise ValueError("message role must be assistant")

        tool_calls = assistant_message.get("tool_calls")

        if not isinstance(tool_calls, list) or not tool_calls:
            raise ValueError("assistant message must contain tool_calls")

        # Validate the batch structure before executing any tool.
        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                raise ValueError("tool_call must be an object")

            if not isinstance(tool_call.get("id"), str) or not tool_call["id"]:
                raise ValueError("tool_call id is required")

            if tool_call.get("type") != "function":
                raise ValueError("unsupported tool_call type")

            function = tool_call.get("function")
            if not isinstance(function, dict):
                raise ValueError("tool_call function must be an object")

            if not isinstance(function.get("name"), str) or not function["name"]:
                raise ValueError("tool name is required")

            if not isinstance(function.get("arguments"), str):
                raise ValueError("tool arguments must be a JSON string")

        tool_messages = []

        for index, tool_call in enumerate(tool_calls, start=1):
            if stats is not None:
                call_index = stats["total"] + 1
                call_total = None
            else:
                call_index = index
                call_total = len(tool_calls)

            tool_message = await self.execute_tool_call(
                tool_call,
                stats=stats,
                call_index=call_index,
                call_total=call_total,
            )
            tool_messages.append(tool_message)
        return assistant_message, tool_messages

    async def run(self, user_message: str) -> str:
        """Run one request and always print its tool execution summary."""

        stats = {
            "total": 0,
            "success": 0,
            "failed": 0,
        }

        print("[REQUEST] 开始处理用户请求")

        try:
            return await self._run_with_stats(
                user_message,
                stats,
            )
        finally:
            print("[REQUEST SUMMARY]")
            print(f"  tool_calls={stats['total']}")
            print(f"  success={stats['success']}")
            print(f"  failed={stats['failed']}")

    async def _run_with_stats(
        self,
        user_message: str,
        stats: dict[str, int],
    ) -> str:
        """Run a complete multi-round tool-calling conversation."""

        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("user_message must be a non-empty string")

        if self.llm_client is None:
            raise RuntimeError("LLM client is not configured")

        tools = registry_to_openai_tools(self.registry)

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ]

        tool_call_count = 0

        for round_index in range(self.max_rounds):
            assistant_message = await self.llm_client.chat_with_tools(
                messages=messages,
                tools=tools,
                temperature=0.0,
                max_tokens=4096,
                tool_choice="auto",
            )

            if not isinstance(assistant_message, dict):
                raise ValueError("LLM response must be an object")

            tool_calls = assistant_message.get("tool_calls")

            # No tool calls: this is the final assistant response.
            if tool_calls is None:
                content = assistant_message.get("content")

                if not isinstance(content, str):
                    raise ValueError(
                        "LLM final response content must be a string"
                    )

                if not content.strip():
                    finish_reason = assistant_message.get(
                        "_finish_reason", "unknown"
                    )
                    usage = assistant_message.get("_usage")
                    if not isinstance(usage, dict):
                        usage = {}

                    print(
                        "[LLM-DIAG] "
                        f"finish_reason={finish_reason} "
                        "content_chars=0 "
                        f"tool_calls={0 if tool_calls is None else len(tool_calls)} "
                        f"prompt_tokens={usage.get('prompt_tokens', 'unknown')} "
                        f"completion_tokens={usage.get('completion_tokens', 'unknown')} "
                        f"total_tokens={usage.get('total_tokens', 'unknown')}"
                    )

                    raise RuntimeError(
                        "LLM returned an empty final response "
                        f"(finish_reason={finish_reason})"
                    )

                usage = assistant_message.get("_usage")
                if not isinstance(usage, dict):
                    usage = {}

                print(
                    "[LLM-DIAG] "
                    f"finish_reason={assistant_message.get('_finish_reason', 'unknown')} "
                    f"content_chars={len(content)} "
                    f"tool_calls=0 "
                    f"prompt_tokens={usage.get('prompt_tokens', 'unknown')} "
                    f"completion_tokens={usage.get('completion_tokens', 'unknown')} "
                    f"total_tokens={usage.get('total_tokens', 'unknown')}"
                )

                messages.append({
                    key: value
                    for key, value in assistant_message.items()
                    if key not in {"_finish_reason", "_usage"}
                })
                return content

            if not isinstance(tool_calls, list) or not tool_calls:
                raise ValueError("LLM tool_calls must be a non-empty list")

            # Do not execute tools if there is no remaining model round
            # to consume their results and produce a final answer.
            if round_index == self.max_rounds - 1:
                raise RuntimeError(
                    "Maximum model rounds reached before final answer"
                )

            # Check the entire batch before executing any tool.
            if tool_call_count + len(tool_calls) > self.max_tool_calls:
                raise RuntimeError(
                    "Maximum tool call limit exceeded"
                )

            original_message, tool_messages = (
                await self.execute_tool_calls(
                    assistant_message,
                    stats=stats,
                )
            )

            # Internal MaaS metadata must not enter the next LLM request.
            model_message = {
                key: value
                for key, value in original_message.items()
                if key not in {"_finish_reason", "_usage"}
            }

            messages.append(model_message)
            messages.extend(tool_messages)

            tool_call_count += len(tool_calls)

        raise RuntimeError("Maximum model rounds reached")