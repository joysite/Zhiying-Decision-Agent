"""Interactive entry point for Zhiying Decision Agent."""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.orchestrator import Orchestrator
from app.llm.client import MaaSClient
from app.llm.config import validate_llm_config
from app.tools.dispatcher import ToolDispatcher
from app.tools.loader import load_default_registry

def read_user_message() -> str | None:
    """Read a multi-line user message. Return None when exiting."""

    print("输入多行问题，单独输入 END 提交；输入 exit/quit 退出。")

    lines: list[str] = []

    while True:
        try:
            prompt = "你：" if not lines else "… "
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return None

        # Allow exit commands before any meaningful content.
        if (
            not any(part.strip() for part in lines)
            and line.strip().lower() in {"exit", "quit"}
        ):
            print("再见。")
            return None

        if line.strip() == "END":
            return "\n".join(lines).strip()

        lines.append(line)

async def main() -> None:
    print("=" * 60)
    print("智营决策 | Zhiying Decision")
    print("=" * 60)

    validate_llm_config()

    print("\n[1/3] Connecting to MCP Runtimes...")

    registry = await load_default_registry()

    tools = registry.list_tools()

    print(f"PASS: discovered {len(tools)} tools")

    for tool in tools:
        print(f"  [{tool.service}] {tool.name}")

    print("\n[2/3] Initializing Agent...")

    dispatcher = ToolDispatcher(registry)
    llm_client = MaaSClient()

    orchestrator = Orchestrator(
        registry=registry,
        dispatcher=dispatcher,
        llm_client=llm_client,
    )

    print("PASS: Agent initialized")
    print("\n[3/3] Ready.")
    print("输入中文问题开始对话，输入 exit 退出。\n")

    while True:
        user_message = read_user_message()

        if user_message is None:
            break

        if not user_message:
            continue

        try:
            print("\n智营决策：正在分析...\n")

            answer = await orchestrator.run(user_message)

            print(answer)
            print()

        except Exception as exc:
            print(f"\n请求失败：{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    asyncio.run(main())
