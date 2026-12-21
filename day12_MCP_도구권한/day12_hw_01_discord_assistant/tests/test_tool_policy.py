"""실제 도구 목록과 가짜 메시지 전송으로 승인 정책을 확인합니다."""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from fastmcp import Client
from fastmcp.client.group import ClientGroup
from fastmcp.client.transports import StdioTransport
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from tool_policy import POLICY, SEND_TOOL, build_interrupt_on, select_tools

REPOSITORY_DIR = HERE.parents[2]
ALERT = "123456789012345678"
OTHER = "987654321098765432"


class ScriptedModel(FakeMessagesListChatModel):
    """정해진 도구 요청을 반환하며 실제 모델을 호출하지 않습니다."""

    def bind_tools(self, tools, **kwargs):
        return self


async def show_actual_tools():
    token = os.getenv("DISCORD_TOKEN") or dotenv_values(REPOSITORY_DIR / ".env").get("DISCORD_TOKEN")
    if not token:
        raise ValueError("저장소 최상위 .env의 DISCORD_TOKEN 설정이 필요합니다.")
    servers = json.loads((HERE / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    with tempfile.TemporaryDirectory(prefix="policy_test_") as directory:
        assistant = dict(servers["assistant"])
        assistant["env"] = {"ASSISTANT_TODO_DB": str(Path(directory) / "todos.db")}
        discord = dict(servers["discord"])
        discord["env"] = {**discord["env"], "DISCORD_TOKEN": token}
        group = ClientGroup({
            "assistant": Client(StdioTransport(**assistant, cwd=str(HERE), log_file=HERE / "mcp_server.log"), timeout=120),
            "discord": Client(StdioTransport(**discord, cwd=str(HERE), log_file=HERE / "mcp_server.log"), timeout=120),
        })
        async with group:
            actual_tools = await group.list_tools()
            selected = select_tools(actual_tools)
            names = {item.name for item in selected}
            print("=== 모델에 넘길 도구 ===")
            for item in selected:
                print(item.name)
            print("\n=== 승인 대상 도구 ===")
            for name in build_interrupt_on(ALERT):
                print(name)
            forbidden = {name for name, policy in POLICY.items() if policy == "금지"}
            assert not names & forbidden
            assert all(name in POLICY and POLICY[name] != "금지" for name in names)
            assert "discord_discord_reply_message" not in names
            print("\n금지 도구와 표에 없는 도구가 전달됐는지: 아니요")
            try:
                select_tools([item for item in actual_tools if item.name != "assistant_list_todos"])
            except ValueError as error:
                assert "assistant_list_todos" in str(error)
                print("허용 도구가 없을 때: 오류 확인")
            else:
                raise AssertionError("없는 허용 도구를 감지하지 못했습니다.")


def test_interrupts():
    calls = []

    @tool(SEND_TOOL)
    def fake_send(channel_id: str = "", content: str = "") -> str:
        """디스코드 전송 대신 호출 여부만 기록합니다."""
        calls.append((channel_id, content))
        return "가짜 전송 완료"

    def agent_for(args):
        model = ScriptedModel(responses=[
            AIMessage(content="", tool_calls=[{"name": SEND_TOOL, "args": args, "id": "call-test"}]),
            AIMessage(content="테스트 종료"),
        ])
        return create_agent(model, tools=[fake_send], middleware=[HumanInTheLoopMiddleware(interrupt_on=build_interrupt_on(ALERT))], checkpointer=InMemorySaver())

    def run_case(channel_id, thread):
        args = {"content": "테스트"}
        if channel_id is not None:
            args["channel_id"] = channel_id
        agent = agent_for(args)
        config = {"configurable": {"thread_id": thread}}
        result = agent.invoke({"messages": [{"role": "user", "content": "테스트"}]}, config)
        return agent, config, result

    print("\n=== 가짜 도구와 실제 승인 미들웨어 확인 ===")
    _, _, result = run_case(ALERT, "alert")
    assert not result.get("__interrupt__") and calls == [(ALERT, "테스트")]
    print("알림 채널: 승인 없이 가짜 도구 실행")

    agent, config, result = run_case(OTHER, "other")
    assert result.get("__interrupt__") and calls == [(ALERT, "테스트")]
    print("다른 채널: 승인 대기, 실행 전")
    agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": "사용자가 거절했습니다."}]}), config)
    assert calls == [(ALERT, "테스트")]
    print("다른 채널 거절 후: 실행되지 않음")

    _, _, result = run_case(None, "missing")
    assert result.get("__interrupt__") and calls == [(ALERT, "테스트")]
    print("채널 ID 없음: 승인 대기")

    for value in (None, "", "   "):
        try:
            build_interrupt_on(value)
        except ValueError:
            continue
        raise AssertionError("알림 채널 ID가 없는데 정책이 생성됐습니다.")
    print("알림 채널 설정 없음: 오류 확인")
    print("실제 디스코드에는 메시지를 보내지 않았습니다.")


if __name__ == "__main__":
    asyncio.run(show_actual_tools())
    test_interrupts()
