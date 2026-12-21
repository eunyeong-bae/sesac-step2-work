"""할 일과 디스코드를 분류하고 승인 정책을 적용하는 비서 그래프."""

import json
import os
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, TypedDict

import aiosqlite
from dotenv import dotenv_values
from fastmcp import Client
from fastmcp.client.group import ClientGroup
from fastmcp.client.transports import StdioTransport
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, before_model
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage, HumanMessage
from langchain_typesafe import Choice, TypeSafeClassifier
from langchain_upstage import ChatUpstage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tool_policy import build_interrupt_on, select_tools

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CHECKPOINT_DB = HERE / "checkpoint.db"
LOG_FILE = HERE / "mcp_server.log"
CHOICES = {
    "유형": Choice(
        instructions="현재 사용자 요청을 기준에 맞는 유형 하나로 분류하세요. 생략된 대상은 최근 대화를 참고합니다. 할 일·일정 정보와 디스코드 작업이 모두 필요하면 '일정과 디스코드 함께'를 선택하세요.",
        criteria={
            "일정·할 일": "디스코드 작업 없이 할 일이나 공휴일을 다루는 요청",
            "디스코드": "할 일 정보 없이 채널을 읽거나 요약하거나 메시지를 보내는 요청",
            "일정과 디스코드 함께": "할 일·일정 정보와 디스코드 작업이 모두 필요한 요청",
            "일반 대화": "위 도구가 필요 없는 일반적인 대화",
        },
    )
}
ROUTES = {"일정·할 일": "schedule", "디스코드": "discord", "일정과 디스코드 함께": "schedule_discord", "일반 대화": "general"}
SCHEDULE = {"assistant_add_todo", "assistant_list_todos", "assistant_update_todo", "assistant_delete_todo", "assistant_find_public_holidays", "assistant_days_until"}
DISCORD = {"discord_discord_list_channels", "discord_discord_read_messages", "discord_discord_add_reaction", "discord_discord_send_message"}


@before_model(can_jump_to=["end"])
def refuse_message_deletion(state, runtime):
    """명시적인 디스코드 메시지 삭제 요청은 도구 없이 안내합니다."""
    last = state["messages"][-1]
    if not isinstance(last, HumanMessage) or not isinstance(last.content, str):
        return None
    text = last.content
    if any(word in text for word in ("메시지", "채팅", "대화", "글")) and any(word in text for word in ("삭제", "지워", "지우", "제거", "없애")):
        return {"messages": [AIMessage(content="디스코드 메시지 삭제 도구가 없어 삭제할 수 없습니다.")], "jump_to": "end"}
    return None


class AssistantState(TypedDict):
    messages: Annotated[list, add_messages]
    request_type: str
    classification_probabilities: dict[str, float]


def classification_context(messages):
    """최근 사용자와 비서의 글 2~3턴 및 현재 요청만 분류에 사용합니다."""
    conversation = [m for m in messages if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls and isinstance(m.content, str) and m.content)]
    if not conversation or not isinstance(conversation[-1], HumanMessage):
        raise ValueError("분류할 사용자 요청이 없습니다.")
    previous = conversation[:-1]
    user_positions = [i for i, item in enumerate(previous) if isinstance(item, HumanMessage)]
    if len(user_positions) > 3:
        previous = previous[user_positions[-3]:]
    lines = [f"{'사용자' if isinstance(m, HumanMessage) else '비서'}: {m.content}" for m in previous]
    return "최근 대화:\n" + ("\n".join(lines) or "(없음)") + f"\n현재 사용자 요청: {conversation[-1].content}"


def build_graph(tools, checkpointer, jev, llm, alert_channel_id, guild_id):
    """허용한 도구와 부모 체크포인터로 선택된 네 비서를 연결합니다."""
    allowed = select_tools(tools)
    prompt = f"""당신은 디스코드 스터디 비서입니다. 오늘은 {date.today().isoformat()}입니다.
사용자 요청과 앞 대화를 참고하고 대상이 불분명하면 질문합니다. 도구 결과에 없는 내용을 꾸며내지 마세요.
할 일 변경은 승인 결과를 기다리며 거절되면 재시도하지 않습니다. 디스코드 메시지만 삭제해 달라는 요청은 도구를 호출하거나 추가 정보를 묻지 말고 '디스코드 메시지 삭제 도구가 없어 삭제할 수 없습니다.'라고 바로 답합니다. 실제 하지 않은 확인이나 실패를 주장하지 않습니다.
연습 서버(길드) ID는 {guild_id}입니다. 채널 이름을 ID로 바꿀 때 이 서버 ID로 채널 목록을 조회합니다. 알림 채널 ID는 {alert_channel_id}입니다.
채널 메시지를 읽어 요약할 때는 읽은 메시지에 👀 반응을 답니다. 사용자가 요약의 줄 수를 지정하면 정확히 그 줄 수로 핵심 내용을 묶어 답합니다. 승인 거절된 작업은 다시 실행하지 마세요."""

    def make_agent(names):
        chosen = [item for item in allowed if item.name in names]
        interrupts = {name: setting for name, setting in build_interrupt_on(alert_channel_id).items() if name in names}
        middleware = [refuse_message_deletion] if names & DISCORD else []
        if interrupts:
            middleware.append(HumanInTheLoopMiddleware(interrupt_on=interrupts, description_prefix="실행 전에 승인이 필요합니다"))
        return create_agent(llm, tools=chosen, system_prompt=prompt, middleware=middleware)

    async def classify(state):
        response = await jev.ainvoke({"state": classification_context(state["messages"]), "questions": CHOICES})
        answer = response.choices["유형"]
        if answer.choice not in ROUTES:
            raise ValueError("알 수 없는 분류 결과입니다.")
        return {"request_type": answer.choice, "classification_probabilities": answer.probabilities}

    builder = StateGraph(AssistantState)
    builder.add_node("classify", classify)
    builder.add_node("schedule", make_agent(SCHEDULE))
    builder.add_node("discord", make_agent(DISCORD))
    builder.add_node("schedule_discord", make_agent(SCHEDULE | DISCORD))
    builder.add_node("general", make_agent(set()))
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", lambda state: state["request_type"], ROUTES)
    for node in ROUTES.values():
        builder.add_edge(node, END)
    return builder.compile(checkpointer=checkpointer)


@asynccontextmanager
async def open_graph(todo_db=None, checkpoint_db=CHECKPOINT_DB, tool_transform=None):
    """MCP 연결과 SQLite 체크포인터를 그래프 사용 동안 유지합니다."""
    env = dotenv_values(ROOT / ".env")
    values = {name: os.getenv(name) or env.get(name) for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY", "DISCORD_TOKEN", "DISCORD_ALERT_CHANNEL_ID")}
    missing = [name for name, value in values.items() if not value or not value.strip()]
    if missing:
        raise ValueError(f"필요한 환경변수 설정이 없습니다: {', '.join(missing)}")
    servers = json.loads((HERE / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    assistant = dict(servers["assistant"])
    if todo_db is not None:
        assistant["env"] = {"ASSISTANT_TODO_DB": str(todo_db)}
    discord = dict(servers["discord"])
    discord["env"] = {**discord.get("env", {}), "DISCORD_TOKEN": values["DISCORD_TOKEN"]}
    group = ClientGroup({
        "assistant": Client(StdioTransport(**assistant, cwd=str(HERE), log_file=LOG_FILE), timeout=120),
        "discord": Client(StdioTransport(**discord, cwd=str(HERE), log_file=LOG_FILE), timeout=120),
    })
    llm = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", api_key=values["UPSTAGE_API_KEY"], temperature=0)
    jev = TypeSafeClassifier(model="jev", api_key=values["TIMELY_API_KEY"], base_url="https://api.timelyrouter.ai")
    async with aiosqlite.connect(checkpoint_db) as conn, group, MCPAdapter(group) as adapter:
        tools = await adapter.list_tools()
        if tool_transform:
            tools = tool_transform(tools, values["DISCORD_ALERT_CHANNEL_ID"])
        graph = build_graph(tools, AsyncSqliteSaver(conn), jev, llm, values["DISCORD_ALERT_CHANNEL_ID"], discord["env"]["DISCORD_ALLOWED_GUILDS"])
        yield graph, group, values["DISCORD_ALERT_CHANNEL_ID"]
