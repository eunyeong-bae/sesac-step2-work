"""Streamlit 대화 화면 기본 예시: Solar 가 미니 비서로 대화합니다. 5단계에서 답을 만드는 자리에 4단계 그래프를 연결하고, 승인과 거절 버튼을 둡니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values
from langchain_upstage import ChatUpstage

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다


def load_env():
    """이 폴더에서 위로 올라가며 .env 와 pyproject.toml 이 함께 있는 저장소 맨 위 폴더를 찾아 그 .env 를 환경 변수로 둡니다. 없으면 가장 가까운 위쪽 .env 를 읽습니다."""
    folders = [HERE, *HERE.parents]  # 이 폴더부터 맨 위 폴더까지
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]  # 저장소 맨 위
    nearest = [folder for folder in folders if (folder / ".env").is_file()]  # 맨 위를 못 찾으면 가장 가까운 위쪽 .env
    for folder in (tops or nearest)[:1]:  # 찾은 폴더 하나의 .env 만 읽습니다
        for key, value in dotenv_values(folder / ".env").items():  # 키 이름과 값(UPSTAGE_API_KEY 등)
            if value:  # 빈 값은 쓰지 않습니다
                os.environ[key] = value


load_env()

SYSTEM_PROMPT = "너는 스터디 디스코드 서버와 내 할 일을 돕는 미니 비서다. 한국어 두세 문장으로 답한다."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1")  # 수업에서 쓰는 주소


def make_reply(messages):
    """대화 기록을 받아 비서의 답을 돌려줍니다."""
    # TODO 5단계: 아래 두 줄 대신 4단계 그래프를 부릅니다
    import asyncio
    from assistant_graph import open_graph
    from langchain_core.messages import HumanMessage

    async def run():
        async with open_graph() as (graph, _, __):
            return await graph.ainvoke(
                {"messages": [HumanMessage(content=messages[-1]["content"])]},
                {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 50},
            )

    try:
        result = asyncio.run(run())
    except Exception:
        st.session_state.approval_status = "uncertain"
        st.rerun()
    if result.get("__interrupt__"):
        interrupts = result["__interrupt__"]
        if len(interrupts) != 1:
            st.session_state.approval_status = "uncertain"
            st.rerun()
        st.session_state.pending_requests = interrupts[0].value["action_requests"]
        st.session_state.pending_decisions = []
        st.session_state.approval_status = "pending"
        st.rerun()
    replies = [m.content for m in result.get("messages", []) if m.type == "ai" and not m.tool_calls and isinstance(m.content, str) and m.content]
    return replies[-1] if replies else "완료된 답변을 찾지 못했습니다."


st.set_page_config(page_title="디스코드 미니 비서",          # 브라우저 탭에 보이는 제목
                   page_icon=":material/forum:")          # 브라우저 탭에 보이는 아이콘
st.title("디스코드 미니 비서")  # 화면 맨 위 제목
st.caption("할 일과 디스코드를 함께 관리합니다. 필요한 작업은 실행 전에 승인을 요청합니다.")

if not os.getenv("UPSTAGE_API_KEY"):  # 값을 화면에 보이지 않고 있는지만 확인합니다
    st.warning("저장소 맨 위 .env 에 UPSTAGE_API_KEY 를 적고 앱을 다시 켭니다.")
    st.stop()
later = [name for name in ("TIMELY_API_KEY", "DATA_GO_KR_KEY", "YOUTUBE_API_KEY", "DISCORD_TOKEN", "DISCORD_ALERT_CHANNEL_ID") if not os.getenv(name)]  # 그래프와 MCP 서버를 연결하면 쓰는 키
if later:
    st.info(f"저장소 맨 위 .env 에 아직 {', '.join(later)} 가 없습니다. 준비 절과 2단계를 마치면 적습니다.")

# TODO 5단계: 사이드바(st.sidebar)에 "새 대화" 버튼을 둡니다
import uuid

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex
if "pending_requests" not in st.session_state:
    st.session_state.pending_requests = []
if "pending_decisions" not in st.session_state:
    st.session_state.pending_decisions = []
if "approval_status" not in st.session_state:
    st.session_state.approval_status = "idle"
if st.sidebar.button("새 대화"):
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.pending_requests = []
    st.session_state.pending_decisions = []
    st.session_state.approval_status = "idle"

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 비서, user 는 나입니다
    st.markdown("할 일과 일정, 디스코드 채널에 대해 말로 부탁합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# TODO 5단계: 그래프가 승인 후 실행 도구 앞에서 멈추면 도구 이름과 인자, 승인과 거절 버튼을 보이고 누른 결정으로 이어 갑니다
if st.session_state.approval_status == "processing":
    st.session_state.approval_status = "uncertain"
if st.session_state.approval_status == "uncertain":
    st.warning("요청을 이어 가는 중 오류가 발생했습니다. 작업이 실행됐는지 확인한 뒤 새 대화를 시작해 주세요.")
    st.stop()

if st.session_state.pending_requests:
    import asyncio
    from assistant_graph import open_graph
    from langgraph.types import Command

    index = len(st.session_state.pending_decisions)
    request = st.session_state.pending_requests[index]
    st.subheader(f"실행 승인 ({index + 1}/{len(st.session_state.pending_requests)})")
    st.write("도구:", request["name"])
    st.json(request["args"])
    approve_col, reject_col = st.columns(2)
    approved = approve_col.button("승인", key=f"approve_{index}")
    rejected = reject_col.button("거절", key=f"reject_{index}")

    if approved or rejected:
        decision = {"type": "approve"} if approved else {"type": "reject", "message": "사용자가 실행을 거절했습니다."}
        st.session_state.pending_decisions.append(decision)
        if len(st.session_state.pending_decisions) < len(st.session_state.pending_requests):
            st.rerun()

        async def resume_graph():
            async with open_graph() as (graph, _, __):
                return await graph.ainvoke(
                    Command(resume={"decisions": st.session_state.pending_decisions}),
                    {"configurable": {"thread_id": st.session_state.thread_id}, "recursion_limit": 50},
                )

        st.session_state.approval_status = "processing"
        try:
            with st.spinner("선택한 결정을 처리하고 있습니다"):
                result = asyncio.run(resume_graph())
        except Exception:
            st.session_state.approval_status = "uncertain"
            st.rerun()
        st.session_state.pending_requests = []
        st.session_state.pending_decisions = []
        if result.get("__interrupt__"):
            interrupts = result["__interrupt__"]
            if len(interrupts) != 1:
                st.session_state.approval_status = "uncertain"
                st.rerun()
            st.session_state.pending_requests = interrupts[0].value["action_requests"]
            st.session_state.approval_status = "pending"
        else:
            replies = [m.content for m in result.get("messages", []) if m.type == "ai" and not m.tool_calls and isinstance(m.content, str) and m.content]
            st.session_state.messages.append({"role": "assistant", "content": replies[-1] if replies else "완료된 답변을 찾지 못했습니다."})
            st.session_state.approval_status = "idle"
        st.rerun()
    st.stop()

question = st.chat_input("예: 오늘 할 일 추천해 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 내 말을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 내 말 말풍선
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)  # 답 말풍선
    st.session_state.messages.append({"role": "assistant", "content": reply})  # 답도 기록에 더해 다음 화면에 다시 보입니다
