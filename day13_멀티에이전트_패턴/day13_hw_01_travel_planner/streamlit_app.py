"""Streamlit 대화 화면 기본 예시: Solar 가 여행 계획 도우미로 대화합니다. 5단계에서 답을 만드는 자리에 3단계 수퍼바이저를 연결합니다.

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

SYSTEM_PROMPT = "너는 여행 계획 도우미다. 한국어 두세 문장으로 답한다."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1",  # 수업에서 쓰는 주소
                       api_key=os.getenv("UPSTAGE_API_KEY"),  # 저장소 맨 위 .env 에서 읽은 키
                       temperature=0)                         # 같은 질문에 되도록 같은 답을 냅니다


def make_reply(messages):
    """대화 기록을 받아 도우미의 답을 돌려줍니다."""
    # TODO 5단계: 아래 두 줄 대신 3단계 수퍼바이저를 thread_id 로 부르고, 스페셜리스트를 부른 순서도 함께 돌려줍니다
    import sqlite3
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.sqlite import SqliteSaver
    from itinerary_edit import is_second_afternoon_request, replace_second_afternoon, split_second_afternoon
    from supervisor import create_supervisor

    if "supervisor" not in st.session_state:
        connection = sqlite3.connect(str(HERE / "checkpoint.db"), check_same_thread=False)
        st.session_state.supervisor = create_supervisor(checkpointer=SqliteSaver(connection))
    agent = st.session_state.supervisor
    config = {"configurable": {"thread_id": st.session_state.thread_id}, "max_concurrency": 1}
    before = agent.get_state(config).values.get("messages", [])
    known_ids = {message.id for message in before if message.id}
    request = messages[-1]["content"]
    parts = None
    if is_second_afternoon_request(request):
        previous = next((m["content"] for m in reversed(messages[:-1]) if m["role"] == "assistant"), "")
        parts = split_second_afternoon(previous)
        if parts is None:
            reply = "기존 일정에서 둘째 날 오후를 정확히 찾지 못했습니다. 날짜별 일정과 오후 항목을 확인해 주세요. 다른 부분은 변경하지 않았습니다."
            agent.update_state(config, {"messages": [{"role": "user", "content": request}, {"role": "assistant", "content": reply}]})
            st.session_state.specialist_calls.append([])
            st.session_state.messages.append({"role": "assistant", "content": reply})
            st.rerun()
        request += "\n둘째 날 오후에 넣을 수정 내용만 한 문단으로 작성하세요. 제목, 목록과 다른 날짜의 내용은 출력하지 마세요."
    result = agent.invoke({"messages": [{"role": "user", "content": request}]}, config=config)
    names = {"weather_specialist": "날씨", "budget_specialist": "환율과 예산",
             "places_specialist": "여행지", "itinerary_specialist": "일정표"}
    called = [names[call["name"]] for message in result["messages"]
              if isinstance(message, AIMessage) and message.id not in known_ids
              for call in message.tool_calls if call["name"] in names]
    reply = result["messages"][-1].content
    if parts is not None:
        try:
            reply = replace_second_afternoon(parts, reply)
        except ValueError:
            reply = "수정할 오후 내용을 안전하게 분리하지 못했습니다. 다른 일정은 변경하지 않았으니 다시 요청해 주세요."
        agent.update_state(config, {"messages": [{"role": "assistant", "content": reply}]})
    st.session_state.specialist_calls.append(called)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()


st.set_page_config(page_title="여행 계획 도우미",          # 브라우저 탭에 보이는 제목
                   page_icon=":material/travel_explore:")  # 브라우저 탭에 보이는 아이콘
st.title("여행 계획 도우미")  # 화면 맨 위 제목
# TODO 5단계: 수퍼바이저를 연결한 뒤 아래 안내 문구를 고칩니다
st.caption("여행 조건을 알려 주시면 날씨와 예산을 확인해 일정을 계획합니다.")

if not os.getenv("UPSTAGE_API_KEY"):  # 값을 화면에 보이지 않고 있는지만 확인합니다
    st.warning("저장소 맨 위 .env 에 UPSTAGE_API_KEY 를 적고 앱을 다시 켭니다.")
    st.stop()

# TODO 5단계: 사이드바(st.sidebar)에 "새 대화" 버튼을 두고, 누르면 새 thread_id 로 시작합니다
import uuid

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "specialist_calls" not in st.session_state:
    st.session_state.specialist_calls = []
if st.sidebar.button("새 대화"):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.specialist_calls = []
    st.rerun()

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 도우미, user 는 나입니다
    st.markdown("여행할 도시, 날짜, 예산을 말하면 일정을 짜 드립니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# TODO 5단계: 답 아래에 스페셜리스트를 부른 순서를 접어 두는 칸(st.expander)을 보입니다
calls_placeholder = st.empty()


def show_specialist_calls():
    with calls_placeholder.container():
        if st.session_state.specialist_calls:
            with st.expander("스페셜리스트 호출 내역"):
                for index, calls in enumerate(st.session_state.specialist_calls, start=1):
                    st.write(f"{index}번째 답변: {' → '.join(calls) if calls else '호출한 스페셜리스트 없음'}")


show_specialist_calls()
question = st.chat_input("예: 이번 주 금요일부터 2박 3일 도쿄 여행 일정 짜 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 내 말을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 내 말 말풍선
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)  # 답 말풍선
    st.session_state.messages.append({"role": "assistant", "content": reply})  # 답도 기록에 더해 다음 화면에 다시 보입니다
