"""일정과 공부 도우미 에이전트의 Streamlit 대화 화면.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import json

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent import build_agent, invoke_agent


@st.cache_resource
def load_agent():
    return build_agent()


def make_reply(messages: list[BaseMessage]) -> list[BaseMessage]:
    """지난 대화와 새 질문을 넘기고 에이전트의 전체 메시지를 받습니다."""
    return invoke_agent(load_agent(), messages)


def read_tool_result(message: ToolMessage) -> dict | str:
    """검색 결과는 JSON으로 읽고 일반 안내는 글로 보여 줍니다."""
    text = message.text
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return text
    return result if isinstance(result, dict) else text


def render_videos(videos: dict[str, dict], answer: str) -> None:
    if not videos:
        return

    # 답에서 소개한 영상이 있으면 그 영상을 먼저 보여 줍니다.
    featured = next(
        (video for video in videos.values() if video["url"] in answer),
        next(iter(videos.values())),
    )
    if featured.get("title"):
        st.subheader(featured["title"], anchor=False)
    if featured.get("channel"):
        st.caption(featured["channel"])
    st.video(featured["url"])
    st.link_button("YouTube에서 열기", featured["url"])

    for video in videos.values():
        if video["video_id"] != featured["video_id"]:
            st.link_button(video.get("title") or "YouTube에서 열기", video["url"])


def render_reply(messages: list[BaseMessage]) -> None:
    answer = messages[-1].text
    st.markdown(answer)

    calls = [
        call
        for message in messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    results = {
        message.tool_call_id: read_tool_result(message)
        for message in messages
        if isinstance(message, ToolMessage)
    }
    videos = {}
    for call in calls:
        result = results.get(call.get("id"))
        if not isinstance(result, dict) or not result.get("ok"):
            continue
        if call["name"] == "search_youtube_videos":
            matches = result["videos"]
        elif call["name"] == "get_youtube_video_details":
            matches = [result["video"]]
        else:
            continue
        for video in matches:
            videos.setdefault(video["video_id"], video)
    render_videos(videos, answer)

    if calls:
        with st.expander(f"사용한 도구 {len(calls)}개"):
            for call in calls:
                st.code(call["name"], language=None)
                st.caption("인자")
                st.json(call["args"])
                st.caption("결과")
                result = results.get(call.get("id"))
                if isinstance(result, dict):
                    st.json(result)
                else:
                    st.text(result or "도구 결과를 확인할 수 없어요.")


st.set_page_config(page_title="내 일정과 공부 도우미", page_icon=":material/event:")
st.title("내 일정과 공부 도우미")

if "messages" not in st.session_state:
    st.session_state.messages = []
elif st.session_state.messages and isinstance(st.session_state.messages[0], dict):
    # 기존 화면에서 이미 나눈 질문과 답도 새 메시지 형식으로 이어 갑니다.
    st.session_state.messages = [
        HumanMessage(content=message["content"])
        if message["role"] == "user"
        else AIMessage(content=message["content"])
        for message in st.session_state.messages
    ]

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("공휴일, 할 일, 공부할 영상을 물으면 답합니다.")

reply_start = 0
for index, message in enumerate(st.session_state.messages):
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.text)
        reply_start = index + 1
    elif isinstance(message, AIMessage) and not message.tool_calls:
        with st.chat_message("assistant"):
            render_reply(st.session_state.messages[reply_start:index + 1])

question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        history = st.session_state.messages
        try:
            with st.spinner("답을 만들고 있습니다"):
                messages = make_reply([*history, HumanMessage(content=question)])
        except Exception:
            st.error("에이전트의 답을 받지 못했어요.")
        else:
            st.session_state.messages = messages
            render_reply(messages[len(history) + 1:])
