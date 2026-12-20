"""저장된 고객 응대 연습을 Streamlit에서 이어 한다."""

import re
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import streamlit as st
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_typesafe.client import TypeSafeAPIError
from openai import APIError

from training_graph import TrainingState, load_jev, load_solar
from training_report import ROUND_LIMIT
from training_sessions import SessionSummary, TrainingSessions, open_training_sessions


SEOUL = ZoneInfo("Asia/Seoul")
PROGRESS_STYLE = """
<style>
.practice-progress {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: .35rem 1.15rem;
    margin: .8rem 0 .35rem;
    padding: .7rem 1rem;
    background: #edf7f5;
    color: #183747;
    border-left: 4px solid #187365;
    border-radius: 0 .4rem .4rem 0;
    font-family: system-ui, sans-serif;
}
.practice-progress strong { color: #104f47; font-size: 1.02rem; }
.practice-progress span { font-variant-numeric: tabular-nums; }
</style>
"""


@st.cache_resource
def load_models():
    return load_jev(), load_solar()


def session_label(session: SessionSummary) -> str:
    scenario = " ".join(session["scenario"].split())
    if len(scenario) > 24:
        scenario = scenario[:24] + "…"
    customer_type = session["customer_type"] or "미선택"
    progress = f"{session['completed_rounds']}/{ROUND_LIMIT} 완료"
    created_at = datetime.fromisoformat(session["created_at"]).astimezone(SEOUL)
    return f"{session['industry']} · {scenario} · {customer_type} · {progress} · {created_at:%m-%d %H:%M}"


def select_session(sessions: TrainingSessions) -> str | None:
    with st.sidebar:
        st.header("연습 세션")
        with st.form("new_session"):
            industry = st.text_input("업종", placeholder="예: 이커머스")
            scenario = st.text_area("상황", placeholder="어떤 고객 상황을 연습하나요?")
            service_rules = st.text_area("응대 기준", placeholder="예: 보상은 적립금 5천 원까지")
            submitted = st.form_submit_button("새 세션", type="primary")
        if submitted:
            try:
                st.session_state["selected_thread_id"] = sessions.create_session(
                    industry, scenario, service_rules
                )
            except ValueError as error:
                st.error(str(error))

        listing = sessions.list_sessions()
        labels = {session["thread_id"]: session_label(session) for session in listing}
        duplicates = set()
        seen = set()
        for label in labels.values():
            if label in seen:
                duplicates.add(label)
            seen.add(label)
        for thread_id, label in labels.items():
            if label in duplicates:
                labels[thread_id] = f"{label} ({thread_id[:8]})"

        options = list(labels)
        active_id = st.session_state.get("selected_thread_id")
        active_index = options.index(active_id) if active_id in labels else None
        # Rebind the widget when its display labels change and keep the selected ID separately.
        widget_key = f"session_picker_{hash(tuple(labels.items()))}"
        selected = st.selectbox(
            "저장된 세션",
            options=options,
            index=active_index,
            key=widget_key,
            format_func=labels.__getitem__,
            placeholder="이어 할 세션을 고르세요",
        )
        st.session_state["selected_thread_id"] = selected
        return selected


def render_conversation(state: TrainingState) -> None:
    customer_type = state["customer_type"] or "미선택"
    st.subheader(state["industry"])
    st.write(state["scenario"])
    st.caption(f"고객 유형 {customer_type}")

    rounds = state["round_records"]
    completed = len(rounds)
    total_score = sum(record["score"] for record in rounds)
    progress = f"{completed}/{ROUND_LIMIT}라운드 완료"
    if state["pending_customer_message"] is not None:
        progress += f" · {completed + 1}라운드 응대 대기"
    score = f"누적 {total_score}/{completed * 5}점" if completed else "채점 전"
    st.html(
        f'<div class="practice-progress"><strong>{progress}</strong><span>{score}</span></div>'
    )
    if rounds:
        scores = " · ".join(str(record["score"]) for record in rounds)
        st.caption(f"라운드별 점수 {scores}")

    with st.expander("이 세션의 응대 기준", expanded=True):
        st.markdown(state["service_rules"].replace("\n", "  \n"))

    if state["customer_type"] is None:
        st.info("채팅에서 감정형, 분석형, 회피형 중 하나를 골라 주세요.")

    for message in state["messages"]:
        body = message.text
        if isinstance(message, HumanMessage):
            speaker, avatar = "직원", ":material/support_agent:"
        elif re.match(r"^\d+라운드 채점", body) or body.startswith("최종 리포트"):
            speaker, avatar = "코치", ":material/rate_review:"
            if re.match(r"^\d+라운드 채점", body):
                body = body.replace("\n", "\n\n")
        else:
            speaker, avatar = "고객", ":material/person:"
        with st.chat_message(speaker, avatar=avatar):
            st.caption(speaker)
            st.markdown(body)


def main() -> None:
    st.set_page_config(page_title="고객 응대 연습 트레이너", page_icon=":material/support_agent:")
    st.title("고객 응대 연습 트레이너")
    st.html(PROGRESS_STYLE)

    try:
        jev, solar = load_models()
    except SystemExit as error:
        st.error(str(error))
        return

    try:
        with open_training_sessions(jev, solar) as sessions:
            thread_id = select_session(sessions)
            if thread_id is None:
                st.info("사이드바에서 새 세션을 만들거나 저장된 세션을 선택해 주세요.")
                return

            state = sessions.load_session(thread_id)
            render_conversation(state)
            prompt = st.chat_input(
                "예: 분석형 고객으로 연습할래" if state["customer_type"] is None else "응대를 입력하세요",
                key=f"chat-{thread_id}",
            )
            if prompt:
                try:
                    with st.spinner("응대를 처리하고 있습니다."):
                        sessions.send_turn(thread_id, prompt)
                except ValueError as error:
                    st.error(str(error))
                except RuntimeError as error:
                    st.error(str(error))
                except (APIError, TypeSafeAPIError, OutputParserException):
                    st.error("이번 응답을 처리하지 못했습니다. 저장된 대화에서 진행 상태를 확인해 주세요.")
                else:
                    st.rerun()
    except sqlite3.Error:
        st.error("세션 DB를 열거나 저장하지 못했습니다. 잠시 후 다시 시도해 주세요.")
    except KeyError:
        st.error("선택한 세션을 불러오지 못했습니다. 목록에서 다시 선택해 주세요.")


if __name__ == "__main__":
    main()
