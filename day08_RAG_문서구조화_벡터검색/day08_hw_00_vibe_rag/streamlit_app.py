"""Streamlit 대화 화면에서 안내서 근거와 쪽 번호가 붙은 답을 제공합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import streamlit as st
from dotenv import load_dotenv
from langchain_upstage import ChatUpstage

from answer import answer_question, create_vector_store

load_dotenv()  # 위쪽 폴더로 올라가며 8일차 폴더의 .env 를 찾아 키를 읽습니다


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1")  # 수업에서 쓰는 주소


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 벡터 DB를 다시 만들지 않습니다
def load_vector_store():
    """안내서 청크가 적재된 Chroma 벡터 DB를 만듭니다."""
    return create_vector_store()


def make_reply(messages):
    """마지막 질문을 6단계 답 함수에 전달해 근거가 붙은 답을 만듭니다."""
    return answer_question(
        messages[-1]["content"],
        vector_store=load_vector_store(),
        chat_model=load_llm(),
    )


st.set_page_config(page_title="청년 복지 안내",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("청년 복지서비스 안내")
st.caption("청년 고용·주거 지원 안내서를 검색해 근거와 원본 쪽 번호를 붙여 답합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("청년 고용, 주거 지원에 관해 궁금한 것을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("예: 청년월세 지원은 얼마까지 받을 수 있어?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
