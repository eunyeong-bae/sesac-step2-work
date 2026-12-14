"""Streamlit 대화 화면에서 6단계 영화 추천 함수를 사용합니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import streamlit as st
from recommend_movies import recommend_movie

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."


def make_reply(messages):
    """마지막 사용자 질문을 6단계 추천 함수에 전달합니다."""
    last_user_message = next(
        message for message in reversed(messages) if message["role"] == "user"
    )
    return recommend_movie(last_user_message["content"])


def render_assistant_message(result):
    """추천 답, 적용 조건, 영화 카드를 assistant 말풍선에 표시합니다."""
    st.markdown(result["answer"])

    applied_conditions = result["applied_conditions"]
    recommendations = result["recommendations"]
    if applied_conditions:
        st.caption("적용 조건: " + " · ".join(applied_conditions))
    elif recommendations:
        st.caption("metadata 필터 없이 줄거리 의미로 검색")

    for movie in recommendations:
        with st.container(border=True):
            st.subheader(movie["title"])
            genres = " · ".join(movie["genres"]) or "장르 정보 없음"
            st.caption("{} · {}".format(movie["release_date"], genres))
            st.write(
                "평점 {:.1f} · 유사도 {:.2f}".format(
                    movie["vote_average"],
                    movie["similarity"],
                )
            )

            overview = movie["overview"]
            preview_length = 160
            if len(overview) > preview_length:
                st.write(overview[:preview_length].rstrip() + "…")
                with st.expander("전체 줄거리"):
                    st.write(overview)
            else:
                st.write(overview)


st.set_page_config(page_title="2026 영화 찾기",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/movie:")  # 브라우저 탭에 보이는 아이콘
st.title("2026 개봉 영화 찾기")
st.caption("질문에서 조건을 뽑아 모은 2026년 개봉 영화 가운데 추천합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("보고 싶은 영화의 이야기와 조건을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "result" in message:
            render_assistant_message(message["result"])
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 봄에 개봉한 로맨스 영화 추천해 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("영화를 찾고 추천 답을 만들고 있습니다"):
            result = make_reply(st.session_state.messages)
        render_assistant_message(result)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "result": result,
        }
    )

st.divider()
st.caption(f"데이터 출처: TMDB. {NOTICE}")
