"""2026 개봉 영화 안내 화면: 9단계 답 함수로 답하고, 답에 쓴 근거 영화를 카드로 보입니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import re

import streamlit as st

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."  # TMDB 이용약관이 요구하는 출처 고지
POSTER_URL = "https://image.tmdb.org/t/p/w342"  # 포스터 주소 앞부분. 뒤에 메타데이터의 poster_path 를 붙입니다
NOT_FOUND = "영화 데이터에서 확인할 수 없는 질문입니다. 2026년 개봉 영화의 제목, 감독, 배우, 장르, 개봉 월로 물어보세요."


@st.cache_resource(show_spinner="영화 데이터를 여는 중입니다")  # 앱이 켜져 있는 동안 한 번만 실행해 벡터 DB 와 모델을 다시 만들지 않습니다
def load_tools():
    """벡터 DB, 임베딩 모델, 키워드 검색기를 열고 9단계 답 함수와 확인 불가 문장을 돌려줍니다."""
    from movie_answer import REFUSAL
    from movie_hybrid import get_bm25
    from movie_search import answer_movie
    from movie_store import get_store
    get_store()
    get_bm25()
    return answer_movie, REFUSAL


def make_reply(messages):
    """마지막 질문에 답해 대화 기록에 넣을 말풍선 하나를 돌려줍니다. movies 는 답에 쓴 (근거 번호, 영화 정보) 목록이고, 확인 불가면 비어 있습니다."""
    answer_movie, refusal = load_tools()
    result = answer_movie(messages[-1]["content"])
    answer = result["answer"].strip()
    movies = []
    if answer != refusal:
        cited = {int(number) for mark in re.findall(r"\[근거[^\]]*\]", answer) for number in re.findall(r"\d+", mark)}
        movies = [(number, doc.metadata) for number, doc in enumerate(result["documents"], start=1) if number in cited]
    return {"role": "assistant", "content": answer, "movies": movies, "found": answer != refusal}


def show_card(number, movie):
    """근거 영화 한 편을 카드로 그립니다."""
    with st.container(border=True):
        poster, info = st.columns([1, 3])
        poster.image(POSTER_URL + movie["poster_path"])
        info.markdown(f"**[근거 {number}] {movie['title']}**")
        info.markdown(f"개봉일 {movie['release_date']}  \n"
                      f"장르 {', '.join(movie['genres'])}  \n"
                      f"감독 {', '.join(movie['directors'])}  \n"
                      f"출연 {', '.join(movie['cast'][:3])}  \n"  # 데이터에 먼저 적힌 배우 3명
                      f"평점 {movie['vote_average']:.1f} / 상영 시간 {movie['runtime']}분")


def show_message(message):
    """말풍선 하나를 그립니다. 새 답과 지난 대화를 같은 모양으로 보입니다."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for number, movie in message.get("movies", []):
            show_card(number, movie)
        if not message.get("found", True):
            st.info(NOT_FOUND)


st.set_page_config(page_title="2026 영화 안내",    # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("2026 개봉 영화 안내")  # 화면 맨 위 제목
st.caption("2026년 개봉 영화 87편의 정보만 보고 답합니다. 답의 [근거 번호]는 아래 카드의 번호와 같습니다.")

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 이고, 답에는 카드로 보일 영화도 함께 저장합니다

show_message({"role": "assistant", "content": "2026년 개봉 영화에 관해 궁금한 것을 입력합니다."})
for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 카드까지 다시 보입니다
    show_message(message)

question = st.chat_input("예: 크리스토퍼 놀란이 감독한 영화는 어떤 이야기야?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 질문을 대화 기록에 더합니다
    show_message(st.session_state.messages[-1])
    with st.spinner("답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
        reply = make_reply(st.session_state.messages)
    st.session_state.messages.append(reply)  # 답과 근거 영화를 기록에 더해 다음 화면에 다시 보입니다
    show_message(reply)

st.caption(NOTICE)  # 화면 아래 TMDB 고지(지우지 않음)
