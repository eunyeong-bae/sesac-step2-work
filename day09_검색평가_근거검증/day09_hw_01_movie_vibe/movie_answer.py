"""3단계: 검색된 영화만 근거로 답합니다.

이 폴더에서 실행합니다: uv run python movie_answer.py
"""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from movie_store import search_semantic

HERE = Path(__file__).resolve().parent
for folder in (HERE.parents[2], HERE.parents[1], HERE.parent):  # 저장소 맨 위, 내작업, 9일차 폴더의 .env 를 차례로 읽습니다
    if (folder / ".env").exists():
        for key, value in dotenv_values(folder / ".env").items():
            if value:  # 빈 값은 건너뛰어, 같은 키는 가까운 폴더의 값이 남습니다
                os.environ[key] = value

REFUSAL = "제공된 영화 정보에서 근거를 찾을 수 없어 답변할 수 없습니다."  # 확인 불가 문장. 골든셋의 정답 답변으로도 씁니다

SYSTEM_PROMPT = f"""[역할]
너는 [검색된 영화]만 근거로 2026년 개봉 영화에 관한 질문에 답하는 안내 도우미다.

[규칙]
1. [검색된 영화] 가운데 질문에 직접 답하는 영화만 근거로 쓴다. 제목, 장르, 줄거리가 비슷해도 질문한 영화나 조건에 맞지 않으면 쓰지 않는다.
2. 사람 이름은 한글과 원래 표기가 달라도 소리가 같으면 같은 사람으로 본다. 예: 톰 행크스와 Tom Hanks.
3. 답의 모든 문장은 끝에 그 문장의 근거가 된 영화 번호를 [근거 n] 형식으로 붙인다. 앞뒤 문장의 근거가 같아도 문장마다 따로 붙인다.
4. 질문에 직접 답하는 영화가 없으면 "{REFUSAL}" 한 문장만 쓰고 끝낸다. 이 문장을 바꾸지 않고, 이유나 설명을 덧붙이지 않는다.
5. 질문의 일부에만 근거가 있으면 그 부분만 근거 번호와 함께 답하고, 나머지는 영화 정보에서 찾을 수 없다고 쓴다. 찾을 수 없다는 문장에는 번호를 붙이지 않는다.
6. 영화 정보에 없는 결말, 수상, 흥행 같은 내용을 추측하거나 일반 지식으로 보태지 않는다.

[출력 형식]
- 근거가 있을 때: 한국어 존댓말로 한 문장에서 세 문장까지 쓴다. 예: 이 영화는 바다를 건너는 소년의 이야기입니다 [근거 2]. 소년은 섬에서 친구를 만납니다 [근거 2].
- 근거가 없을 때: {REFUSAL}"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "[검색된 영화]\n{movies}\n\n[질문]\n{question}"),
])


@lru_cache(maxsize=1)  # 모델을 한 번만 만듭니다
def get_llm():
    """답을 만들 Solar 모델을 돌려줍니다."""
    return ChatUpstage(model="solar-mini-4-5",
                       base_url="https://api.upstage.ai/v1",
                       temperature=0,   # 실행마다 답이 덜 달라지게 함
                       timeout=60,      # 60초 안에 답이 안 오면 끊고 다시 보냄(정하지 않으면 10분까지 기다림)
                       max_retries=6)   # 요청 한도에 걸리면 기다렸다 다시 보냄


def format_movies(documents):
    """검색된 영화 글 앞에 [근거 1], [근거 2] 처럼 번호를 붙여 한 글로 만듭니다."""
    return "\n\n".join(f"[근거 {number}]\n{doc.page_content}" for number, doc in enumerate(documents, start=1))


def answer_grounded(question, documents):
    """받은 영화만 근거로 답 글을 만듭니다. 맞는 영화가 없으면 REFUSAL 을 돌려줍니다."""
    return (PROMPT | get_llm()).invoke({"movies": format_movies(documents), "question": question}).content


def answer_rag(question):
    """의미 검색 상위 3편으로 답하고, 답 글과 검색된 영화를 함께 돌려줍니다."""
    documents = [doc for doc, score in search_semantic(question, k=3)]
    return {"answer": answer_grounded(question, documents), "documents": documents}


if __name__ == "__main__":
    for question in ("크리스토퍼 놀란이 감독한 영화는 어떤 이야기야?", "기생충 감독이 누구야?"):
        result = answer_rag(question)
        print("\n질문:", question)
        print("검색된 영화:", [doc.metadata["title"] for doc in result["documents"]])
        print("답:", result["answer"])
