import re

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from embeddings import get_embeddings
from search_chunks import COLLECTION_NAME, CHROMA_PATH, TOP_K, search_chunks


EVALUATION_QUESTION = (
    "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 "
    "받는 구직촉진수당은 한 달에 얼마입니까?"
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "당신은 청년 복지서비스 안내서의 내용을 답하는 도우미입니다. "
            "검색 근거에 있는 내용만 사용해 한국어로 답하세요. "
            "각 답변의 근거가 된 청크 번호를 [근거 1] 형식으로 표시하세요. "
            "쪽 번호나 절 이름을 직접 만들어 쓰지 마세요. "
            "검색 근거에서 답을 확인할 수 없으면 안내서에서 확인할 수 없다고 답하세요.",
        ),
        (
            "human",
            "검색 근거:\n{context}\n\n질문:\n{question}",
        ),
    ]
)


def create_vector_store():
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_PATH),
    )


def create_chat_model():
    load_dotenv()
    return ChatUpstage(model="solar-mini-4-5")


def format_context(results):
    context_parts = []
    for source_number, (document, _) in enumerate(results, start=1):
        metadata = document.metadata
        context_parts.append(
            f"[근거 {source_number}] 원본 쪽: {metadata.get('page', '알 수 없음')}쪽; "
            f"절: {metadata.get('section', '알 수 없음')}; "
            f"요소: {metadata.get('category', '알 수 없음')}\n"
            f"{document.page_content}"
        )
    return "\n\n".join(context_parts)


def format_answer(answer, results):
    if "안내서에서 확인할 수 없습니다" in answer:
        return f"답변: {answer}\n근거: 검색된 청크에서 확인되지 않음"

    citation_numbers = {
        int(number)
        for number in re.findall(r"\[근거\s*(\d+)\]", answer)
    }
    valid_numbers = set(range(1, len(results) + 1))
    if not citation_numbers or not citation_numbers.issubset(valid_numbers):
        return (
            "답변: 검색된 근거에서 답과 출처를 확인할 수 없습니다.\n"
            "근거: 출처 표시가 없어 쪽 번호를 붙이지 못했습니다."
        )

    sources = []
    for source_number in sorted(citation_numbers):
        document, _ = results[source_number - 1]
        page = document.metadata.get("page", "알 수 없음")
        section = document.metadata.get("section", "알 수 없음")
        sources.append(f"원본 {page}쪽 ({section})")

    return f"답변: {answer.strip()}\n근거: {'; '.join(sources)}"


def answer_question(question, vector_store, chat_model, section=None):
    results = search_chunks(
        vector_store,
        question,
        section=section,
        k=TOP_K,
    )
    if not results:
        return "답변: 안내서 검색 결과에서 확인할 수 없습니다.\n근거: 검색된 문서 없음"

    response = (ANSWER_PROMPT | chat_model).invoke(
        {
            "context": format_context(results),
            "question": question,
        }
    )
    return format_answer(str(response.content).strip(), results)


def main():
    answer = answer_question(
        EVALUATION_QUESTION,
        vector_store=create_vector_store(),
        chat_model=create_chat_model(),
    )
    print(answer)


if __name__ == "__main__":
    main()
