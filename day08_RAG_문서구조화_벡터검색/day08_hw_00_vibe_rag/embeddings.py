import math

from dotenv import load_dotenv
from langchain_upstage import UpstageEmbeddings


EVALUATION_QUERY = "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?"


def get_embeddings():
    load_dotenv()
    return UpstageEmbeddings(model="solar-embedding-2")


def main():
    embeddings = get_embeddings()
    vector = embeddings.embed_query(EVALUATION_QUERY)
    vector_length = math.sqrt(sum(value * value for value in vector))

    print(f"벡터 앞 5개 값: {vector[:5]}")
    print(f"차원: {len(vector)}")
    print(f"벡터 길이(L2 norm): {vector_length:.6f}")


if __name__ == "__main__":
    main()
