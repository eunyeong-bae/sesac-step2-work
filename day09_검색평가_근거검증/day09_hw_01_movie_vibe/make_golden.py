"""4단계: 후보 40개에 사람의 검수 결과를 반영하고 문서 밖 질문을 더해 골든셋을 저장합니다.

이 폴더에서 실행합니다: uv run python make_golden.py
"""

import json
from collections import Counter
from pathlib import Path

from movie_answer import REFUSAL
from movie_store import get_store

HERE = Path(__file__).resolve().parent
CANDIDATES_PATH = HERE / "outputs" / "golden_candidates.json"
GOLDEN_PATH = HERE / "outputs" / "golden_movie.json"

# 검수 결과. 아래 두 곳에 없는 번호는 남김입니다
DROPPED = {2, 7, 14, 17}  # 버림
FIXES = {  # 고침: 번호마다 (고친 질문, 고친 정답 답변). None 은 후보의 정답 답변을 그대로 씁니다
    1: ("알레한드로 몬테베르데 감독의 영화가 뭐야?", "알레한드로 몬테베르데 감독의 영화는 제로 A.D.: 새로운 시대입니다."),
    4: ("존 햄버그 감독의 영화가 뭐야?", "존 햄버그 감독의 영화는 미트 페어런츠 4입니다."),
    9: ("오리올 파울로 감독의 영화가 뭐야?", "오리올 파울로 감독의 영화는 타인의 이름으로입니다."),
    15: ("연상호 감독의 영화가 뭐야?", "연상호 감독의 영화는 군체입니다."),
    19: ("다친 군인 삼촌이 소심한 조카를 훈련시켜 주는 영화 제목이 뭐야?", "해당 영화는 '워리어 키드' - Way of the Warrior Kid입니다."),
    20: ("밤에 병원으로 배달 가던 기사가 사람을 치고 정체 모를 존재들에게 쫓기는 영화가 뭐야?", "해당 영화는 레지던트 이블: 0번째 밤입니다."),
    21: ("마을이 통째로 공룡 시대로 옮겨져 한 가족이 살아남으려 하는 영화가 뭐야?", "해당 영화는 오크 스트리트의 마지막 날입니다."),
    23: ("사고로 글을 못 쓰게 된 유명 작가 대신 소설을 이어 쓰러 간 작가가 비밀 원고를 발견하는 영화가 뭐야?", "해당 영화는 베러티입니다."),
    26: ("하트 오브 비스트 상영 시간 몇 분이야?", None),
    34: ("12월에 개봉한 SF 영화 알려 줘", None),
    39: ("가을(9~11월)에 개봉한 전쟁 영화 알려 줘", None),
    40: ("평점 8점 이상인 한국 영화 알려 줘", "평점 8점 이상인 한국 영화는 군체입니다."),
}
OUTSIDE = ["어벤져스 둠스데이 지금 상영 중인 극장이 어디야?", "기생충 감독이 누구야?"]  # 문서 밖 질문


def make_goldens():
    """검수 결과를 반영한 골든 목록을 만듭니다."""
    goldens = []
    for item in json.loads(CANDIDATES_PATH.read_text(encoding="utf-8")):
        number = item["number"]
        if number in DROPPED:
            continue
        question, answer = FIXES.get(number, (item["input"], None))
        goldens.append({"input": question, "expected_output": answer or item["expected_output"],
                        "in_doc": True, "kind": item["kind"],
                        "movie_ids": item["movie_ids"], "movie_titles": item["movie_titles"], "context": item["context"],
                        "source": f"Synthesizer 후보 {number}번, 검수: {'고침' if number in FIXES else '남김'}"})
    for question in OUTSIDE:
        goldens.append({"input": question, "expected_output": REFUSAL, "in_doc": False, "kind": "문서 밖",
                        "movie_ids": [], "movie_titles": [], "context": [], "source": "사람이 작성(문서 밖 질문)"})
    return [{"id": number, **golden} for number, golden in enumerate(goldens, start=1)]


if __name__ == "__main__":
    goldens = make_goldens()
    GOLDEN_PATH.write_text(json.dumps(goldens, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    movie_ids = {str(movie_id) for golden in goldens for movie_id in golden["movie_ids"]}
    stored = set(get_store().get(ids=list(movie_ids), include=[])["ids"])
    print("문항 수:", len(goldens))
    print("유형별 문항 수:", dict(Counter(golden["kind"] for golden in goldens)))
    print("근거 영화 수:", len(movie_ids), "| 벡터 DB 에 없는 근거 영화:", sorted(movie_ids - stored) or "없음")
