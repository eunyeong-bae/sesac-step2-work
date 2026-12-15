"""4단계: DeepEval Synthesizer 로 질문 유형별 골든셋 후보를 만듭니다. 검수하기 전의 후보입니다.

이 폴더에서 실행합니다: uv run python make_candidates.py
다시 실행하면 후보가 새로 만들어져 검수한 번호와 어긋나므로, 후보 파일이 있으면 멈춥니다.
"""

import asyncio
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))  # 9일차 폴더의 eval_tools(판사 모델)를 가져옵니다
from eval_tools import SolarJudge  # 이 줄이 DeepEval 사용 통계 전송도 끕니다

from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, StylingConfig

from movie_docs import make_documents

CANDIDATES_PATH = HERE / "outputs" / "golden_candidates.json"
PER_KIND = 8  # 유형마다 만들 후보 수

# 영화 정보 유형에서 물을 항목
FACTS = ["감독", "상영 시간", "평점", "개봉일"]

# 조건으로 찾기 유형의 조건. 검색이 3편을 가져오므로 맞는 영화가 1~3편인 조건만 씁니다
CONDITIONS = [
    ("12월에 개봉한 액션 영화", {"months": [12], "genre": "액션"}),
    ("12월에 개봉한 SF 영화", {"months": [12], "genre": "SF"}),
    ("12월에 개봉한 평점 8점 이상 영화", {"months": [12], "min_vote": 8}),
    ("6월에 개봉한 애니메이션 영화", {"months": [6], "genre": "애니메이션"}),
    ("봄(3~5월)에 개봉한 공포 영화", {"months": [3, 4, 5], "genre": "공포"}),
    ("여름(6~8월)에 개봉한 공포 영화", {"months": [6, 7, 8], "genre": "공포"}),
    ("가을(9~11월)에 개봉한 전쟁 영화", {"months": [9, 10, 11], "genre": "전쟁"}),
    ("평점 8점 이상인 한국 영화", {"language": "ko", "min_vote": 8}),
]


def matches(meta, months=None, genre=None, language=None, min_vote=None):
    """영화의 metadata 가 조건에 모두 맞는지 봅니다."""
    return ((months is None or meta["release_month"] in months)
            and (genre is None or genre in meta["genres"])
            and (language is None or meta["original_language"] == language)
            and (min_vote is None or meta["vote_average"] >= min_vote))


def make_tasks(documents):
    """후보 하나마다 (유형, 질문 형식, 근거 영화 목록)을 정합니다. 영화는 정해진 씨앗으로 골라 늘 같습니다."""
    pool = documents[:]
    random.Random(9).shuffle(pool)
    people = Counter(name for doc in documents for name in set(doc.metadata["directors"] + doc.metadata["cast"]))  # 사람마다 나온 영화 수

    def take(condition):
        """조건에 맞는 영화를 PER_KIND 편 꺼냅니다. 꺼낸 영화는 다른 유형에서 다시 쓰지 않습니다."""
        chosen = [doc for doc in pool if condition(doc.metadata)][:PER_KIND]
        for doc in chosen:
            pool.remove(doc)
        return chosen

    def only_one(name):
        return people[name] == 1  # 정답이 하나가 되게, 영화 한 편에만 나온 사람만 씁니다

    tasks = []
    for doc in take(lambda meta: meta["directors"][0].isascii() and only_one(meta["directors"][0])):
        name = doc.metadata["directors"][0]
        tasks.append(("영어 이름을 한글로", f"감독 {name} 의 이름을 한글 소리로 바꿔 쓰고 그 감독의 영화가 무엇인지 묻는 짧은 한국어 질문 한 문장. 영화 제목과 영어 글자는 쓰지 않는다", [doc]))

    for number, doc in enumerate(take(lambda meta: not meta["directors"][0].isascii() and only_one(meta["directors"][0]) and only_one(meta["cast"][0]) and not meta["cast"][0].isascii())):
        role, name = ("감독", doc.metadata["directors"][0]) if number % 2 == 0 else ("배우", doc.metadata["cast"][0])
        tasks.append(("인물로 찾기", f"{role} {name} 의 이름을 넣어 그 {role}의 영화가 무엇인지 묻는 짧은 한국어 질문 한 문장. 영화 제목은 쓰지 않는다", [doc]))

    for doc in take(lambda meta: True):
        tasks.append(("줄거리로 찾기", "줄거리의 핵심 상황을 원문과 다른 일상어로 짧게 설명하며 어떤 영화인지 제목을 묻는 한국어 질문 한 문장. 영화 제목, 사람 이름, 개봉일, 장르는 쓰지 않는다", [doc]))

    for number, doc in enumerate(take(lambda meta: True)):
        tasks.append(("영화 정보", f"영화 제목을 넣어 {FACTS[number % len(FACTS)]}만 묻는 짧은 한국어 질문 한 문장", [doc]))

    for text, condition in CONDITIONS:
        found = [doc for doc in documents if matches(doc.metadata, **condition)]
        assert 1 <= len(found) <= 3, f"맞는 영화가 1~3편이어야 합니다: {text} {len(found)}편"
        tasks.append(("조건으로 찾기", f"'{text}'라는 조건을 그대로 넣어 어떤 영화가 있는지 묻는 짧은 한국어 질문 한 문장. 영화 제목은 쓰지 않는다", found))
    return tasks


async def make_candidate(number, task, judge):
    """작업 하나로 후보 하나를 만듭니다."""
    kind, input_format, sources = task
    synthesizer = Synthesizer(
        model=judge,
        max_concurrent=1,
        styling_config=StylingConfig(scenario="관객이 2026년 개봉 영화 안내 도우미에게 영화에 대해 묻는다.",
                                     task="2026년 개봉 영화 안내 질의응답",
                                     input_format=input_format,
                                     expected_output_format="질문에 직접 답하는 한국어 한 문장. 영화 제목을 넣고, 묻지 않은 정보는 쓰지 않는다. 맞는 영화가 여럿이면 제목을 모두 쓴다"),
        evolution_config=EvolutionConfig(num_evolutions=0),  # 질문을 더 어렵게 다시 쓰지 않습니다
        filtration_config=FiltrationConfig(critic_model=judge, max_quality_retries=1),  # 품질이 낮으면 한 번 고쳐 씁니다
    )
    golden = (await synthesizer.a_generate_goldens_from_contexts(contexts=[[doc.page_content for doc in sources]], max_goldens_per_context=1))[0]
    return {"number": number, "kind": kind, "input": golden.input, "expected_output": golden.expected_output,
            "movie_ids": [doc.metadata["id"] for doc in sources],
            "movie_titles": [doc.metadata["title"] for doc in sources],
            "context": golden.context}


async def main():
    if CANDIDATES_PATH.exists():
        sys.exit(f"{CANDIDATES_PATH.name} 이 이미 있습니다. 새로 만들려면 파일을 먼저 옮기거나 지웁니다.")
    os.chdir(HERE)  # DeepEval 이 만드는 .deepeval 폴더를 과제 폴더에 둡니다(.gitignore 에 있음)
    judge = SolarJudge()
    candidates = []
    for number, task in enumerate(make_tasks(make_documents()), start=1):
        candidates.append(await make_candidate(number, task, judge))
    CANDIDATES_PATH.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("후보 수:", len(candidates), dict(Counter(item["kind"] for item in candidates)))
    for item in candidates:
        print(f"\n{item['number']} [{item['kind']}] {item['movie_titles']}\n  질문: {item['input']}\n  정답: {item['expected_output']}")


if __name__ == "__main__":
    asyncio.run(main())
