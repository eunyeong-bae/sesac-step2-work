"""9단계: 검색 설정 4개로 골든셋에 답하게 하고 Jev 로 6지표를 재서 5단계 베이스라인(Jev)과 견줍니다.

이 폴더에서 실행합니다: uv run python run_compare.py
"""

import time
from functools import partial

import pandas as pd

from movie_answer import REFUSAL
from movie_eval import METRIC_NAMES, OUTPUTS, collect_answers, load_goldens, score_by_kind, score_with_jev
from movie_hybrid import get_bm25
from movie_rerank import get_reranker
from movie_search import SETTINGS, answer_with, search_movies
from movie_store import get_store

FILE_NAMES = {"기법 없음": "plain", "하이브리드만": "hybrid", "리랭킹만": "rerank", "둘 다": "both"}  # outputs 의 파일 이름


def measure_search_time(goldens, setting):
    """질문 하나를 검색하는 평균 시간(초)을 잽니다. 필터를 만드는 시간은 네 설정이 같아서 뺍니다(미리 만들어 둠)."""
    start = time.perf_counter()
    for golden in goldens:
        search_movies(golden["input"], setting)
    return (time.perf_counter() - start) / len(goldens)


if __name__ == "__main__":
    goldens = load_goldens()
    get_store(), get_bm25(), get_reranker()  # 모델을 불러오는 시간이 검색 시간에 섞이지 않게 먼저 엽니다
    for golden in goldens:
        search_movies(golden["input"], "기법 없음")  # 네 설정이 같은 필터를 쓰게 질문마다 필터를 한 번 만들어 둡니다

    tables = {"베이스라인(필터 없음)": pd.read_csv(OUTPUTS / "baseline_jev.csv")}
    seconds, refused = {}, {}
    for setting in SETTINGS:
        name = FILE_NAMES[setting]
        seconds[setting] = measure_search_time(goldens, setting)
        rows = collect_answers(goldens, partial(answer_with, setting=setting), OUTPUTS / f"compare_{name}_answers.json")
        outside = [row["answer"].strip() == REFUSAL for row in rows if row["kind"] == "문서 밖"]
        refused[setting] = f"{sum(outside)}/{len(outside)}"
        tables[setting] = score_with_jev(goldens, rows, OUTPUTS / f"compare_{name}_jev.csv")
        print("측정 끝:", setting, flush=True)

    summary = pd.DataFrame({name: scores.groupby("지표")["점수"].mean() for name, scores in tables.items()}).T[METRIC_NAMES].round(2)
    summary["검색 시간(초)"] = pd.Series(seconds).round(2)
    summary["문서 밖 거절"] = pd.Series(refused)
    summary.to_csv(OUTPUTS / "compare_summary.csv", encoding="utf-8-sig")
    print("\n===== 설정별 평균 (Jev) =====")
    print(summary.to_string())
    for name, scores in tables.items():
        print(f"\n[{name}] 유형별 평균 | 점수가 빈 칸: {int(scores['점수'].isna().sum())}")
        print(score_by_kind(goldens, scores).to_string())
