"""5단계: 골든셋에 답하게 하고 RAGAS 6지표를 재는 공통 함수입니다. 9단계 설정 비교에서도 씁니다."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))  # 9일차 폴더의 평가 도구를 가져옵니다
from eval_tools import METRIC_NAMES, SolarJudge, run_goldens, score_table, six_metrics
from jev_tools import jev_check

OUTPUTS = HERE / "outputs"


def load_goldens():
    """4단계 골든셋을 읽습니다."""
    return json.loads((OUTPUTS / "golden_movie.json").read_text(encoding="utf-8"))


def collect_answers(goldens, answer_function, path):
    """골든마다 answer_function(질문)으로 답하게 하고, 답과 검색된 영화를 path 에 저장합니다."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda golden: answer_function(golden["input"]), goldens))
    rows = [{"id": golden["id"], "kind": golden["kind"], "input": golden["input"],
             "answer": result["answer"],
             "titles": [doc.metadata["title"] for doc in result["documents"]],
             "contexts": [doc.page_content for doc in result["documents"]]}  # 모델이 읽은 글 그대로
            for golden, result in zip(goldens, results)]
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows


def split_answers(rows):
    """저장한 답을 평가 도구가 받는 답 목록과 문서 목록으로 나눕니다."""
    return [row["answer"] for row in rows], [[Document(page_content=text) for text in row["contexts"]] for row in rows]


def score_with_judge(goldens, rows, path):
    """판사 모델(solar-pro-4)로 6지표를 재서 저장합니다. 문서 밖 문항은 Answer Correctness 만 잽니다."""
    scores = run_goldens(goldens, *split_answers(rows), six_metrics(SolarJudge()))
    scores.to_csv(path, index=False, encoding="utf-8-sig")
    return scores


def score_with_jev(goldens, rows, path):
    """Jev 로 같은 6지표를 재서 저장합니다. 판사 모델 점수와는 견주지 않습니다."""
    scores = jev_check(goldens, *split_answers(rows))
    scores.to_csv(path, index=False, encoding="utf-8-sig")
    return scores


def score_by_kind(goldens, scores):
    """질문 유형별 지표 평균 표를 만듭니다."""
    kinds = pd.DataFrame([{"문항": golden["id"], "유형": golden["kind"]} for golden in goldens])
    table = scores.merge(kinds, on="문항").pivot_table(index="유형", columns="지표", values="점수")
    return table.reindex(index=kinds["유형"].unique(), columns=METRIC_NAMES).round(2)


def show_scores(name, goldens, scores):
    """지표별 평균, 유형별 평균, 채점에 실패해 점수가 빈 칸 수를 출력합니다."""
    print(f"\n===== {name} =====")
    print(score_table(scores).to_string())
    print("\n유형별 평균")
    print(score_by_kind(goldens, scores).to_string())
    print("점수가 빈 칸:", int(scores["점수"].isna().sum()))
