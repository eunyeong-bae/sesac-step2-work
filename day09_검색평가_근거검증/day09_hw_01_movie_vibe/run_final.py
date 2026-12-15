"""9단계 최종 비교: 고른 설정의 답을 판사 모델로 6지표를 재서 5단계 베이스라인(판사 모델)과 견줍니다.

run_compare.py 를 먼저 실행해 둔 뒤, 이 폴더에서 실행합니다: uv run python run_final.py
"""

import json

import pandas as pd

from movie_eval import METRIC_NAMES, OUTPUTS, load_goldens, score_by_kind, score_with_judge
from movie_search import FINAL_SETTING
from run_compare import FILE_NAMES

if __name__ == "__main__":
    goldens = load_goldens()
    path = OUTPUTS / f"compare_{FILE_NAMES[FINAL_SETTING]}_answers.json"
    rows = json.loads(path.read_text(encoding="utf-8"))  # Jev 로 잰 것과 같은 답을 채점합니다
    tables = {"베이스라인": pd.read_csv(OUTPUTS / "baseline_judge.csv"),
              FINAL_SETTING: score_with_judge(goldens, rows, OUTPUTS / "final_judge.csv")}

    summary = pd.DataFrame({name: scores.groupby("지표")["점수"].mean() for name, scores in tables.items()}).T[METRIC_NAMES]
    summary.loc["차이"] = summary.loc[FINAL_SETTING] - summary.loc["베이스라인"]
    summary.round(2).to_csv(OUTPUTS / "final_summary.csv", encoding="utf-8-sig")
    print("\n===== 최종 비교 (판사 모델) =====")
    print(summary.round(2).to_string())
    for name, scores in tables.items():
        print(f"\n[{name}] 유형별 평균 | 점수가 빈 칸: {int(scores['점수'].isna().sum())}")
        print(score_by_kind(goldens, scores).to_string())
