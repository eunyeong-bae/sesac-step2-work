"""5단계: 의미 검색 상위 3편으로 답하는 RAG 의 베이스라인을 판사 모델과 Jev 로 잽니다.

이 폴더에서 실행합니다: uv run python run_baseline.py
"""

from movie_answer import answer_rag
from movie_eval import OUTPUTS, collect_answers, load_goldens, score_with_jev, score_with_judge, show_scores
from movie_store import get_store

if __name__ == "__main__":
    goldens = load_goldens()
    get_store()  # 여러 질문을 동시에 보내기 전에 임베딩 모델과 벡터 DB 를 한 번 열어 둡니다
    rows = collect_answers(goldens, answer_rag, OUTPUTS / "baseline_answers.json")  # 두 방식이 같은 답을 채점하게 먼저 저장합니다
    print("답한 문항 수:", len(rows))

    show_scores("Jev", goldens, score_with_jev(goldens, rows, OUTPUTS / "baseline_jev.csv"))
    show_scores("판사 모델", goldens, score_with_judge(goldens, rows, OUTPUTS / "baseline_judge.csv"))
