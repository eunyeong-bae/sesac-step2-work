"""단일 에이전트와 수퍼바이저를 측정하고 블라인드 채점합니다."""

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from comparison_run import REQUEST

OUTPUT = HERE / "outputs"
LABELS = {"single": "단일 에이전트", "supervisor": "수퍼바이저"}
CRITERIA = {"weather": ("날씨의 정확성과 반영", 25), "budget": ("금액과 예산", 25),
            "requirements": ("요청 조건 충족", 20), "evidence": ("장소와 정보의 근거", 15),
            "practicality": ("실용성과 이해하기 쉬운 정도", 15)}


def load_keys():
    folders = [HERE, *HERE.parents]
    tops = [p for p in folders if (p / ".env").is_file() and (p / "pyproject.toml").is_file()]
    nearest = [p for p in folders if (p / ".env").is_file()]
    for folder in (tops or nearest)[:1]:
        load_dotenv(folder / ".env", override=True)


def measure(mode, today, temp_dir):
    path = Path(temp_dir) / f"{mode}.json"
    subprocess.run([sys.executable, str(HERE / "comparison_run.py"), mode, str(today), str(path)],
                   cwd=HERE, check=True)
    return json.loads(path.read_text(encoding="utf-8"))


def totals(result):
    calls = result["model_calls"]
    complete = bool(calls) and all(c["status"] == "completed" and c["input_tokens"] is not None
                                   and c["output_tokens"] is not None for c in calls)
    return {"calls": len(calls) if calls else None,
            "input": sum(c["input_tokens"] for c in calls) if complete else None,
            "output": sum(c["output_tokens"] for c in calls) if complete else None,
            "seconds": result["elapsed_seconds"]}


def judge(client, entries):
    rubric = "\n".join(f"{key}: {label} {maximum}점" for key, (label, maximum) in CRITERIA.items())
    prompt = f"""여행 일정 A와 B를 독립적으로 평가하세요. 작성 방식은 추측하지 마세요.
각 일정은 그 일정과 함께 제공된 도구 결과만 사실 근거로 대조하고, 근거가 없으면 미확인이라고 하세요.
날씨, 금액, 장소 오류는 근거와 함께 적으세요. 예산 제안과 실제 가격을 구분하고,
비나 눈이 오는 날의 실내 활동, 요청 조건, 일정의 실용성과 읽기 쉬운 정도도 평가하세요.
각 점수는 다음 배점을 넘지 않는 정수로 채점하세요:\n{rubric}
오직 JSON 객체로 답하세요. 형식:
{{"A": {{"scores": {{"weather": 0, "budget": 0, "requirements": 0, "evidence": 0, "practicality": 0}},
"reason": "항목별 점수를 준 이유", "mismatches": "도구 결과와 다른 내용", "unknowns": "확인할 수 없는 내용"}},
"B": {{"scores": {{"weather": 0, "budget": 0, "requirements": 0, "evidence": 0, "practicality": 0}},
"reason": "항목별 점수를 준 이유", "mismatches": "도구 결과와 다른 내용", "unknowns": "확인할 수 없는 내용"}},
"difference": "두 일정의 주요 차이"}}"""
    data = {"request": REQUEST, "A": {"itinerary": entries["A"]["itinerary"], "tool_results": entries["A"]["tools"]},
            "B": {"itinerary": entries["B"]["itinerary"], "tool_results": entries["B"]["tools"]}}
    start = time.perf_counter()
    response = client.chat.completions.create(model="gpt-6-luna",
        messages=[{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(data, ensure_ascii=False)}])
    text = response.choices[0].message.content or ""
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    parsed = json.loads(text)
    for letter in ("A", "B"):
        scores = parsed[letter]["scores"]
        if set(scores) != set(CRITERIA):
            raise ValueError("판사 채점 항목이 기준과 다릅니다.")
        for key, (_, maximum) in CRITERIA.items():
            if type(scores[key]) is not int or not 0 <= scores[key] <= maximum:
                raise ValueError("판사 점수가 배점 범위를 벗어났습니다.")
        for key in ("reason", "mismatches", "unknowns"):
            if not isinstance(parsed[letter][key], str):
                raise ValueError("판사 채점 이유 형식이 올바르지 않습니다.")
    usage = response.usage
    return parsed, {"seconds": time.perf_counter() - start,
                    "input_tokens": usage.prompt_tokens if usage else None,
                    "output_tokens": usage.completion_tokens if usage else None}


def display(value):
    return "측정 불가" if value is None else str(value)


def report(results, scores, mapping, judge_usage):
    lines = ["# 여행 에이전트 비교", "", "| 방식 | 모델 호출 수 | 입력 토큰 | 출력 토큰 | 걸린 시간 | 판사 점수 |",
             "|---|---:|---:|---:|---:|---:|"]
    for mode in ("single", "supervisor"):
        m = totals(results[mode])
        letter = next(k for k, v in mapping.items() if v == mode)
        score = sum(scores[letter]["scores"][key] for key in CRITERIA)
        lines.append(f"| {LABELS[mode]} | {display(m['calls'])} | {display(m['input'])} | {display(m['output'])} | {m['seconds']:.2f}초 | {score}/100 |")
    lines += ["", "## 판사 채점 이유", ""]
    for letter in ("A", "B"):
        item = scores[letter]
        lines.append(f"### {LABELS[mapping[letter]]} (일정표 {letter})")
        for key, (label, maximum) in CRITERIA.items():
            lines.append(f"- {label}: {item['scores'][key]}/{maximum}")
        lines += [f"- 이유: {item['reason']}", f"- 불일치: {item['mismatches']}", f"- 미확인: {item['unknowns']}", ""]
    lines += [f"두 일정의 차이: {scores['difference']}", "", f"판사 채점 호출 별도 측정(연결 확인 호출 제외): {json.dumps(judge_usage, ensure_ascii=False)}", ""]
    for mode in ("single", "supervisor"):
        lines += [f"## {LABELS[mode]} 일정표", "", results[mode]["itinerary"], ""]
    return "\n".join(lines)


def main():
    load_keys()
    if not os.getenv("UPSTAGE_API_KEY") or not os.getenv("TIMELY_API_KEY"):
        raise RuntimeError("UPSTAGE_API_KEY와 TIMELY_API_KEY가 필요합니다. 저장소 환경 설정을 확인하세요.")
    OUTPUT.mkdir(exist_ok=True)
    client = OpenAI(api_key=os.getenv("TIMELY_API_KEY"), base_url="https://api.timelyrouter.ai/v1", timeout=60)
    if "--judge-only" in sys.argv[1:]:
        results = {mode: json.loads((OUTPUT / f"comparison_{mode}.json").read_text(encoding="utf-8"))
                   for mode in ("single", "supervisor")}
    else:
        print("판사 모델 연결 확인 중...", flush=True)
        client.chat.completions.create(model="gpt-6-luna", messages=[{"role": "user", "content": "확인이라고 답하세요."}], max_completion_tokens=16)
        today = date.today()
        results = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            for mode in ("single", "supervisor"):
                print(f"{LABELS[mode]} 실행 중...", flush=True)
                results[mode] = measure(mode, today, temp_dir)
                (OUTPUT / f"comparison_{mode}.json").write_text(json.dumps(results[mode], ensure_ascii=False, indent=2), encoding="utf-8")
                (OUTPUT / f"comparison_{mode}_itinerary.txt").write_text(results[mode]["itinerary"], encoding="utf-8")
    modes = ["single", "supervisor"]
    random.SystemRandom().shuffle(modes)
    mapping = dict(zip(("A", "B"), modes))
    print("블라인드 채점 중...", flush=True)
    scores, usage = judge(client, {letter: results[mode] for letter, mode in mapping.items()})
    content = report(results, scores, mapping, usage)
    (OUTPUT / "comparison_report.md").write_text(content, encoding="utf-8")
    print(content)
    print(f"\n저장: {OUTPUT / 'comparison_report.md'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"비교 실행 실패: {type(exc).__name__} (상태 코드: {getattr(exc, 'status_code', '없음')})", file=sys.stderr)
        detail = getattr(exc, "message", "")
        if detail:
            for key in ("UPSTAGE_API_KEY", "TIMELY_API_KEY"):
                value = os.getenv(key)
                if value:
                    detail = detail.replace(value, "[비공개]")
            print(f"오류 상세: {detail}", file=sys.stderr)
        sys.exit(1)
