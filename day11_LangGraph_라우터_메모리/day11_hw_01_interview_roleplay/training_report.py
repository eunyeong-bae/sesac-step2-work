"""라운드 기록을 집계하고 최종 코칭 리포트를 만든다."""

import json
from collections import defaultdict
from typing import TypedDict

from langchain_core.language_models import LanguageModelInput
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from training_rounds import RoundRecord


ROUND_LIMIT = 5


class RepeatedViolation(TypedDict):
    rule: str
    count: int
    round_numbers: list[int]


class FinalReport(TypedDict):
    total_score: int
    repeated_violations: list[RepeatedViolation]
    strengths: list[str]
    weaknesses: list[str]
    next_practice: list[str]


class ReportCoaching(BaseModel):
    strengths: list[str] = Field(description="근거가 된 라운드와 함께 설명하는 강점")
    weaknesses: list[str] = Field(description="근거가 된 라운드와 함께 설명하는 약점")
    next_practice: list[str] = Field(description="다음 응대에서 연습할 구체적인 행동")


COACHING_PROMPT = """너는 신입 직원의 고객 응대 연습을 마무리하는 코치다.
한 세션의 업종, 상황, 고객 유형, 회사 응대 기준과 5개의 채점 기록을 읽어라.
강점과 약점에는 구체적인 직원 행동과 근거 라운드를 적어라.
앞 라운드에서 한 약속을 뒤에서 정정했다면 문제와 개선을 구분하라.
다음 연습에는 직원이 실제로 할 수 있는 말이나 행동을 적어라.
점수와 위반 집계는 앱이 처리한다. 제공된 기록에 근거해 한국어 코칭만 작성하라."""


def calculate_report_totals(
    round_records: list[RoundRecord],
) -> tuple[int, list[RepeatedViolation]]:
    rounds_by_rule: dict[str, set[int]] = defaultdict(set)
    for record in round_records:
        for violation in record["violations"]:
            rounds_by_rule[violation["rule"].strip()].add(record["round_number"])

    repeated: list[RepeatedViolation] = [
        {"rule": rule, "count": len(round_numbers), "round_numbers": sorted(round_numbers)}
        for rule, round_numbers in rounds_by_rule.items()
        if len(round_numbers) >= 2
    ]
    repeated.sort(key=lambda violation: (-violation["count"], violation["rule"]))
    return sum(record["score"] for record in round_records), repeated


def build_final_report(
    coach: Runnable[LanguageModelInput, ReportCoaching],
    *,
    industry: str,
    scenario: str,
    service_rules: str,
    customer_type: str | None,
    round_records: list[RoundRecord],
) -> FinalReport:
    if len(round_records) != ROUND_LIMIT:
        raise ValueError(f"최종 리포트는 완료된 라운드 {ROUND_LIMIT}개가 필요합니다.")

    total_score, repeated_violations = calculate_report_totals(round_records)
    context = {
        "업종": industry,
        "상황": scenario,
        "회사 응대 기준": service_rules,
        "고객 유형": customer_type,
        "라운드별 채점 기록": round_records,
    }
    coaching = coach.invoke(
        [("system", COACHING_PROMPT), ("human", json.dumps(context, ensure_ascii=False))]
    )
    return {
        "total_score": total_score,
        "repeated_violations": repeated_violations,
        "strengths": coaching.strengths,
        "weaknesses": coaching.weaknesses,
        "next_practice": coaching.next_practice,
    }


def format_final_report(report: FinalReport) -> str:
    lines = [f"최종 리포트 · {report['total_score']}/{ROUND_LIMIT * 5}점"]
    for label, items in (
        ("강점", report["strengths"]),
        ("약점", report["weaknesses"]),
    ):
        lines.extend(["", label, *(f"- {item}" for item in items)])

    lines.extend(["", "자주 어긴 응대 기준"])
    if report["repeated_violations"]:
        for violation in report["repeated_violations"]:
            round_numbers = "·".join(str(number) for number in violation["round_numbers"])
            lines.append(f"- {violation['rule']} — {violation['count']}회 ({round_numbers}라운드)")
    else:
        lines.append("- 반복 위반 없음")

    lines.extend(["", "다음에 연습할 것", *(f"- {item}" for item in report["next_practice"])])
    return "\n".join(lines)
