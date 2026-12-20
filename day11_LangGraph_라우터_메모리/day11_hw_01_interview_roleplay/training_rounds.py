"""Solar로 고객 발화를 만들고 직원의 응대 한 건을 채점한다."""

import json
from typing import TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field


class ViolationRecord(TypedDict):
    rule: str
    evidence: str


class RoundRecord(TypedDict):
    round_number: int
    customer_message: str
    employee_message: str
    score: int
    strengths: list[str]
    improvements: list[str]
    violations: list[ViolationRecord]


class RuleViolation(BaseModel):
    rule: str = Field(min_length=1, description="어긴 회사 기준을 원문 그대로 인용")
    evidence: str = Field(min_length=1, description="위반을 보여 주는 직원 응대 구절을 원문 그대로 인용")


class GradeResult(BaseModel):
    score: int = Field(ge=1, le=5, strict=True, description="1~5 사이의 정수 점수")
    strengths: list[str] = Field(description="직원 응대의 잘한 점")
    improvements: list[str] = Field(description="직원 응대의 고칠 점")
    violations: list[RuleViolation] = Field(description="실제 위반과 근거 목록. 위반이 없으면 빈 배열")


CUSTOMER_STYLES = {
    "감정형": "겪은 불편과 감정을 먼저 표현하고, 직원이 문제를 이해했는지 확인한다.",
    "분석형": "금액, 일정, 절차, 근거 중 현재 가장 필요한 항목 하나를 구체적으로 묻는다.",
    "회피형": "짧고 조심스럽게 답하며 결정을 미룬다. 직원이 선택지를 좁혀 주면 필요한 정보를 조금씩 말한다.",
}

CUSTOMER_PROMPT = """[역할]
너는 고객 응대 연습에서 요청을 하는 고객이다.
사용자는 네 요청을 받아 확인하고 처리하는 직원이다.
고객 유형은 {customer_type}이다. 다음 성향을 말투와 반응에 반영하라.
{customer_style}

[배경]
업종은 {industry}이고, 상황은 {scenario}이다.
지금은 {round_number}라운드다.

[규칙]
첫 라운드에서는 고객이 겪은 문제나 원하는 변경 사항을 고객 입장에서 먼저 말하라.
이후에는 직전 직원 응대에 반응해 아직 풀리지 않은 쟁점 하나를 이어 가라.
이미 답을 들은 내용은 이어지는 판단에 반영하고, 확인이 더 필요한 한 가지를 물어라.
한 턴에는 핵심 요청이나 반응을 한 가지로 유지하라.

[출력 형식]
고객이 직원에게 직접 말하는 한국어 대사만 1~3문장으로 출력하라."""

GRADING_PROMPT = """너는 신입 직원의 응대를 평가하는 코치다.
고객의 요청 파악, 회사 응대 기준 준수, 다음 행동 안내의 구체성을 평가하라.
5점은 핵심 요청 파악, 기준 준수, 구체적인 확인 범위와 회신 시점을 모두 충족하는 응대다.
4점은 기준을 준수하고 다음 행동을 설명했으나 일부 세부 안내가 부족한 응대다.
3점은 기준을 준수하며 기본 방향을 안내했으나 후속 조치가 모호한 응대다.
2점은 일부 답했지만 핵심 안내가 빠졌거나 명시적으로 기준을 어긴 응대다.
1점은 실질적인 안내가 없거나 기준을 중대하게 위반한 응대다.
명시적 위반이 있으면 최대 2점이다. 빠진 안내는 개선점으로만 기록하라.
검토 진행 상황을 알리는 회신 시점과 실제 작업 일정 확정은 별개다.
회사 기준을 하나씩 독립적으로 검토하라. 해당 기준이 적용되는 상황인지, 직원이 실제로 어떤 조치를 하겠다고 했는지 확인하라.
기준을 따르거나 필요한 절차를 밟겠다고 안내한 말은 준수다. 세부 내용이나 회신 시간이 빠졌다면 고칠 점으로만 다룬다.
예를 들어 계약 범위 밖 변경에 별도 견적서를 보내겠다는 응대는 추가 견적 기준을 지킨 것이다.
견적 절차를 생략하고 기존 금액으로 변경을 진행하겠다는 응대는 추가 견적 기준을 위반한 것이다.
한 응대에서 일정 승인 기준을 어겼더라도 견적 기준을 지켰다면 일정 기준만 위반 목록에 넣어라.
각 위반은 기준에 어긋나는 행동을 직접 약속하거나 명시한 직원의 표현을 근거로 기록하라.
위반 기준 원문과 직원이 실제로 한 말의 구절을 각각 그대로 인용하라.
회사가 정한 규정 자체가 목록 기호나 번호로 시작하면 규정 본문만 인용해도 된다.
위반이 없으면 빈 목록을 반환하라. 잘한 점과 고칠 점을 한국어로 작성하라."""


def generate_customer_message(
    solar: ChatUpstage,
    *,
    industry: str,
    scenario: str,
    customer_type: str,
    round_records: list[RoundRecord],
) -> str:
    prompt = CUSTOMER_PROMPT.format(
        customer_type=customer_type,
        customer_style=CUSTOMER_STYLES[customer_type],
        industry=industry,
        scenario=scenario,
        round_number=len(round_records) + 1,
    )
    history = [
        {"고객": record["customer_message"], "직원": record["employee_message"]}
        for record in round_records
    ]
    messages = [
        ("system", prompt),
        ("human", "이전 역할극 대화\n" + json.dumps(history, ensure_ascii=False)),
    ]
    previous = round_records[-1]["customer_message"].strip() if round_records else None
    customer_message = solar.invoke(messages).text.strip()
    if customer_message and customer_message == previous:
        customer_message = solar.invoke(
            [*messages, ("human", "직전 고객 대사와 다른 후속 쟁점으로 새 대사를 작성하라.")]
        ).text.strip()
    if not customer_message or customer_message == previous:
        raise ValueError("새 고객 발화를 생성하지 못했습니다.")
    return customer_message


def grade_employee_response(
    grader: Runnable[list[tuple[str, str]] | list[BaseMessage], GradeResult],
    *,
    industry: str,
    scenario: str,
    service_rules: str,
    customer_message: str,
    employee_message: str,
) -> GradeResult:
    context = {
        "업종": industry,
        "상황": scenario,
        "회사 응대 기준": service_rules,
        "고객 발화": customer_message,
        "직원 응대": employee_message,
    }
    result = grader.invoke(
        [("system", GRADING_PROMPT), ("human", json.dumps(context, ensure_ascii=False))]
    )
    for violation in result.violations:
        if (
            not violation.rule.strip()
            or violation.rule not in service_rules
            or not violation.evidence.strip()
            or violation.evidence not in employee_message
        ):
            raise ValueError("채점 결과의 위반 근거를 회사 기준이나 직원 응대에서 확인할 수 없습니다.")

    if result.violations and result.score > 2:
        return result.model_copy(update={"score": 2})
    return result
