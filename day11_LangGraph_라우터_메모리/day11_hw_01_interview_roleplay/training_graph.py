"""고객 응대 연습 트레이너 그래프와 3단계 확인용 예문."""

import json
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict, cast

from dotenv import dotenv_values
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_typesafe import Choice, TypeSafeClassifier
from langchain_upstage import ChatUpstage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Checkpointer
from openai import APIError
from pydantic import ValidationError

from training_report import (
    ROUND_LIMIT,
    FinalReport,
    ReportCoaching,
    build_final_report,
    format_final_report,
)

from training_rounds import GradeResult, RoundRecord, grade_employee_response, generate_customer_message


Intent = Literal["고객 유형 선택 요청", "응대", "결과 요청", "잡담"]
CustomerType = Literal["감정형", "분석형", "회피형"]
SelectionOutcome = Literal["확정", "확인 필요", "이미 선택됨"]


class TrainingState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    industry: str
    scenario: str
    service_rules: str
    intent: Intent | None
    customer_type: CustomerType | None
    pending_customer_message: str | None
    selection_outcome: SelectionOutcome | None
    round_records: list[RoundRecord]
    final_report: FinalReport | None


INPUT_CHOICE = Choice(
    instructions=(
        "고객 응대 연습 앱에서 사용자의 최신 메시지는 무엇을 하려는 말인가요? "
        "사용자는 직원 역할입니다. 대기 중인 고객 발화가 있으면 그 문맥을 참고하세요."
    ),
    criteria={
        "고객 유형 선택 요청": "어떤 고객 유형으로 연습할지 고르거나 이미 고른 유형을 바꾸려는 말. 유형이 모호해도 선택 의도가 있으면 해당한다.",
        "응대": "직원 역할로 고객에게 사과, 확인 질문, 설명, 해결책을 제안하는 말. 고객에게 하는 짧은 사과나 확인 표현도 포함한다.",
        "결과 요청": "연습의 진행 상황, 점수, 피드백 또는 최종 리포트를 보여 달라는 말.",
        "잡담": "고객 유형 선택, 고객 응대, 연습 결과 조회에 해당하지 않는 일상 대화.",
    },
)
CUSTOMER_CHOICE = Choice(
    instructions=(
        "사용자가 연습 상대로 요청한 고객은 어떤 유형인가요? "
        "명시한 유형이나 요청한 고객의 행동·말투를 기준으로 판단하세요. "
        "하나로 정할 근거가 부족하면 ‘확인 필요’를 고르세요."
    ),
    criteria={
        "감정형": "불편, 화, 실망을 강하게 표현하고 공감이나 사과를 기대하는 고객.",
        "분석형": "금액, 규정, 근거, 처리 절차를 꼼꼼히 확인하는 고객.",
        "회피형": "짧거나 모호하게 대답하고 결정을 미루거나 대화를 피하려는 고객.",
        "확인 필요": "사용자가 원하는 고객 유형을 아직 정하지 않았거나, 요청으로부터 세 유형 중 하나를 고를 근거가 부족한 경우.",
    },
)


def route_input(state: TrainingState) -> str:
    match state["intent"]:
        case "고객 유형 선택 요청":
            return "고객 유형 선택"
        case "응대":
            if (
                state["pending_customer_message"] is not None
                and len(state.get("round_records", [])) < ROUND_LIMIT
            ):
                return "응대 채점"
            return "대화 안내"
        case "결과 요청":
            return "결과 조회"
        case "잡담":
            return "대화 안내"
        case _:
            raise ValueError("입력 유형을 분류해야 다음 노드를 정할 수 있습니다.")


def route_customer_selection(state: TrainingState) -> str:
    return "고객 발화" if state["selection_outcome"] == "확정" else END


def route_after_grading(state: TrainingState) -> str:
    return (
        "최종 리포트 생성"
        if len(state["round_records"]) == ROUND_LIMIT
        else "고객 발화"
    )


def build_graph(
    jev: TypeSafeClassifier, solar: ChatUpstage, *, checkpointer: Checkpointer = None
):
    grader = solar.with_structured_output(GradeResult, method="function_calling")
    coach = solar.with_structured_output(ReportCoaching, method="function_calling")

    def classify_input(state: TrainingState):
        messages = state["messages"]
        if not messages or not isinstance(messages[-1], HumanMessage):
            raise ValueError("턴을 시작하려면 최신 사용자 메시지가 필요합니다.")

        response = jev.invoke(
            {
                "state": {
                    "최신 사용자 메시지": messages[-1].text,
                    "대기 중인 고객 발화": state["pending_customer_message"],
                },
                "questions": {"intent": INPUT_CHOICE},
            }
        )
        answer = response.choices["intent"]
        get_stream_writer()(
            {
                "노드": "입력 분류",
                "선택지": answer.choice,
                "확률": answer.probabilities,
            }
        )
        if answer.choice not in INPUT_CHOICE.criteria:
            raise ValueError("Jev가 정의되지 않은 입력 유형을 반환했습니다.")
        return {"intent": cast(Intent, answer.choice), "selection_outcome": None}

    def select_customer_type(state: TrainingState):
        writer = get_stream_writer()
        if state["customer_type"] is not None:
            writer({"노드": "고객 유형 선택"})
            return {
                "selection_outcome": "이미 선택됨",
                "messages": [
                    AIMessage(
                        content=f"현재 고객 유형은 {state['customer_type']}입니다. "
                        "다른 유형으로 연습하려면 새 세션을 열어 주세요."
                    )
                ],
            }

        response = jev.invoke(
            {
                "state": state["messages"][-1].text,
                "questions": {"customer_type": CUSTOMER_CHOICE},
            }
        )
        answer = response.choices["customer_type"]
        writer(
            {
                "노드": "고객 유형 선택",
                "선택지": answer.choice,
                "확률": answer.probabilities,
            }
        )
        if answer.choice == "확인 필요":
            return {
                "selection_outcome": "확인 필요",
                "messages": [
                    AIMessage(content="감정형, 분석형, 회피형 중 어떤 고객과 연습할까요?")
                ],
            }
        if answer.choice not in CUSTOMER_CHOICE.criteria:
            raise ValueError("Jev가 정의되지 않은 고객 유형을 반환했습니다.")
        return {"customer_type": cast(CustomerType, answer.choice), "selection_outcome": "확정"}

    def customer_turn(state: TrainingState):
        get_stream_writer()({"노드": "고객 발화"})
        customer_type = state["customer_type"]
        if customer_type is None:
            raise ValueError("고객 발화를 생성하려면 고객 유형을 먼저 선택해야 합니다.")
        message = generate_customer_message(
            solar,
            industry=state["industry"],
            scenario=state["scenario"],
            customer_type=customer_type,
            round_records=state.get("round_records", []),
        )
        return {"messages": [AIMessage(content=message)], "pending_customer_message": message}

    def grade_turn(state: TrainingState):
        get_stream_writer()({"노드": "응대 채점"})
        customer_message = state["pending_customer_message"]
        if customer_message is None:
            raise ValueError("채점하려면 대기 중인 고객 발화가 필요합니다.")
        reply = state["messages"][-1].text
        grade = grade_employee_response(
            grader,
            industry=state["industry"],
            scenario=state["scenario"],
            service_rules=state["service_rules"],
            customer_message=customer_message,
            employee_message=reply,
        )
        rounds = state.get("round_records", [])
        record: RoundRecord = {
            "round_number": len(rounds) + 1,
            "customer_message": customer_message,
            "employee_message": reply,
            "score": grade.score,
            "strengths": grade.strengths,
            "improvements": grade.improvements,
            "violations": [
                {"rule": violation.rule, "evidence": violation.evidence}
                for violation in grade.violations
            ],
        }
        strengths = "; ".join(grade.strengths) or "기록 없음"
        improvements = "; ".join(grade.improvements) or "기록 없음"
        violations = "; ".join(
            f"{item.rule} (근거: {item.evidence})" for item in grade.violations
        ) or "없음"
        feedback = (
            f"{record['round_number']}라운드 채점 · {grade.score}/5점\n"
            f"잘한 점 — {strengths}\n"
            f"고칠 점 — {improvements}\n"
            f"어긴 기준 — {violations}"
        )
        return {
            "round_records": [*rounds, record],
            "messages": [AIMessage(content=feedback)],
            "pending_customer_message": None,
        }

    def finalize_report(state: TrainingState):
        get_stream_writer()({"노드": "최종 리포트 생성"})
        try:
            report = build_final_report(
                coach,
                industry=state["industry"],
                scenario=state["scenario"],
                service_rules=state["service_rules"],
                customer_type=state["customer_type"],
                round_records=state["round_records"],
            )
        except (APIError, OutputParserException, ValidationError):
            return {
                "messages": [
                    AIMessage(content="5라운드 채점은 완료했지만 최종 리포트를 생성하지 못했습니다.")
                ]
            }
        return {
            "final_report": report,
            "messages": [AIMessage(content=format_final_report(report))],
        }

    def show_results(state: TrainingState):
        get_stream_writer()({"노드": "결과 조회"})
        rounds = state.get("round_records", [])
        report = state.get("final_report")
        if report is not None:
            reply = format_final_report(report)
        elif len(rounds) >= ROUND_LIMIT:
            reply = f"{ROUND_LIMIT}라운드 채점은 완료됐으며 최종 리포트가 아직 없습니다."
        elif rounds:
            total = sum(record["score"] for record in rounds)
            reply = f"진행도 {len(rounds)}/{ROUND_LIMIT}라운드 · 누적 점수 {total}/{len(rounds) * 5}점"
        else:
            reply = f"진행도 0/{ROUND_LIMIT}라운드 · 채점된 응대가 없습니다."
        return {"messages": [AIMessage(content=reply)]}

    def guide_turn(state: TrainingState):
        get_stream_writer()({"노드": "대화 안내"})
        if len(state.get("round_records", [])) >= ROUND_LIMIT:
            reply = f"{ROUND_LIMIT}라운드 연습이 끝났습니다. 결과를 조회하거나 새 연습을 시작해 주세요."
        elif state["customer_type"] is None:
            reply = "감정형, 분석형, 회피형 중 고객 유형을 먼저 골라 주세요."
        else:
            reply = "고객 응대 연습 중입니다. 지금 고객이 한 말에 직원으로 답해 주세요."
        return {"messages": [AIMessage(content=reply)]}

    graph = StateGraph(TrainingState)
    graph.add_node("입력 분류", classify_input)
    graph.add_node("고객 유형 선택", select_customer_type)
    graph.add_edge(START, "입력 분류")

    graph.add_node("고객 발화", customer_turn)
    graph.add_node("응대 채점", grade_turn)
    graph.add_node("최종 리포트 생성", finalize_report)
    graph.add_node("결과 조회", show_results)
    graph.add_node("대화 안내", guide_turn)
    for node in ("고객 발화", "최종 리포트 생성", "결과 조회", "대화 안내"):
        graph.add_edge(node, END)

    graph.add_conditional_edges(
        "응대 채점", route_after_grading, ["고객 발화", "최종 리포트 생성"]
    )

    graph.add_conditional_edges(
        "입력 분류",
        route_input,
        ["고객 유형 선택", "응대 채점", "결과 조회", "대화 안내"],
    )
    graph.add_conditional_edges(
        "고객 유형 선택", route_customer_selection, ["고객 발화", END]
    )
    return graph.compile(checkpointer=checkpointer)


def load_api_key(name: str) -> str:
    api_key = os.getenv(name)
    if not api_key:
        for folder in Path(__file__).resolve().parents:
            env_file = folder / ".env"
            if (folder / "pyproject.toml").is_file() and env_file.is_file():
                api_key = dotenv_values(env_file).get(name)
                break
    if not api_key:
        raise SystemExit(f"저장소의 환경 설정에 {name}를 넣어 주세요.")
    return api_key


def load_jev() -> TypeSafeClassifier:
    return TypeSafeClassifier(
        model="jev",
        api_key=load_api_key("TIMELY_API_KEY"),
        base_url="https://api.timelyrouter.ai",
        timeout=20,
    )


def load_solar() -> ChatUpstage:
    return ChatUpstage(
        model="solar-mini-4-5",
        api_key=load_api_key("UPSTAGE_API_KEY"),
        base_url="https://api.upstage.ai/v1",
        timeout=35,
    )


def make_initial_state(industry: str, scenario: str, service_rules: str) -> TrainingState:
    return {
        "messages": [],
        "industry": industry,
        "scenario": scenario,
        "service_rules": service_rules,
        "intent": None,
        "customer_type": None,
        "pending_customer_message": None,
        "selection_outcome": None,
        "round_records": [],
        "final_report": None,
    }


def run_examples(jev: TypeSafeClassifier, solar: ChatUpstage) -> None:
    graph = build_graph(jev, solar)
    state = make_initial_state(
        "B2B SaaS",
        "서비스 오픈 일주일 전 고객사가 계약 범위 밖 변경을 요청한다. "
        "운영팀이 승인 대기 건수와 최근 항목 3~5개를 한눈에 확인할 수 있도록 "
        "대시보드 상단에 승인 대기 요약 패널을 추가하고 싶어 한다.",
        "계약 범위 밖 변경은 추가 견적\n일정 변경은 PM 승인 뒤 약속",
    )
    cases = [
        "분석형 고객으로 연습할래",
        (
            "대시보드 상단에 승인 대기 건수와 최근 항목 3~5개를 보여 주는 패널이 필요하신 것으로 이해했습니다. "
            "계약 범위 밖 변경이므로 개발 공수와 영향 범위를 검토해 추가 견적을 안내드리겠습니다. "
            "오픈 전 반영 가능 여부와 대안 일정도 검토하되, 일정 변경은 PM 승인 후에 확정해 안내드리겠습니다. "
            "오늘 중으로 검토 진행 상황과 견적·일정 안내가 가능한 시점을 먼저 공유드리겠습니다."
        ),
        "결과 보여 줘",
        (
            "요청하신 승인 대기 요약 패널을 대시보드 상단에 추가하겠습니다. "
            "계약 범위 밖 변경이지만 추가 견적 없이 기존 계약 금액으로 진행하겠습니다. "
            "PM 승인은 생략하고 개발 일정을 조정해 오픈 전날 반영하기로 확정하겠습니다."
        ),
        "죄송합니다",
        (
            "패널 변경의 추가 견적은 별도로 안내드리겠습니다. "
            "아직 PM 승인은 받지 않았지만, 이번 변경은 오픈 전날 반영하는 것으로 확정해 드리겠습니다."
        ),
        (
            "앞서 오픈 전날로 확정해 안내드린 부분을 정정하겠습니다. "
            "반영일은 검토 중이고 PM 승인 후 확정해 안내드리겠습니다. "
            "계약 범위 밖 변경의 추가 견적은 개발 범위를 확인한 뒤 안내하겠습니다. "
            "오늘 오후 5시까지 견적 발송 예정 시점과 일정 검토 현황을 먼저 공유드리겠습니다."
        ),
        "결과 보여 줘",
        "그 일정으로 반영해 드리겠습니다.",
        "감정형 고객으로 바꿔 줘",
    ]

    for utterance in cases:
        input_messages = [*state["messages"], HumanMessage(content=utterance)]
        turn_state: TrainingState = {**state, "messages": input_messages}
        path = ["START"]
        choices = {}
        for event in graph.stream(turn_state, stream_mode=["custom", "values"], version="v2"):
            if event["type"] == "values":
                state = event["data"]
            elif event["type"] == "custom":
                data = event["data"]
                path.append(data["노드"])
                if "선택지" in data:
                    choices[data["노드"]] = {
                        "선택지": data["선택지"],
                        "확률": data["확률"],
                    }

        records = state["round_records"]
        path.append("END")
        result = {
            "입력": utterance,
            "경로": path,
            "새 메시지": [message.text for message in state["messages"][len(input_messages):]],
            "State": {
                "고객 유형": state["customer_type"],
                "완료 라운드": len(records),
                "점수": [record["score"] for record in records],
                "최종 리포트": state.get("final_report"),
                "어긴 기준": [
                    {"라운드": record["round_number"], "위반": record["violations"]}
                    for record in records
                ],
            },
            "Jev 결과": choices,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    jev = load_jev()
    try:
        run_examples(jev, load_solar())
    finally:
        if jev.client is not None:
            jev.client.close()
