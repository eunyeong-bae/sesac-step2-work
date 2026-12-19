"""고객 응대 연습 트레이너 1단계 그래프와 Jev 확인용 예문."""

import json
import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict, cast

from dotenv import dotenv_values
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_typesafe import Choice, TypeSafeClassifier
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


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
            if state["pending_customer_message"] is not None:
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


def build_graph(jev: TypeSafeClassifier):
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

    def placeholder(node_name: str):
        def visit(_state: TrainingState):
            get_stream_writer()({"노드": node_name})
            return {}

        return visit

    graph = StateGraph(TrainingState)
    graph.add_node("입력 분류", classify_input)
    graph.add_node("고객 유형 선택", select_customer_type)
    graph.add_edge(START, "입력 분류")

    placeholders = ("고객 발화", "응대 채점", "결과 조회", "대화 안내")
    for node in placeholders:
        graph.add_node(node, placeholder(node))
        graph.add_edge(node, END)

    graph.add_conditional_edges(
        "입력 분류",
        route_input,
        ["고객 유형 선택", "응대 채점", "결과 조회", "대화 안내"],
    )
    graph.add_conditional_edges(
        "고객 유형 선택", route_customer_selection, ["고객 발화", END]
    )
    return graph.compile()


def load_jev() -> TypeSafeClassifier:
    api_key = os.getenv("TIMELY_API_KEY")
    if not api_key:
        for folder in Path(__file__).resolve().parents:
            env_file = folder / ".env"
            if (folder / "pyproject.toml").is_file() and env_file.is_file():
                api_key = dotenv_values(env_file).get("TIMELY_API_KEY")
                break
    if not api_key:
        raise SystemExit("저장소의 환경 설정에 TIMELY_API_KEY를 넣어 주세요.")

    return TypeSafeClassifier(
        model="jev",
        api_key=api_key,
        base_url="https://api.timelyrouter.ai",
        timeout=20,
    )


def run_examples(jev: TypeSafeClassifier) -> None:
    graph = build_graph(jev)
    pending = "배송이 늦었는데, 정확히 어떤 보상을 받을 수 있나요?"
    cases: list[tuple[str, CustomerType | None, str | None]] = [
        ("화난 고객으로 연습할래", None, None),
        ("죄송합니다", "감정형", pending),
        ("죄송합니다", None, None),
        ("결과 보여 줘", "감정형", pending),
        ("오늘 날씨 어때", "감정형", pending),
        ("고객 유형을 고를래. 어떤 유형으로 할지는 아직 모르겠어", None, None),
        ("분석형으로 바꿔 줘", "감정형", pending),
    ]

    for utterance, customer_type, pending_message in cases:
        messages: list[AnyMessage] = []
        if pending_message is not None:
            messages.append(AIMessage(content=pending_message))
        messages.append(HumanMessage(content=utterance))
        state: TrainingState = {
            "messages": messages,
            "industry": "이커머스",
            "scenario": "배송 지연에 대해 보상을 요청하는 고객 응대",
            "service_rules": "보상은 적립금 5천 원까지",
            "intent": None,
            "customer_type": customer_type,
            "pending_customer_message": pending_message,
            "selection_outcome": None,
        }
        path = ["START"]
        choices = {}
        final_state = state
        for event in graph.stream(state, stream_mode=["custom", "values"], version="v2"):
            if event["type"] == "values":
                final_state = event["data"]
            elif event["type"] == "custom":
                data = event["data"]
                path.append(data["노드"])
                if "선택지" in data:
                    choices[data["노드"]] = {
                        "선택지": data["선택지"],
                        "확률": data["확률"],
                    }

        path.append("END")
        result = {
            "입력": utterance,
            "초기 고객 유형": customer_type,
            "대기 발화 있음": pending_message is not None,
            "Jev 결과": choices,
            "경로": " → ".join(path),
            "선택 처리 결과": final_state["selection_outcome"],
            "최종 고객 유형": final_state["customer_type"],
        }
        latest = final_state["messages"][-1]
        if isinstance(latest, AIMessage):
            result["안내"] = latest.text
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    jev = load_jev()
    try:
        run_examples(jev)
    finally:
        if jev.client is not None:
            jev.client.close()
