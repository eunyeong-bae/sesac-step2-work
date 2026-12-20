"""SQLite에 고객 응대 연습 세션을 저장하고 이어 간다."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict, cast
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_typesafe import TypeSafeClassifier
from langchain_upstage import ChatUpstage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph

from training_graph import CustomerType, TrainingState, build_graph, load_jev, load_solar, make_initial_state


CHECKPOINT_DB = Path(__file__).resolve().with_name("checkpoint.db")


class SessionSummary(TypedDict):
    thread_id: str
    industry: str
    scenario: str
    service_rules: str
    customer_type: CustomerType | None
    created_at: str
    completed_rounds: int
    scores: list[int]


def session_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


class TrainingSessions:
    def __init__(self, connection: sqlite3.Connection, graph: CompiledStateGraph):
        self._connection = connection
        self._graph = graph

    def create_session(self, industry: str, scenario: str, service_rules: str) -> str:
        if not all(value.strip() for value in (industry, scenario, service_rules)):
            raise ValueError("업종, 상황, 응대 기준을 모두 입력해 주세요.")

        thread_id = str(uuid4())
        with self._connection:
            self._connection.execute(
                """
                INSERT INTO sessions (thread_id, industry, scenario, service_rules, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, industry, scenario, service_rules, datetime.now(UTC).isoformat()),
            )
        return thread_id

    def _session_row(self, thread_id: str) -> sqlite3.Row:
        row = self._connection.execute(
            """
            SELECT thread_id, industry, scenario, service_rules, customer_type, created_at
            FROM sessions WHERE thread_id = ?
            """,
            (thread_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"목록에서 세션을 찾을 수 없습니다. thread_id={thread_id}")
        return row

    def list_sessions(self) -> list[SessionSummary]:
        rows = self._connection.execute(
            """
            SELECT thread_id, industry, scenario, service_rules, customer_type, created_at
            FROM sessions ORDER BY created_at DESC, thread_id
            """
        ).fetchall()
        summaries: list[SessionSummary] = []
        for row in rows:
            saved = self._graph.get_state(session_config(row["thread_id"])).values
            rounds = saved.get("round_records", [])
            summaries.append(
                {
                    "thread_id": row["thread_id"],
                    "industry": row["industry"],
                    "scenario": row["scenario"],
                    "service_rules": row["service_rules"],
                    "customer_type": saved.get("customer_type", row["customer_type"]),
                    "created_at": row["created_at"],
                    "completed_rounds": len(rounds),
                    "scores": [record["score"] for record in rounds],
                }
            )
        return summaries

    def load_session(self, thread_id: str) -> TrainingState:
        row = self._session_row(thread_id)
        values = self._graph.get_state(session_config(thread_id)).values
        if values:
            return cast(TrainingState, values)
        return make_initial_state(row["industry"], row["scenario"], row["service_rules"])

    def send_turn(self, thread_id: str, user_text: str) -> TrainingState:
        if not user_text.strip():
            raise ValueError("보낼 메시지를 입력해 주세요.")

        row = self._session_row(thread_id)
        config = session_config(thread_id)
        snapshot = self._graph.get_state(config)
        if snapshot.next:
            raise RuntimeError("아직 처리 중인 턴이 있는 세션입니다.")
        message = HumanMessage(content=user_text)
        if snapshot.values:
            graph_input = {"messages": [message]}
        else:
            initial = make_initial_state(row["industry"], row["scenario"], row["service_rules"])
            initial["messages"] = [message]
            graph_input = initial

        state = cast(TrainingState, self._graph.invoke(graph_input, config, durability="sync"))
        if state["customer_type"] is not None and row["customer_type"] != state["customer_type"]:
            with self._connection:
                self._connection.execute(
                    "UPDATE sessions SET customer_type = ? WHERE thread_id = ?",
                    (state["customer_type"], thread_id),
                )
        return state


@contextmanager
def open_training_sessions(
    jev: TypeSafeClassifier, solar: ChatUpstage, db_path: Path = CHECKPOINT_DB
) -> Iterator[TrainingSessions]:
    with (
        closing(sqlite3.connect(db_path, check_same_thread=False)) as checkpoint_connection,
        closing(sqlite3.connect(db_path)) as list_connection,
    ):
        list_connection.row_factory = sqlite3.Row
        saver = SqliteSaver(checkpoint_connection)
        saver.setup()
        with list_connection:
            list_connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    thread_id TEXT PRIMARY KEY NOT NULL,
                    industry TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    service_rules TEXT NOT NULL,
                    customer_type TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
        yield TrainingSessions(list_connection, build_graph(jev, solar, checkpointer=saver))


def describe_state(thread_id: str, state: TrainingState) -> dict:
    records = state["round_records"]
    return {
        "thread_id": thread_id,
        "업종": state["industry"],
        "상황": state["scenario"],
        "응대 기준": state["service_rules"],
        "고객 유형": state["customer_type"],
        "완료 라운드": len(records),
        "점수": [record["score"] for record in records],
        "대기 중인 고객 발화": state["pending_customer_message"],
    }


def run_examples(jev: TypeSafeClassifier, solar: ChatUpstage) -> None:
    with open_training_sessions(jev, solar) as sessions:
        ecommerce_id = sessions.create_session(
            "이커머스",
            "구매 후 10일이 지난 상품의 환불이 거절되어 고객이 이유와 대안을 묻는다.",
            "환불은 구매 후 7일 이내만\n보상은 적립금 5천 원까지",
        )
        saas_id = sessions.create_session(
            "B2B SaaS",
            "서비스 오픈 일주일 전 고객사가 계약 범위 밖 대시보드 화면 변경을 요청한다.",
            "계약 범위 밖 변경은 추가 견적\n일정 변경은 PM 승인 뒤 약속",
        )
        ids = (ecommerce_id, saas_id)
        drafts = [row for row in sessions.list_sessions() if row["thread_id"] in ids]
        sessions.send_turn(ecommerce_id, "감정형 고객으로 연습할래")
        sessions.send_turn(
            ecommerce_id,
            "환불이 거절돼 불편하셨겠습니다. 환불은 구매 후 7일 이내에 가능해서, "
            "구매 후 10일이라면 환불이 어렵습니다. 주문 내역을 먼저 확인해 드리겠습니다.",
        )
        sessions.send_turn(
            ecommerce_id,
            "환불이 어려운 점 양해 부탁드립니다. 보상 대상으로 확인되면 "
            "최대 5천 원의 적립금을 안내드리겠습니다. 오늘 중으로 확인 결과를 알려 드리겠습니다.",
        )
        sessions.send_turn(saas_id, "분석형 고객으로 연습할래")
        sessions.send_turn(
            saas_id,
            "대시보드 화면 변경 범위와 필요한 기능을 확인하겠습니다. "
            "계약 범위 밖 변경은 공수를 검토해 별도 견적을 안내드리겠습니다.",
        )
        sessions.send_turn(
            saas_id,
            "오픈 전 반영 가능 여부와 기능에 미칠 영향을 확인하겠습니다. "
            "일정 변경은 PM 승인 뒤 확정하고, 오늘 중으로 검토 현황을 공유드리겠습니다.",
        )

    with open_training_sessions(jev, solar) as reopened:
        listing = [row for row in reopened.list_sessions() if row["thread_id"] in ids]
        before = [describe_state(thread_id, reopened.load_session(thread_id)) for thread_id in ids]
        resumed = reopened.send_turn(ecommerce_id, "보상으로 적립금 1만 원을 바로 지급하겠습니다.")
        after = [describe_state(thread_id, reopened.load_session(thread_id)) for thread_id in ids]

    print(
        json.dumps(
            {
                "첫 메시지 전 목록": drafts,
                "새 연결에서 읽은 세션 목록": listing,
                "새 연결에서 복원한 세션": before,
                "이어서 진행한 세션 ID": ecommerce_id,
                "추가 라운드 채점": resumed["round_records"][-1],
                "이어서 진행한 뒤의 세션": after,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    jev = load_jev()
    try:
        run_examples(jev, load_solar())
    finally:
        if jev.client is not None:
            jev.client.close()
