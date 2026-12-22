"""비교 대상 하나를 별도 프로세스에서 실행하고 측정 결과를 저장합니다."""

import json
import sys
import threading
import time
from datetime import date
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage

from single_agent import create_single_agent
from specialists import create_specialists
from supervisor import create_supervisor


REQUEST = "이번 주 금요일부터 2박 3일 도쿄 여행을 가. 항공권 빼고 예산 80만 원이야. 비 오는 날은 실내 위주로 일정 짜 줘."


class ModelRecorder(BaseCallbackHandler):
    """모델별 호출과 공급자가 반환한 토큰 사용량을 기록합니다."""

    def __init__(self, records, lock, owner):
        super().__init__()
        self.records = records
        self.lock = lock
        self.owner = owner

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        with self.lock:
            self.records[str(run_id)] = {"owner": self.owner, "status": "running", "input_tokens": None, "output_tokens": None}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.on_llm_start(serialized, messages, run_id=run_id, **kwargs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = None
        if response.generations and response.generations[0]:
            message = getattr(response.generations[0][0], "message", None)
            usage = getattr(message, "usage_metadata", None)
        with self.lock:
            record = self.records.get(str(run_id))
            if record is not None:
                record["status"] = "completed"
                if usage:
                    record["input_tokens"] = usage.get("input_tokens")
                    record["output_tokens"] = usage.get("output_tokens")

    def on_llm_error(self, error, *, run_id, **kwargs):
        with self.lock:
            if str(run_id) in self.records:
                self.records[str(run_id)]["status"] = "error"


def extract_tools(messages):
    calls = {}
    entries = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = call
        elif isinstance(message, ToolMessage) and message.tool_call_id in calls:
            call = calls[message.tool_call_id]
            entries.append({"name": call["name"], "args": call["args"], "result": message.content})
    return entries


def run(mode, today):
    records = {}
    lock = threading.Lock()
    trace = []
    factory = lambda owner: ModelRecorder(records, lock, owner)
    if mode == "single":
        create_specialists()  # 기존 설정 로더로 저장소의 API 키를 읽습니다.
        agent = create_single_agent(factory, today)
    elif mode == "supervisor":
        agent = create_supervisor(tool_trace=trace, callback_factory=factory, today=today)
    else:
        raise ValueError("알 수 없는 실행 방식입니다.")
    start = time.perf_counter()
    result = agent.invoke({"messages": [{"role": "user", "content": REQUEST}]}, config={"max_concurrency": 1})
    elapsed = time.perf_counter() - start
    model_calls = list(records.values())
    if mode == "single":
        tools = extract_tools(result["messages"])
    else:
        tools = [entry for item in trace for entry in item["entries"]]
    return {"request": REQUEST, "today": str(today), "itinerary": result["messages"][-1].content,
            "elapsed_seconds": elapsed, "model_calls": model_calls, "tools": tools}


if __name__ == "__main__":
    mode, iso_day, output = sys.argv[1:]
    Path(output).write_text(json.dumps(run(mode, date.fromisoformat(iso_day)), ensure_ascii=False, indent=2), encoding="utf-8")
