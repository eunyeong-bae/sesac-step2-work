"""대표 요청으로 수퍼바이저의 위임 순서와 결과를 확인합니다."""

import sys
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from supervisor import create_supervisor


REQUESTS = [
    "이번 주 금요일부터 2박 3일 도쿄 여행을 가. 항공권 빼고 예산 80만 원이야. 비 오는 날은 실내 위주로 일정 짜 줘.",
    "다음 달 셋째 주말에 오사카 1박 2일, 항공권 빼고 예산 50만 원으로 일정 짜 줘.",
    "이번 주 토요일 도쿄 날씨만 알려 줘.",
]


def main():
    tool_trace = []
    supervisor = create_supervisor(tool_trace=tool_trace)
    for index, request in enumerate(REQUESTS, start=1):
        tool_trace.clear()
        print(f"\n=== 대표 요청 {index} ===\n{request}", flush=True)
        result = supervisor.invoke(
            {"messages": [{"role": "user", "content": request}]},
            config={"max_concurrency": 1},
        )
        calls = {}
        itinerary = None
        trace_names = {"weather_specialist": "날씨", "budget_specialist": "환율과 예산"}
        for message in result["messages"]:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    calls[call["id"]] = call["name"]
                    print(f"\n담당자: {call['name']}\n맡긴 내용: {call['args']}")
            elif isinstance(message, ToolMessage):
                name = calls.get(message.tool_call_id, message.name)
                if name in trace_names:
                    trace = next((item for item in tool_trace if item["specialist"] == trace_names[name]), None)
                    if trace is not None:
                        tool_trace.remove(trace)
                        if not trace["entries"]:
                            print(f"\n{name} 내부 도구 호출 없음")
                        for entry in trace["entries"]:
                            print(f"\n원본 도구 호출: {entry['name']} | 입력: {entry['args']}")
                            print(f"원본 도구 결과:\n{entry['result']}")
                print(f"\n받은 답변 ({name}):\n{message.content}")
                if name == "itinerary_specialist" and message.status != "error":
                    itinerary = message.content
        answer = result["messages"][-1].content
        print(f"\n수퍼바이저 최종 답변:\n{answer}", flush=True)
        if index == 1:
            if itinerary:
                output = HERE / "outputs" / "travel_itinerary.txt"
                output.parent.mkdir(exist_ok=True)
                output.write_text(itinerary, encoding="utf-8")
                print(f"\n일정표 저장: {output}", flush=True)
            else:
                print("\n일정표가 생성되지 않아 저장하지 않았습니다.", flush=True)


if __name__ == "__main__":
    main()
