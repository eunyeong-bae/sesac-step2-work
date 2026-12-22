"""스페셜리스트를 차례로 실행하고 도구 호출과 답변을 확인합니다."""

import sys
from datetime import date, timedelta
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from specialists import create_specialists


def run_specialist(name, agent, request):
    print(f"\n=== {name} ===", flush=True)
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    called = False
    guide_calls = set()
    guide_results = set()
    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                called = True
                if call["name"] == "travel_guide":
                    guide_calls.add(call["id"])
                print(f"도구 호출: {call['name']} | 입력: {call['args']}")
        elif isinstance(message, ToolMessage):
            if message.tool_call_id in guide_calls and message.status != "error" and message.content:
                guide_results.add(message.tool_call_id)
            print(f"도구 결과 ({message.name}):\n{message.content}")
    if not called:
        print("도구 호출 없음")
    answer = result["messages"][-1].content
    print(f"최종 답변:\n{answer}", flush=True)
    if name == "여행지" and not guide_results:
        print("여행 안내 확인 실패: travel_guide의 정상 도구 결과가 없어 일정표 생성을 중단합니다.", flush=True)
        return None
    return answer


def main():
    today = date.today()
    friday = today + timedelta(days=(4 - today.weekday()) % 7)
    last_day = friday + timedelta(days=2)
    trip = f"도쿄 {friday}부터 {last_day}까지 2박 3일, 항공권 제외 예산 800000원. 비 오는 날은 실내 위주."
    agents = create_specialists()
    weather = run_specialist("날씨", agents["날씨"], trip)
    budget = run_specialist("환율과 예산", agents["환율과 예산"], trip + " 숙소 예산을 포함해 예산 배분을 제안해 주세요.")
    places = run_specialist("여행지", agents["여행지"], f"{trip}\n\n날씨 정보:\n{weather}\n\n환율과 예산 정보:\n{budget}")
    if places is None:
        return
    run_specialist("일정표", agents["일정표"], f"{trip}\n\n날씨 정보:\n{weather}\n\n환율과 예산 정보:\n{budget}\n\n여행지 정보:\n{places}")


if __name__ == "__main__":
    main()
