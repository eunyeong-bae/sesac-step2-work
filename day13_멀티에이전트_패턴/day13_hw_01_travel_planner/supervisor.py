"""여행 스페셜리스트에게 일을 맡기는 수퍼바이저입니다."""

from datetime import date

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_upstage import ChatUpstage

from specialists import create_specialists


def create_supervisor(tool_trace=None, callback_factory=None, today=None, checkpointer=None):
    """네 스페셜리스트를 도구로 연결한 수퍼바이저를 만듭니다."""
    agents = create_specialists(callback_factory=callback_factory)

    def run_agent(name, request):
        result = agents[name].invoke(
            {"messages": [{"role": "user", "content": request}]},
            config={"max_concurrency": 1},
        )
        if tool_trace is not None and name in ("날씨", "환율과 예산", "여행지"):
            tool_calls = {}
            entries = []
            for message in result["messages"]:
                if isinstance(message, AIMessage):
                    for call in message.tool_calls:
                        tool_calls[call["id"]] = call
                elif isinstance(message, ToolMessage) and message.tool_call_id in tool_calls:
                    call = tool_calls[message.tool_call_id]
                    entries.append({"name": call["name"], "args": call["args"], "result": message.content})
            tool_trace.append({"specialist": name, "entries": entries})
        if name == "여행지":
            calls = {
                call["id"]
                for message in result["messages"]
                if isinstance(message, AIMessage)
                for call in message.tool_calls
                if call["name"] == "travel_guide"
            }
            results = [
                message for message in result["messages"]
                if isinstance(message, ToolMessage)
                and message.tool_call_id in calls
                and message.status != "error"
                and isinstance(message.content, str)
                and message.content.startswith("출처: Wikivoyage ")
            ]
            if not results:
                return "여행 안내 확인 실패: travel_guide에서 유효한 안내를 받지 못했습니다. 여행지와 가격을 확인하지 못했습니다."
            sources = "\n".join(message.content.splitlines()[0] for message in results)
            return f"여행 안내 도구 호출 및 결과 확인:\n{sources}\n\n{result['messages'][-1].content}"
        return result["messages"][-1].content

    @tool
    def weather_specialist(request: str) -> str:
        """날씨가 필요할 때 도시와 시작일·종료일을 전달해 예보를 확인합니다."""
        return run_agent("날씨", request)

    @tool
    def budget_specialist(request: str) -> str:
        """여행 목적지와 현지 통화, 여행 예산과 원래 통화, 숙박 기간을 전달해 환율과 숙소 예산 제안을 확인합니다."""
        return run_agent("환율과 예산", request)

    @tool
    def places_specialist(request: str) -> str:
        """도시와 날짜, 날씨 결과, 예보 미확인 날짜, 전체 예산과 통화, 숙소 예산 제안, 여행자의 요청을 전달해 여행지를 찾습니다."""
        return run_agent("여행지", request)

    @tool
    def itinerary_specialist(request: str) -> str:
        """여행 조건과 날씨, 환율·예산, 여행지 담당자의 답변을 전달해 일정표를 작성합니다."""
        return run_agent("일정표", request)

    today = today or date.today()
    weekdays = ("월", "화", "수", "목", "금", "토", "일")
    prompt = f"""당신은 여행 계획 수퍼바이저입니다. 오늘은 {today} ({weekdays[today.weekday()]}요일)입니다.
상대 날짜를 오늘 기준으로 해석해 YYYY-MM-DD 형식으로 담당자에게 전달하세요.
날짜나 여행 조건이 모호해 결정을 할 수 없으면 사용자에게 확인하세요.
요청에 필요한 스페셜리스트만 호출하세요. 날씨만 물으면 weather_specialist만 호출하세요.
전체 일정은 먼저 날씨와 환율·예산을 확인하고, 그 결과를 여행지 담당자에게 전달한 뒤
날씨, 예산, 여행지 담당자의 답변을 모두 일정표 담당자에게 전달하세요.
환율·예산 담당자에게 여행 목적지와 현지 통화, 원래 예산과 통화, 숙박 기간을 반드시 전달하세요.
여행지 담당자에게 도시·날짜, 비나 눈이 예보된 날짜, 예보를 확인하지 못한 날짜,
전체 예산과 통화, 숙소 예산 제안과 여행자의 요청을 명시하세요. 확인하지 못한 값은 추측하지 마세요.
예보가 없다면 예보가 없다고 밝히고 날씨를 지어내지 마세요. 예산 제안과 실제 가격을 구분하세요.
금액의 통화와 숫자를 바꾸지 말고, 여행 안내 확인에 실패했다면 그 사실을 일정표에 전달하세요.
스페셜리스트에게 맡긴 결과를 충실하게 반영해 한국어로 답하세요."""
    prompt += "\n기존 일정의 일부를 수정할 때는 사용자가 요청한 부분만 바꾸고 나머지는 그대로 유지하세요."
    callbacks = [callback_factory("수퍼바이저")] if callback_factory else None
    model = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", temperature=0, callbacks=callbacks)
    return create_agent(
        model,
        tools=[weather_specialist, budget_specialist, places_specialist, itinerary_specialist],
        system_prompt=prompt,
        checkpointer=checkpointer,
    )
