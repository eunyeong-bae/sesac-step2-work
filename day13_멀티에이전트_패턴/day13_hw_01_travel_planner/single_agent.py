"""네 여행 도구를 직접 사용하는 단일 에이전트입니다."""

from datetime import date

from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from travel_tools import ALL_TOOLS


def create_single_agent(callback_factory=None, today=None):
    today = today or date.today()
    weekdays = ("월", "화", "수", "목", "금", "토", "일")
    prompt = f"""당신은 여행 계획 도우미입니다. 오늘은 {today} ({weekdays[today.weekday()]}요일)입니다.
상대 날짜를 오늘 기준 YYYY-MM-DD로 해석하고 불명확하면 사용자에게 확인하세요.
날씨, 환율, 여행 안내는 해당 도구로 확인하고 금액 계산에는 calculate를 사용하세요.
여행 날짜의 날씨와 전체 예산, 통화, 환율 기준일을 제시하세요. 여행 안내에서 볼거리와 숙소를 확인하고
비나 눈이 예보된 날은 확인된 실내 활동을 우선하세요. 예보가 없으면 추측하지 마세요.
예산 배분 제안과 실제 가격을 구분하고 확인하지 않은 날씨, 금액, 장소는 만들지 마세요.
날짜별 일정, 날씨와 예산, 출처, 확인하지 못한 정보를 한국어로 정리하세요."""
    callbacks = [callback_factory("단일 에이전트")] if callback_factory else None
    model = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", temperature=0, callbacks=callbacks)
    return create_agent(model, tools=ALL_TOOLS, system_prompt=prompt)
