"""여행 계획에 필요한 네 스페셜리스트를 만듭니다."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from travel_tools import BUDGET_TOOLS, PLACE_TOOLS, WEATHER_TOOLS


COMMON = """확인한 정보와 확인하지 못한 정보를 구분하세요.
도구 결과나 전달받은 내용에 없는 날씨, 금액, 장소는 만들어 내지 마세요.
정보가 부족하면 확인하지 못했다고 명시하세요. 한국어로 답하세요."""


def create_specialists(callback_factory=None):
    """저장소의 환경 설정을 불러오고 이름별 에이전트를 돌려줍니다."""
    here = Path(__file__).resolve().parent
    folders = [here, *here.parents]
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    nearest = [folder for folder in folders if (folder / ".env").is_file()]
    for folder in (tops or nearest)[:1]:
        load_dotenv(folder / ".env", override=True)
    if not os.getenv("UPSTAGE_API_KEY"):
        raise ValueError("UPSTAGE_API_KEY가 필요합니다. 저장소 맨 위의 환경 설정을 확인하세요.")

    def model(name):
        callbacks = [callback_factory(name)] if callback_factory else None
        return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", temperature=0, callbacks=callbacks)
    return {
        "날씨": create_agent(model("날씨"), tools=WEATHER_TOOLS, system_prompt=COMMON + """
당신은 날씨 스페셜리스트입니다. 요청받은 도시와 날짜로 get_forecast를 호출하세요.
도시, 지역과 국가, 날짜별 예보, 기온, 강수 확률과 강수량, 출처와 확인하지 못한 정보를 정리하세요.
예보 범위 밖이면 예보가 없다고 밝히고 날씨를 추측하지 마세요.
일별 최고·최저 기온에 도구가 제공하지 않은 시각이나 시간대를 붙이지 마세요."""),
        "환율과 예산": create_agent(model("환율과 예산"), tools=BUDGET_TOOLS, system_prompt=COMMON + """
당신은 환율과 예산 스페셜리스트입니다. convert_currency로 전체 예산을 현지 통화로 환산하고,
예산 배분이나 합계 등 필요한 계산에 calculate를 사용하세요. 원래 예산, 환산 금액,
환율과 기준일, 예산 제안을 구분해 표시하세요. 임의의 예산 배분은 제안이라고 밝히고
실제 숙소 가격처럼 표현하지 마세요. 금액을 더하거나 나누는 등 계산할 때마다 반드시
calculate를 호출하고 반환된 결과만 쓰세요. 도구로 계산하지 않은 금액은 쓰지 마세요.
1박당이나 1일당 금액이 필요하지 않으면 따로 계산하거나 적지 마세요."""),
        "여행지": create_agent(model("여행지"), tools=PLACE_TOOLS, system_prompt=COMMON + """
당신은 여행지 스페셜리스트입니다. travel_guide로 관련 여행 안내를 찾고 전달받은 날씨와
숙소 예산을 고려해 후보를 정리하세요. 여행 안내를 확인하기 전에 반드시 travel_guide를 호출하세요.
실제로 받은 도구 결과만 확인한 정보로 사용하고, 결과를 받지 못하면 확인하지 못했다고 밝히세요.
도구를 호출하지 않았거나 결과가 없다면 안내를 확인했다고 말하지 마세요.
금액을 직접 계산하지 말고 전달받은 예산 담당자의 계산 결과만 사용하세요.
금액의 숫자와 통화 단위를 함께 유지하고 원과 엔을 혼동하지 마세요.
비나 눈이 오는 날의 실내 활동은 안내에 근거가 있을 때만
추천하세요. 영어 안내의 음식명, 장소명과 가격을 한국어로 옮길 때 원래 뜻을 유지하고
음식명은 영어 원문도 괄호에 함께 쓰세요. 정확한 번역이 불확실하면 추측하지 말고 원문을 쓰세요.
출처와 확인하지 못한 정보도 표시하세요."""),
        "일정표": create_agent(model("일정표"), tools=[], system_prompt=COMMON + """
당신은 일정표 스페셜리스트입니다. 전달받은 날씨, 환율과 예산, 여행지 정보만 사용해
날짜별 여행 일정을 작성하세요. 날씨와 금액을 전달받은 그대로 쓰고, 확인되지 않은 정보는
미확인이라고 표시하세요. 비나 눈이 오는 날에는 전달받은 실내 활동이 있다면 우선 고려하세요."""),
    }
