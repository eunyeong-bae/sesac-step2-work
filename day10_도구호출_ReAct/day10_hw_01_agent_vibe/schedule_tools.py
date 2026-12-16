"""월별 공휴일·기념일 조회와 남은 날 계산 도구."""

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal
from urllib.parse import unquote
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field

SERVICE_URL = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"
OPERATIONS = {
    "holiday": ("getRestDeInfo", "공휴일"),
    "anniversary": ("getAnniversaryInfo", "기념일"),
}
SEOUL = ZoneInfo("Asia/Seoul")


class SpecialDayInput(BaseModel):
    year: int = Field(strict=True, ge=1000, le=9999, description="네 자리 연도")
    month: int = Field(strict=True, ge=1, le=12, description="1부터 12까지의 월")
    kind: Literal["holiday", "anniversary"] = Field(
        description="holiday는 공휴일, anniversary는 기념일"
    )


class DaysUntilInput(BaseModel):
    target_date: str = Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$",
        description="남은 날을 계산할 날짜. YYYY-MM-DD 형식",
    )


def _load_service_key() -> str:
    # 10일차 폴더, 내작업, 저장소 루트 순서로 가까운 키를 찾습니다.
    for folder in Path(__file__).resolve().parent.parents[:3]:
        env_file = folder / ".env"
        if env_file.is_file():
            key = (dotenv_values(env_file).get("DATA_GO_KR_KEY") or "").strip()
            if key:
                return unquote(key)
    return ""


def _today_in_seoul() -> date:
    return datetime.now(SEOUL).date()


@tool(args_schema=SpecialDayInput)
def find_special_days(year: int, month: int, kind: Literal["holiday", "anniversary"]) -> str:
    """지정한 연도와 월의 공휴일 또는 기념일의 날짜와 이름을 조회한다."""
    operation, label = OPERATIONS[kind]
    service_key = _load_service_key()
    if not service_key:
        return "특일 정보 API 인증키 DATA_GO_KR_KEY를 찾을 수 없습니다."

    params = {
        "ServiceKey": service_key,
        "solYear": str(year),
        "solMonth": f"{month:02d}",
        "numOfRows": 100,
        "pageNo": 1,
    }
    days: list[tuple[date, str]] = []
    while True:
        try:
            response = requests.get(f"{SERVICE_URL}/{operation}", params=params, timeout=10)
            response.raise_for_status()
        except requests.HTTPError as error:
            return f"{label} 조회 요청에 실패했습니다(HTTP {error.response.status_code})."
        except requests.RequestException:
            return f"{label} 조회 중 특일 정보 API에 연결하지 못했습니다."

        try:
            root = ElementTree.fromstring(response.content)
            if root.findtext("header/resultCode") != "00":
                return f"특일 정보 API가 {label} 조회 요청을 처리하지 못했습니다."

            total_count = int(root.findtext("body/totalCount", ""))
            if total_count == 0:
                return f"{year}년 {month}월에는 {label}이 없습니다."

            items = root.findall("body/items/item")
            if not items:
                return f"특일 정보 API의 {label} 응답에 날짜 항목이 없습니다."

            for item in items:
                day = date.fromisoformat(item.findtext("locdate", ""))
                name = item.findtext("dateName", "").strip()
                if not name:
                    return f"특일 정보 API의 {label} 응답에 날짜 이름이 없습니다."
                days.append((day, name))
        except (ElementTree.ParseError, ValueError):
            return f"특일 정보 API의 {label} 응답 형식을 읽을 수 없습니다."

        if len(days) >= total_count:
            days.sort(key=lambda entry: entry[0])
            return "\n".join(f"{day.isoformat()} {name}" for day, name in days)

        params["pageNo"] += 1


find_special_days.handle_validation_error = (
    "연도는 네 자리 정수, 월은 1~12 사이의 정수로 입력해 주세요. "
    "종류는 holiday(공휴일) 또는 anniversary(기념일)입니다."
)


@tool(args_schema=DaysUntilInput)
def days_until(target_date: str) -> str:
    """한국 시간 기준 오늘부터 지정한 날짜까지 남은 달력 일수를 계산한다."""
    try:
        target = date.fromisoformat(target_date)
    except ValueError:
        return f"입력한 날짜({target_date})는 유효한 날짜가 아닙니다."

    remaining = (target - _today_in_seoul()).days
    if remaining < 0:
        return f"입력한 날짜({target_date})는 이미 지났습니다."
    return f"{remaining}일"


days_until.handle_validation_error = "날짜를 YYYY-MM-DD 형식으로 입력해 주세요."


if __name__ == "__main__":
    for year, month, kind in (
        (2026, 12, "holiday"),
        (2027, 2, "holiday"),
        (2026, 11, "holiday"),
        (2027, 2, "anniversary"),
        (2027, 13, "holiday"),
    ):
        print(f"\n{year}년 {month}월 {OPERATIONS[kind][1]}")
        print(find_special_days.invoke({"year": year, "month": month, "kind": kind}))

    today = _today_in_seoul()
    for target in (
        today.isoformat(),
        (today + timedelta(days=1)).isoformat(),
        (today - timedelta(days=1)).isoformat(),
        "2027-02-30",
    ):
        print(f"\n{target}까지 남은 날")
        print(days_until.invoke({"target_date": target}))
