"""일정과 공부 도우미. 터미널에서 uv run python agent.py로 실행한다."""

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_upstage import ChatUpstage

from schedule_tools import SEOUL, days_until, find_special_days
from todo_tools import add_todo, list_todos
from youtube_tools import get_youtube_video_details, search_youtube_videos


SYSTEM_PROMPT = """[역할]
너는 취업 준비생의 일정과 공부를 돕는 한국어 도우미다.
공휴일·기념일, 할 일, 유튜브 영상에 관한 답은 도구 결과를 근거로 작성한다.

[규칙]
- 앱이 전달한 한국 시간(Asia/Seoul) 기준 오늘 날짜는 {today}다.
  ‘오늘’, ‘내일’, ‘이번 달’, ‘내년’은 이 날짜를 기준으로 해석한다.
  도구의 날짜 인자는 YYYY-MM-DD 형식으로 전달한다.
- 공휴일이나 기념일의 날짜를 찾을 때는 find_special_days를 쓴다.
  연도와 월을 정수로 넘기고, 공휴일은 holiday, 기념일은 anniversary를 지정한다.
- 남은 날을 물으면 days_until을 쓴다. 날짜부터 찾아야 하면 먼저 조회하고,
  조회 결과에서 확인한 날짜를 넘긴다.
- 할 일 조회에는 list_todos를 쓴다. 전체 조회일 때는 날짜를 생략한다.
  사용자가 등록을 요청했고 내용과 날짜가 확정되면 add_todo를 쓴다.
  등록 성공 응답을 받은 뒤에만 등록됐다고 말한다.
- 새 영상을 찾을 때는 search_youtube_videos를 쓴다. 요청한 개수가 있으면 반영한다.
  조회수, 좋아요 수, 길이가 필요할 때는 get_youtube_video_details를 쓴다.
  ‘그 영상’이 앞선 도구 결과에서 하나로 확인되면 그 영상의 ID를 재사용한다.
- 요청에 필요한 도구만 쓴다. 앞 도구의 결과가 다음 도구의 입력이면,
  결과를 받은 뒤 확인된 값을 넘긴다. 가리키는 대상이 여럿이거나
  필수 입력을 확정할 수 없으면 필요한 항목만 되묻는다.
- 빈 결과는 ‘조회 결과 없음’, 오류는 ‘조회 또는 등록 실패’로 알려 준다.
  일부 값이 빠졌으면 그 항목을 ‘확인할 수 없음’으로 표시한다.
  날짜, 숫자, 영상 제목과 주소는 확인된 값만 답에 포함한다.

[출력 형식]
- 결론을 먼저 짧게 답한다. 결과가 여러 개면 항목별로 한 줄씩 쓴다.
- 일정은 날짜와 이름을, 남은 날은 도구가 반환한 일수를 보여 준다.
- 할 일은 날짜와 내용을 함께 보여 준다.
- 영상은 확인된 제목, 채널, 시청 주소를 보여 준다.
  요청받은 상세 정보가 있으면 해당 영상 아래에 덧붙인다.
"""


@dataclass
class RequestContext:
    today: str


@dynamic_prompt
def prompt_with_today(request: ModelRequest[RequestContext]) -> str:
    return SYSTEM_PROMPT.format(today=request.runtime.context.today)


def _load_upstage_key() -> str:
    # 과제 폴더에서 저장소 루트까지, 가까운 파일의 키를 먼저 확인한다.
    for folder in Path(__file__).resolve().parents[:4]:
        env_file = folder / ".env"
        if env_file.is_file():
            key = (dotenv_values(env_file).get("UPSTAGE_API_KEY") or "").strip()
            if key:
                return key

    key = os.getenv("UPSTAGE_API_KEY", "").strip()
    if not key:
        raise ValueError("UPSTAGE_API_KEY를 찾을 수 없습니다.")
    return key


def build_agent():
    model = ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
        api_key=_load_upstage_key(),
    )
    return create_agent(
        model=model,
        tools=[
            find_special_days,
            days_until,
            add_todo,
            list_todos,
            search_youtube_videos,
            get_youtube_video_details,
        ],
        middleware=[prompt_with_today],
        context_schema=RequestContext,
    )


def invoke_agent(agent, messages: list[BaseMessage]) -> list[BaseMessage]:
    today = datetime.now(SEOUL).date().isoformat()
    result = agent.invoke({"messages": messages}, context=RequestContext(today=today))
    return result["messages"]


def main() -> None:
    question = input("질문> ").strip()
    if not question:
        raise SystemExit("질문을 입력해 주세요.")

    agent = build_agent()
    messages = invoke_agent(agent, [HumanMessage(content=question)])
    for message in messages:
        message.pretty_print()


if __name__ == "__main__":
    main()
