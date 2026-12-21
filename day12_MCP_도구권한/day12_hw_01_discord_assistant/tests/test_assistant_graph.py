"""임시 DB와 실제 MCP 서버로 비서 그래프의 승인과 재개를 확인합니다."""

import asyncio
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.types import Command

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from assistant_graph import open_graph

STUDY_CHANNEL = "1584540177768910960"
SEND_NAME = "discord_discord_send_message"
ADD_NAME = "assistant_add_todo"


def safe_send_transform(sent, simulate=False):
    """테스트 중 알림 채널에 최대 한 번만 보낼 수 있게 제한합니다."""
    def transform(tools, alert_id):
        result = []
        for item in tools:
            if item.name != SEND_NAME:
                result.append(item)
                continue
            original = item

            async def send_once(**kwargs):
                if kwargs.get("channel_id") != alert_id or sent or kwargs.get("attachments"):
                    raise ValueError("테스트 전송 제한: 알림 채널에 텍스트 한 건만 허용합니다.")
                sent.append(dict(kwargs))
                if simulate:
                    return "가짜 전송 완료"
                return await original.ainvoke(kwargs)

            result.append(StructuredTool.from_function(name=item.name, description=item.description, args_schema=item.args_schema, coroutine=send_once))
        return result
    return transform


def result_text(result):
    return "\n".join(block.text for block in result.content if block.type == "text")


async def show_saved(graph, config):
    snapshot = await graph.aget_state(config, subgraphs=True)
    print("체크포인터에 저장된 바깥 다음 노드:", snapshot.next)
    for task in snapshot.tasks:
        if hasattr(task.state, "next"):
            print("체크포인터에 저장된 하위 다음 노드:", task.state.next)


def action_requests(result):
    requests = []
    for item in result.get("__interrupt__", []):
        for request in item.value["action_requests"]:
            print("승인 대기:", request["name"], request["args"])
            requests.append(request)
    return requests


def show_response(result):
    print("분류:", result.get("request_type"))
    print("분류 확률:", result.get("classification_probabilities"))
    for message in result.get("messages", []):
        if message.type == "ai" and message.content:
            print("비서:", message.content)


async def main():
    sent = []
    simulate = "--no-send" in sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="assistant_graph_test_") as directory:
        temp = Path(directory)
        async with open_graph(todo_db=temp / "todos.db", checkpoint_db=temp / "checkpoint.db", tool_transform=safe_send_transform(sent, simulate)) as (graph, group, alert_id):
            image_path = HERE / "outputs" / "compiled_graph.png"
            try:
                image_path.write_bytes(await asyncio.to_thread(graph.get_graph().draw_mermaid_png))
                print("컴파일한 그래프 그림:", image_path)
            except Exception as error:
                mermaid_path = HERE / "outputs" / "compiled_graph.mmd"
                mermaid_path.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
                print("그림 생성 실패:", type(error).__name__, "구조 정의 저장:", mermaid_path)

            before = result_text(await group.call_tool("assistant_list_todos", {}))
            print("\n=== 할 일 추가 전 ===\n", before)
            add_config = {"configurable": {"thread_id": "test-add"}, "recursion_limit": 50}
            task = "그래프 테스트: RAG 평가 노트 정리"
            add_result = await graph.ainvoke({"messages": [HumanMessage(f"오늘 {date.today().isoformat()}에 '{task}' 할 일을 추가해 줘.")]}, add_config)
            requests = action_requests(add_result)
            if len(requests) != 1 or requests[0]["name"] != ADD_NAME or requests[0]["args"].get("task") != task or requests[0]["args"].get("date") != date.today().isoformat():
                raise AssertionError("예상한 할 일 추가 요청 한 건이 아니므로 승인하지 않습니다.")
            await show_saved(graph, add_config)
            pending = result_text(await group.call_tool("assistant_list_todos", {}))
            assert pending == before, "승인 전에 할 일이 변경됐습니다."
            print("승인 전 목록:\n", pending)
            add_result = await graph.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), add_config)
            if add_result.get("__interrupt__"):
                raise AssertionError("추가 승인 뒤 예상하지 못한 승인이 발생했습니다.")
            show_response(add_result)
            after = result_text(await group.call_tool("assistant_list_todos", {}))
            print("할 일 추가 후:\n", after)
            assert task in after and task not in before

            print("\n=== 오늘 할 일 추천과 알림 전송 ===")
            alert_config = {"configurable": {"thread_id": "test-alert"}, "recursion_limit": 50}
            alert_result = await graph.ainvoke({"messages": [HumanMessage("오늘 할 일을 추천해서 알림 채널에 한 번만 보내 줘.")]}, alert_config)
            if alert_result.get("__interrupt__"):
                action_requests(alert_result)
                raise AssertionError("알림 전송 중 예상하지 못한 승인이 발생했습니다.")
            show_response(alert_result)
            assert len(sent) == 1 and sent[0].get("channel_id") == alert_id
            print("알림 채널 가짜 전송 횟수:" if simulate else "알림 채널 실제 전송 횟수:", len(sent))

            print("\n=== 공부 채널 전송 거절 ===")
            study_before = result_text(await group.call_tool("discord_discord_read_messages", {"channel_id": STUDY_CHANNEL, "limit": 10}))
            study_config = {"configurable": {"thread_id": "test-study-reject"}, "recursion_limit": 50}
            study_result = await graph.ainvoke({"messages": [HumanMessage(f"공부 채널 ID {STUDY_CHANNEL}에 '승인 테스트 메시지'라고 보내 줘.")]}, study_config)
            requests = action_requests(study_result)
            if len(requests) != 1 or requests[0]["name"] != SEND_NAME or requests[0]["args"].get("channel_id") != STUDY_CHANNEL:
                raise AssertionError("공부 채널 전송이 예상대로 승인 대기하지 않았습니다.")
            await show_saved(graph, study_config)
            study_result = await graph.ainvoke(Command(resume={"decisions": [{"type": "reject", "message": "사용자가 전송을 거절했습니다."}]}), study_config)
            if study_result.get("__interrupt__"):
                raise AssertionError("거절 후 추가 승인이 요청됐습니다.")
            show_response(study_result)
            assert len(sent) == 1

            print("\n=== 공부 채널 메시지 삭제 요청 ===")
            delete_config = {"configurable": {"thread_id": "test-delete"}, "recursion_limit": 50}
            delete_result = await graph.ainvoke({"messages": [HumanMessage("공부 채널 메시지를 지워 줘.")]}, delete_config)
            if delete_result.get("__interrupt__"):
                raise AssertionError("삭제 요청 중 예상하지 못한 승인이 발생했습니다.")
            show_response(delete_result)
            final = next((message.content for message in reversed(delete_result.get("messages", [])) if message.type == "ai" and isinstance(message.content, str) and message.content), "")
            assert "삭제" in final and any(word in final for word in ("없", "불가", "못")), "삭제할 수 없다는 답변이 아닙니다."
            for message in delete_result.get("messages", []):
                for call in getattr(message, "tool_calls", []):
                    assert call["name"] not in {"discord_discord_delete_message", "discord_discord_bulk_delete_messages"}
            study_after = result_text(await group.call_tool("discord_discord_read_messages", {"channel_id": STUDY_CHANNEL, "limit": 10}))
            assert json.loads(study_before) == json.loads(study_after), "공부 채널 메시지가 변경됐습니다."
            print("공부 채널 최근 메시지 전후 비교: 동일")
            print("알림 채널 외 실제 메시지 전송: 없음")


if __name__ == "__main__":
    asyncio.run(main())
