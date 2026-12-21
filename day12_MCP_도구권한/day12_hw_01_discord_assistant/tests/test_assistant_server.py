"""임시 DB를 쓰는 서버를 stdio로 실행해 각 도구를 확인합니다."""

import asyncio
import sys
import tempfile
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

PROJECT_DIR = Path(__file__).resolve().parents[1]


async def main():
    with tempfile.TemporaryDirectory(prefix="assistant_test_") as directory:
        db_path = Path(directory) / "todos.db"
        transport = StdioTransport(
            command=sys.executable,
            args=[str(PROJECT_DIR / "assistant_server.py")],
            env={"ASSISTANT_TODO_DB": str(db_path)},
            cwd=str(PROJECT_DIR),
        )
        async with Client(transport) as client:
            tools = await client.list_tools()
            print("=== 도구 목록과 읽기 전용 표시 ===")
            for tool in tools:
                print(f"{tool.name}: readOnlyHint={tool.annotations.read_only_hint if tool.annotations else None}")
            expected = {"add_todo": False, "list_todos": True, "update_todo": False, "delete_todo": False, "find_public_holidays": True, "days_until": True}
            assert {tool.name: tool.annotations.read_only_hint for tool in tools} == expected

            async def call(name, arguments):
                result = await client.call_tool(name, arguments)
                value = "\n".join(item.text for item in result.content if item.type == "text")
                print(f"\n{name} {arguments}\n{value}")
                return value

            result = await call("add_todo", {"date": "2027-01-02", "task": "노트 정리"})
            assert "1번" in result
            assert "노트 정리" in await call("list_todos", {})
            await call("update_todo", {"todo_id": 1, "date": "2027-01-03", "task": "노트 검토"})
            assert "2027-01-03 노트 검토" in await call("list_todos", {})
            await call("delete_todo", {"todo_id": 1})
            assert "등록된 할 일이 없습니다" in await call("list_todos", {})
            assert "형식" in await call("add_todo", {"date": "1월 2일", "task": "잘못된 날짜"})
            assert "없습니다" in await call("delete_todo", {"todo_id": 999})
            assert "일 남았습니다" in await call("days_until", {"target_date": "2099-12-31"})
            await call("find_public_holidays", {"year": 2027, "month": 1})
            print("\n임시 DB에서 도구 확인을 마쳤습니다.")


if __name__ == "__main__":
    asyncio.run(main())
