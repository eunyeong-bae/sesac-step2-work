"""SQLite에 할 일을 등록하고 조회하는 도구."""

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field

DB_PATH = Path(__file__).resolve().with_name("todos.db")
DATE_ERROR = "날짜는 실제로 있는 날짜를 YYYY-MM-DD 형식으로 입력해 주세요."


class AddTodoInput(BaseModel):
    content: str = Field(description="등록할 할 일의 내용")
    due_date: str = Field(description="할 일을 할 날짜. YYYY-MM-DD 형식")


class ListTodosInput(BaseModel):
    due_date: str | None = Field(
        default=None, description="조회할 날짜. YYYY-MM-DD 형식이며 생략하면 전체 조회"
    )


def _is_valid_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _create_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS todos (
            id INTEGER PRIMARY KEY,
            content TEXT NOT NULL,
            due_date TEXT NOT NULL
        )
        """
    )


@tool(args_schema=AddTodoInput)
def add_todo(content: str, due_date: str) -> str:
    """사용자가 요청한 할 일 한 건을 지정한 날짜에 등록한다."""
    content = content.strip()
    if not content:
        return "등록할 할 일의 내용을 입력해 주세요."
    if not _is_valid_date(due_date):
        return DATE_ERROR

    try:
        with closing(sqlite3.connect(DB_PATH)) as connection, connection:
            _create_table(connection)
            connection.execute(
                "INSERT INTO todos (content, due_date) VALUES (?, ?)",
                (content, due_date),
            )
    except sqlite3.Error:
        return "할 일을 저장하지 못했어요. 잠시 후 다시 시도해 주세요."

    return f"할 일을 등록했어요. {due_date} · {content}"


@tool(args_schema=ListTodosInput)
def list_todos(due_date: str | None = None) -> str:
    """저장된 할 일을 조회한다. 날짜를 생략하면 전체를 날짜순으로 보여 준다."""
    if due_date is not None and not _is_valid_date(due_date):
        return DATE_ERROR

    try:
        with closing(sqlite3.connect(DB_PATH)) as connection, connection:
            _create_table(connection)
            if due_date is None:
                rows = connection.execute(
                    "SELECT due_date, content FROM todos ORDER BY due_date, id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT due_date, content FROM todos WHERE due_date = ? ORDER BY id",
                    (due_date,),
                ).fetchall()
    except sqlite3.Error:
        return "할 일을 조회하지 못했어요. 잠시 후 다시 시도해 주세요."

    if rows:
        return "\n".join(f"- {day} · {content}" for day, content in rows)
    if due_date is None:
        return "등록된 할 일이 없어요."
    return f"{due_date}에 등록된 할 일이 없어요."


add_todo.handle_validation_error = "할 일 내용과 날짜(YYYY-MM-DD)를 입력해 주세요."
list_todos.handle_validation_error = DATE_ERROR
