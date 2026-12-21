"""두 MCP 서버를 stdio로 묶어 도구와 디스코드 읽기를 확인합니다."""

import asyncio
import json
import os
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from fastmcp import Client
from fastmcp.client.group import ClientGroup
from fastmcp.client.transports import StdioTransport

HERE = Path(__file__).resolve().parent.parent
REPOSITORY_DIR = HERE.parents[2]
LOG_FILE = HERE / "mcp_server.log"


def result_json(result):
    if result.is_error:
        raise RuntimeError("디스코드 읽기 도구 호출에 실패했습니다. 서버 기록과 봇 권한을 확인하세요.")
    texts = [item.text for item in result.content if item.type == "text"]
    if len(texts) != 1:
        raise ValueError("디스코드 도구가 예상과 다른 형식의 결과를 반환했습니다.")
    return json.loads(texts[0])


def channels_in(value):
    """카테고리별 결과에서 이름과 ID가 있는 채널을 찾습니다."""
    if isinstance(value, dict):
        if "id" in value and "name" in value and "type" in value:
            yield value
        else:
            for item in value.values():
                yield from channels_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from channels_in(item)


async def main():
    token = os.getenv("DISCORD_TOKEN") or dotenv_values(REPOSITORY_DIR / ".env").get("DISCORD_TOKEN")
    if not token:
        raise RuntimeError("저장소 최상위 .env의 DISCORD_TOKEN 설정을 확인하세요.")

    servers = json.loads((HERE / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    discord_config = servers["discord"]
    guild_id = discord_config["env"]["DISCORD_ALLOWED_GUILDS"]

    with tempfile.TemporaryDirectory(prefix="discord_mcp_test_") as directory:
        assistant_config = dict(servers["assistant"])
        assistant_config["env"] = {"ASSISTANT_TODO_DB": str(Path(directory) / "todos.db")}
        discord_config["env"] = {**discord_config["env"], "DISCORD_TOKEN": token}
        group = ClientGroup({
            "assistant": Client(StdioTransport(**assistant_config, cwd=str(HERE), log_file=LOG_FILE), timeout=120),
            "discord": Client(StdioTransport(**discord_config, cwd=str(HERE), log_file=LOG_FILE), timeout=120),
        })
        async with group:
            tools = await group.list_tools()
            print(f"=== 두 서버의 도구 ({len(tools)}개) ===")
            for tool in tools:
                hint = tool.annotations.read_only_hint if tool.annotations else None
                destructive = tool.annotations.destructive_hint if tool.annotations else None
                print(f"{tool.name}: readOnlyHint={hint}, destructiveHint={destructive}")
            assert all(tool.name.startswith(("assistant_", "discord_")) for tool in tools)
            assert any(tool.name.startswith("assistant_") for tool in tools)
            assert any(tool.name.startswith("discord_") for tool in tools)

            channel_result = await group.call_tool("discord_discord_list_channels", {"guild_id": guild_id})
            channels = list(channels_in(result_json(channel_result)))
            text_channels = [channel for channel in channels if str(channel["type"]).lower() in {"0", "text", "guild_text", "guildtext"}]
            print("\n=== 텍스트 채널 이름과 ID ===")
            for channel in text_channels:
                print(f"{channel['name']}: {channel['id']}")
            study = [channel for channel in text_channels if channel["name"] == "공부"]
            if len(study) != 1:
                raise ValueError(f"공부 채널이 {len(study)}개입니다. 채널 이름과 봇 권한을 확인하세요.")
            messages = await group.call_tool("discord_discord_read_messages", {"channel_id": study[0]["id"], "limit": 10})
            print("\n=== 공부 채널의 최근 메시지 10개 ===")
            print(json.dumps(result_json(messages), ensure_ascii=False, indent=2))
            print("\n디스코드의 공부 채널과 메시지가 같은지 확인하세요.")


if __name__ == "__main__":
    asyncio.run(main())
