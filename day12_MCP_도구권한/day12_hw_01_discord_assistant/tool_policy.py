"""README의 3단계 도구 허용과 승인 정책."""

POLICY = {
    "assistant_list_todos": "바로 실행",
    "assistant_find_public_holidays": "바로 실행",
    "assistant_days_until": "바로 실행",
    "assistant_add_todo": "승인 후 실행",
    "assistant_update_todo": "승인 후 실행",
    "assistant_delete_todo": "승인 후 실행",
    "discord_discord_list_channels": "바로 실행",
    "discord_discord_read_messages": "바로 실행",
    "discord_discord_add_reaction": "바로 실행",
    "discord_discord_send_message": "바로 실행",
    "discord_discord_delete_message": "금지",
    "discord_discord_bulk_delete_messages": "금지",
}

SEND_TOOL = "discord_discord_send_message"


def select_tools(tools):
    """정책에서 허용한 실제 도구만 순서대로 고릅니다."""
    allowed = {name for name, policy in POLICY.items() if policy != "금지"}
    available = {tool.name for tool in tools}
    missing = allowed - available
    if missing:
        raise ValueError(f"허용한 도구가 없습니다: {', '.join(sorted(missing))}")
    return [tool for tool in tools if tool.name in allowed]


def build_interrupt_on(alert_channel_id):
    """고정된 알림 채널 ID를 기준으로 승인 조건을 만듭니다."""
    if not isinstance(alert_channel_id, str) or not alert_channel_id.strip():
        raise ValueError("DISCORD_ALERT_CHANNEL_ID 설정이 필요합니다.")
    alert_channel_id = alert_channel_id.strip()

    def needs_approval(request):
        args = request.tool_call.get("args")
        return not isinstance(args, dict) or args.get("channel_id") != alert_channel_id

    interrupts = {
        name: {"allowed_decisions": ["approve", "reject"]}
        for name, policy in POLICY.items()
        if policy == "승인 후 실행"
    }
    interrupts[SEND_TOOL] = {"allowed_decisions": ["approve", "reject"], "when": needs_approval}
    return interrupts
