"""기존 일정표에서 둘째 날 오후만 안전하게 교체합니다."""

import re


HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
ORDINAL_DAY = re.compile(r"(?:[1-9][0-9]*\s*일차|[1-9][0-9]*\s*일째)")
CALENDAR_DAY = re.compile(r"(?:\d{1,2}월\s*\d{1,2}일|(?:20\d{2}-)?\d{1,2}-\d{1,2}(?!\d))")
AFTERNOON = re.compile(r"^(\s*)[-*]\s+(?:\*\*)?오후(?:\s*\([^)]*\))?(?:\*\*)?\s*[:：](?:\*\*)?")
BULLET = re.compile(r"^(\s*)[-*]\s+")


def is_second_afternoon_request(text):
    return bool(re.search(r"(?:둘째\s*날|두\s*번째\s*날|2\s*일차|2\s*일째).*오후", text))


def split_second_afternoon(text):
    """둘째 날 오후 항목의 앞뒤를 원문 그대로 돌려줍니다. 모호하면 None입니다."""
    lines = text.splitlines(keepends=True)
    headings = [(i, match.group(2)) for i, line in enumerate(lines)
                if (match := HEADING.match(line.strip()))]
    days = [(i, title) for i, title in headings if ORDINAL_DAY.search(title)]
    if len(days) >= 2:
        numbers = [int(re.search(r"\d+", ORDINAL_DAY.search(title).group()).group()) for _, title in days]
        if numbers[:2] != [1, 2] or len(numbers) != len(set(numbers)):
            return None
    else:
        days = [(i, title) for i, title in headings
                if CALENDAR_DAY.search(title) and not re.search(r"[~～]", title)]
        labels = [CALENDAR_DAY.search(title).group() for _, title in days]
        if len(labels) != len(set(labels)):
            return None
    if len(days) < 2:
        return None
    start = days[1][0] + 1
    end = days[2][0] if len(days) > 2 else len(lines)
    matches = [(i, match) for i in range(start, end) if (match := AFTERNOON.match(lines[i]))]
    if len(matches) != 1:
        return None
    index, match = matches[0]
    indent = len(match.group(1))
    finish = index + 1
    while finish < end:
        line = lines[finish]
        bullet = BULLET.match(line)
        if HEADING.match(line.strip()) or (bullet and len(bullet.group(1)) <= indent):
            break
        finish += 1
    # 항목 뒤의 빈 줄은 다음 내용의 일부로 남깁니다.
    while finish > index + 1 and not lines[finish - 1].strip():
        finish -= 1
    return "".join(lines[:index]), "".join(lines[finish:]), match.group(1)


def replace_second_afternoon(parts, replacement):
    before, after, indent = parts
    text = replacement.strip()
    if not text or "\n" in text or len(text) > 1000 or text.startswith(("#", "- ", "* ")):
        raise ValueError("수정 내용을 한 문단으로 확인할 수 없습니다.")
    return f"{before}{indent}- **오후:** {text}\n{after}"
