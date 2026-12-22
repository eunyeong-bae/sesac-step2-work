"""일정의 다른 문구를 보존하는지 확인합니다."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from itinerary_edit import replace_second_afternoon, split_second_afternoon


class ItineraryEditTests(unittest.TestCase):
    def test_only_second_afternoon_changes(self):
        original = ("# 여행\n\n## 1일차\n- **오후:** 첫날 일정\n\n"
                    "## 2일차\n- **오전:** 아침\n- **오후:** 기존 오후\n"
                    "  - 세부 일정\n- **저녁:** 식사\n\n## 3일차\n- **오후:** 귀가\n")
        parts = split_second_afternoon(original)
        updated = replace_second_afternoon(parts, "실내 쇼핑을 합니다.")
        self.assertEqual(updated, original.replace("- **오후:** 기존 오후\n  - 세부 일정\n", "- **오후:** 실내 쇼핑을 합니다.\n"))

    def test_date_headings_work(self):
        original = "## 12월 25일(금)\n- 오후: 첫날\n## 12월 26일(토)\n- 오후: 둘째날\n## 12월 27일(일)\n- 오후: 마지막\n"
        self.assertEqual(replace_second_afternoon(split_second_afternoon(original), "쇼핑"),
                         original.replace("- 오후: 둘째날", "- **오후:** 쇼핑"))

    def test_ambiguous_afternoon_is_rejected(self):
        original = "## 1일차\n- 오후: 산책\n## 2일차\n- 오전: 식사\n## 3일차\n- 오후: 귀가\n"
        self.assertIsNone(split_second_afternoon(original))

    def test_repeated_day_headings_are_rejected(self):
        original = "## 1일차\n- 오후: 산책\n## 1일차\n- 오후: 식사\n## 2일차\n- 오후: 쇼핑\n"
        self.assertIsNone(split_second_afternoon(original))


if __name__ == "__main__":
    unittest.main()
