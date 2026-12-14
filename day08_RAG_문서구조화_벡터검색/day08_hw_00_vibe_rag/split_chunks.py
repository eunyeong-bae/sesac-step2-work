import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from langchain_core.documents import Document


BASE_DIR = Path(__file__).parent
INPUT_PATH = BASE_DIR / "outputs" / "parsed_elements.jsonl"
OUTPUT_PATH = BASE_DIR / "outputs" / "chunks.jsonl"


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def text(self):
        return " ".join(part.strip() for part in self.parts if part.strip())


def visible_text(content):
    parser = TextExtractor()
    parser.feed(content)
    return parser.text()


def split_chunks():
    elements = []
    for line in INPUT_PATH.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        elements.append(
            Document(
                page_content=record["page_content"],
                metadata=record["metadata"],
            )
        )

    chunks = [document for document in elements if visible_text(document.page_content)]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(
                json.dumps(
                    {
                        "page_content": chunk.page_content,
                        "metadata": chunk.metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    categories = Counter(chunk.metadata.get("category", "(category 없음)") for chunk in chunks)
    table_chunks = [chunk for chunk in chunks if chunk.metadata.get("category") == "table"]
    max_length = max(len(visible_text(chunk.page_content)) for chunk in chunks)

    print(f"입력 요소: {len(elements)}")
    print(f"빈 텍스트 요소 제외: {len(elements) - len(chunks)}")
    print(f"청크 수: {len(chunks)}")
    print(f"표 청크 수: {len(table_chunks)}")
    print(f"가장 긴 청크: {max_length}자 (HTML 태그 제외 텍스트 기준)")
    print(f"저장 위치: {OUTPUT_PATH}")
    print("요소 종류별 청크 수:")
    for category, count in sorted(categories.items()):
        print(f"- {category}: {count}")


if __name__ == "__main__":
    split_chunks()
