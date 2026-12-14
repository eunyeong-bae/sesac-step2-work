import json
import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

from dotenv import load_dotenv
from langchain_upstage import UpstageDocumentParseLoader


BASE_DIR = Path(__file__).parent
PDF_PATH = BASE_DIR / "data" / "youth_welfare_2026.pdf"
OUTPUT_PATH = BASE_DIR / "outputs" / "parsed_elements.jsonl"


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


def page_labels(documents):
    page_texts = [visible_text(doc.page_content) for doc in documents]
    all_text = "\n".join(page_texts)

    source_page_matches = set(
        re.findall(r"(?<!\d)(\d{1,3})\s*2026\s*나에게\s*힘이\s*되는\s*복지서비스", all_text)
    )
    source_page_matches.update(
        re.findall(r"청년층\s*(\d{1,3})(?!\d)", all_text)
    )
    sections = set(re.findall(r"(고용지원|주거지원|주거대출)", all_text))

    if len(source_page_matches) != 1:
        raise ValueError(
            "인쇄된 원본 쪽 번호를 페이지 내용에서 하나로 찾지 못했습니다: "
            f"{sorted(source_page_matches)}"
        )
    if len(sections) > 1:
        raise ValueError(
            "페이지에서 절 이름을 하나로 찾지 못했습니다: "
            f"{sorted(sections)}"
        )

    section = next(iter(sections)) if sections else None
    return int(next(iter(source_page_matches))), section


def parse_pdf():
    load_dotenv()
    loader = UpstageDocumentParseLoader(
        str(PDF_PATH),
        split="element",
        output_format="html",
        coordinates=False,
    )
    documents = loader.load()

    by_pdf_page = defaultdict(list)
    for document in documents:
        by_pdf_page[int(document.metadata["page"])].append(document)

    output_documents = []
    page_summary = []
    current_section = None
    for pdf_page_index in sorted(by_pdf_page):
        page_documents = by_pdf_page[pdf_page_index]
        source_page, section = page_labels(page_documents)
        if section is not None:
            current_section = section
        if current_section is None:
            raise ValueError(f"원본 쪽 {source_page}의 절 이름을 앞쪽 페이지에서도 찾지 못했습니다.")
        section = current_section
        page_summary.append((source_page, section, len(page_documents)))

        for document in page_documents:
            metadata = dict(document.metadata)
            metadata["pdf_page"] = pdf_page_index
            metadata["page"] = source_page
            metadata["section"] = section
            output_documents.append(
                {"page_content": document.page_content, "metadata": metadata}
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for document in output_documents:
            output_file.write(json.dumps(document, ensure_ascii=False) + "\n")

    print(f"요소 수: {len(output_documents)}")
    print(f"PDF 쪽 수: {len(page_summary)}")
    print(f"저장 위치: {OUTPUT_PATH}")
    print("쪽별 요약 (원본 쪽, 절, 요소 수):")
    for summary in page_summary:
        print(summary)


if __name__ == "__main__":
    parse_pdf()
