from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pymupdf

MAX_CHUNK_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 80
RESULT_LIMIT = 4

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.+/#-][a-z0-9]+)*", re.IGNORECASE)
_RUNNING_HEADER_RE = re.compile(r"^ALUMNX AI LABS\s+Company and Program Overview$", re.I)
_RUNNING_FOOTER_RE = re.compile(r"^alumnx\.com\s+·.*(?:Page\s+\d+)?$", re.I)
_PAGE_NUMBER_RE = re.compile(r"^Page\s+\d+$", re.I)
_DATE_HEADING_RE = re.compile(
    r"^(?:\d{1,2}\s+[A-Za-z]{3,}\s+to\s+\d{1,2}\s+[A-Za-z]{3,}|\d{1,2}\s+to\s+\d{1,2}\s+[AP]M)",
    re.I,
)
_STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "of",
    "on",
    "or",
    "our",
    "next",
    "the",
    "their",
    "they",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "will",
    "with",
    "you",
    "your",
}


@dataclass(frozen=True)
class KnowledgeChunk:
    text: str
    section: str
    page_start: int
    page_end: int


@dataclass(frozen=True)
class SearchResult:
    chunk: KnowledgeChunk
    score: float


def _normalise_token(token: str) -> str:
    value = token.casefold()
    if len(value) > 5 and value.endswith("ies"):
        return value[:-3] + "y"
    if value in {"begin", "begins", "began"}:
        return "start"
    if len(value) > 4 and value.endswith("s") and not value.endswith("ss"):
        return value[:-1]
    return value


def _terms(text: str) -> list[str]:
    return [
        term
        for raw in _TOKEN_RE.findall(text)
        if (term := _normalise_token(raw)) not in _STOPWORDS and len(term) > 1
    ]


def _page_headings(page: pymupdf.Page) -> set[str]:
    headings: set[str] = set()
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line["spans"]
            text = " ".join(" ".join(span["text"].split()) for span in spans).strip()
            size = max((span["size"] for span in spans), default=0)
            if (
                text
                and len(text) <= 140
                and size >= 14.5
                and not _DATE_HEADING_RE.match(text)
                and not re.search(r"\b(?:AM|PM|IST)\b", text, re.I)
            ):
                headings.add(text)
    return headings


def _split_by_tokens(text: str) -> list[str]:
    spans = list(_TOKEN_RE.finditer(text))
    if len(spans) <= MAX_CHUNK_TOKENS:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    start = 0
    while start < len(spans):
        end = min(start + MAX_CHUNK_TOKENS, len(spans))
        if end < len(spans):
            candidate = text[spans[start].start() : spans[end - 1].end()]
            boundary = max(candidate.rfind(". "), candidate.rfind("? "), candidate.rfind("! "))
            if boundary >= len(candidate) // 2:
                end = start + len(_TOKEN_RE.findall(candidate[: boundary + 1]))

        chunks.append(text[spans[start].start() : spans[end - 1].end()].strip())
        if end == len(spans):
            break
        start = max(start + 1, end - CHUNK_OVERLAP_TOKENS)
    return chunks


def _extract_sections(pdf_path: Path) -> list[tuple[str, int, str]]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Knowledge Base PDF not found: {pdf_path}")

    paragraphs: list[tuple[str, int, str]] = []
    current_section = "Alumnx AI Labs overview"
    with pymupdf.open(pdf_path) as document:
        for page_index, page in enumerate(document, start=1):
            buffered_lines: list[str] = []
            headings = {
                " ".join(heading.split()) for heading in _page_headings(page)
            }

            def flush_paragraph() -> None:
                if buffered_lines:
                    paragraphs.append(
                        (current_section, page_index, " ".join(buffered_lines))
                    )
                    buffered_lines.clear()

            for raw_line in page.get_text(sort=True).splitlines():
                line = " ".join(raw_line.split())
                if not line:
                    flush_paragraph()
                    continue
                if (
                    _RUNNING_HEADER_RE.match(line)
                    or _RUNNING_FOOTER_RE.match(line)
                    or _PAGE_NUMBER_RE.match(line)
                ):
                    continue
                if line in headings:
                    flush_paragraph()
                    current_section = line
                    buffered_lines.append(line)
                    flush_paragraph()
                    continue
                buffered_lines.append(line)
            flush_paragraph()
    return paragraphs


def _build_chunks(paragraphs: list[tuple[str, int, str]]) -> list[KnowledgeChunk]:
    chunks: list[KnowledgeChunk] = []
    current_section = ""
    section_text: list[str] = []
    section_pages: list[int] = []

    def flush_section() -> None:
        if not section_text:
            return
        joined = "\n".join(section_text)
        for piece in _split_by_tokens(joined):
            chunks.append(
                KnowledgeChunk(
                    text=piece,
                    section=current_section,
                    page_start=min(section_pages),
                    page_end=max(section_pages),
                )
            )
        section_text.clear()
        section_pages.clear()

    for section, page, text in paragraphs:
        if section != current_section and section_text:
            flush_section()
        current_section = section
        section_text.append(text)
        section_pages.append(page)
    flush_section()
    return chunks


@lru_cache(maxsize=4)
def load_knowledge_base(pdf_path: str) -> tuple[KnowledgeChunk, ...]:
    paragraphs = _extract_sections(Path(pdf_path))
    chunks = _build_chunks(paragraphs)
    if not chunks:
        raise ValueError(f"No readable text found in Knowledge Base PDF: {pdf_path}")
    return tuple(chunks)


def search_knowledge_base(
    query: str, chunks: tuple[KnowledgeChunk, ...], limit: int = RESULT_LIMIT
) -> list[SearchResult]:
    query_terms = set(_terms(query))
    if not query_terms:
        return []

    document_terms = [_terms(chunk.text) for chunk in chunks]
    document_frequencies: dict[str, int] = {}
    for terms in document_terms:
        for term in query_terms.intersection(terms):
            document_frequencies[term] = document_frequencies.get(term, 0) + 1

    average_length = sum(map(len, document_terms)) / max(1, len(document_terms))
    scored: list[SearchResult] = []
    for chunk, terms in zip(chunks, document_terms, strict=True):
        if len(terms) < 12:
            continue
        term_counts = Counter(terms)
        matched_terms = query_terms.intersection(term_counts)
        if not matched_terms:
            continue
        score = 0.0
        for term in matched_terms:
            frequency = term_counts[term]
            inverse_document_frequency = math.log(
                1
                + (len(chunks) - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            normalized_length = max(1.0, len(terms) / max(1.0, average_length))
            denominator = frequency + 1.2 * (
                1 - 0.75 + 0.75 * normalized_length
            )
            score += inverse_document_frequency * frequency * 2.2 / denominator
        score *= 0.4 + 0.6 * len(matched_terms) / len(query_terms)
        if score > 0:
            scored.append(SearchResult(chunk=chunk, score=score))
    return sorted(scored, key=lambda result: result.score, reverse=True)[:limit]


def format_grounded_answer(query: str, results: list[SearchResult]) -> str:
    if not results:
        return (
            "I couldn't find that information in the Alumnx AI Labs Knowledge Base. "
            "I don't want to guess."
        )

    query_terms = set(_terms(query))
    chunk = results[0].chunk
    lines = [
        line.strip()
        for line in re.split(r"(?<=[.!?])\s+|\n+", chunk.text)
        if line.strip()
    ]
    ranked_lines = sorted(
        enumerate(lines),
        key=lambda item: (
            len(query_terms.intersection(_terms(item[1]))),
            -item[0],
        ),
        reverse=True,
    )
    selected = [
        line
        for _, line in ranked_lines[:2]
        if query_terms.intersection(_terms(line))
    ]
    excerpt = " ".join(selected) or " ".join(lines[:3])
    if len(excerpt) > 650:
        excerpt = excerpt[:647].rsplit(" ", 1)[0] + "..."
    page_label = (
        f"p. {chunk.page_start}"
        if chunk.page_start == chunk.page_end
        else f"pp. {chunk.page_start}-{chunk.page_end}"
    )
    passage = f"{excerpt}\n(Source: {page_label}, {chunk.section})"
    return "From the Alumnx AI Labs Knowledge Base:\n\n" + passage
