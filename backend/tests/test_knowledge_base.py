from __future__ import annotations

import unittest
from pathlib import Path

from app.knowledge_base import (
    MAX_CHUNK_TOKENS,
    _TOKEN_RE,
    format_grounded_answer,
    load_knowledge_base,
    search_knowledge_base,
)

PDF_PATH = Path(__file__).parents[1] / "knowledge_base" / "Alumnx-AI-Labs-Overview.pdf"


class KnowledgeBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks = load_knowledge_base(str(PDF_PATH.resolve()))

    def answer(self, query: str) -> str:
        return format_grounded_answer(
            query, search_knowledge_base(query, self.chunks)
        )

    def test_answers_founder_question_from_source(self) -> None:
        answer = self.answer("Who founded Alumnx AI Labs?")
        self.assertIn("Vijender Pochampally", answer)
        self.assertNotIn("FDE Talent Hunt", answer)

    def test_answers_program_fee_from_source(self) -> None:
        answer = self.answer("What is the fee for the AI FDE Accelerator Standard plan?")
        self.assertIn("20,060", answer)

    def test_answers_office_location_from_source(self) -> None:
        self.assertIn("Whitefields", self.answer("What is the Alumnx office address?"))

    def test_refuses_question_not_covered_by_source(self) -> None:
        answer = self.answer("What is the capital of Neptune?")
        self.assertIn("couldn't find that information", answer)

    def test_chunk_size_stays_within_configured_limit(self) -> None:
        self.assertTrue(
            all(
                len(_TOKEN_RE.findall(chunk.text)) <= MAX_CHUNK_TOKENS
                for chunk in self.chunks
            )
        )


if __name__ == "__main__":
    unittest.main()
