from __future__ import annotations

import unittest

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import (
    RESUME_RATE_LIMIT,
    ChatRequest,
    HistoryMessage,
    _enforce_rate_limit,
    _rate_buckets,
    _validate_resume_magic_bytes,
    app,
)


class SecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        _rate_buckets.clear()

    def test_rate_limit_blocks_excess_requests(self) -> None:
        for _ in range(RESUME_RATE_LIMIT):
            _enforce_rate_limit("resume", "1.2.3.4", RESUME_RATE_LIMIT)
        with self.assertRaises(HTTPException) as ctx:
            _enforce_rate_limit("resume", "1.2.3.4", RESUME_RATE_LIMIT)
        self.assertEqual(ctx.exception.status_code, 429)

    def test_oversized_history_message_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            HistoryMessage(role="user", content="x" * 2001)
        with self.assertRaises(ValidationError):
            ChatRequest(
                conversation_id="11111111-1111-4111-8111-111111111111",
                message="Hi",
                history=[HistoryMessage(role="user", content="ok")] * 21,
            )

    def test_magic_bytes_rejects_spoofed_extension(self) -> None:
        with self.assertRaises(HTTPException) as pdf_ctx:
            _validate_resume_magic_bytes("fake.pdf", b"#!/bin/sh\necho pwned")
        self.assertEqual(pdf_ctx.exception.status_code, 415)

        with self.assertRaises(HTTPException) as docx_ctx:
            _validate_resume_magic_bytes("fake.docx", b"MZ\x90\x00not_a_zip")
        self.assertEqual(docx_ctx.exception.status_code, 415)

        _validate_resume_magic_bytes("real.pdf", b"%PDF-1.7\n...")
        _validate_resume_magic_bytes("real.docx", b"PK\x03\x04...")

    def test_security_headers_are_set_on_health(self) -> None:
        client = TestClient(app)
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")


if __name__ == "__main__":
    unittest.main()
