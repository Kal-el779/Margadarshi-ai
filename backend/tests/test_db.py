from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.db import (
    delete_conversation,
    ensure_conversation,
    init_db,
    list_conversations,
    save_message,
    update_message_feedback,
)


class DatabaseTests(unittest.TestCase):
    def test_conversation_and_feedback_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "test.db")
            with patch.dict(os.environ, {"SQLITE_DB_PATH": db_file}):
                init_db()
                ensure_conversation("conv-1", title="Alumnx fees", session_id="sess-a")
                ensure_conversation("conv-2", title="Other user", session_id="sess-b")
                save_message(
                    message_id="msg-1",
                    conversation_id="conv-1",
                    role="assistant",
                    content="Fee is 20,060.",
                    input_tokens=300,
                    output_tokens=40,
                    estimated_cost_usd=0.000035,
                    category="Fees & Admissions",
                    sentiment="neutral",
                    sentiment_source="ai_evaluated",
                )
                self.assertFalse(update_message_feedback("msg-1", "not_happy", session_id="sess-b"))
                self.assertTrue(update_message_feedback("msg-1", "happy", session_id="sess-a"))
                with self.assertRaises(PermissionError):
                    ensure_conversation("conv-1", title="Hijack", session_id="sess-b")
                convs = list_conversations(session_id="sess-a")
                self.assertEqual(list_conversations(session_id=None), [])
                self.assertFalse(delete_conversation("conv-1", session_id="sess-b"))
                self.assertTrue(delete_conversation("conv-1", session_id="sess-a"))
                self.assertEqual(list_conversations(session_id="sess-a"), [])

        self.assertEqual(len(convs), 1)
        self.assertEqual(convs[0]["title"], "Alumnx fees")
        msg = convs[0]["messages"][0]
        self.assertEqual(msg["feedback"], "happy")
        self.assertEqual(msg["sentimentSource"], "human_provided")


if __name__ == "__main__":
    unittest.main()
