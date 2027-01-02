from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = "./data/alumnx.db"


def _db_path() -> Path:
    path = Path(os.getenv("SQLITE_DB_PATH", DEFAULT_DB_PATH))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL DEFAULT 'default',
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                estimated_cost_usd REAL,
                category TEXT,
                feedback TEXT,
                sentiment TEXT,
                sentiment_source TEXT,
                attachment_json TEXT,
                jobs_json TEXT,
                stage_usage_json TEXT,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            """
        )
        conv_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(conversations)").fetchall()
        }
        if "session_id" not in conv_cols:
            conn.execute(
                "ALTER TABLE conversations ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'"
            )
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(messages)").fetchall()
        }
        if "stage_usage_json" not in cols:
            conn.execute("ALTER TABLE messages ADD COLUMN stage_usage_json TEXT")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_conversation(
    conversation_id: str,
    title: str = "New conversation",
    timestamp: str | None = None,
    session_id: str = "default",
) -> None:
    now = timestamp or _now_iso()
    with _connect() as conn:
        existing = conn.execute(
            "SELECT id, session_id, title FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO conversations (id, session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, session_id, title, now, now),
            )
        else:
            if existing["session_id"] != session_id:
                raise PermissionError("Conversation belongs to another session.")
            if existing["title"] == "New conversation" and title != "New conversation":
                conn.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                    (title, now, conversation_id),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (now, conversation_id),
                )


def save_message(
    *,
    message_id: str,
    conversation_id: str,
    role: str,
    content: str,
    created_at: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    estimated_cost_usd: float | None = None,
    category: str | None = None,
    feedback: str | None = None,
    sentiment: str | None = None,
    sentiment_source: str | None = None,
    attachment: dict[str, Any] | None = None,
    jobs: list[dict[str, Any]] | None = None,
    stage_usage: list[dict[str, Any]] | None = None,
) -> None:
    now = created_at or _now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO messages (
                id, conversation_id, role, content, created_at,
                input_tokens, output_tokens, estimated_cost_usd,
                category, feedback, sentiment, sentiment_source,
                attachment_json, jobs_json, stage_usage_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                conversation_id,
                role,
                content,
                now,
                input_tokens,
                output_tokens,
                estimated_cost_usd,
                category,
                feedback,
                sentiment,
                sentiment_source,
                json.dumps(attachment) if attachment is not None else None,
                json.dumps(jobs) if jobs is not None else None,
                json.dumps(stage_usage) if stage_usage is not None else None,
            ),
        )


def update_message_feedback(
    message_id: str, feedback: str, session_id: str = "default"
) -> bool:
    with _connect() as conn:
        cursor = conn.execute(
            """
            UPDATE messages
            SET feedback = ?, sentiment = ?, sentiment_source = 'human_provided'
            WHERE id = ?
              AND conversation_id IN (
                  SELECT id FROM conversations WHERE session_id = ?
              )
            """,
            (feedback, feedback, message_id, session_id),
        )
        return cursor.rowcount > 0


def delete_conversation(conversation_id: str, session_id: str) -> bool:
    with _connect() as conn:
        cursor = conn.execute(
            "DELETE FROM conversations WHERE id = ? AND session_id = ?",
            (conversation_id, session_id),
        )
        return cursor.rowcount > 0


def get_latest_resume_context(
    conversation_id: str, session_id: str = "default"
) -> str | None:
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT m.content, m.jobs_json
            FROM messages m
            JOIN conversations c ON c.id = m.conversation_id
            WHERE m.conversation_id = ?
              AND c.session_id = ?
              AND m.role = 'assistant'
              AND m.jobs_json IS NOT NULL
            ORDER BY m.created_at DESC, m.rowid DESC
            LIMIT 1
            """,
            (conversation_id, session_id),
        ).fetchone()
    if row is None:
        return None

    summary = (row["content"] or "")[:400]
    jobs = json.loads(row["jobs_json"] or "[]")
    job_lines = []
    for job in jobs[:5]:
        score = f" ({job['match_score']}% match)" if job.get("match_score") is not None else ""
        missing = (
            f" | Missing: {', '.join(job['missing_skills'])}"
            if job.get("missing_skills")
            else ""
        )
        job_lines.append(f"- {job.get('title', 'Role')}{score}{missing}")
    return f"Resume Summary: {summary}\nMatched Jobs:\n" + "\n".join(job_lines)


def list_conversations(session_id: str | None = None) -> list[dict[str, Any]]:
    if not session_id:
        return []
    with _connect() as conn:
        conv_rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE session_id = ? ORDER BY updated_at DESC",
            (session_id,),
        ).fetchall()
        msg_rows = conn.execute(
            """
            SELECT m.id, m.conversation_id, m.role, m.content, m.created_at,
                   m.input_tokens, m.output_tokens, m.estimated_cost_usd,
                   m.category, m.feedback, m.sentiment, m.sentiment_source,
                   m.attachment_json, m.jobs_json, m.stage_usage_json
            FROM messages m
            JOIN conversations c ON c.id = m.conversation_id
            WHERE c.session_id = ?
            ORDER BY m.created_at ASC, m.rowid ASC
            """,
            (session_id,),
        ).fetchall()

    messages_by_conv: dict[str, list[dict[str, Any]]] = {}
    for row in msg_rows:
        msg: dict[str, Any] = {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "createdAt": row["created_at"],
        }
        if row["input_tokens"] is not None:
            msg["inputTokens"] = row["input_tokens"]
        if row["output_tokens"] is not None:
            msg["outputTokens"] = row["output_tokens"]
        if row["estimated_cost_usd"] is not None:
            msg["estimatedCostUsd"] = row["estimated_cost_usd"]
        if row["category"] is not None:
            msg["category"] = row["category"]
        if row["feedback"] is not None:
            msg["feedback"] = row["feedback"]
        if row["sentiment"] is not None:
            msg["sentiment"] = row["sentiment"]
        if row["sentiment_source"] is not None:
            msg["sentimentSource"] = row["sentiment_source"]
        if row["attachment_json"] is not None:
            msg["attachment"] = json.loads(row["attachment_json"])
        if row["jobs_json"] is not None:
            msg["jobs"] = json.loads(row["jobs_json"])
        if row["stage_usage_json"] is not None:
            msg["stageUsage"] = json.loads(row["stage_usage_json"])
        messages_by_conv.setdefault(row["conversation_id"], []).append(msg)

    return [
        {
            "id": conv["id"],
            "title": conv["title"],
            "updatedAt": conv["updated_at"],
            "messages": messages_by_conv.get(conv["id"], []),
        }
        for conv in conv_rows
    ]
