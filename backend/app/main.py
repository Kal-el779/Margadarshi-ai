from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import SentimentValue, run_chat_agent
from app.db import (
    delete_conversation,
    ensure_conversation,
    get_latest_resume_context,
    init_db,
    list_conversations,
    save_message,
    update_message_feedback,
)
from app.resume_matcher import analyze_and_match_resume

init_db()
logger = logging.getLogger("alumnx")

app = FastAPI(title="Alumnx AI Agent API", version="0.1.0")

allowed_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("FRONTEND_ORIGIN", "http://localhost:3000").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


class HistoryMessage(BaseModel):
    role: Literal["assistant", "user"]
    content: str = Field(min_length=1, max_length=2_000)


class ChatRequest(BaseModel):
    conversation_id: UUID
    message: str = Field(min_length=1, max_length=10_000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)


class StageUsage(BaseModel):
    stage: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = None


class JobMatch(BaseModel):
    title: str
    company: str | None = None
    location: str | None = None
    url: str
    match_score: int | None = None
    match_reason: str | None = None
    matching_skills: list[str] | None = None
    missing_skills: list[str] | None = None


class ChatResponse(BaseModel):
    message_id: str
    answer: str
    category: str | None = None
    sentiment: SentimentValue | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    jobs: list[JobMatch] | None = None
    stage_usage: list[StageUsage] | None = None


class ResumeResponse(BaseModel):
    message_id: str
    summary: str
    jobs: list[JobMatch]
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    stage_usage: list[StageUsage] | None = None


class FeedbackRequest(BaseModel):
    feedback: SentimentValue


RATE_WINDOW_SECONDS = 60.0
CHAT_RATE_LIMIT = 20
RESUME_RATE_LIMIT = 5
_rate_buckets: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(bucket: str, key: str, limit: int) -> None:
    now = time.monotonic()
    window = _rate_buckets[(bucket, key)]
    while window and now - window[0] > RATE_WINDOW_SECONDS:
        window.popleft()
    if len(window) >= limit:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute before trying again.",
        )
    window.append(now)


def _clean_session_id(x_session_id: str | None) -> str:
    cleaned = (x_session_id or "").strip()[:64]
    return cleaned or "default"


def _validate_resume_magic_bytes(filename: str, content: bytes) -> None:
    lower = filename.lower()
    if lower.endswith(".pdf") and not content.lstrip().startswith(b"%PDF-"):
        raise HTTPException(
            status_code=415,
            detail="Uploaded file content does not match a valid PDF document.",
        )
    if lower.endswith(".docx") and not content.startswith(b"PK\x03\x04"):
        raise HTTPException(
            status_code=415,
            detail="Uploaded file content does not match a valid .docx document.",
        )


@app.get("/health")
@app.get("/api/status")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/conversations")
def get_conversations(
    x_session_id: str | None = Header(default=None),
) -> list[dict]:
    cleaned = (x_session_id or "").strip()[:64]
    if not cleaned:
        return []
    return list_conversations(session_id=cleaned)


@app.patch("/api/messages/{message_id}/feedback")
def set_message_feedback(
    message_id: UUID,
    request: FeedbackRequest,
    x_session_id: str | None = Header(default=None),
) -> dict[str, str | bool]:
    updated = update_message_feedback(
        str(message_id),
        request.feedback,
        session_id=_clean_session_id(x_session_id),
    )
    return {"status": "ok", "persisted": updated}


@app.delete("/api/conversations/{conversation_id}")
def remove_conversation(
    conversation_id: UUID,
    x_session_id: str | None = Header(default=None),
) -> dict[str, str | bool]:
    deleted = delete_conversation(
        str(conversation_id),
        session_id=_clean_session_id(x_session_id),
    )
    return {"status": "ok", "deleted": deleted}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    http_request: Request,
    request: ChatRequest,
    x_session_id: str | None = Header(default=None),
) -> ChatResponse:
    _enforce_rate_limit("chat", _client_ip(http_request), CHAT_RATE_LIMIT)
    pdf_path = os.path.join(
        os.getenv("KNOWLEDGE_BASE_DIR", "./knowledge_base"),
        "Alumnx-AI-Labs-Overview.pdf",
    )
    session_id = _clean_session_id(x_session_id)
    conv_id = str(request.conversation_id)
    title = (
        f"{request.message[:36]}…"
        if len(request.message) > 36
        else request.message
    )
    try:
        ensure_conversation(conv_id, title=title, session_id=session_id)
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error

    try:
        resume_ctx = get_latest_resume_context(conv_id, session_id=session_id)
        reply = await run_chat_agent(
            message=request.message,
            history=[item.model_dump() for item in request.history],
            pdf_path=os.path.abspath(pdf_path),
            resume_context=resume_ctx,
        )
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="The Alumnx Knowledge Base PDF is not configured on the backend.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=500,
            detail="The configured Alumnx Knowledge Base PDF contains no readable text.",
        ) from error
    save_message(
        message_id=str(uuid4()),
        conversation_id=conv_id,
        role="user",
        content=request.message,
    )

    assistant_id = str(uuid4())
    save_message(
        message_id=assistant_id,
        conversation_id=conv_id,
        role="assistant",
        content=reply.answer,
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
        estimated_cost_usd=reply.estimated_cost_usd,
        category=reply.category,
        sentiment=reply.sentiment,
        sentiment_source="ai_evaluated" if reply.sentiment else None,
        jobs=reply.jobs,
        stage_usage=reply.stage_usage,
    )

    return ChatResponse(
        message_id=assistant_id,
        answer=reply.answer,
        category=reply.category,
        sentiment=reply.sentiment,
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
        estimated_cost_usd=reply.estimated_cost_usd,
        jobs=[JobMatch(**job) for job in reply.jobs] if reply.jobs else None,
        stage_usage=[StageUsage(**s) for s in reply.stage_usage] if reply.stage_usage else None,
    )


@app.post("/api/resume", response_model=ResumeResponse)
async def recommend_jobs(
    http_request: Request,
    conversation_id: UUID = Form(...),
    file: UploadFile = File(...),
    x_session_id: str | None = Header(default=None),
) -> ResumeResponse:
    _enforce_rate_limit("resume", _client_ip(http_request), RESUME_RATE_LIMIT)
    conv_id = str(conversation_id)
    filename = file.filename or ""
    lower_name = filename.lower()
    if not lower_name.endswith((".pdf", ".doc", ".docx")):
        raise HTTPException(
            status_code=415,
            detail="Please upload a PDF or Word document (.doc or .docx).",
        )

    content = await file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Resume must be 10 MB or smaller.")
    _validate_resume_magic_bytes(filename, content)

    try:
        result = await analyze_and_match_resume(filename, content)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        safe_msg = str(error).split("http")[0].strip()
        logger.error("Resume matching error (%s): %s", type(error).__name__, safe_msg)
        raise HTTPException(
            status_code=502,
            detail="Could not complete resume job matching. Please try again.",
        ) from error

    jobs_payload = [
        {
            "title": job.title,
            "company": job.company,
            "location": job.location,
            "url": job.url,
            "match_score": job.match_score,
            "match_reason": job.match_reason,
            "matching_skills": job.matching_skills,
            "missing_skills": job.missing_skills,
        }
        for job in result.jobs
    ]
    try:
        ensure_conversation(
            conv_id, title="Resume review", session_id=_clean_session_id(x_session_id)
        )
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    save_message(
        message_id=str(uuid4()),
        conversation_id=conv_id,
        role="user",
        content="I'd like recommendations based on my resume.",
        attachment={"name": filename, "size": len(content)},
    )
    assistant_id = str(uuid4())
    save_message(
        message_id=assistant_id,
        conversation_id=conv_id,
        role="assistant",
        content=result.summary,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        jobs=jobs_payload,
        stage_usage=result.stage_usage,
    )

    return ResumeResponse(
        message_id=assistant_id,
        summary=result.summary,
        jobs=[JobMatch(**job) for job in jobs_payload],
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
        stage_usage=[StageUsage(**s) for s in result.stage_usage] if result.stage_usage else None,
    )
