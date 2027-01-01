# Alumnx AI Career Copilot

Conversational AI agent for **Alumnx AI Labs** (built for the AI FDE Talent Hunt) featuring a WhatsApp-style Next.js interface, FastAPI backend, Knowledge Base retrieval, resume-to-job matching via Alumnx Jobs MCP, SQLite persistence, and an analytics & sentiment dashboard.

## Architecture & Key Technical Decisions

- **Single-Pass Structured Gemini (`gemini-3.5-flash-lite`)**: Chat turns return `answer`, `category`, and `sentiment` in one JSON-mode API call, cutting token consumption by ~79% (`~440–835` tokens per turn vs. multi-round tool loops).
- **Section-Aware BM25 Knowledge Base Retrieval**: Pre-retrieves top 2 relevant chunks from `backend/knowledge_base/Alumnx-AI-Labs-Overview.pdf` with page/section citations and strict refusal when answers are not in the source—avoiding unnecessary vector DB overhead for a 17-page document.
- **Multi-Stage Resume Pipeline + Alumnx Jobs MCP**: Parses `.pdf` (`pymupdf`) and `.docx` (`python-docx` + XML textbox/header fallback) in memory, extracts candidate skills/roles, queries `search_jobs_by_resume` (plus `search_jobs_by_keyword` fallback, with `post_job` explicitly blocked), and re-ranks jobs with `match_score`, `match_reason`, `+matching_skills`, and `-missing_skills`.
- **Unified Chat + Resume Follow-Up Memory**: Job-search queries in chat route to MCP `search_jobs_by_keyword`, and follow-up questions after a resume upload automatically include the conversation's latest resume/job match context.
- **SQLite Persistence & Stage-Wise Observability**: Conversations, messages, job cards, human feedback (`Happy`, `Neutral`, `Not happy`), AI-evaluated sentiment, and stage-wise token/cost breakdowns persist in `backend/data/alumnx.db`.

## Run Locally

### 1. Backend (FastAPI)

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Add GEMINI_FDE_TALENT_HUNT_KEY and ALUMNX_MCP_URL to backend/.env
python -m uvicorn app.main:app --reload
```

### 2. Frontend (Next.js)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

## Tests & Evaluations

```powershell
cd backend
python -m unittest discover -s tests -v
python -m evals.run_evals
```

## Deployment Notes

- **Backend**: Deploy `backend/` with [backend/Dockerfile](backend/Dockerfile) on Render or Railway. Set `GEMINI_FDE_TALENT_HUNT_KEY`, `GEMINI_BASE_URL`, `GEMINI_MODEL`, `ALUMNX_MCP_URL`, and `FRONTEND_ORIGIN` (supports comma-separated origins).
- **Frontend**: Deploy `frontend/` on Vercel with `NEXT_PUBLIC_API_URL` pointing to your deployed backend URL.
