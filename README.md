# Alumnx AI career copilot

Early-stage web app for the Alumnx AI FDE Talent Hunt. It uses a Next.js chat
interface and a FastAPI backend, with integration points planned for Gemini,
the Alumnx Knowledge Base, PostgreSQL/pgvector, and the Alumnx Jobs MCP.

## Start the frontend

```powershell
cd frontend
npm run dev
```

Open `http://localhost:3000`.

## Start the backend

In a second terminal:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

If PowerShell says the `uvicorn.exe` launcher is blocked by Application
Control, run `python -m uvicorn` as shown above to start it through Python.

The chat list, messages, and feedback currently persist in this browser's local
storage. The analytics screen reports that local data and does not imply
server-wide analytics. The backend now retrieves source passages from the
provided Alumnx overview PDF for chat questions. Gemini-generated answers and
resume-to-job matching are still waiting on API credentials and the Jobs MCP
connection.

## Needed to finish live integrations

- The official Alumnx AI Labs Knowledge Base.
- Gemini API access/credentials.
- The participant's Alumnx Jobs MCP URL and connection instructions.
- Database credentials or approval to set up a local PostgreSQL/pgvector
  instance.

Keep all API keys, database credentials, and personal MCP URLs on the backend
in environment variables. Never put them in frontend code or commit them.
