# Alumnx AI Agent API

FastAPI service for the chat and resume-matching flows.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

If PowerShell blocks the `uvicorn.exe` launcher, use `python -m uvicorn` to
start the server through Python instead.

The health endpoint is available at `http://localhost:8000/health`. The chat
endpoint now searches the included Alumnx overview PDF and returns source
passages with page references. Until Gemini access is configured, this is
extractive retrieval rather than generated answers. Resume matching remains
disabled until Gemini and the participant-specific Jobs MCP URL are available.
No demo answers or job links are fabricated.

Run the Knowledge Base checks from this directory:

```powershell
python -m unittest discover -s tests -v
```
