# Windows 11 Setup Guide (Optimized for Intel i3-1115G4 / 8 GB RAM)

This guide runs the complete Evaluated Agentic RAG platform **without Docker Desktop** to conserve RAM on 8 GB laptops, using embedded persistent Qdrant (`QDRANT_MODE=path`), SQLite, and a cloud LLM (`gemini` or `groq`).

## Prerequisites

- Python 3.11 or 3.12 (`python --version`)
- Node.js 20+ (`node --version`)
- Optional: `uv` (`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`)
- Free API key for **Google Gemini** (`GEMINI_API_KEY`) or **Groq** (`GROQ_API_KEY`)

## 1. Backend Setup (PowerShell)

```powershell
git clone https://github.com/durgeshmishra18/agentic-rag-eval.git
cd agentic-rag-eval

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install backend + dev dependencies
pip install -e ".[dev]"

# Copy environment template
Copy-Item .env.example .env
```

Edit `.env` with the recommended **low-RAM settings**:

```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your-real-key-here

# Use local embedded Qdrant disk storage (zero Docker container overhead)
QDRANT_MODE=path
QDRANT_PATH=./data/qdrant_local

# Disable heavy reranker & Phoenix unless needed
RERANKER_ENABLED=false
OTEL_ENABLED=false

# Strong secret for local JWT signing
JWT_SECRET_KEY=replace-with-a-random-32-character-secret
```

Start the FastAPI backend:

```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify health: open `http://localhost:8000/health` or `http://localhost:8000/docs`.

## 2. Frontend Setup (Second PowerShell Window)

```powershell
cd agentic-rag-eval\frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite dev server automatically proxies `/v1`, `/health`, and `/metrics` to `http://localhost:8000`.

## 3. Running Tests Locally

```powershell
# Backend tests + lint
.\.venv\Scripts\Activate.ps1
pytest tests/unit evals/test_rag_pipeline.py -v
ruff check src evals tests scripts

# Frontend tests + build
cd frontend
npm test
npm run build
```

## 4. Docker Compose (When RAM Allows)

```powershell
Copy-Item .env.example .env
# Edit .env with GEMINI_API_KEY / GROQ_API_KEY and JWT_SECRET_KEY
docker compose up --build
```

- Frontend UI: `http://localhost:5173`
- FastAPI API & Swagger Docs: `http://localhost:8000/docs`
- Qdrant Dashboard: `http://localhost:6333/dashboard`
- Optional Phoenix Tracing UI: `docker compose --profile observability up --build` (`http://localhost:6006`)
