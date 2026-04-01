# LexAI — Legal Case Outcome Predictor
### Complete Setup & Run Guide

---

## Project Structure

```
lexai/
├── index.html          ← Home page
├── about.html          ← About / architecture page
├── contact.html        ← Contact / request access page
├── README.md           ← This file
│
├── backend/            ← FastAPI Python backend
│   ├── app/
│   │   ├── api/        ← Route handlers
│   │   ├── models/     ← Pydantic schemas
│   │   ├── services/   ← Prediction, retrieval, strategy logic
│   │   ├── db/         ← SQLAlchemy models & migrations
│   │   └── ml/         ← Model loading & inference
│   ├── Dockerfile
│   └── requirements.txt
│
├── frontend/           ← React attorney UI (Vite)
│   ├── src/
│   │   ├── components/ ← All 8 UI components
│   │   ├── pages/      ← Route-level page components
│   │   ├── hooks/      ← Custom React hooks
│   │   └── store/      ← Zustand global state
│   ├── package.json
│   └── Dockerfile
│
├── ml_pipeline/        ← Training scripts (Member 1)
│   ├── data/
│   ├── notebooks/
│   ├── train/
│   └── eval/
│
└── infra/
    ├── k8s/            ← Kubernetes manifests
    └── docker-compose.yml
```

---

## Option A — Open the Frontend Pages (No Install Required)

The three marketing/info pages are pure HTML/CSS/JS with no build step.

**Open directly in browser:**
```bash
# macOS
open index.html

# Linux
xdg-open index.html

# Windows
start index.html
```

Pages: `index.html` (Home) → `about.html` (About) → `contact.html` (Contact)

---

## Option B — Run with a Local Static Server (Recommended)

**Using Python (zero install):**
```bash
cd lexai
python3 -m http.server 8080
# Open: http://localhost:8080
```

**Using Node.js:**
```bash
npx serve .
# Open the URL shown in terminal
```

**Using VS Code:**
- Install "Live Server" extension → Right-click `index.html` → "Open with Live Server"

---

## Option C — Run the Full Stack (Backend + Frontend + DB)

### Prerequisites

| Tool     | Version | Install                          |
|----------|---------|----------------------------------|
| Python   | 3.11+   | https://pyenv.run                |
| Node.js  | 20 LTS  | https://github.com/nvm-sh/nvm    |
| Docker   | 24+     | https://docs.docker.com          |
| Git      | 2.40+   | https://git-scm.com              |

### Step 1 — Configure environment

```bash
git clone https://github.com/your-org/lexai.git && cd lexai
cp .env.example .env
# Edit .env — add your ANTHROPIC_API_KEY, DATABASE_URL, AUTH0 keys, etc.
```

### Step 2 — Start infrastructure

```bash
docker compose up -d
# Starts PostgreSQL (port 5432) + Redis (port 6379)
```

### Step 3 — Backend

```bash
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000
# API: http://localhost:8000  |  Docs: http://localhost:8000/docs
```

### Step 4 — Frontend

```bash
# New terminal tab
cd frontend
npm install
npm run dev
# UI: http://localhost:5173
```

### Step 5 — ML Pipeline (Member 1 only)

```bash
cd ml_pipeline
pip install transformers datasets torch sentence-transformers faiss-cpu xgboost scikit-learn
python train/scrape_corpus.py   # Scrape 2M+ judgments (hours)
python train/preprocess.py      # Clean + label + feature engineer
python train/train_bert.py      # Fine-tune Legal-BERT (GPU recommended)
python train/train_xgboost.py   # Train XGBoost ensemble
python train/build_faiss.py     # Build FAISS index
python eval/evaluate.py         # Run evaluation suite
```

> Set `USE_MOCK_MODELS=true` in `.env` to run backend without trained models.

---

## API Endpoints

| Method   | Endpoint                    | Description                        |
|----------|-----------------------------|------------------------------------|
| POST     | /api/v1/analyze             | Case → full prediction + strategy  |
| POST     | /api/v1/upload-pdf          | PDF → extract + pre-fill           |
| GET      | /api/v1/precedents          | Semantic precedent search          |
| POST     | /api/v1/strategy/generate   | Regenerate strategy                |
| POST     | /api/v1/feedback            | Attorney rating (RLHF signal)      |
| GET      | /api/v1/history             | Paginated analysis history         |
| GET      | /api/v1/health              | Health check                       |
| DELETE   | /api/v1/case/{id}           | GDPR hard delete                   |

---

## Team — Who Runs What

| Member           | Daily commands                                              |
|------------------|-------------------------------------------------------------|
| M1 — ML/Data     | `python train/*.py`, `python eval/evaluate.py`, WandB      |
| M2 — Backend     | `uvicorn app.main:app --reload`, `alembic upgrade head`, `pytest` |
| M3 — Frontend    | `npm run dev`, `npm run build`, Sentry + Grafana dashboards |

---

## Testing

```bash
# Backend
cd backend && pytest tests/ -v

# Frontend
cd frontend && npm run test && npm run lint
```

---

## Troubleshooting

**Port 5432 already in use:**
```bash
lsof -ti:5432 | xargs kill -9
```

**alembic fails — DB not ready:**
```bash
sleep 5 && alembic upgrade head
```

**Frontend CORS error:**
```bash
echo "VITE_API_URL=http://localhost:8000" > frontend/.env.local
```

---

*LexAI — For educational and research purposes only.*
*All outputs are probabilistic estimates, not legal advice.*
