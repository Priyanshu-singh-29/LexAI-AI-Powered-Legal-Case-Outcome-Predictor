import time
import sentry_sdk
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, make_asgi_app

from app.api import analyze, upload, precedents, strategy, feedback, history, health
from app.core.config import settings

# ── Sentry ──────────────────────────────────────────────────────
if settings.SENTRY_DSN:
    sentry_sdk.init(dsn=settings.SENTRY_DSN, traces_sample_rate=0.2)

# ── Prometheus metrics ───────────────────────────────────────────
REQUEST_COUNT = Counter("lexai_requests_total", "Total requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("lexai_request_latency_seconds", "Request latency", ["endpoint"])

app = FastAPI(
    title="LexAI API",
    description="Legal Case Outcome Predictor — AI-powered analysis pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ─────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request timing middleware ─────────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency = time.perf_counter() - start
    REQUEST_COUNT.labels(request.method, request.url.path, response.status_code).inc()
    REQUEST_LATENCY.labels(request.url.path).observe(latency)
    response.headers["X-Response-Time"] = f"{latency * 1000:.1f}ms"
    return response

# ── Mount Prometheus metrics endpoint ────────────────────────────
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# ── Routers ──────────────────────────────────────────────────────
PREFIX = "/api/v1"
app.include_router(health.router,      prefix=PREFIX, tags=["Health"])
app.include_router(analyze.router,     prefix=PREFIX, tags=["Analysis"])
app.include_router(upload.router,      prefix=PREFIX, tags=["Upload"])
app.include_router(precedents.router,  prefix=PREFIX, tags=["Precedents"])
app.include_router(strategy.router,    prefix=PREFIX, tags=["Strategy"])
app.include_router(feedback.router,    prefix=PREFIX, tags=["Feedback"])
app.include_router(history.router,     prefix=PREFIX, tags=["History"])

@app.on_event("startup")
async def startup():
    from app.db.session import init_db
    from app.ml.loader import ModelLoader
    await init_db()
    ModelLoader.load_all()

@app.on_event("shutdown")
async def shutdown():
    pass
