from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # App
    APP_ENV: str = "development"
    SECRET_KEY: str = "changeme-in-production"
    ALLOWED_ORIGINS: List[str] = ["http://localhost:5173", "http://localhost:3000"]

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://lexai:lexai@localhost:5432/lexai"
    DATABASE_POOL_SIZE: int = 10

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 3600

    # Auth0
    AUTH0_DOMAIN: str = ""
    AUTH0_AUDIENCE: str = ""
    AUTH0_ALGORITHMS: List[str] = ["RS256"]

    # Claude / Anthropic
    ANTHROPIC_API_KEY: str = ""
    CLAUDE_MODEL: str = "claude-sonnet-4-20250514"
    CLAUDE_MAX_TOKENS: int = 1500
    CLAUDE_TEMPERATURE: float = 0.4

    # ML
    USE_MOCK_MODELS: bool = False          # Set true to skip loading real models
    BERT_MODEL_PATH: str = "models/legal-bert"
    XGBOOST_MODEL_PATH: str = "models/xgb_ensemble.json"
    FAISS_INDEX_PATH: str = "models/faiss.index"
    FAISS_METADATA_PATH: str = "models/faiss_meta.pkl"
    TOP_K_PRECEDENTS: int = 50

    # Observability
    SENTRY_DSN: str = ""

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
