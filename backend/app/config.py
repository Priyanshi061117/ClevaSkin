
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Application configuration
APP_NAME = "ClevaSkin AI"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "AI-powered personalized skincare product suitability "
    "and recommendation system."
)


# Backend configuration
API_PREFIX = "/api"


# RAG configuration
RAG_INDEX_DIR = PROJECT_ROOT / "rag" / "index"

RAG_DEFAULT_TOP_K = 5
RAG_MAX_TOP_K = 10

