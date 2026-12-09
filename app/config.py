"""All settings are read here, so the rest of the code never touches .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Turns text into vectors of 384 numbers and reads at most 512 tokens.
# Changing it means changing VECTOR(384) in db/schema.sql and re-embedding.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# Which service writes the answers: "ollama" (default, on this computer) or
# "gemini" (Google's API: questions and passages are sent to Google).
# The key goes in .env only, never in code.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()

# The LLM that writes answers. By default it is Ollama on this computer.
# For Ollama's cloud, set LLM_BASE_URL=https://ollama.com, a cloud model name
# and OLLAMA_API_KEY in .env. The local setup needs no key.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434").strip().rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b").strip()
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "").strip()

# How passages are found: "vector", "keyword" or "hybrid" (see app/retriever.py)
SEARCH_METHOD = os.getenv("SEARCH_METHOD", "hybrid").strip().lower()

# Reorders the search results with a second model (see app/reranker.py).
# It is about 1 GB and adds time to every question.
RERANKER_MODEL = "BAAI/bge-reranker-base"
RERANK = os.getenv("RERANK", "false").strip().lower() in ("1", "true", "yes")

# Which engine does the searching: "pgvector" or "qdrant". Documents and chunks
# are always saved in PostgreSQL; Qdrant holds a copy (see app/qdrant_store.py).
VECTOR_STORE = os.getenv("VECTOR_STORE", "pgvector").strip().lower()
QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333").strip().rstrip("/")
QDRANT_COLLECTION = "chunks"

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()

DB_SETTINGS = {
    "user": os.environ["POSTGRES_USER"],
    "password": os.environ["POSTGRES_PASSWORD"],
    "dbname": os.environ["POSTGRES_DB"],
    "host": os.environ["POSTGRES_HOST"],
    "port": os.environ["POSTGRES_PORT"],
}
