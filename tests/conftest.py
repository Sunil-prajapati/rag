"""Settings for the tests. This runs before any app module is imported."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Use your database settings if there is a .env, otherwise harmless defaults
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
for name, value in {
    "POSTGRES_USER": "rag",
    "POSTGRES_PASSWORD": "rag_local_dev",
    "POSTGRES_DB": "ragdb",
    "POSTGRES_HOST": "127.0.0.1",
    "POSTGRES_PORT": "5432",
}.items():
    os.environ.setdefault(name, value)

# The tests must not depend on the choices made in .env
os.environ["VECTOR_STORE"] = "pgvector"
os.environ["SEARCH_METHOD"] = "hybrid"
os.environ["RERANK"] = "false"
os.environ["LLM_PROVIDER"] = "ollama"  # and no test may use a real key
os.environ["GEMINI_API_KEY"] = ""
os.environ["GEMINI_MODEL"] = ""
