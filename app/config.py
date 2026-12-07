"""All settings are read here, so the rest of the code never touches .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Turns text into vectors of 384 numbers and reads at most 512 tokens.
# Changing it means changing VECTOR(384) in db/schema.sql and re-embedding.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

DB_SETTINGS = {
    "user": os.environ["POSTGRES_USER"],
    "password": os.environ["POSTGRES_PASSWORD"],
    "dbname": os.environ["POSTGRES_DB"],
    "host": os.environ["POSTGRES_HOST"],
    "port": os.environ["POSTGRES_PORT"],
}
