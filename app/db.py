"""One place that opens database connections."""

import psycopg
from pgvector.psycopg import register_vector

from app.config import DB_SETTINGS


def connect(with_vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(**DB_SETTINGS, connect_timeout=5)
    if with_vector:
        # Teaches psycopg the vector type. The extension must already exist,
        # which is why init_db.py connects with with_vector=False.
        register_vector(conn)
    return conn
