-- Adds the "vector" column type and the distance operators
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per file you load
CREATE TABLE IF NOT EXISTS documents (
    id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_name  TEXT NOT NULL,
    file_path  TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per piece of a file. Search happens on this table.
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,       -- position of the chunk inside the file
    page        INT,                -- used for citations; empty for Markdown
    content     TEXT NOT NULL,
    embedding   VECTOR(384),        -- 384 = output size of bge-small-en-v1.5
    UNIQUE (document_id, chunk_index)
);

-- HNSW index: finds near vectors without comparing against every row.
-- The result is approximate. vector_cosine_ops matches the <=> operator.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Keyword search: the words of each chunk, reduced to their stems
-- ("trained" becomes "train") with common words such as "the" removed.
-- PostgreSQL fills this column itself, so ingestion does not change.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS search_text TSVECTOR
    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

-- GIN index: looks up which chunks contain a word, like the index of a book.
CREATE INDEX IF NOT EXISTS chunks_search_text_idx
    ON chunks USING gin (search_text);
