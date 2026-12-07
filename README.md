# Document Q&A assistant (RAG)

## What is in this folder

| Path | Purpose |
|---|---|
| `docker-compose.yml` | Starts PostgreSQL with pgvector |
| `.env` | Database settings (not committed to Git) |
| `requirements.txt` | Python packages |
| `db/schema.sql` | The two tables: `documents` and `chunks` |
| `app/config.py` | Reads the settings |
| `app/db.py` | Opens database connections |
| `app/init_db.py` | Creates the tables |
| `app/test_vector.py` | Day 1 check |
| `data/` | Put your PDF and Markdown files here |

## Day 1 commands (PowerShell, from this folder)

Install the packages into the project's own environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the database (needs Docker Desktop, running):

```powershell
docker compose up -d
```

Wait until the status shows `healthy`:

```powershell
docker compose ps
```

Create the tables:

```powershell
.\.venv\Scripts\python.exe -m app.init_db
```

Insert and search test vectors:

```powershell
.\.venv\Scripts\python.exe -m app.test_vector
```

## Day 2: ingestion

| Path | Purpose |
|---|---|
| `app/loader.py` | Reads and cleans PDF and Markdown files |
| `app/chunker.py` | Splits text: up to 400 tokens per chunk, up to 60 repeated |
| `app/ingest.py` | Saves the chunks to the database |

Show what would be saved, without changing the database:

```powershell
.\.venv\Scripts\python.exe -m app.ingest --preview
```

Save (safe to run again; each file is replaced, not duplicated):

```powershell
.\.venv\Scripts\python.exe -m app.ingest
```

A file you remove from `data/` stays in the database until you delete its row.

## Day 3: embeddings and search

| Path | Purpose |
|---|---|
| `app/embedder.py` | Loads `bge-small-en-v1.5` and turns text into vectors |
| `app/embed.py` | Fills the `embedding` column |
| `app/search.py` | Returns the 5 passages closest to a question |

Create the HNSW index (safe to run again):

```powershell
.\.venv\Scripts\python.exe -m app.init_db
```

Embed the chunks (run this after every ingestion, which clears embeddings
for the files it replaces):

```powershell
.\.venv\Scripts\python.exe -m app.embed
```

Search:

```powershell
.\.venv\Scripts\python.exe -m app.search "How does dense retrieval compare with BM25?"
```

## Stop the database

Your data is kept:

```powershell
docker compose down
```
