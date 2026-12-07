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
| `app/chunker.py` | Splits text: 300 words per chunk, 50 repeated |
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

## Stop the database

Your data is kept:

```powershell
docker compose down
```
