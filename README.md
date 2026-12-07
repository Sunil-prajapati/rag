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

## Day 4: answers with citations

| Path | Purpose |
|---|---|
| `app/llm.py` | Calls the model through Ollama |
| `app/ask.py` | Retrieves passages, builds the prompt, checks the citations |

The default is a model on this computer, so no key is needed and nothing
is sent to a cloud LLM. Download it once, with the Ollama app running:

```powershell
ollama pull llama3.2:3b
```

Ask a question:

```powershell
.\.venv\Scripts\python.exe -m app.ask "Why is Sentence-BERT faster than BERT?"
```

It runs on the CPU only (`GPU_LAYERS = 0` in `app/llm.py`): on this machine
the GT 710 made the model about 5 times slower. Expect 1 to 3 minutes per
question.

To use Ollama's cloud instead (needs usage credits), set
`LLM_BASE_URL=https://ollama.com`, `LLM_MODEL` and `OLLAMA_API_KEY` in
`.env`. Your question and passages are then sent to Ollama's servers.

## Day 5: HTTP API

| Path | Purpose |
|---|---|
| `app/api.py` | FastAPI endpoints around the same code as the commands |

| Endpoint | What it does |
|---|---|
| `GET /documents` | Lists the files and their chunk counts |
| `POST /upload` | Saves a `.pdf` or `.md` file to `data/`, then ingests and embeds it |
| `POST /ask` | Returns the answer, its sources and any warnings |

Start the API (needs the database and Ollama running):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api:app
```

Then open http://127.0.0.1:8000/docs to try the endpoints. Press `Ctrl+C`
to stop. There is no login, so do not expose it to a network.

Uploading a file with an existing name replaces it.

## Day 6: test set

| Path | Purpose |
|---|---|
| `eval/questions.json` | 50 questions with the passages that answer them |
| `app/testset.py` | Loads the questions and checks every label |

Each label is a file, a page and a short quote, so it stays valid when the
chunk size changes. A question can have several labels; finding any one of
them counts.

- `dev` (40 questions): use these while improving the system.
- `test` (10 questions): do not look at their results until the end.
- `unanswerable` (6 questions): no passage should answer these.

The labels refer to these files in `data/`, which are not in the repository:
arXiv papers `1901.04085v5`, `1908.10084v1`, `2004.04906v3`,
`2005.11401v4`, and the pgvector README saved as `pgvector.md`.

Check the labels:

```powershell
.\.venv\Scripts\python.exe -m app.testset
```

Read the questions and quotes:

```powershell
.\.venv\Scripts\python.exe -m app.testset --show
```

## Stop the database

Your data is kept:

```powershell
docker compose down
```
