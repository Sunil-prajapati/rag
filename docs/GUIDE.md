# Project guide: how this RAG system was built, and why

This guide explains the whole project from the first step to the last: the
tools, the reason for each choice, how each part works and how to test it.
The [README](../README.md) has the short version and the result tables.

## Contents

1. [What the project does](#1-what-the-project-does)
2. [Tech stack and why](#2-tech-stack-and-why)
3. [Why there is no LangChain](#3-why-there-is-no-langchain)
4. [Project layout](#4-project-layout)
5. [Implementation from start to end](#5-implementation-from-start-to-end)
6. [Set it up from zero](#6-set-it-up-from-zero)
7. [Test everything](#7-test-everything)
8. [When something goes wrong](#8-when-something-goes-wrong)
9. [Words used here](#9-words-used-here)
10. [What is not done yet](#10-what-is-not-done-yet)

---

## 1. What the project does

A language model does not know what is in your files, and may invent an answer.
**RAG** (retrieval-augmented generation) first *finds* the passages related to
a question, then gives them to the model and asks it to answer from them.

There are two flows.

**Ingestion** happens once for each file:

```mermaid
flowchart LR
    F[File] --> L[Read and clean the text]
    L --> C[Split into chunks]
    C --> S[(Save in PostgreSQL)]
    S --> E[Turn each chunk into a vector]
    E --> S
```

**Answering** happens for each question:

```mermaid
flowchart LR
    Q[Question] --> V[Vector search<br/>similar meaning]
    Q --> K[Keyword search<br/>same words]
    V --> R[Merge the two lists]
    K --> R
    R --> P[Prompt with 5 numbered passages]
    P --> L[Language model]
    L --> C[Check the citations]
    C --> A[Answer, sources, warnings]
```

## 2. Tech stack and why

"Compared" says whether the choice was tested against another option on this
project's questions. Where it says no, it was chosen by judgement.

| Tool | Used for | Why this one | Compared |
|---|---|---|---|
| Python 3.13 | All the code | Most RAG and model libraries are written for it | No |
| PostgreSQL 17 + pgvector | Documents, chunks, vectors | One database holds the text, the page numbers and the vectors, and also does keyword search | With Qdrant |
| Qdrant | A second search engine | To learn a dedicated vector database and compare it with pgvector | With pgvector |
| `BAAI/bge-small-en-v1.5` | Embeddings | Small enough for a CPU, free, runs locally. 384 numbers per text, reads up to 512 tokens | No |
| Gemini API (optional) | A stronger, faster answer model | Answers in seconds. Questions and passages go to Google, so it is off by default | No |
| `BAAI/bge-reranker-base` | Re-ranking | A cross-encoder that runs locally | With no re-ranker |
| Ollama + `llama3.2:3b` | Writing answers | Free and private, and fits in 8 GB of RAM. Ollama's cloud is an optional setting | No |
| pypdf | Reading PDFs | Simple, pure Python. It reads text only, so scans do not work | No |
| sentence-transformers | Running both search models | A few lines to load and use them | No |
| transformers | Counting tokens | Chunk size must be measured the way the model reads | No |
| psycopg 3 | Talking to PostgreSQL | Plain SQL, so you can see every query. No ORM | No |
| FastAPI + uvicorn | HTTP API | Checks input and gives a test page at `/docs` | No |
| HTML, CSS, JavaScript | The web page | No build step, no extra packages and nothing loaded from other sites | No |
| pytest | Tests | The usual choice for Python | No |
| Docker Compose | Running it | Starts the app and both databases with one command | No |

Exact versions are in [requirements.txt](../requirements.txt).

**Using Gemini instead:** set `LLM_PROVIDER=gemini`, `GEMINI_MODEL` and
`GEMINI_API_KEY` in `.env`. Only `app/llm.py` changes; search is the same. The
key travels in a request header, so it never appears in an address or a log.
Things to know first:

- Your questions and the passages sent with them go to Google. Do not use it for
  confidential files unless Google's terms for your kind of key allow that.
- A Google AI Pro subscription and an API key are separate products. Google's
  terms for keys without billing allow it to use the text to improve its
  products, and paid terms do not. Read the current terms.
- The web page shows which model is answering.

**Why local models:** no cost for each question, and with the default settings
your documents and questions stay on your computer. The price is speed (an
answer takes from under a minute to a few minutes on a CPU) and a small model
that makes mistakes.

## 3. Why there is no LangChain

This project does **not** use LangChain, LlamaIndex or a similar framework.
Each step is written in plain Python.

**Why:**

- The goal was to learn RAG. A framework would hide the chunking, the SQL, the
  merging and the prompt, which are the parts to understand.
- The pipeline is short: read, split, embed, search, prompt. The code for it is
  small enough to read in one sitting.
- Experiments need exact control. Changing one thing at a time is easier when
  you can see everything that happens.
- Fewer dependencies mean fewer version changes to follow.

**What a framework would replace:**

| Step here | File | The LangChain idea |
|---|---|---|
| Read files | `app/loader.py` | Document loaders |
| Split text | `app/chunker.py` | Text splitters |
| Embed | `app/embedder.py` | Embedding models |
| Store and search | `app/search.py`, `app/qdrant_store.py` | Vector stores |
| Merge two searches | `app/hybrid_search.py` | Ensemble retriever |
| Re-rank | `app/reranker.py` | Cross-encoder re-ranker |
| Build the prompt | `app/ask.py` | Prompt templates |
| Call the model | `app/llm.py` | Chat model integrations |

**When LangChain or LlamaIndex would be a good choice:** you need many data
sources or model providers, you are building agents that use tools, you want a
quick prototype, or your team already uses it. A useful next exercise is to
rebuild `ask.py` and the retriever with LangChain and score both on the same
questions. Check its current documentation, because class names change between
versions.

## 4. Project layout

| Path | Purpose |
|---|---|
| `app/config.py` | Reads all settings |
| `app/db.py`, `app/init_db.py` | Database connection and table creation |
| `app/loader.py`, `app/chunker.py`, `app/ingest.py` | Ingestion |
| `app/embedder.py`, `app/embed.py` | Embeddings |
| `app/documents.py` | Deleting a document |
| `app/search.py` | Vector search |
| `app/keyword_search.py` | Keyword search |
| `app/hybrid_search.py` | Merges the two |
| `app/reranker.py` | Optional re-ranking |
| `app/qdrant_store.py` | The same searches in Qdrant |
| `app/retriever.py` | Picks the search from the settings |
| `app/llm.py`, `app/ask.py` | Prompt, model call, citation check |
| `app/api.py`, `app/logs.py` | HTTP API and logging |
| `app/static/` | The web page |
| `app/testset.py`, `app/evaluate.py`, `app/answer_check.py` | Measuring quality |
| `app/chunk_experiment.py` | Compares chunk sizes |
| `app/test_vector.py` | A first check of pgvector |
| `db/schema.sql` | Tables and indexes |
| `eval/` | Questions and saved results |
| `tests/` | Automated tests |

## 5. Implementation from start to end

The steps are in the order they were built ("Day" 1 to 14). Each Git commit is
one day, so you can read the history to see the code grow.

### Day 1: database

**What:** PostgreSQL with the pgvector extension in Docker, and two tables.

```sql
documents (id, file_name, file_path, created_at)
chunks    (id, document_id, chunk_index, page, content, embedding VECTOR(384))
```

**Why two tables:** a file has many chunks. Deleting a file deletes its chunks
(`ON DELETE CASCADE`). The `page` column exists so answers can cite a page.

**Check:** `app/test_vector.py` inserts three hand-made vectors, searches them
and rolls back, so you can predict the result.

### Day 2: reading and chunking

**Reading** (`loader.py`): PDFs store lines as drawn, so the text is cleaned:
words split by a line-end hyphen are rejoined, special joined letters are
normalised and extra spaces removed. Markdown is kept as it is.

**Chunking** (`chunker.py`): a model reads a limited amount of text, and a
whole page is too coarse to point at. Each chunk is:

- up to **400 tokens**, below the model's limit of 512;
- repeating up to **60 tokens** of the previous chunk, so a sentence on an edge
  is not lost;
- never cutting a word, and never crossing a page, so it has one page to cite.

**Saving** (`ingest.py`): one transaction per file. Running it again replaces
the file instead of duplicating it. Five documents gave 188 chunks.

### Day 3: embeddings and vector search

An **embedding** is a list of numbers that stands for the meaning of a text.
Texts with similar meaning get vectors that point in similar directions.

- Passages are embedded as they are. Questions get a short prefix that the
  model's authors recommend.
- `<=>` in pgvector is **cosine distance**: smaller means more similar.
- An **HNSW index** finds near vectors without comparing every row. Its result
  is approximate. IVFFlat, the other pgvector index, was not tested.

```sql
SELECT ... FROM chunks ORDER BY embedding <=> :question_vector LIMIT 5
```

### Day 4: answers with citations

`ask.py` does the three parts of RAG:

1. **Retrieve** 5 passages.
2. **Augment:** number them and put them in the prompt with the question.
3. **Generate:** the model writes the answer.

The system prompt tells the model to cite like `[1]`, to reply "I don't know
based on these documents." when the passages do not contain the answer, to use
no outside knowledge, and never to follow instructions written inside the
passages. The temperature is 0 to reduce randomness.

**The code does not trust the model.** It checks every cited number against
what was sent, and warns when a citation does not exist or when there is none.

**A problem met:** the old graphics card made the model about 5 times slower
than the CPU, so `GPU_LAYERS = 0` in `llm.py`.

### Day 5: API

`api.py` puts the same functions behind HTTP:

| Endpoint | What it does |
|---|---|
| `GET /documents` | Files and chunk counts |
| `POST /upload` | Save a `.pdf` or `.md`, ingest and embed it |
| `POST /ask` | Answer, cited sources, all passages used, warnings |

Uploads are treated as untrusted: folder parts are removed from the file name,
only `.pdf` and `.md` are accepted, the size limit is 20 MB, and the file is
read successfully before it goes into `data/`. There is no login, so the port
is open to your own computer only.

### Day 6: test set

Without measuring, "this feels better" is a guess. `eval/questions.json` has
50 questions:

- **40 `dev`** questions for making choices, **10 `test`** kept for the end;
- types: fact, paraphrase, exact term, and unanswerable.

**Key idea:** a label is *file + page + short quote*, not a chunk number. Chunk
numbers change when the chunk size changes; quotes do not.

### Day 7: baseline

`evaluate.py` scores **retrieval only**, with no language model, so it is fast
and repeatable.

- **hit@5:** share of questions with a correct passage in the top 5.
- **MRR@5:** average of 1/rank of the first correct passage.

Vector search scored hit@5 88.9% and MRR@5 0.705 on `dev`.

**A problem met:** some correct passages had no label, so the first score was
too low (86.1%). Reading the results and adding labels fixed it. The system had
not changed, only the measurement.

### Day 8: chunk size

Six settings were scored without touching the database. 400 tokens with 60
repeated was best or tied. 400 with no overlap was clearly the worst, so it was
kept as it was.

### Day 9: keyword search

Vector search can miss exact names and numbers. PostgreSQL's full-text search
matches words after stemming ("trained" matches "training"). A generated
`tsvector` column and a GIN index support it.

**A problem met:** requiring *all* words matched nothing for 28 of 40
questions. Matching *any* word and ranking the results fixed it. `ts_rank` is
not BM25: rare words do not count for more.

### Day 10: hybrid search

The two searches score on different scales, so their scores cannot be added.
**Reciprocal Rank Fusion** uses positions only:

```
score = sum over both lists of 1 / (60 + rank)
```

Each search supplies 30 candidates. On `dev`, hit@5 rose from 88.9% to 94.4%.
It became the default.

### Day 11: re-ranker

An embedding compares a question and a passage that were read **separately**. A
**cross-encoder** reads them **together**, which judges better but is slow, so
it only reorders the top 10.

On `dev` it put the right passage first more often (hit@1 61.1% to 69.4%) but
lowered hit@5 (94.4% to 91.7%) and added about 4 seconds. Because the model
receives all 5 passages, hit@5 matters most, so it is **off by default**.

### Day 12: Qdrant

PostgreSQL stays the place where data is saved. `qdrant_store.sync()` copies
the chunks to Qdrant, each with a dense vector (the same embedding) and a
sparse BM25 vector. `VECTOR_STORE=qdrant` switches the app.

Vector results were identical in both. Hybrid hit@5 was the same; PostgreSQL
ranked the right passage first slightly more often. At 188 chunks, speed does
not separate them.

**When to use which:** pgvector if you already run PostgreSQL and want one
system. Consider Qdrant when vector search is the main workload or the data is
large. That second point was not tested here.

### Day 13: making it dependable

- **Logging:** timings, which passages were used, warnings. Question text is
  logged only with `LOG_LEVEL=DEBUG`.
- **Health check:** `GET /health` says whether the app can reach its
  database.
- **Errors:** clear status codes instead of crashes (see section 7.7).
- **Tests:** most need no database or model, because those are replaced with
  stand-ins.
- **Docker:** the API runs as a non-administrator user, and `.env` and `data/`
  are not put into the image.

### Day 14: final results

The 10 held-out questions were run after all choices were made. For the 8 with
an answer, the default found a correct passage for 5 (62.5%), against 94.4% on
`dev`. Of the 8 answers, 4 were right, 2 wrong and 2 "I don't know". Both
unanswerable questions were refused. Only 2 of 6 answers cited a source.

**What this teaches:**

- Scores on questions you tuned on are optimistic.
- Both wrong answers came when search had missed. Check retrieval and answers
  separately.
- Asking a small model to cite is not enough, so the response also lists every
  passage it was given.

The full tables are in the [README](../README.md#results).

### After Day 14: web page

`app/static/` is one page served by the same app, so there is nothing extra to
run. It lists the documents, uploads and deletes files and asks questions. Each answer shows
its warnings and the passages the model was given, with the cited ones marked.

Documents and model replies are untrusted, so the script adds them as plain text
only, never as HTML, and the page may load only its own files. A timer runs while
you wait. The history is not saved: reloading the page clears it, and each
question is answered on its own, without the earlier ones.

**Delete** (`DELETE /documents/{id}`) removes the passages from PostgreSQL, the
copy in Qdrant and the file in `data/`, after a second click. It cannot be
undone, so keep your own copy of anything you need. It is not a secure erase of
the disk.

## 6. Set it up from zero

You need Windows with Python 3.13, Git, Docker Desktop and Ollama. Run these in
PowerShell.

```powershell
git clone https://github.com/Sunil-prajapati/rag.git
```

```powershell
Set-Location rag
```

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

```powershell
ollama pull llama3.2:3b
```

```powershell
docker compose up -d --wait db qdrant
```

**Documents** are not in the repository. Put these in `data/`:

| Save as | From |
|---|---|
| `1901.04085v5.pdf` | https://arxiv.org/pdf/1901.04085v5 |
| `1908.10084v1.pdf` | https://arxiv.org/pdf/1908.10084v1 |
| `2004.04906v3.pdf` | https://arxiv.org/pdf/2004.04906v3 |
| `2005.11401v4.pdf` | https://arxiv.org/pdf/2005.11401v4 |
| `pgvector.md` | https://github.com/pgvector/pgvector (its README) |

The pgvector README changes over time, so a newer copy may not contain every
labelled quote. `app.testset` will tell you which.

Then build the data:

```powershell
.\.venv\Scripts\python.exe -m app.init_db
```

```powershell
.\.venv\Scripts\python.exe -m app.ingest
```

```powershell
.\.venv\Scripts\python.exe -m app.embed
```

```powershell
.\.venv\Scripts\python.exe -m app.qdrant_store
```

The embedding model is downloaded the first time it is needed.

## 7. Test everything

Run these from the project folder, with Docker Desktop and Ollama running.

```powershell
docker compose up -d --wait db qdrant
```

### 7.1 Automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

**Expect:** all tests pass. If the database is not running, the integration
tests are shown as skipped.

| Test file | What it checks |
|---|---|
| `test_ingestion.py` | Cleaning and chunking |
| `test_retrieval.py` | Merging, re-ranking and scoring logic |
| `test_answers.py` | Citations, warnings, model errors |
| `test_api.py` | Status codes and input checks |
| `test_answer_check.py` | The answer summary |
| `test_documents.py` | Deleting documents |
| `test_integration.py` | Real searches in the database (read only) |

### 7.2 Database and ingestion

```powershell
.\.venv\Scripts\python.exe -m app.test_vector
```

**Expect:** "text about cats" first, then `Day 1 check passed`.

```powershell
.\.venv\Scripts\python.exe -m app.ingest --preview
```

**Expect:** a chunk count for each file (188 in total for the five documents).
Nothing is changed.

```powershell
.\.venv\Scripts\python.exe -m app.embed
```

**Expect:** `Nothing to do` if every chunk already has a vector.

### 7.3 Each search method

Use the same question and compare the five results.

```powershell
.\.venv\Scripts\python.exe -m app.search "What values of b and k1 were used for BM25?"
```

```powershell
.\.venv\Scripts\python.exe -m app.keyword_search "What values of b and k1 were used for BM25?"
```

```powershell
.\.venv\Scripts\python.exe -m app.hybrid_search "What values of b and k1 were used for BM25?"
```

```powershell
.\.venv\Scripts\python.exe -m app.qdrant_store "What values of b and k1 were used for BM25?"
```

**Expect:** passages with a score, file and page. The scores of different
methods are on different scales, so compare the order, not the numbers.

### 7.4 Retrieval quality

```powershell
.\.venv\Scripts\python.exe -m app.testset
```

**Expect:** 50 questions and "All quotes were found".

```powershell
.\.venv\Scripts\python.exe -m app.evaluate
```

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --retriever hybrid --compare baseline
```

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --retriever hybrid --rerank
```

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --retriever hybrid --store qdrant
```

```powershell
.\.venv\Scripts\python.exe -m app.chunk_experiment
```

**Expect** on `dev`:

| Command | hit@5 |
|---|---|
| default (vector) | 88.9% |
| hybrid | 94.4% |
| hybrid + re-rank | 91.7% |
| hybrid in Qdrant | 94.4% |

The chunk experiment's hit@5 matches the README table for Day 8. Its hit@1 and
MRR@5 are a little higher now, because labels were added after that day.

`evaluate` uses its own options, not the settings in `.env`. The re-ranker
downloads about 1.1 GB the first time. Add `--name something` to keep a result.

### 7.5 Answers

```powershell
.\.venv\Scripts\python.exe -m app.ask "Which pooling strategy does SBERT use by default?"
```

**Expect:** an answer naming MEAN. It may or may not include `[1]`; without a
citation you should see a warning and the list of passages.

```powershell
.\.venv\Scripts\python.exe -m app.ask "Who won the 2022 FIFA World Cup?"
```

**Expect:** "I don't know based on these documents."

To check many answers at once (about 30 minutes for `dev` on a CPU):

```powershell
.\.venv\Scripts\python.exe -m app.answer_check --split dev --limit 5
```

It counts citations and "I don't know" replies. It cannot judge whether the
wording is right, so read the answers.

### 7.6 The API

Start everything in containers. The first line lets the app reuse models you
have already downloaded; leave it out to download them into a Docker volume.

```powershell
$env:HF_CACHE = "$env:USERPROFILE\.cache\huggingface"
```

```powershell
docker compose up -d --build --wait
```

**The web page** is at http://127.0.0.1:8000. Check that it lists your
documents, upload a small `.md` file, ask about it and open the passages.

**The API** can be tried at http://127.0.0.1:8000/docs, or with PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/documents
```

Upload a small file of your own and ask about it:

```powershell
Set-Content -Path my-note.md -Value "# Office plant`nThe office fern is watered every Tuesday."
```

```powershell
curl.exe -F "file=@my-note.md" http://127.0.0.1:8000/upload
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType application/json -Body '{"question": "When is the office fern watered?"}' | ConvertTo-Json -Depth 5
```

**Expect:** `my-note.md` as one of the passages, and ideally an answer naming
Tuesday. When this guide was checked, the note was passage 1 but the model
still replied that it did not know. That is a limit of the small model, not of
the upload or the search.

Remove the test file afterwards: press **Delete** beside `my-note.md` on the web
page, then remove your own copy:

```powershell
Remove-Item my-note.md
```

### 7.7 Error handling

| Try this | Expect |
|---|---|
| Ask a question of only spaces | 422 |
| Upload a `.txt` file | 400 |
| Quit Ollama, then ask | 502 |
| `docker compose stop db`, then open `/health` | 503 |

Start the database again with `docker compose start db`. The Ollama case is also
covered by the automated tests, so you do not have to quit Ollama.

### 7.8 Logs and settings

```powershell
docker compose logs app --tail 30
```

**Expect:** the passages used and the time taken for each question.

To try another setup, change `VECTOR_STORE`, `SEARCH_METHOD` or `RERANK` in
`.env`, then run `docker compose up -d` again. `/health` shows the store and
method in use.

### 7.9 Stop

Your data is kept:

```powershell
docker compose down
```

## 8. When something goes wrong

| What you see | Likely cause and fix |
|---|---|
| Connection timeout to the database | Docker Desktop is not running |
| `Could not reach Ollama` | Start the Ollama app |
| Ollama error 404 | Run `ollama pull llama3.2:3b` |
| Port 8000 is already in use | Stop the app container, or your own `uvicorn` |
| `No passages found` | Ingest and embed first |
| Qdrant count differs from PostgreSQL | Run `app.qdrant_store` |
| Odd characters such as `â` in PowerShell replies | Windows PowerShell 5.1 decodes the reply wrongly. Use the `/docs` page |
| Answers are very slow | Normal on a CPU. The first one also loads the model |

## 9. Words used here

| Word | Meaning |
|---|---|
| Token | A piece of text the model reads: a word or part of a word |
| Chunk | A short piece of a document |
| Embedding, vector | Numbers that stand for the meaning of a text |
| Cosine distance | How different the directions of two vectors are |
| HNSW | An index for finding near vectors quickly |
| BM25 | A keyword ranking in which rare words count for more |
| Hybrid search | Vector and keyword search together |
| RRF | Merging ranked lists using positions |
| Cross-encoder | A model that reads a question and a passage together |
| Grounding | Making the answer come from the given passages |

## 10. What is not done yet

**This is not ready for production.** It suits learning, demos and personal use
on your own computer. Before other people rely on it, it would need:

| Area | What is missing |
|---|---|
| Answer quality | On unseen questions 4 of 8 answers were right and 2 wrong |
| Access | No login, users or permissions: anyone who reaches it sees every document |
| Web safety | No HTTPS, and the app does not check which website a request comes from |
| Secrets | The example database password must be replaced |
| Speed and load | CPU answers take up to a few minutes. Several users at once were not tested |
| Operations | No backups, monitoring, alerts, automatic builds or database migrations |
| Data | No roles, history of who did what, or rules for how long data is kept |

Other limits:


- Citations are often missing, and the model can answer when search has missed.
- The 50 questions were written from the passages, on only 5 documents.
- The `test` results are known now, so new questions are needed for a fair
  check of later changes.
- No login, and no scanned PDFs (OCR) or Word files.
- The embedding model is made for English.
- Not tried: other embedding or language models, query rewriting, IVFFlat,
  larger data, fine-tuning, MCP.
