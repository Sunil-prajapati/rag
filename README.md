# Document Q&A assistant (RAG)

Ask questions about your own PDF and Markdown files. Each answer comes with the
passages the model was given (file, and page for PDFs) and the ones it cited.
The model is told to say "I don't know based on these documents." when the
passages do not answer the question. Everything runs on one computer with the
default settings.

Built over 14 steps ("days") to learn retrieval-augmented generation, measuring
each change before keeping it.

**[Read the project guide](docs/GUIDE.md)** for the tech stack and why each tool
was chosen, why there is no LangChain, how every part was built, and how to
test all of it.

## How it works

```mermaid
flowchart LR
    F[PDF and Markdown files] --> C[Chunks<br/>400 tokens, 60 overlap]
    C --> E[Embeddings<br/>bge-small-en-v1.5]
    E --> DB[(PostgreSQL + pgvector<br/>or Qdrant)]
    Q[Question] --> V[Vector search]
    Q --> K[Keyword search]
    DB --> V
    DB --> K
    V --> R[Reciprocal Rank Fusion]
    K --> R
    R --> RR[Re-ranker<br/>off by default]
    RR --> L[llama3.2:3b in Ollama]
    L --> A[Answer with file and page]
```

## Quick start

You need Docker Desktop (running) and Ollama with the model downloaded
(`ollama pull llama3.2:3b`).

Create the settings file, only if you do not have a `.env` yet:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Start the API and both databases:

```powershell
docker compose up -d --build
```

Open http://127.0.0.1:8000 for the web page: add and delete files, ask questions
and open the passages behind each answer. The API test page is at
http://127.0.0.1:8000/docs. For files you copy into `data/` yourself:

```powershell
docker compose exec app python -m app.ingest
```

```powershell
docker compose exec app python -m app.embed
```

## Demo

Ask from PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType application/json -Body '{"question": "How many lists should I start with for an IVFFlat index?"}' | ConvertTo-Json -Depth 5
```

The reply has `answer`, `sources` (cited by the model), `passages` (everything
it was given) and `warnings`. Real answers from `llama3.2:3b`:

| Question | Answer | What happened |
|---|---|---|
| How many lists should I start with for an IVFFlat index? | "a good place to start is `rows / 1000` for up to 1M rows and `sqrt(rows)` for over 1M rows. [1]" | Right, and cited `pgvector.md` |
| Who won the 2022 FIFA World Cup? | "I don't know based on these documents." | Right: not in the documents |
| How long did it take to fine-tune the re-ranker on MS MARCO? | "...the re-ranker was trained for 400k steps." | Wrong: the paper says about 30 hours. Flagged as citing no source |

Asked a second time, through the API, the first question got the same facts but
no citation. The warning appeared, and `passages` still showed `pgvector.md`.

## Settings

Set these in `.env`, then restart the app.

| Setting | Default | Other values |
|---|---|---|
| `VECTOR_STORE` | `pgvector` | `qdrant` (run `python -m app.qdrant_store` once) |
| `SEARCH_METHOD` | `hybrid` | `vector`, `keyword` |
| `RERANK` | `false` | `true` (about 1.1 GB model, a few seconds per question) |
| `LLM_PROVIDER` | `ollama` (this computer) | `gemini` (Google's servers, needs `GEMINI_API_KEY` and `GEMINI_MODEL`) |
| `LLM_BASE_URL`, `LLM_MODEL` | local Ollama, `llama3.2:3b` | see Day 4 |

With Docker Compose, the app's model address is `DOCKER_LLM_BASE_URL` instead
of `LLM_BASE_URL`.

## Results

How often a correct passage is among the results, using the same 188 chunks.
**hit@5** is the one that matters most, because the model receives 5 passages.

### Practice questions (`dev`, 36 answerable)

These were used to make choices.

| Search | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|
| Vector | 55.6% | 86.1% | 88.9% | 0.705 |
| Keyword | 58.3% | 83.3% | 86.1% | 0.701 |
| **Hybrid (default)** | 61.1% | 88.9% | 94.4% | 0.745 |
| Hybrid + re-ranker | 69.4% | 86.1% | 91.7% | 0.786 |
| Hybrid in Qdrant | 52.8% | 88.9% | 94.4% | 0.713 |

### Held-out questions (`test`, 8 answerable)

Run once, after every choice was made. Nothing was changed afterwards.

| Search | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|
| Vector | 25.0% | 62.5% | 75.0% | 0.406 |
| Keyword | 37.5% | 50.0% | 62.5% | 0.442 |
| **Hybrid (default)** | 50.0% | 62.5% | 62.5% | 0.562 |
| Hybrid + re-ranker | 37.5% | 50.0% | 75.0% | 0.494 |
| Hybrid in Qdrant | 37.5% | 62.5% | 75.0% | 0.525 |

What this says:

- **Expect the lower numbers.** The default found a correct passage for 5 of 8
  new questions (62.5%), against 94.4% on the practice questions.
- Likely reasons for the gap: the settings were chosen on the practice
  questions, and missing labels were added to those but not to the held-out
  ones. How much each one matters was not measured.
- Hybrid still ranked best (hit@1, MRR@5), but vector search alone found one
  more question in its top 5. With 8 questions, one question is 12.5 points, so
  these rows cannot be told apart reliably.
- None of these five searches put a correct passage for `q23` ("Why does the
  keyword method win on SQuAD?") in the top 5.

### Answers on the held-out questions

Default search and `llama3.2:3b`. Each answer was compared with the labelled
quote by hand; the saved answers are in `eval/results/answers-test.json`.

| 8 answerable questions | Count |
|---|---|
| Right answer | 4 |
| Wrong answer | 2 |
| "I don't know" | 2 |

- The correct passage was retrieved for 5 questions. The model answered 4 of
  them correctly and said it did not know for the fifth.
- For the other 3, it said it did not know once and **gave a wrong answer
  twice**.
- Both questions with no answer in the documents got "I don't know".
- **Citations are weak:** only 2 of the 6 answers cited a source. The other 4,
  two right and two wrong, were flagged "cites no source".

## What was learned

- Both wrong answers came when retrieval had missed: the model answered anyway.
  Finding the passage and writing the answer have to be checked separately.
- Telling a small model to cite is not enough; the code has to check.
- Hybrid search helped on the practice questions: keyword and vector search
  miss different things. The held-out questions are too few to confirm it.
- Chunk overlap mattered: 400 tokens with none was clearly the worst setting.
- A re-ranker is not a free win: it improved the order on practice questions
  but lowered hit@5 there and added seconds.
- pgvector and Qdrant returned the same vector results for the same
  embeddings. At this size the choice is about operations, not quality.
- The test set needs care: unlabeled correct passages and quotes cut by chunk
  edges both made the system look worse than it was.

## Limits

- 50 questions, written from the passages themselves, on 5 documents.
- The `test` results are now known, so they are no longer a fair check for
  later improvements. That needs new questions.
- The model often leaves out citations, even for the same question and
  settings that produced one before.
- A citation shows which passage the model pointed to, not that the passage
  supports the claim.
- No login. Keep it on your own computer.
- On a CPU an answer takes from under a minute to a few minutes.
- Only text is read from PDFs, so scanned pages are not searchable.
- Removing a file from `data/` by hand does not remove it from the app. Use the
  Delete button.

---

# How it was built, step by step

The scores in these sections are for the practice questions.

## The first files

| Path | Purpose |
|---|---|
| `docker-compose.yml` | Starts PostgreSQL with pgvector |
| `.env` | Database settings (not committed to Git) |
| `requirements.txt` | Python packages |
| `db/schema.sql` | The two tables, `documents` and `chunks`, and their indexes |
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
| `POST /ask` | Returns the answer, cited sources, all passages used and any warnings |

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

## Day 7: retrieval baseline

| Path | Purpose |
|---|---|
| `app/evaluate.py` | Scores retrieval on the test set (no LLM) |
| `eval/results/` | Saved scores, one file per experiment |

Score the `dev` questions:

```powershell
.\.venv\Scripts\python.exe -m app.evaluate
```

To keep a result, add `--name` with a new name, for example
`--name keyword-only`. An existing result is never overwritten.

- **hit@k**: share of questions with a correct passage in the top k.
- **MRR@5**: average of 1/rank of the first correct passage. Rank 1 counts
  as 1, rank 2 as 0.5, and not in the top 5 as 0.

### Baseline

Vector search only, `bge-small-en-v1.5`, chunks of up to 400 tokens with up
to 60 repeated, 188 chunks, 36 answerable `dev` questions:

| hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|
| 55.6% | 86.1% | 88.9% | 0.705 |

Read these with care:

- With 36 questions, one question changes hit@5 by about 2.8 points.
- The questions were written from the passages, so real users' questions
  would probably score lower.
- After the first run, passages that also answer a question but had no label
  were added for 3 `dev` questions, and one quote was shortened. This raised
  hit@5 from 86.1% to 88.9% and MRR@5 from 0.631 to 0.705. The system did
  not change. The `test` labels were not reviewed this way.

## Day 8: chunk size and overlap

| Path | Purpose |
|---|---|
| `app/chunk_experiment.py` | Scores several chunk sizes without changing the database |

```powershell
.\.venv\Scripts\python.exe -m app.chunk_experiment
```

Same documents, model, search and questions; only the chunking changes.

| Chunk tokens | Overlap | Chunks | hit@1 | hit@3 | hit@5 | MRR@5 | In 2000 tokens |
|---|---|---|---|---|---|---|---|
| 256 | 0 | 258 | 50.0% | 72.2% | 86.1% | 0.637 | 94.4% |
| 256 | 40 | 291 | 55.6% | 77.8% | 86.1% | 0.677 | 94.4% |
| 400 | 0 | 171 | 33.3% | 69.4% | 80.6% | 0.526 | 80.6% |
| **400** | **60** | 188 | 55.6% | 86.1% | 88.9% | 0.705 | 88.9% |
| 500 | 0 | 146 | 47.2% | 75.0% | 88.9% | 0.627 | 88.9% |
| 500 | 75 | 158 | 50.0% | 80.6% | 86.1% | 0.647 | 86.1% |

"In 2000 tokens" is how often a correct passage is reached within the same
amount of text, which is fairer than comparing 5 small chunks with 5 large
ones.

**Decision: keep 400 / 60.** It is best or tied on hit@1, hit@3, hit@5 and
MRR@5.

- Overlap raised hit@1, hit@3 and MRR@5 at all three sizes. Its effect on
  hit@5 was mixed.
- 256-token chunks did better within 2000 tokens (34 of 36 against 32), a
  difference of only 2 questions.
- Where the chunk edges fall matters: every other setting found `q14`, which
  400 / 60 misses.
- `q28` is not in the top 5 with any setting.
- 1024 tokens was not tested. It needs a model that reads longer text.
- The labels added on Day 7 came from reading 400 / 60 results, which may
  favour that setting, mainly on hit@1 and MRR@5.

Two more quotes (`q16`, `q38`) were shortened because a chunk edge cut off a
word or two. The baseline scores did not change.

## Day 9: keyword search

| Path | Purpose |
|---|---|
| `db/schema.sql` | Adds the `search_text` column and its GIN index |
| `app/keyword_search.py` | Returns the 5 passages that best match the words |

Add the column and index (safe to run again). PostgreSQL fills the column for
existing chunks and for every chunk ingested later:

```powershell
.\.venv\Scripts\python.exe -m app.init_db
```

Search:

```powershell
.\.venv\Scripts\python.exe -m app.keyword_search "What values of b and k1 were used for BM25?"
```

Score it and compare with the baseline:

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --retriever keyword --compare baseline
```

Same chunks and questions:

| Search | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|
| Vector (baseline) | 55.6% | 86.1% | 88.9% | 0.705 |
| Keyword | 58.3% | 83.3% | 86.1% | 0.701 |

- Only keyword search finds `q11` and `q14`. Only vector search finds `q02`,
  `q08` and `q17`. Neither finds `q05` or `q28`.
- At least one of them has a correct passage in its top 5 for 34 of 36
  questions. That is two lists of 5, so it shows what hybrid search could
  gain, not what it will score.
- By type, keyword search ranks `exact` questions higher (MRR@5 0.875 against
  0.812) and `paraphrase` questions lower (0.507 against 0.669).

How the query is built and ranked:

- Words must be joined with OR. With AND, 28 of the 40 `dev` questions
  matched no chunk at all.
- `ts_rank` was chosen over `ts_rank_cd` (hit@5 75.0%) by comparing them on
  the `dev` questions. Neither is BM25: rare words do not count for more.
- Punctuation is not indexed, so a search for `<#>` alone returns nothing.

Passages that also answer `q18` and `q27` but had no label were found in the
keyword results and added. The baseline scores did not change. Day 8's saved
results were made before this: with the new labels hit@5 is the same for
every setting, some MRR@5 values are slightly higher, and 400 / 60 still
leads.

## Day 10: hybrid search

| Path | Purpose |
|---|---|
| `app/hybrid_search.py` | Merges vector and keyword results with Reciprocal Rank Fusion |
| `app/retriever.py` | Chooses the search method the app uses |

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --retriever hybrid --compare baseline
```

RRF gives a passage `1 / (60 + rank)` for each list it appears in and adds
the parts. It uses positions only, so the two searches' different score
scales do not matter. Each search supplies 30 candidates.

| Search | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|
| Vector | 55.6% | 86.1% | 88.9% | 0.705 |
| Keyword | 58.3% | 83.3% | 86.1% | 0.701 |
| **Hybrid** | 61.1% | 88.9% | 94.4% | 0.745 |

- Hybrid finds `q11` and `q14`, which vector search missed, and loses
  nothing that either method found. `q05` and `q28` are still missed.
- Taking 10 candidates instead of 30 lowered hit@5 to 91.7%. Using k = 10
  instead of 60 gave the same hit@5 and MRR@5 0.755, too small a gain to
  choose it. Counting the vector list twice lowered hit@1 to 52.8%.
- The RRF score cannot tell that there is no answer: the best score was
  0.031 to 0.033 for answerable questions and 0.029 to 0.033 for the others.

The app and the API now use hybrid search. To change it, set `SEARCH_METHOD`
in `.env` to `vector`, `keyword` or `hybrid`.

## Day 11: re-ranker

| Path | Purpose |
|---|---|
| `app/reranker.py` | Reorders search results with `bge-reranker-base` |

The re-ranker (a cross-encoder) reads the question and a passage together, so
it judges the pair better than two separate vectors can, but it is slow. The
first run downloads about 1.1 GB.

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --retriever hybrid --rerank --compare hybrid
```

| Search | Candidates | hit@1 | hit@3 | hit@5 | MRR@5 | Re-rank time |
|---|---|---|---|---|---|---|
| Hybrid, no re-ranker | | 61.1% | 88.9% | **94.4%** | 0.745 | none |
| Hybrid + re-ranker | 10 | 69.4% | 86.1% | 91.7% | 0.786 | 3.7 s |
| Hybrid + re-ranker | 20 | 69.4% | 88.9% | 88.9% | 0.787 | 7.3 s |
| Hybrid + re-ranker | 30 | 66.7% | 88.9% | 88.9% | 0.764 | 11.0 s |
| Vector + re-ranker | 30 | 69.4% | 88.9% | 88.9% | 0.787 | 11.0 s |

**Decision: the re-ranker is off by default.** It puts the correct passage
first more often (hit@1 and MRR@5 rise), but on hybrid results it lowers
hit@5, which is what the LLM receives, and adds seconds to every question.
Hybrid search alone takes under 0.1 s. Set `RERANK=true` in `.env` to use it.

- With 10 candidates it did as well as with 30 or better, at a third of the
  time, so `CANDIDATES` is 10.
- Compared with plain vector search (hit@1 55.6%, MRR@5 0.705), re-ranking is
  a clear gain in ordering.
- The re-ranker's best score was at most 0.013 for the 4 unanswerable `dev`
  questions, which a score cutoff might use. 4 questions are too few to set
  one.
- No question and passage pair was longer than the re-ranker's 512 tokens.

A label for `q15` was added after reading the re-ranked results. The vector,
keyword and hybrid scores did not change.

## Day 12: Qdrant

| Path | Purpose |
|---|---|
| `docker-compose.yml` | Now starts Qdrant too, on 127.0.0.1:6333 |
| `app/qdrant_store.py` | Copies the chunks to Qdrant and searches there |

PostgreSQL stays the place where documents and chunks are saved. Qdrant holds
a copy of the chunks with two vectors each: the same embedding as pgvector,
and a sparse vector for BM25 keyword search that the Qdrant server builds.

Start it, then copy the chunks:

```powershell
docker compose up -d
```

```powershell
.\.venv\Scripts\python.exe -m app.qdrant_store
```

To make the app search in Qdrant, set `VECTOR_STORE=qdrant` in `.env`. After
that, `app.embed` and uploads copy new chunks across by themselves. The
dashboard is at http://127.0.0.1:6333/dashboard.

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --store qdrant --retriever hybrid --compare hybrid
```

| Search | Engine | hit@1 | hit@3 | hit@5 | MRR@5 |
|---|---|---|---|---|---|
| Vector | pgvector | 55.6% | 86.1% | 88.9% | 0.705 |
| Vector | Qdrant | 55.6% | 86.1% | 88.9% | 0.705 |
| Keyword | PostgreSQL `ts_rank` | 58.3% | 83.3% | 86.1% | 0.701 |
| Keyword | Qdrant BM25 | 55.6% | 80.6% | 88.9% | 0.686 |
| Hybrid | PostgreSQL | 61.1% | 88.9% | 94.4% | 0.745 |
| Hybrid | Qdrant | 52.8% | 88.9% | 94.4% | 0.713 |

- With the same embeddings, vector search returned the same top 5 chunks in
  the same order for all 40 `dev` questions.
- Hybrid reaches the same hit@5 on both. PostgreSQL puts the correct passage
  first for 3 more questions, a small difference on this test set.
- With 188 chunks both engines are fast enough that speed does not separate
  them, and neither has to rely on its approximate index much. This test set
  cannot say which is better at large scale.

## Day 13: run it all, logs, errors and tests

| Path | Purpose |
|---|---|
| `Dockerfile`, `.dockerignore` | The API as a container; `.env` and `data/` stay out of the image |
| `app/logs.py` | Logs timings, the passages used, warnings and errors |
| `tests/` | Automated tests |

### Everything with one command

Needs Docker Desktop and, on your computer, Ollama with the model downloaded:

```powershell
docker compose up -d --build
```

Then open http://127.0.0.1:8000/docs. The first build downloads several
hundred MB and the image is about 2 GB. The first start also downloads the
embedding model into a Docker volume. To reuse the models you already have,
set this before starting:

```powershell
$env:HF_CACHE = "$env:USERPROFILE\.cache\huggingface"
```

Watch the logs, and stop:

```powershell
docker compose logs -f app
```

```powershell
docker compose down
```

The container uses port 8000, so stop it before running `uvicorn` yourself.
To start only the databases: `docker compose up -d db qdrant`.

### Errors

| Situation | API answer |
|---|---|
| Bad file name or unreadable file | 400 |
| Question too short, too long or only spaces | 422 |
| Nothing ingested yet | 409 |
| Ollama unreachable or returns an error | 502 |
| PostgreSQL or Qdrant unreachable | 503 |

`GET /health` reports whether the app can reach what it needs.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Most tests need no database or language model (the chunking tests use the
tokenizer). The `integration` tests only read from the database and are
skipped when it is not running.

## Day 14: final results

| Path | Purpose |
|---|---|
| `app/answer_check.py` | Records the answers, citations and "I don't know" replies |

The held-out retrieval scores came from commands like this one:

```powershell
.\.venv\Scripts\python.exe -m app.evaluate --split test --retriever hybrid
```

The answers (uses the model, several minutes):

```powershell
.\.venv\Scripts\python.exe -m app.answer_check --split test
```

Use `--split dev` while improving the system.

## Stop the database

Your data is kept:

```powershell
docker compose down
```
