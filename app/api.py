"""HTTP API for the project.

Start it:  .\\.venv\\Scripts\\python.exe -m uvicorn app.api:app
Try it:    http://127.0.0.1:8000/docs

There is no login, so keep it on 127.0.0.1 (the default).
"""

import ntpath
import re
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi import Path as UrlPart
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app import logs, qdrant_store, reranker
from app.ask import NoPassages, answer_question
from app.chunker import get_tokenizer
from app.config import RERANK, ROOT, SEARCH_METHOD, VECTOR_STORE
from app.db import connect
from app.documents import delete_document
from app.embed import embed_pending
from app.embedder import get_model
from app.ingest import build_chunks, save
from app.llm import LLMError, describe
from app.loader import SUPPORTED
from app.logs import log

DATA = ROOT / "data"
STATIC = Path(__file__).resolve().parent / "static"  # the web page
# The page may only load its own files, and may not be shown inside another site
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none';"
    " base-uri 'none'"
}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
upload_lock = threading.Lock()  # one upload or delete at a time


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logs.setup()
    # Load the models once at startup instead of on every question
    get_tokenizer()
    get_model()
    if RERANK:
        reranker.get_model()
    log.info(
        "ready: store=%s method=%s rerank=%s llm=%s",
        VECTOR_STORE,
        SEARCH_METHOD,
        RERANK,
        describe(),
    )
    yield


app = FastAPI(title="Document Q&A (RAG)", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


class Question(BaseModel):
    # Spaces are removed first, so a question of only spaces is rejected
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)
    ]


def failure(status: int, detail: str, error: Exception) -> JSONResponse:
    # The log gets the technical reason; the caller gets a short message
    log.error("%s (%s: %s)", detail, type(error).__name__, error)
    return JSONResponse(status_code=status, content={"detail": detail})


@app.exception_handler(psycopg.OperationalError)
def database_down(_request, error):
    return failure(503, "Cannot reach the database. Is Docker running?", error)


@app.exception_handler(ResponseHandlingException)
def qdrant_down(_request, error):
    return failure(503, "Cannot reach Qdrant. Is Docker running?", error)


@app.exception_handler(UnexpectedResponse)
def qdrant_failed(_request, error):
    return failure(502, "Qdrant returned an error", error)


@app.get("/health")
def health() -> dict:
    """Used by Docker to tell whether the app can do its job."""
    with connect() as conn:
        conn.execute("SELECT 1")
    if VECTOR_STORE == "qdrant":
        qdrant_store.client().get_collections()
    return {
        "status": "ok",
        "store": VECTOR_STORE,
        "method": SEARCH_METHOD,
        "rerank": RERANK,
        "llm": describe(),
    }


@app.get("/documents")
def list_documents() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT d.id, d.file_name, count(c.id), count(c.embedding)"
            " FROM documents d LEFT JOIN chunks c ON c.document_id = d.id"
            " GROUP BY d.id ORDER BY d.file_name"
        ).fetchall()
    return [{"id": i, "file": f, "chunks": n, "embedded": e} for i, f, n, e in rows]


@app.delete("/documents/{document_id}")
def delete(document_id: Annotated[int, UrlPart(ge=1, lt=2**63)]) -> dict:
    """Removes the document, its passages and its file in data/. No undo."""
    with upload_lock:
        try:
            result = delete_document(document_id)
        except OSError as error:
            log.error("could not delete document %d: %s", document_id, error)
            raise HTTPException(
                409, "Could not delete the file. Is it open in another program?"
            ) from None
    if result is None:
        raise HTTPException(404, "There is no such document")
    log.info("deleted %s: %d chunks", result["file"], result["chunks"])
    for warning in result["warnings"]:
        log.warning("%s", warning)
    return result


def safe_file_name(name: str) -> str:
    """The name comes from the client, so never use it as a path as it is."""
    name = ntpath.basename(name)  # drops any folders, such as ..\\..\\
    if (
        not re.fullmatch(r"\w[\w .()-]{0,150}", name)
        or Path(name).suffix.lower() not in SUPPORTED
        or ntpath.isreserved(name)  # names Windows treats as devices, e.g. CON
    ):
        raise HTTPException(400, "Use a simple file name ending in .pdf or .md")
    return name


@app.post("/upload")
def upload(file: UploadFile) -> dict:
    name = safe_file_name(file.filename or "")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 20 MB")

    with upload_lock:
        # Check the file in a temporary folder before it goes into data/
        with tempfile.TemporaryDirectory() as folder:
            temporary = Path(folder) / name
            temporary.write_bytes(content)
            try:
                chunks = build_chunks(temporary)
            except Exception as error:  # damaged PDF, wrong text encoding, ...
                raise HTTPException(
                    400, f"Could not read the file: {type(error).__name__}"
                ) from None
            if not chunks:
                raise HTTPException(400, "No text found (is it a scanned PDF?)")

            target = DATA / name
            replaced = target.exists()
            shutil.copyfile(temporary, target)

        save(target, chunks)  # same steps as app.ingest ...
        embed_pending()  # ... and app.embed

    log.info("uploaded %s: %d chunks, replaced=%s", name, len(chunks), replaced)
    return {"file": name, "chunks": len(chunks), "replaced": replaced}


# A plain "def" runs in a worker thread, so a slow answer does not freeze the API
@app.post("/ask")
def ask(body: Question) -> dict:
    try:
        return answer_question(body.question)
    except NoPassages as error:
        raise HTTPException(409, str(error)) from None
    except LLMError as error:
        log.error("%s", error)
        raise HTTPException(502, str(error)) from None
