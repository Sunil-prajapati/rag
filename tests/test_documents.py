"""Deleting a document, without a database or Qdrant."""

import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app import api, documents

client = TestClient(api.app)


class FakeDatabase:
    """Stands in for one stored document with two chunks."""

    def __init__(self, file_path):
        self.file_path = file_path
        self.deleted = False

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def execute(self, sql, values):
        if sql.startswith("DELETE"):
            self.deleted = True
        self.rows = (
            [("note.md", self.file_path)]
            if sql.startswith("SELECT file_name")
            else [(11,), (12,)]
        )
        return self

    def fetchone(self):
        return self.rows[0]

    def fetchall(self):
        return self.rows


@pytest.fixture
def setup(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "note.md").write_text("hello")
    database = FakeDatabase("data/note.md")
    removed = []
    monkeypatch.setattr(documents, "connect", lambda: database)
    monkeypatch.setattr(documents.qdrant_store, "remove", removed.extend)
    return tmp_path, database, removed


def test_the_file_the_rows_and_the_qdrant_copy_are_removed(setup):
    root, database, removed = setup
    result = documents.delete_document(1, root)
    assert result == {"file": "note.md", "chunks": 2, "warnings": []}
    assert not (root / "data" / "note.md").exists()
    assert database.deleted and removed == [11, 12]


def test_a_file_outside_data_is_never_deleted(setup):
    root, database, _ = setup
    (root / "keep.txt").write_text("not yours")
    database.file_path = "data/../keep.txt"
    documents.delete_document(1, root)
    assert (root / "keep.txt").exists() and database.deleted


def unreachable(chunk_ids):
    raise ResponseHandlingException(ConnectionError("refused"))


def test_without_qdrant_the_user_is_warned(setup, monkeypatch):
    root, database, _ = setup
    monkeypatch.setattr(documents.qdrant_store, "remove", unreachable)
    result = documents.delete_document(1, root)
    assert result["warnings"] == [documents.QDRANT_LEFT_BEHIND] and database.deleted


def test_nothing_is_marked_deleted_if_qdrant_is_in_use_and_down(setup, monkeypatch):
    root, database, _ = setup
    monkeypatch.setattr(documents, "VECTOR_STORE", "qdrant")
    monkeypatch.setattr(documents.qdrant_store, "remove", unreachable)
    with pytest.raises(ResponseHandlingException):
        documents.delete_document(1, root)
    assert not database.deleted


def test_deleting_an_unknown_document_is_404(monkeypatch):
    monkeypatch.setattr(api, "delete_document", lambda document_id: None)
    assert client.delete("/documents/999").status_code == 404


def test_a_file_in_use_gives_a_clear_message(monkeypatch):
    def locked(document_id):
        raise PermissionError("in use")

    monkeypatch.setattr(api, "delete_document", locked)
    response = client.delete("/documents/1")
    assert response.status_code == 409 and "open" in response.json()["detail"]


@pytest.mark.parametrize("bad", ["0", "-1", "abc", str(2**63)])
def test_impossible_ids_are_refused(bad):
    assert client.delete(f"/documents/{bad}").status_code == 422
