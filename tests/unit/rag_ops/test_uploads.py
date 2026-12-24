import os
import uuid

import numpy as np
import pytest

from app.rag.domain.models import DocumentChunk
from app.rag_ops.ingestion.source import DocumentError
from app.rag_ops.uploads.service import overlap_with_previous
from app.rag_ops.uploads.store import DraftStore, is_safe_filename


@pytest.mark.parametrize("name", ["guia.md", "DA Inglés A1.docx", "a..b.pdf"])
def test_plain_names_are_accepted(name):
    assert is_safe_filename(name)


@pytest.mark.parametrize(
    "name",
    [
        "",
        "../a.md",
        "..\\a.md",
        "/etc/a.md",
        "C:a.md",
        ".oculto.md",
        "~$a.docx",
        "a\n.md",
        "a\x00.md",
        "a" * 201,
    ],
)
def test_names_that_could_escape_or_be_ignored_are_rejected(name):
    assert not is_safe_filename(name)


def test_a_draft_keeps_the_text_until_it_is_discarded(tmp_path):
    store = DraftStore(tmp_path)
    draft = store.create("guia.md", "línea 1\r\nlínea 2".encode())
    found = store.get(draft.id)
    assert found.document.content == "línea 1\nlínea 2"
    assert found.document_id == "ingesta/cargas/guia.md"
    store.discard(draft)
    assert store.get(draft.id) is None


def test_a_file_without_text_leaves_nothing_behind(tmp_path):
    with pytest.raises(DocumentError):
        DraftStore(tmp_path).create("vacio.md", b"   ")
    assert list(tmp_path.iterdir()) == []


def test_an_old_draft_expires_and_is_removed(tmp_path):
    store = DraftStore(tmp_path)
    old = store.create("viejo.md", b"hola")
    os.utime(old.directory, (0, 0))
    assert store.get(old.id) is None
    store.create("nuevo.md", b"hola")
    assert not old.directory.exists()


def test_an_unknown_draft_does_not_exist(tmp_path):
    assert DraftStore(tmp_path).get(uuid.uuid4()) is None


@pytest.mark.parametrize(("start", "expected"), [(4, 2), (6, 0), (9, 0)])
def test_the_overlap_is_measured_from_the_positions(start, expected):
    chunks = [
        DocumentChunk(content="abcdef", metadata={"start_index": 0}),
        DocumentChunk(content="efghij", metadata={"start_index": start}),
    ]
    assert overlap_with_previous(chunks, 0) == 0
    assert overlap_with_previous(chunks, 1) == expected


def test_a_draft_can_be_discarded_while_it_is_searched(tmp_path):
    store = DraftStore(tmp_path)
    draft = store.create("guia.md", b"# Guia")
    store.discard(draft)
    draft.save_vectors("recursive-256-20", np.zeros((1, 2)))
    assert draft.load_vectors("recursive-256-20") is None
