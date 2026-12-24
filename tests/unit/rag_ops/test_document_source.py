import pytest

from app.rag_ops.ingestion.source import DocumentError, DocumentSource


@pytest.fixture
def source(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("hola", encoding="utf-8")
    (tmp_path / "vacio.md").write_text("  \n", encoding="utf-8")
    (tmp_path / "latin.md").write_bytes("año".encode("latin-1"))
    (tmp_path / "roto.pdf").write_bytes(b"not a pdf")
    (tmp_path / "hoja.xlsx").write_bytes(b"x")
    (tmp_path / "~$a.docx").write_bytes(b"lock")
    return DocumentSource(tmp_path)


def test_supported_and_unsupported_files_are_told_apart(source):
    supported, unsupported = source.list_documents()
    assert sorted(supported) == ["latin.md", "roto.pdf", "sub/a.md", "vacio.md"]
    assert unsupported == ["hoja.xlsx"]


def test_a_missing_directory_has_no_documents(tmp_path):
    assert DocumentSource(tmp_path / "nope").list_documents() == ([], [])


def test_a_document_is_read_with_its_id(source):
    document = source.read("sub/a.md")
    assert document.content == "hola"
    assert document.metadata["document_id"] == "sub/a.md"


@pytest.mark.parametrize(
    ("document_id", "code"),
    [
        ("vacio.md", "without_text"),
        ("latin.md", "unreadable"),
        ("roto.pdf", "unreadable"),
        ("hoja.xlsx", "unsupported_format"),
        ("nope.md", "missing_file"),
    ],
)
def test_each_failure_has_its_code(source, document_id, code):
    with pytest.raises(DocumentError) as caught:
        source.read(document_id)
    assert caught.value.code == code
