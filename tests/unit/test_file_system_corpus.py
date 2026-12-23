import pytest
from docx import Document

from app.rag.evaluation.adapters.file_system_corpus import FileSystemCorpus
from app.rag.evaluation.domain.exceptions import DocumentNotFoundError
from app.rag.use_cases.streaming_read_markdown_files import (
    StreamingReadMarkdownFilesUseCase,
)
from tests.unit.pdf_factory import PageSpec, build_pdf


@pytest.fixture
def base(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    return folder


def write(folder, name, content: bytes):
    (folder / name).write_bytes(content)


def test_it_returns_the_text_of_the_document(base):
    write(base, "01_FAQ.md", "¿Qué es pctur?".encode())
    assert FileSystemCorpus(base).read("01_FAQ.md") == "¿Qué es pctur?"


def test_it_reads_exactly_like_the_ingestion_does(base):
    write(base, "doc.md", "\n\nLínea\x0c uno\r\nLínea dos  \n".encode())
    (document,) = StreamingReadMarkdownFilesUseCase(base).execute()
    assert FileSystemCorpus(base).read("doc.md") == document.content


def test_crlf_is_translated_to_lf_like_the_ingestion(base):
    write(base, "doc.md", b"uno\r\ndos")
    assert FileSystemCorpus(base).read("doc.md") == "uno\ndos"


def test_a_lone_cr_is_also_translated_to_lf(base):
    write(base, "doc.md", b"uno\rdos")
    assert FileSystemCorpus(base).read("doc.md") == "uno\ndos"


def test_surrounding_whitespace_is_trimmed_like_the_ingestion(base):
    write(base, "doc.md", b"\n  hola  \n\n")
    assert FileSystemCorpus(base).read("doc.md") == "hola"


def test_a_utf8_bom_is_kept_because_the_ingestion_keeps_it_too(base):
    write(base, "doc.md", b"\xef\xbb\xbfhola")
    assert FileSystemCorpus(base).read("doc.md") == "﻿hola"


def test_it_accepts_the_base_dir_as_text_or_as_path(base):
    write(base, "doc.md", b"hola")
    assert FileSystemCorpus(str(base)).read("doc.md") == "hola"


def test_a_relative_base_dir_works(base, monkeypatch):
    write(base, "doc.md", b"hola")
    monkeypatch.chdir(base.parent)
    assert FileSystemCorpus("corpus").read("doc.md") == "hola"


def test_two_reads_of_the_same_document_give_the_same_text(base):
    write(base, "doc.md", b"hola")
    corpus = FileSystemCorpus(base)
    assert corpus.read("doc.md") == corpus.read("doc.md")


def test_a_missing_document(base):
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read("99_no_existe.md")


@pytest.mark.parametrize("bad", ["", " ", "   ", "\n"])
def test_an_empty_or_blank_id(base, bad):
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read(bad)


def test_a_directory_is_not_a_document(base):
    (base / "carpeta.md").mkdir()
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read("carpeta.md")


def test_the_message_of_the_error_names_the_document(base):
    with pytest.raises(DocumentNotFoundError, match=r"99_no_existe\.md"):
        FileSystemCorpus(base).read("99_no_existe.md")


@pytest.mark.parametrize(
    "bad",
    [
        "../secreto.md",
        "..\\secreto.md",
        "sub\\doc.md",
        "./doc.md",
        "..",
        ".",
    ],
)
def test_ids_that_are_not_a_discovered_document_are_rejected(base, bad):
    write(base, "doc.md", b"hola")
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read(bad)


def test_traversal_to_a_file_that_really_exists_outside_is_rejected(base):
    write(base.parent, "secreto.md", b"contrasena")
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read("../secreto.md")


def test_an_absolute_path_is_rejected_even_if_the_file_exists(base, tmp_path):
    outside = tmp_path / "fuera.md"
    outside.write_bytes(b"secreto")
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read(str(outside))


def test_a_file_in_a_subfolder_is_read_by_its_relative_path(base):
    (base / "sub").mkdir()
    write(base / "sub", "doc.md", b"hola")
    assert FileSystemCorpus(base).read("sub/doc.md") == "hola"


def test_a_word_document_is_read_as_the_ingestion_extracts_it(base):
    document = Document()
    document.add_heading("Titulo", 1)
    document.add_paragraph("Hola mundo")
    document.save(base / "doc.docx")
    assert FileSystemCorpus(base).read("doc.docx") == "# Titulo\n\nHola mundo"


def test_a_pdf_is_read_through_the_pdf_reader(base):
    write(base, "doc.pdf", build_pdf([PageSpec(before=["Hola mundo"])]))
    assert FileSystemCorpus(base).read("doc.pdf") == "Hola mundo"


def test_a_symlink_that_points_outside_is_rejected(base, tmp_path):
    outside = tmp_path / "fuera.md"
    outside.write_bytes(b"secreto")
    try:
        (base / "enlace.md").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("este sistema no permite crear enlaces simbólicos")
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read("enlace.md")


def test_a_null_byte_in_the_id_is_rejected_cleanly(base):
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read("doc\x00.md")


def test_a_file_the_ingestion_skips_is_not_found(base):
    write(base, "roto.md", b"\xff\xfe\x00 no es utf-8 \xc3")
    with pytest.raises(DocumentNotFoundError):
        FileSystemCorpus(base).read("roto.md")
