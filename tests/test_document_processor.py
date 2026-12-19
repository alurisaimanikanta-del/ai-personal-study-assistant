
from modules.document_processor import (
    clean_text,
    extract_txt_text,
    split_into_chunks,
    process_document
)

from utils.file_handler import validate_file


def test_clean_text():
    result = clean_text("Hello    world\n\n\nPython")
    assert result == "Hello world\n\nPython"


def test_validate_txt():
    assert validate_file("notes.txt", b"Hello world") is True


def test_reject_empty_file():
    try:
        validate_file("notes.txt", b"")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_reject_unsupported_file():
    try:
        validate_file("notes.docx", b"Hello")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_extract_txt():
    result = extract_txt_text(b"Artificial Intelligence")
    assert result[0]["text"] == "Artificial Intelligence"
    assert result[0]["page"] is None


def test_chunk_metadata():
    pages = [{
        "text": "Artificial Intelligence " * 200,
        "page": 1
    }]

    chunks = split_into_chunks(pages, "notes.txt")

    assert len(chunks) > 1
    assert chunks[0]["metadata"]["source"] == "notes.txt"
    assert chunks[0]["metadata"]["page"] == 1


def test_process_document():
    result = process_document(
        "notes.txt",
        b"Artificial Intelligence is an important technology."
    )

    assert result["file_name"] == "notes.txt"
    assert result["total_pages"] == 1
    assert result["total_chunks"] >= 1


def run_all_tests():
    test_clean_text()
    test_validate_txt()
    test_reject_empty_file()
    test_reject_unsupported_file()
    test_extract_txt()
    test_chunk_metadata()
    test_process_document()

    print("All document processing tests passed!")


if __name__ == "__main__":
    run_all_tests()
