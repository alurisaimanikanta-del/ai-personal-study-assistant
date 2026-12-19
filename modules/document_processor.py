
from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.file_handler import validate_file

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def clean_text(text):
    if not text:
        return ""

    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_pdf_text(file_bytes):
    try:
        reader = PdfReader(BytesIO(file_bytes))

        if reader.is_encrypted:
            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = clean_text(text)

            if text:
                extracted_pages.append({
                    "text": text,
                    "page": page_number
                })

        if not extracted_pages:
            raise ValueError(
                "No readable text found. "
                "The PDF may be scanned or image-based."
            )

        return extracted_pages

    except ValueError:
        raise
    except Exception as error:
        raise ValueError(
            f"Could not read PDF file: {error}"
        ) from error


def extract_txt_text(file_bytes):
    try:
        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = file_bytes.decode("cp1252")

        text = clean_text(text)

        if not text:
            raise ValueError(
                "The TXT file does not contain readable text."
            )

        return [{
            "text": text,
            "page": None
        }]

    except ValueError:
        raise
    except Exception as error:
        raise ValueError(
            f"Could not read TXT file: {error}"
        ) from error


def extract_document(file_name, file_bytes):
    validate_file(file_name, file_bytes)

    extension = Path(file_name).suffix.lower()

    if extension == ".pdf":
        return extract_pdf_text(file_bytes)

    elif extension == ".txt":
        return extract_txt_text(file_bytes)

    else:
        raise ValueError("Unsupported file format.")


def split_into_chunks(pages, file_name):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for page_data in pages:
        documents = splitter.create_documents(
            texts=[page_data["text"]]
        )

        for document in documents:
            chunks.append({
                "text": document.page_content,
                "metadata": {
                    "source": file_name,
                    "page": page_data["page"]
                }
            })

    return chunks


def process_document(file_name, file_bytes):
    pages = extract_document(file_name, file_bytes)

    chunks = split_into_chunks(pages, file_name)

    return {
        "file_name": file_name,
        "pages": pages,
        "chunks": chunks,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "total_characters": sum(
            len(page["text"]) for page in pages
        )
    }
