
from pathlib import Path

from langchain_core.documents import Document

from modules.document_processor import process_document
from modules.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store
)

VECTOR_DB_PATH = Path("data/vector_db")


def build_knowledge_base(file_name, file_bytes):
    """
    Process a document and add its chunks
    to the existing FAISS knowledge base.
    """

    # Step 1: Extract and split document text
    processed_data = process_document(file_name, file_bytes)

    chunks = processed_data["chunks"]

    if not chunks:
        raise ValueError("No text chunks found in document.")

    # Step 2: Convert chunks into LangChain documents
    documents = [
        Document(
            page_content=chunk["text"],
            metadata=chunk["metadata"]
        )
        for chunk in chunks
    ]

    # Step 3: Add to existing database or create a new one
    index_file = VECTOR_DB_PATH / "index.faiss"

    if index_file.exists():
        vector_store = load_vector_store(VECTOR_DB_PATH)
        vector_store.add_documents(documents)
    else:
        vector_store = create_vector_store(chunks)

    # Step 4: Save the updated database
    save_vector_store(vector_store, VECTOR_DB_PATH)

    return {
    "file_name": file_name,
    "pages": processed_data["pages"],
    "total_pages": processed_data["total_pages"],
    "total_chunks": processed_data["total_chunks"],
    "total_characters": processed_data["total_characters"],
    "vector_store_path": str(VECTOR_DB_PATH)
}
