
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from modules.embedding_manager import get_embedding_model


# Folder where FAISS databases will be stored
VECTOR_DB_PATH = Path("data/vector_db")


def create_vector_store(chunks):
    """
    Convert document chunks into embeddings
    and create a FAISS vector database.
    """

    if not chunks:
        raise ValueError("No document chunks provided.")

    embedding_model = get_embedding_model()

    documents = [
        Document(
            page_content=chunk["text"],
            metadata=chunk["metadata"]
        )
        for chunk in chunks
    ]

    vector_store = FAISS.from_documents(
        documents,
        embedding_model
    )

    return vector_store


def save_vector_store(vector_store, folder_path=VECTOR_DB_PATH):
    """
    Save the FAISS vector database locally.
    """

    folder_path = Path(folder_path)
    folder_path.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(folder_path))

    return True


def load_vector_store(folder_path=VECTOR_DB_PATH):
    """
    Load an existing FAISS vector database.
    """

    folder_path = Path(folder_path)

    if not (folder_path / "index.faiss").exists():
        raise FileNotFoundError(
            f"No FAISS database found at {folder_path}"
        )

    embedding_model = get_embedding_model()

    vector_store = FAISS.load_local(
        str(folder_path),
        embedding_model,
        allow_dangerous_deserialization=True
    )

    return vector_store


def search_similar_documents(query, vector_store, k=4):
    """
    Search for the most relevant document chunks.
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    results = vector_store.similarity_search_with_score(
        query,
        k=k
    )

    return results
