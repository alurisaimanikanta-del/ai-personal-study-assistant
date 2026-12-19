
from modules.vector_store import (
    load_vector_store,
    search_similar_documents
)

from pathlib import Path


VECTOR_DB_PATH = Path("data/vector_db")


def retrieve_relevant_documents(query, k=4):
    """
    Retrieve the most relevant document chunks
    from the FAISS vector database.
    """

    if not query or not query.strip():
        raise ValueError("Please enter a valid question.")

    # Check whether the vector database exists
    index_file = VECTOR_DB_PATH / "index.faiss"

    if not index_file.exists():
        raise FileNotFoundError(
            "FAISS database not found. "
            "Please upload and process study documents first."
        )

    # Load the FAISS database
    vector_store = load_vector_store(VECTOR_DB_PATH)

    # Search for relevant document chunks
    results = search_similar_documents(
        query=query,
        vector_store=vector_store,
        k=k
    )

    # Prepare retrieved information
    retrieved_documents = []

    for document, score in results:

        retrieved_documents.append({
            "content": document.page_content,
            "source": document.metadata.get("source", "Unknown"),
            "page": document.metadata.get("page"),
            "score": float(score)
        })

    return retrieved_documents


def format_retrieved_context(documents):
    """
    Combine retrieved document chunks
    into one context string.
    """

    if not documents:
        return "No relevant information found."

    context = ""

    for index, document in enumerate(documents, start=1):

        context += f"""
Source {index}:
Document: {document['source']}
Page: {document['page']}

Content:
{document['content']}

-------------------------
"""

    return context
