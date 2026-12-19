
from pathlib import Path
import shutil

import modules.knowledge_base as kb

from modules.vector_store import (
    load_vector_store,
    search_similar_documents
)


def test_multiple_documents():

    # Use a separate test database
    test_path = Path("data/test_knowledge_base_db")
    kb.VECTOR_DB_PATH = test_path

    try:
        # First document
        first_result = kb.build_knowledge_base(
            "biology.txt",
            b"Photosynthesis is the process by which green plants use sunlight to make food."
        )

        # Second document
        second_result = kb.build_knowledge_base(
            "physics.txt",
            b"Gravity is the force that attracts objects toward each other."
        )

        assert first_result["file_name"] == "biology.txt"
        assert second_result["file_name"] == "physics.txt"

        # Load the combined database
        vector_store = load_vector_store(test_path)

        # Search for information from the first document
        results = search_similar_documents(
            "How do plants make food?",
            vector_store,
            k=2
        )

        assert len(results) == 2

        sources = [
            document.metadata["source"]
            for document, score in results
        ]

        assert "biology.txt" in sources

        print("First document added successfully!")
        print("Second document added successfully!")
        print("Both documents are stored in the same FAISS database!")
        print("Search test passed!")
        print("\nAll multiple-document tests passed!")

    finally:
        if test_path.exists():
            shutil.rmtree(test_path)


if __name__ == "__main__":
    test_multiple_documents()
