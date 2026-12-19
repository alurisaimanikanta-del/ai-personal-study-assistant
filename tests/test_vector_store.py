
from modules.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store,
    search_similar_documents
)

from pathlib import Path
import shutil


def test_vector_database():

    sample_chunks = [
        {
            "text": "Photosynthesis is the process by which green plants make food using sunlight.",
            "metadata": {
                "source": "biology.txt",
                "page": 1
            }
        },
        {
            "text": "The human heart pumps blood throughout the body.",
            "metadata": {
                "source": "biology.txt",
                "page": 2
            }
        },
        {
            "text": "The solar system contains the Sun and the planets that orbit it.",
            "metadata": {
                "source": "astronomy.txt",
                "page": 1
            }
        }
    ]

    test_path = Path("data/test_vector_db")

    try:
        # Create the database
        vector_store = create_vector_store(sample_chunks)

        print("FAISS database created successfully!")

        # Save the database
        save_vector_store(vector_store, test_path)

        print("FAISS database saved successfully!")

        # Load the database
        loaded_store = load_vector_store(test_path)

        print("FAISS database loaded successfully!")

        # Search the database
        results = search_similar_documents(
            "How do plants make their food?",
            loaded_store,
            k=2
        )

        assert len(results) == 2

        print("\nSearch results:")

        for document, score in results:
            print("Text:", document.page_content)
            print("Source:", document.metadata["source"])
            print("Distance:", score)
            print("---")

        assert "Photosynthesis" in results[0][0].page_content

        print("\nAll FAISS tests passed!")

    finally:
        if test_path.exists():
            shutil.rmtree(test_path)


if __name__ == "__main__":
    test_vector_database()
