
from modules.rag_engine import (
    retrieve_relevant_documents,
    format_retrieved_context
)


def test_retrieve_documents():

    question = "What time do I study DSA on Sunday?"

    results = retrieve_relevant_documents(
        question,
        k=4
    )

    assert len(results) > 0

    print("\nRetrieved documents:")

    for document in results:

        print("Source:", document["source"])
        print("Page:", document["page"])
        print("Content:", document["content"][:200])
        print("Distance:", document["score"])
        print("--------------------")

    context = format_retrieved_context(results)

    assert len(context) > 0

    print("\nRAG retrieval test passed!")


if __name__ == "__main__":
    test_retrieve_documents()
