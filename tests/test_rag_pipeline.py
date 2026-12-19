
from modules.rag_pipeline import generate_rag_response


def test_rag_pipeline():

    question = "What time do I study DSA on Sunday?"

    answer = generate_rag_response(question)

    assert answer is not None
    assert len(answer.strip()) > 0

    print("\nAI Study Assistant Response:")
    print(answer)

    print("\nRAG pipeline test passed!")


if __name__ == "__main__":
    test_rag_pipeline()
