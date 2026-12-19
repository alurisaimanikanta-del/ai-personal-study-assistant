
from langchain_huggingface import HuggingFaceEmbeddings

# Name of the Hugging Face embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """
    Load and return the Hugging Face embedding model.
    """

    model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return model


def generate_text_embedding(text):
    """
    Convert a single text string into an embedding vector.
    """

    model = get_embedding_model()

    embedding = model.embed_query(text)

    return embedding


def generate_document_embeddings(texts):
    """
    Convert multiple text strings into embedding vectors.
    """

    model = get_embedding_model()

    embeddings = model.embed_documents(texts)

    return embeddings
