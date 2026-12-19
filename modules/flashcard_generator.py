
import os
import json

from dotenv import load_dotenv
from google import genai


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Please configure your .env file."
    )

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# GENERATE FLASHCARDS
# --------------------------------------------------

def generate_flashcards(
    document_text,
    number_of_cards=10,
    difficulty="Medium"
):
    """
    Generate AI-powered flashcards from study material.

    Each flashcard contains:
    - question
    - answer
    - explanation
    """

    if not document_text or not document_text.strip():
        raise ValueError("Document text cannot be empty.")

    if not isinstance(number_of_cards, int) or not 1 <= number_of_cards <= 30:
        raise ValueError(
            "Number of flashcards must be between 1 and 30."
        )

    if difficulty not in ["Easy", "Medium", "Hard"]:
        raise ValueError("Invalid difficulty level.")

    prompt = f"""
You are an expert educational flashcard generator.

Create exactly {number_of_cards} flashcards using the study material below.

Difficulty level: {difficulty}

Instructions:

1. Base all flashcards strictly on the provided study material.
2. Each flashcard must test an important concept.
3. Questions should be clear and educational.
4. Answers should be accurate and easy to understand.
5. Explanations should provide additional useful context.
6. Avoid duplicate questions.
7. Do not introduce information that is not supported by the document.

Return ONLY valid JSON in this exact format:

{{
    "flashcards": [
        {{
            "question": "What is ...?",
            "answer": "...",
            "explanation": "..."
        }}
    ]
}}

Study Material:

{document_text}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    response_text = response.text

    if not response_text:
        raise ValueError(
            "Gemini returned an empty flashcard response."
        )

    response_text = response_text.strip()

    # Remove optional Markdown code fences

    if response_text.startswith("```"):
        response_text = response_text.replace(
            "```json", "", 1
        ).replace("```", "").strip()

    try:
        flashcard_data = json.loads(response_text)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Could not parse flashcard response: {error}"
        )

    flashcards = flashcard_data.get("flashcards", [])

    if not isinstance(flashcards, list) or not flashcards:
        raise ValueError(
            "No valid flashcards were generated."
        )

    validated_flashcards = []

    for card in flashcards:

        if not isinstance(card, dict):
            continue

        question = card.get("question")
        answer = card.get("answer")
        explanation = card.get("explanation", "")

        if not isinstance(question, str) or not question.strip():
            continue

        if not isinstance(answer, str) or not answer.strip():
            continue

        if not isinstance(explanation, str):
            explanation = ""

        validated_flashcards.append({
            "question": question.strip(),
            "answer": answer.strip(),
            "explanation": explanation.strip()
        })

    if not validated_flashcards:
        raise ValueError(
            "Generated flashcards did not contain valid questions and answers."
        )

    return {
        "flashcards": validated_flashcards[:number_of_cards]
    }

