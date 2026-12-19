import streamlit as st
import uuid

from config import APP_TITLE, APP_ICON, APP_LAYOUT, PAGES
from modules.knowledge_base import build_knowledge_base
from modules.rag_pipeline import generate_rag_response_with_sources
from modules.document_summarizer import summarize_pdf
from modules.quiz_generator import generate_quiz
from modules.flashcard_generator import generate_flashcards
from modules.study_tracker import save_quiz_result


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=APP_LAYOUT,
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    background: linear-gradient(120deg, #312E81, #6366F1);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
}

.hero p {
    color: #E0E7FF;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E5E7EB;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #4F46E5;
}

.metric-label {
    color: #64748B;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "documents" not in st.session_state:
    st.session_state.documents = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_summary_result" not in st.session_state:
    st.session_state.pdf_summary_result = None

if "generated_quiz" not in st.session_state:
    st.session_state.generated_quiz = None

if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False

if "generated_flashcards" not in st.session_state:
    st.session_state.generated_flashcards = None

if "flashcard_index" not in st.session_state:
    st.session_state.flashcard_index = 0

if "flashcard_show_answer" not in st.session_state:
    st.session_state.flashcard_show_answer = False

if "flashcard_studied" not in st.session_state:
    st.session_state.flashcard_studied = []


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.title("🎓 Study Assistant")

    st.caption("Your personal AI learning companion")

    st.divider()

    selected_page = st.radio(
        "MAIN MENU",
        PAGES,
        index=0,
        key="main_navigation"
    )

    st.divider()

    st.caption("AI Personal Study Assistant")
    st.caption("Learn smarter. Study better.")


# --------------------------------------------------
# HOME DASHBOARD
# --------------------------------------------------

def show_home():

    st.title("🎓 Welcome to Your AI Personal Study Assistant")

    st.write(
        "Your personal AI learning companion. "
        "Upload study materials, ask questions, summarize documents, "
        "and generate quizzes and flashcards."
    )

    st.info(
        "Select a feature from the sidebar to get started."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Uploaded Documents",
        len(st.session_state.documents)
    )

    total_chunks = sum(
        doc["total_chunks"]
        for doc in st.session_state.documents
    )

    col2.metric(
        "Processed Chunks",
        total_chunks
    )

    col3.metric(
        "Available Features",
        len(PAGES)
    )


# --------------------------------------------------
# UPLOAD STUDY MATERIALS
# --------------------------------------------------

def show_upload():

    st.title("📁 Upload Study Materials")

    st.write(
        "Upload PDF or TXT study materials. "
        "Your documents will be processed, converted into embeddings, "
        "and stored in the FAISS vector database."
    )

    uploaded_files = st.file_uploader(
        "Choose your study documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="study_document_uploader"
    )

    if st.button(
        "Process Documents",
        type="primary"
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one PDF or TXT document."
            )

        else:

            for uploaded_file in uploaded_files:

                existing_names = [
                    doc["file_name"]
                    for doc in st.session_state.documents
                ]

                if uploaded_file.name in existing_names:

                    st.info(
                        f"{uploaded_file.name} is already in the displayed document list."
                    )

                    continue

                try:

                    with st.spinner(
                        f"Processing {uploaded_file.name}..."
                    ):

                        result = build_knowledge_base(
                            uploaded_file.name,
                            uploaded_file.getvalue()
                        )

                    result["id"] = str(uuid.uuid4())

                    st.session_state.documents.append(result)

                    st.success(
                        f"Successfully indexed {uploaded_file.name}!"
                    )

                except Exception as error:

                    st.error(
                        f"Could not process {uploaded_file.name}: {error}"
                    )

    st.divider()

    st.subheader("📂 Indexed Study Documents")

    if not st.session_state.documents:

        st.info(
            "No documents indexed yet. Upload a PDF or TXT file to begin."
        )

    for document in st.session_state.documents:

        with st.expander(document["file_name"]):

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Pages",
                document["total_pages"]
            )

            col2.metric(
                "Chunks",
                document["total_chunks"]
            )

            col3.metric(
                "Characters",
                document["total_characters"]
            )

            st.write("**Extracted Text Preview:**")

            pages = document.get("pages", [])

            if pages:

                st.text_area(
                    "Document content",
                    value=pages[0]["text"][:2000],
                    height=200,
                    key=f"preview_{document['id']}"
                )

            else:

                st.info("No text preview available.")

            st.caption(
                "Vector database: " + document["vector_store_path"]
            )

            if st.button(
                "Remove from displayed list",
                key=f"remove_{document['id']}"
            ):

                st.session_state.documents = [
                    doc for doc in st.session_state.documents
                    if doc["id"] != document["id"]
                ]

                st.rerun()

    st.caption(
        "Note: Removing a document from this list does not delete "
        "its vectors from FAISS."
    )


# --------------------------------------------------
# AI CHAT PAGE
# --------------------------------------------------

def show_chat():

    st.title("💬 AI Chat Assistant")

    st.write(
        "Ask questions about your study materials. "
        "Gemini will use your FAISS knowledge base to generate answers."
    )

    st.divider()

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:

                    with st.expander("📚 View Sources"):

                        for source in sources:

                            page = source.get("page")

                            if page is not None:

                                st.write(
                                    f"📄 {source['source']} — Page {page}"
                                )

                            else:

                                st.write(
                                    f"📄 {source['source']}"
                                )

    question = st.chat_input(
        "Ask something about your study materials..."
    )

    if question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Gemini is thinking..."):

                try:

                    result = generate_rag_response_with_sources(
                        question
                    )

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if sources:

                        with st.expander("📚 View Sources"):

                            for source in sources:

                                page = source.get("page")

                                if page is not None:

                                    st.write(
                                        f"📄 {source['source']} — Page {page}"
                                    )

                                else:

                                    st.write(
                                        f"📄 {source['source']}"
                                    )

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as error:

                    error_message = (
                        f"Could not generate an answer: {error}"
                    )

                    st.error(error_message)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_message,
                        "sources": []
                    })

        st.rerun()

    if st.session_state.chat_history:

        st.divider()

        if st.button(
            "🗑 Clear Chat",
            use_container_width=True
        ):

            st.session_state.chat_history = []

            st.rerun()


# --------------------------------------------------
# DOCUMENT SUMMARIZER PAGE
# --------------------------------------------------

def show_summarizer():

    st.title("📚 Document Summarizer")

    st.write(
        "Upload a separate PDF document and generate "
        "AI-powered summaries for studying."
    )

    st.divider()

    uploaded_pdf = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        accept_multiple_files=False,
        key="summarizer_pdf_uploader"
    )

    summary_type = st.selectbox(
        "Choose Summary Type",
        [
            "Short Summary",
            "Detailed Summary",
            "Key Points"
        ],
        key="summary_type"
    )

    st.divider()

    if st.button(
        "✨ Generate Summary",
        type="primary",
        use_container_width=True
    ):

        if uploaded_pdf is None:

            st.warning(
                "Please upload a PDF document first."
            )

        else:

            progress_bar = st.progress(
                0,
                text="Preparing your PDF..."
            )

            try:

                def update_progress(progress, message):

                    progress_bar.progress(
                        progress,
                        text=message
                    )

                result = summarize_pdf(
                    uploaded_pdf.getvalue(),
                    summary_type,
                    progress_callback=update_progress
                )

                st.session_state.pdf_summary_result = {
                    "summary": result["summary"],
                    "total_pages": result["total_pages"],
                    "total_characters": result["total_characters"],
                    "total_chunks": result["total_chunks"],
                    "file_name": uploaded_pdf.name,
                    "summary_type": summary_type
                }

                progress_bar.empty()

                st.success(
                    "Summary generated successfully!"
                )

            except Exception as error:

                progress_bar.empty()

                st.error(
                    f"Could not summarize the PDF: {error}"
                )

    if st.session_state.pdf_summary_result:

        result = st.session_state.pdf_summary_result

        st.divider()

        st.subheader("📖 Generated Summary")

        st.caption(
            f"Document: {result['file_name']} | "
            f"Type: {result['summary_type']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Pages",
            result["total_pages"]
        )

        col2.metric(
            "Total Characters",
            result["total_characters"]
        )

        col3.metric(
            "Total Chunks",
            result.get("total_chunks", 0)
        )

        st.markdown(result["summary"])

        st.divider()

        if st.button("🗑 Clear Summary"):

            st.session_state.pdf_summary_result = None

            st.rerun()


# --------------------------------------------------
# QUIZ GENERATOR PAGE
# --------------------------------------------------

def show_quiz():

    st.title("📝 AI Quiz Generator")

    st.write(
        "Prepare for examinations using AI-generated quizzes "
        "based on your uploaded study materials."
    )

    st.divider()

    if not st.session_state.documents:

        st.warning(
            "Please upload and process a study document before generating a quiz."
        )

        st.info(
            "Go to Upload Study Materials and upload a PDF or TXT document."
        )

        return

    document_names = [
        document["file_name"]
        for document in st.session_state.documents
    ]

    selected_document_name = st.selectbox(
        "Select Study Document",
        document_names,
        key="quiz_document_selection"
    )

    col1, col2 = st.columns(2)

    with col1:

        difficulty = st.selectbox(
            "Difficulty Level",
            ["Easy", "Medium", "Hard"],
            key="quiz_difficulty"
        )

    with col2:

        question_type = st.selectbox(
            "Question Type",
            [
                "Multiple Choice",
                "True / False",
                "Short Answer"
            ],
            key="quiz_question_type"
        )

    number_of_questions = st.slider(
        "Number of Questions",
        min_value=1,
        max_value=20,
        value=5,
        key="quiz_question_count"
    )

    st.divider()

    if st.button(
        "✨ Generate Quiz",
        type="primary",
        use_container_width=True
    ):

        selected_document = next(
            (
                document
                for document in st.session_state.documents
                if document["file_name"] == selected_document_name
            ),
            None
        )

        if selected_document is None:

            st.error("Selected document could not be found.")

        else:

            pages = selected_document.get("pages", [])

            document_text = "\n\n".join(
                page.get("text", "")
                for page in pages
            )

            if not document_text.strip():

                st.error(
                    "No readable text was found in the selected document."
                )

            else:

                try:

                    with st.spinner(
                        "Gemini is preparing your quiz. Please wait..."
                    ):

                        quiz_data = generate_quiz(
                            document_text=document_text,
                            difficulty=difficulty,
                            question_type=question_type,
                            number_of_questions=number_of_questions
                        )

                    questions = quiz_data.get("questions", [])

                    if not questions:

                        st.error(
                            "The AI did not generate any questions. Please try again."
                        )

                    else:

                        st.session_state.generated_quiz = {
                            "questions": questions,
                            "document": selected_document_name,
                            "difficulty": difficulty,
                            "question_type": question_type,
                            "quiz_id": str(uuid.uuid4())
                        }

                        st.session_state.quiz_submitted = False

                        st.success(
                            "Your quiz has been generated successfully!"
                        )

                except Exception as error:

                    st.error(
                        f"Could not generate quiz: {error}"
                    )

    if st.session_state.generated_quiz:

        quiz = st.session_state.generated_quiz

        st.divider()

        st.subheader("📖 Your Quiz")

        st.caption(
            f"Document: {quiz['document']} | "
            f"Difficulty: {quiz['difficulty']} | "
            f"Type: {quiz['question_type']}"
        )

        questions = quiz["questions"]

        st.write(
            f"**Total Questions: {len(questions)}**"
        )

        if not st.session_state.quiz_submitted:

            with st.form(
                key=f"quiz_form_{quiz['quiz_id']}"
            ):

                for index, question in enumerate(questions):

                    st.markdown(
                        f"### Question {index + 1}"
                    )

                    st.write(question["question"])

                    if quiz["question_type"] == "Short Answer":

                        st.text_input(
                            "Your Answer",
                            key=f"quiz_answer_{quiz['quiz_id']}_{index}"
                        )

                    else:

                        options = question.get("options", [])

                        if not options:

                            st.warning(
                                f"No answer options were generated for Question {index + 1}."
                            )

                        else:

                            st.radio(
                                "Choose your answer",
                                options,
                                index=None,
                                key=f"quiz_answer_{quiz['quiz_id']}_{index}"
                            )

                    st.divider()

                submitted = st.form_submit_button(
                    "Submit Quiz",
                    type="primary",
                    use_container_width=True
                )

                if submitted:

                    user_answers = []

                    for index in range(len(questions)):

                        answer_key = (
                            f"quiz_answer_{quiz['quiz_id']}_{index}"
                        )

                        user_answer = st.session_state.get(
                            answer_key,
                            ""
                        )

                        user_answers.append(user_answer)

                    st.session_state.quiz_user_answers = user_answers

                    st.session_state.quiz_submitted = True

                    st.rerun()

        if st.session_state.quiz_submitted:

            user_answers = st.session_state.get(
                "quiz_user_answers",
                []
            )

            correct_count = 0

            for index, question in enumerate(questions):

                user_answer = (
                    user_answers[index]
                    if index < len(user_answers)
                    else ""
                )

                correct_answer = question["correct_answer"]

                if quiz["question_type"] == "Short Answer":

                    is_correct = (
                        str(user_answer).strip().lower()
                        == str(correct_answer).strip().lower()
                    )

                else:

                    is_correct = (
                        user_answer == correct_answer
                    )

                if is_correct:
                    correct_count += 1

            total_questions = len(questions)

            percentage = (
                correct_count / total_questions
            ) * 100 if total_questions else 0

            # ------------------------------------------
            # SAVE QUIZ RESULT TO STUDY HISTORY
            # ------------------------------------------

            if st.session_state.get("saved_quiz_id") != quiz["quiz_id"]:

                try:

                    save_quiz_result(
                        document_name=quiz["document"],
                        difficulty=quiz["difficulty"],
                        question_type=quiz["question_type"],
                        total_questions=total_questions,
                        correct_answers=correct_count
                    )

                    st.session_state.saved_quiz_id = quiz["quiz_id"]

                    st.success(
                        "✅ Your quiz result has been saved to Study History!"
                    )

                except Exception as error:

                    st.warning(
                        f"Could not save quiz history: {error}"
                    )

            st.divider()

            st.subheader("🏆 Quiz Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Correct Answers",
                correct_count
            )

            col2.metric(
                "Total Questions",
                total_questions
            )

            col3.metric(
                "Your Score",
                f"{percentage:.1f}%"
            )

            if percentage == 100:

                st.success(
                    "Excellent! Perfect score. You have mastered this topic!"
                )

            elif percentage >= 70:

                st.success(
                    "Great job! You have a good understanding of this topic."
                )

            elif percentage >= 40:

                st.warning(
                    "Good effort! Review the explanations and try again."
                )

            else:

                st.info(
                    "Keep practicing! Review your study material and try again."
                )

            st.divider()

            st.subheader("📋 Answer Review")

            for index, question in enumerate(questions):

                user_answer = (
                    user_answers[index]
                    if index < len(user_answers)
                    else ""
                )

                correct_answer = question["correct_answer"]

                if quiz["question_type"] == "Short Answer":

                    is_correct = (
                        str(user_answer).strip().lower()
                        == str(correct_answer).strip().lower()
                    )

                else:

                    is_correct = (
                        user_answer == correct_answer
                    )

                st.markdown(
                    f"### Question {index + 1}"
                )

                st.write(question["question"])

                if is_correct:

                    st.success("Correct answer!")

                else:

                    st.error("Incorrect answer.")

                st.write(
                    f"**Your Answer:** {user_answer if user_answer else 'Not answered'}"
                )

                st.write(
                    f"**Correct Answer:** {correct_answer}"
                )

                explanation = question.get(
                    "explanation",
                    "No explanation available."
                )

                st.info(
                    f"**Explanation:** {explanation}"
                )

                st.divider()

            if st.button(
                "🔄 Generate Another Quiz",
                type="primary",
                use_container_width=True
            ):

                st.session_state.generated_quiz = None

                st.session_state.quiz_submitted = False

                if "quiz_user_answers" in st.session_state:
                    del st.session_state.quiz_user_answers

                st.rerun()


# --------------------------------------------------
# FLASHCARD GENERATOR PAGE
# --------------------------------------------------

def show_flashcards():

    st.title("🗂 AI Flashcard Generator")

    st.write(
        "Create interactive flashcards from your uploaded study materials "
        "and practise important concepts."
    )

    st.divider()

    if not st.session_state.documents:

        st.warning(
            "Please upload and process a study document before generating flashcards."
        )

        st.info(
            "Go to Upload Study Materials and upload a PDF or TXT document."
        )

        return

    document_names = [
        document["file_name"]
        for document in st.session_state.documents
    ]

    selected_document_name = st.selectbox(
        "Select Study Document",
        document_names,
        key="flashcard_document_selection"
    )

    col1, col2 = st.columns(2)

    with col1:

        difficulty = st.selectbox(
            "Difficulty Level",
            ["Easy", "Medium", "Hard"],
            index=1,
            key="flashcard_difficulty"
        )

    with col2:

        number_of_cards = st.slider(
            "Number of Flashcards",
            min_value=1,
            max_value=30,
            value=10,
            key="flashcard_count"
        )

    if st.button(
        "✨ Generate Flashcards",
        type="primary",
        use_container_width=True
    ):

        selected_document = next(
            (
                document
                for document in st.session_state.documents
                if document["file_name"] == selected_document_name
            ),
            None
        )

        if selected_document is None:

            st.error("Selected document could not be found.")

        else:

            pages = selected_document.get("pages", [])

            document_text = "\n\n".join(
                page.get("text", "")
                for page in pages
            )

            if not document_text.strip():

                st.error(
                    "No readable text was found in the selected document."
                )

            else:

                try:

                    with st.spinner(
                        "Gemini is creating your flashcards. Please wait..."
                    ):

                        flashcard_data = generate_flashcards(
                            document_text=document_text,
                            number_of_cards=number_of_cards,
                            difficulty=difficulty
                        )

                    cards = flashcard_data.get("flashcards", [])

                    if not cards:

                        st.error(
                            "The AI did not generate any flashcards. Please try again."
                        )

                    else:

                        st.session_state.generated_flashcards = {
                            "cards": cards,
                            "document": selected_document_name,
                            "difficulty": difficulty,
                            "flashcard_id": str(uuid.uuid4())
                        }

                        st.session_state.flashcard_index = 0
                        st.session_state.flashcard_show_answer = False
                        st.session_state.flashcard_studied = []

                        st.success(
                            f"Successfully generated {len(cards)} flashcards!"
                        )

                        st.rerun()

                except Exception as error:

                    st.error(
                        f"Could not generate flashcards: {error}"
                    )

    flashcard_set = st.session_state.generated_flashcards

    if not flashcard_set:

        st.info(
            "Choose a document and settings above, then click Generate Flashcards."
        )

        return

    cards = flashcard_set["cards"]
    total_cards = len(cards)

    st.session_state.flashcard_index = max(
        0,
        min(st.session_state.flashcard_index, total_cards - 1)
    )

    current_index = st.session_state.flashcard_index
    current_card = cards[current_index]
    flashcard_id = flashcard_set["flashcard_id"]

    st.divider()

    st.subheader("📖 Your Flashcards")

    st.caption(
        f"Document: {flashcard_set['document']} | "
        f"Difficulty: {flashcard_set['difficulty']}"
    )

    st.progress(
        (current_index + 1) / total_cards,
        text=f"Card {current_index + 1} of {total_cards}"
    )

    st.markdown(
        f"""
        <div style="
            background-color: #EEF2FF;
            border: 2px solid #C7D2FE;
            border-radius: 16px;
            padding: 28px;
            min-height: 170px;
            color: #1E1B4B;
        ">
            <div style="font-size: 13px; font-weight: 600; margin-bottom: 12px;">
                QUESTION
            </div>
            <div style="font-size: 21px; font-weight: 600;">
                {current_card["question"]}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.flashcard_show_answer:

        st.markdown(
            f"""
            <div style="
                background-color: #ECFDF5;
                border: 2px solid #A7F3D0;
                border-radius: 16px;
                padding: 24px;
                margin-top: 14px;
                color: #064E3B;
            ">
                <div style="font-size: 13px; font-weight: 600; margin-bottom: 10px;">
                    ANSWER
                </div>
                <div style="font-size: 18px; font-weight: 600;">
                    {current_card["answer"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        explanation = current_card.get("explanation", "")

        if explanation:
            st.info(f"**Explanation:** {explanation}")

        if current_index not in st.session_state.flashcard_studied:

            if st.button(
                "✓ Mark as Studied",
                key=f"flashcard_studied_{flashcard_id}_{current_index}"
            ):

                st.session_state.flashcard_studied.append(current_index)

                st.rerun()

        else:

            st.success("This flashcard is marked as studied.")

    else:

        if st.button(
            "👀 Reveal Answer",
            type="primary",
            key=f"flashcard_reveal_{flashcard_id}_{current_index}"
        ):

            st.session_state.flashcard_show_answer = True

            st.rerun()

    st.divider()

    studied_count = len(st.session_state.flashcard_studied)

    st.metric(
        "Cards Studied",
        f"{studied_count} / {total_cards}"
    )

    st.progress(
        studied_count / total_cards,
        text="Study progress"
    )

    previous_col, reset_col, next_col = st.columns([1, 1, 1])

    with previous_col:

        if st.button(
            "⬅ Previous",
            disabled=(current_index == 0),
            use_container_width=True,
            key=f"flashcard_previous_{flashcard_id}_{current_index}"
        ):

            st.session_state.flashcard_index -= 1
            st.session_state.flashcard_show_answer = False

            st.rerun()

    with reset_col:

        if st.button(
            "🔄 Start Over",
            use_container_width=True,
            key=f"flashcard_reset_{flashcard_id}"
        ):

            st.session_state.flashcard_index = 0
            st.session_state.flashcard_show_answer = False
            st.session_state.flashcard_studied = []

            st.rerun()

    with next_col:

        if st.button(
            "Next ➡",
            disabled=(current_index == total_cards - 1),
            use_container_width=True,
            key=f"flashcard_next_{flashcard_id}_{current_index}"
        ):

            st.session_state.flashcard_index += 1
            st.session_state.flashcard_show_answer = False

            st.rerun()

    if studied_count == total_cards:

        st.success(
            "🎉 Great work! You have studied every flashcard."
        )

    if st.button(
        "🗑 Clear Flashcards",
        key=f"flashcard_clear_{flashcard_id}"
    ):

        st.session_state.generated_flashcards = None
        st.session_state.flashcard_index = 0
        st.session_state.flashcard_show_answer = False
        st.session_state.flashcard_studied = []

        st.rerun()


# --------------------------------------------------
# STUDY HISTORY PAGE
# --------------------------------------------------

def show_history():

    st.title("📊 Study History")

    st.write(
        "Review your previous study activities."
    )

    st.info(
        "Study history storage will be implemented in a later phase."
    )


# --------------------------------------------------
# PAGE ROUTING
# --------------------------------------------------

if selected_page == "Home":

    show_home()

elif selected_page == "Upload Study Materials":

    show_upload()

elif selected_page == "AI Chat Assistant":

    show_chat()

elif selected_page == "Document Summarizer":

    show_summarizer()

elif selected_page == "Quiz Generator":

    show_quiz()

elif selected_page == "Flashcard Generator":

    show_flashcards()

elif selected_page == "Study History":

    show_history()