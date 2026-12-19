import sqlite3
from pathlib import Path
from datetime import datetime


# --------------------------------------------------
# DATABASE CONFIGURATION
# --------------------------------------------------

DATABASE_PATH = Path("data/study_history.db")


def get_connection():

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# --------------------------------------------------
# CREATE DATABASE TABLES
# --------------------------------------------------

def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS quiz_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            document_name TEXT NOT NULL,

            difficulty TEXT,

            question_type TEXT,

            total_questions INTEGER,

            correct_answers INTEGER,

            score_percentage REAL,

            created_at TEXT

        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS flashcard_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            document_name TEXT NOT NULL,

            total_cards INTEGER,

            studied_cards INTEGER,

            created_at TEXT

        )
    """)

    connection.commit()

    connection.close()


# --------------------------------------------------
# SAVE QUIZ RESULTS
# --------------------------------------------------

def save_quiz_result(
    document_name,
    difficulty,
    question_type,
    total_questions,
    correct_answers
):

    if total_questions <= 0:
        raise ValueError("Total questions must be greater than zero.")

    score_percentage = (
        correct_answers / total_questions
    ) * 100

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO quiz_history (
            document_name,
            difficulty,
            question_type,
            total_questions,
            correct_answers,
            score_percentage,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        document_name,
        difficulty,
        question_type,
        total_questions,
        correct_answers,
        score_percentage,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()

    connection.close()

    return score_percentage


# --------------------------------------------------
# SAVE FLASHCARD PROGRESS
# --------------------------------------------------

def save_flashcard_progress(
    document_name,
    total_cards,
    studied_cards
):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO flashcard_history (
            document_name,
            total_cards,
            studied_cards,
            created_at
        )
        VALUES (?, ?, ?, ?)
    """, (
        document_name,
        total_cards,
        studied_cards,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()

    connection.close()


# --------------------------------------------------
# GET QUIZ HISTORY
# --------------------------------------------------

def get_quiz_history():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM quiz_history
        ORDER BY id DESC
    """)

    results = cursor.fetchall()

    connection.close()

    return [dict(row) for row in results]


# --------------------------------------------------
# GET FLASHCARD HISTORY
# --------------------------------------------------

def get_flashcard_history():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM flashcard_history
        ORDER BY id DESC
    """)

    results = cursor.fetchall()

    connection.close()

    return [dict(row) for row in results]


# --------------------------------------------------
# GET STUDY STATISTICS
# --------------------------------------------------

def get_study_statistics():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            COUNT(*) AS total_quizzes,
            AVG(score_percentage) AS average_score,
            SUM(correct_answers) AS total_correct_answers,
            SUM(total_questions) AS total_questions
        FROM quiz_history
    """)

    quiz_stats = dict(cursor.fetchone())

    cursor.execute("""
        SELECT
            COUNT(*) AS total_flashcard_sessions,
            SUM(total_cards) AS total_cards,
            SUM(studied_cards) AS total_studied_cards
        FROM flashcard_history
    """)

    flashcard_stats = dict(cursor.fetchone())

    connection.close()

    return {
        "total_quizzes": quiz_stats["total_quizzes"] or 0,
        "average_score": quiz_stats["average_score"] or 0,
        "total_correct_answers": quiz_stats["total_correct_answers"] or 0,
        "total_questions": quiz_stats["total_questions"] or 0,
        "total_flashcard_sessions": flashcard_stats["total_flashcard_sessions"] or 0,
        "total_cards": flashcard_stats["total_cards"] or 0,
        "total_studied_cards": flashcard_stats["total_studied_cards"] or 0
    }


# --------------------------------------------------
# DELETE STUDY HISTORY
# --------------------------------------------------

def clear_study_history():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("DELETE FROM quiz_history")

    cursor.execute("DELETE FROM flashcard_history")

    connection.commit()

    connection.close()


# --------------------------------------------------
# INITIALIZE DATABASE
# --------------------------------------------------

initialize_database()