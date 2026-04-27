import sqlite3
from pathlib import Path
from auth import hash_password

DB_PATH = Path("interview_analyzer.db")


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS interview_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            language TEXT NOT NULL,
            question_count INTEGER NOT NULL,
            overall_score REAL NOT NULL,
            confidence_score REAL NOT NULL,
            communication_score REAL NOT NULL,
            technical_score REAL NOT NULL,
            eye_contact_score REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    conn.commit()
    conn.close()


def create_user(name: str, email: str, password: str):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
            (name, email, hash_password(password)),
        )
        conn.commit()
        return True, "Account created successfully"
    except sqlite3.IntegrityError:
        return False, "Email already exists"
    finally:
        conn.close()


def login_user(email: str, password: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT name, email FROM users WHERE email=? AND password=?",
        (email, hash_password(password)),
    )
    row = cur.fetchone()
    conn.close()
    if row:
        return True, {"name": row[0], "email": row[1]}
    return False, None


def save_interview_result(user_email, language, question_count, overall_score,
                          confidence_score, communication_score,
                          technical_score, eye_contact_score):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO interview_history
        (user_email, language, question_count, overall_score, confidence_score,
         communication_score, technical_score, eye_contact_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        ,
        (
            user_email,
            language,
            question_count,
            overall_score,
            confidence_score,
            communication_score,
            technical_score,
            eye_contact_score,
        ),
    )
    conn.commit()
    conn.close()


def get_user_history(user_email: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT language, question_count, overall_score, confidence_score,
               communication_score, technical_score, eye_contact_score, created_at
        FROM interview_history
        WHERE user_email=?
        ORDER BY created_at DESC
        """
        ,
        (user_email,),
    )
    rows = cur.fetchall()
    conn.close()
    return rows
