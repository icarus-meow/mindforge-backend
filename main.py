from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
import time
from typing import List, Optional, Union
import urllib.error
import urllib.request

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from jwt.exceptions import PyJWTError
from psycopg import errors as pg_errors
from pydantic import BaseModel, EmailStr, Field
from pwdlib import PasswordHash

from db import get_connection

load_dotenv()

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-only-change-me")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

app = FastAPI(title="MindForge API", version="0.2.0")
password_hash = PasswordHash.recommended()
bearer_scheme = HTTPBearer(auto_error=False)

user_ai_requests = defaultdict(list)


def ensure_db_schema():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS notes (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    title VARCHAR(255) NOT NULL,
                    subject VARCHAR(120),
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                    is_deleted BOOLEAN DEFAULT FALSE
                );
            """)
            cur.execute("ALTER TABLE notes ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP;")
            cur.execute("ALTER TABLE notes ADD COLUMN IF NOT EXISTS is_deleted BOOLEAN DEFAULT FALSE;")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    subject VARCHAR(120) NOT NULL,
                    topic VARCHAR(180) NOT NULL,
                    score NUMERIC(5,2) NOT NULL,
                    total_questions INTEGER NOT NULL,
                    attempted_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS topic_mastery (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    subject VARCHAR(120) NOT NULL,
                    topic VARCHAR(180) NOT NULL,
                    mastery_score NUMERIC(5,4) NOT NULL DEFAULT 0.5,
                    attempts_count INTEGER NOT NULL DEFAULT 1,
                    updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT uq_user_subject_topic UNIQUE (user_id, subject, topic)
                );
            """)
            conn.commit()


@app.on_event("startup")
def startup_event():
    ensure_db_schema()


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class NoteCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    subject: Optional[str] = Field(default=None, max_length=120)
    content: str = Field(min_length=1)


class NoteUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255)
    subject: Optional[str] = Field(default=None, max_length=120)
    content: Optional[str] = Field(default=None)


class QuizAttemptItem(BaseModel):
    subject: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=180)
    score: float = Field(ge=0.0)
    total_questions: int = Field(ge=1)


class QuizAttemptRequest(BaseModel):
    attempts: List[QuizAttemptItem]


class GenerateQuizRequest(BaseModel):
    content: str = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=120)
    num_questions: int = Field(default=5, ge=1, le=10)


class QuestionDto(BaseModel):
    question: str
    options: List[str]
    correct_index: int
    explanation: str
    topic: str


class GenerateQuizResponse(BaseModel):
    questions: List[QuestionDto]


def create_access_token(user_id: int, email: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": str(user_id),
        "email": email,
        "exp": expire,
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization token.",
        )

    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
        )
        user_id_raw = payload.get("sub")
        if user_id_raw is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token payload.",
            )
        user_id = int(user_id_raw)
    except (PyJWTError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials.",
        )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, display_name FROM users WHERE id = %s",
                (user_id,),
            )
            user = cur.fetchone()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists.",
        )
    return user


def _extract_clean_gemini_error(raw_err: str) -> str:
    try:
        parsed = json.loads(raw_err)
        if isinstance(parsed, dict):
            err_obj = parsed.get("error")
            if isinstance(err_obj, dict) and err_obj.get("message"):
                msg = str(err_obj["message"]).strip()
                return " ".join(msg.split())[:200]
    except Exception:
        pass

    cleaned = " ".join(raw_err.replace("\\n", " ").split()).strip()
    if not cleaned:
        return "AI service is temporarily busy. Please try again in a few seconds."
    return cleaned[:200]


@app.get("/health")
def health_check():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 AS ok, current_database() AS db_name")
            row = cur.fetchone()
    return {"status": "ok", "database": row}


@app.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(data: RegisterRequest):
    normalized_email = data.email.strip().lower()
    normalized_display_name = data.display_name.strip()
    if not normalized_display_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="display_name cannot be blank.",
        )

    hashed_pw = password_hash.hash(data.password)

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO users (email, password_hash, display_name)
                    VALUES (%s, %s, %s)
                    RETURNING id, email
                    """,
                    (normalized_email, hashed_pw, normalized_display_name),
                )
                created = cur.fetchone()
            conn.commit()
    except pg_errors.UniqueViolation:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with that email already exists.",
        )

    token = create_access_token(user_id=created["id"], email=created["email"])
    return TokenResponse(access_token=token)


@app.post("/auth/login", response_model=TokenResponse)
def login(data: LoginRequest):
    normalized_email = data.email.strip().lower()

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, password_hash FROM users WHERE email = %s",
                (normalized_email,),
            )
            user = cur.fetchone()

    if user is None or not password_hash.verify(data.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token = create_access_token(user_id=user["id"], email=user["email"])
    return TokenResponse(access_token=token)


@app.get("/me")
def read_current_user(current_user=Depends(get_current_user)):
    return current_user


@app.post("/notes", status_code=status.HTTP_201_CREATED)
def create_note(note: NoteCreateRequest, current_user=Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO notes (user_id, title, subject, content, created_at, updated_at, is_deleted)
                VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, FALSE)
                RETURNING id, user_id, title, subject, content, created_at, updated_at, is_deleted
                """,
                (current_user["id"], note.title, note.subject, note.content),
            )
            created_note = cur.fetchone()
        conn.commit()
    return created_note


@app.put("/notes/{note_id}")
def update_note(note_id: int, note: NoteUpdateRequest, current_user=Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, title, subject, content FROM notes WHERE id = %s AND user_id = %s AND is_deleted = FALSE",
                (note_id, current_user["id"]),
            )
            existing = cur.fetchone()
            if not existing:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found.")

            new_title = note.title if note.title is not None else existing["title"]
            new_subject = note.subject if note.subject is not None else existing["subject"]
            new_content = note.content if note.content is not None else existing["content"]

            cur.execute(
                """
                UPDATE notes
                SET title = %s, subject = %s, content = %s, updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND user_id = %s
                RETURNING id, user_id, title, subject, content, created_at, updated_at, is_deleted
                """,
                (new_title, new_subject, new_content, note_id, current_user["id"]),
            )
            updated = cur.fetchone()
        conn.commit()
    return updated


@app.delete("/notes/{note_id}")
def delete_note(note_id: int, current_user=Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM notes WHERE id = %s AND user_id = %s",
                (note_id, current_user["id"]),
            )
            existing = cur.fetchone()
            if not existing:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found.")

            cur.execute(
                """
                UPDATE notes
                SET is_deleted = TRUE, updated_at = CURRENT_TIMESTAMP
                WHERE id = %s AND user_id = %s
                RETURNING id, user_id, is_deleted, updated_at
                """,
                (note_id, current_user["id"]),
            )
            deleted = cur.fetchone()
        conn.commit()
    return {"message": "Note soft-deleted successfully", "note": deleted}


@app.get("/notes")
def list_notes(since: Optional[str] = Query(default=None), current_user=Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            if since:
                try:
                    since_dt = datetime.fromisoformat(since.replace("Z", "+00:00"))
                except ValueError:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail="Invalid ISO-8601 format for 'since' parameter.",
                    )
                cur.execute(
                    """
                    SELECT id, user_id, title, subject, content, created_at, updated_at, is_deleted
                    FROM notes
                    WHERE user_id = %s AND updated_at >= %s
                    ORDER BY updated_at DESC
                    """,
                    (current_user["id"], since_dt),
                )
            else:
                cur.execute(
                    """
                    SELECT id, user_id, title, subject, content, created_at, updated_at, is_deleted
                    FROM notes
                    WHERE user_id = %s AND is_deleted = FALSE
                    ORDER BY created_at DESC
                    """,
                    (current_user["id"],),
                )
            rows = cur.fetchall()
    return {"notes": rows}


@app.post("/quiz-attempts", status_code=status.HTTP_201_CREATED)
def record_quiz_attempts(payload: Union[QuizAttemptItem, QuizAttemptRequest], current_user=Depends(get_current_user)):
    if isinstance(payload, QuizAttemptItem):
        attempts = [payload]
    else:
        attempts = payload.attempts

    saved_count = 0
    with get_connection() as conn:
        with conn.cursor() as cur:
            for att in attempts:
                cur.execute(
                    """
                    INSERT INTO quiz_attempts (user_id, subject, topic, score, total_questions, attempted_at)
                    VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                    """,
                    (current_user["id"], att.subject, att.topic, att.score, att.total_questions),
                )
                saved_count += 1

                # Update topic_mastery
                attempt_ratio = att.score / att.total_questions if att.total_questions > 0 else 0.0
                cur.execute(
                    """
                    SELECT mastery_score, attempts_count FROM topic_mastery
                    WHERE user_id = %s AND subject = %s AND topic = %s
                    """,
                    (current_user["id"], att.subject, att.topic),
                )
                existing_mastery = cur.fetchone()
                if existing_mastery:
                    old_score = float(existing_mastery["mastery_score"])
                    old_count = int(existing_mastery["attempts_count"])
                    new_count = old_count + 1
                    new_score = ((old_score * old_count) + attempt_ratio) / new_count
                    cur.execute(
                        """
                        UPDATE topic_mastery
                        SET mastery_score = %s, attempts_count = %s, updated_at = CURRENT_TIMESTAMP
                        WHERE user_id = %s AND subject = %s AND topic = %s
                        """,
                        (new_score, new_count, current_user["id"], att.subject, att.topic),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO topic_mastery (user_id, subject, topic, mastery_score, attempts_count, updated_at)
                        VALUES (%s, %s, %s, %s, 1, CURRENT_TIMESTAMP)
                        """,
                        (current_user["id"], att.subject, att.topic, attempt_ratio),
                    )
        conn.commit()
    return {"message": f"Recorded {saved_count} quiz attempt(s) successfully."}


@app.get("/quiz-attempts")
def list_quiz_attempts(current_user=Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, user_id, subject, topic, score, total_questions, attempted_at
                FROM quiz_attempts
                WHERE user_id = %s
                ORDER BY attempted_at DESC
                """,
                (current_user["id"],),
            )
            rows = cur.fetchall()
    return {"quiz_attempts": rows}


@app.get("/mastery")
def get_topic_mastery(current_user=Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, user_id, subject, topic, mastery_score, attempts_count, updated_at
                FROM topic_mastery
                WHERE user_id = %s
                ORDER BY mastery_score ASC
                """,
                (current_user["id"],),
            )
            rows = cur.fetchall()
    return {"topic_mastery": rows}


@app.post("/ai/generate-quiz", response_model=GenerateQuizResponse)
def generate_ai_quiz(data: GenerateQuizRequest, current_user=Depends(get_current_user)):
    if not GEMINI_API_KEY or GEMINI_API_KEY.strip() == "":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini API key not configured on server (GEMINI_API_KEY is missing).",
        )

    # Enforce rate limit: max 5 successful AI quiz generations per minute per user
    user_id = current_user["id"]
    now = time.time()
    recent = [t for t in user_ai_requests[user_id] if now - t < 60]
    user_ai_requests[user_id] = recent
    if len(recent) >= 5:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Maximum 5 AI quiz generations per minute.",
        )

    prompt = f"""
You are an expert academic tutor and quiz generator.
Subject: {data.subject}
Number of questions: {data.num_questions}
Study Content:
{data.content}

Task:
Generate {data.num_questions} multiple-choice questions based on the study content.
Focus on core concepts, comparisons, rules/applications, and practical scenarios—avoid shallow word-blank trivia.
Return ONLY valid JSON matching this structure:
{{
  "questions": [
    {{
      "question": "Question text?",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_index": 0,
      "explanation": "Concise explanation why the option is correct.",
      "topic": "Topic Name"
    }}
  ]
}}
"""

    api_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-3.5-flash-lite:generateContent?key={GEMINI_API_KEY.strip()}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json"
        },
    }

    req_data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=req_data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    retry_delays = [1.5, 3.0]
    busy_message = "AI service is temporarily busy. Please try again in a few seconds."

    for attempt in range(len(retry_delays) + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp_body = resp.read().decode("utf-8")
                parsed_resp = json.loads(resp_body)
                candidates = parsed_resp.get("candidates", [])
                if not candidates:
                    raise HTTPException(status_code=502, detail="No response candidates returned from Gemini API.")
                content_parts = candidates[0].get("content", {}).get("parts", [])
                if not content_parts:
                    raise HTTPException(status_code=502, detail="Empty response parts from Gemini API.")
                raw_text = "".join(str(p.get("text", "")) for p in content_parts if "text" in p).strip()
                clean_json_str = (
                    raw_text.removeprefix("```json")
                    .removeprefix("```")
                    .removesuffix("```")
                    .strip()
                )
                quiz_data = json.loads(clean_json_str)
                questions_list = quiz_data.get("questions", [])
                validated_questions = []
                for q in questions_list:
                    opts = q.get("options", ["A", "B", "C", "D"])
                    if not isinstance(opts, list) or len(opts) < 2:
                        opts = ["Option A", "Option B", "Option C", "Option D"]
                    idx = int(q.get("correct_index", 0))
                    if idx < 0 or idx >= len(opts):
                        idx = 0
                    validated_questions.append(
                        QuestionDto(
                            question=str(q.get("question", "Question")),
                            options=[str(o) for o in opts[:4]],
                            correct_index=idx,
                            explanation=str(q.get("explanation", "")),
                            topic=str(q.get("topic") or data.subject),
                        )
                    )
                recent.append(time.time())
                user_ai_requests[user_id] = recent
                return GenerateQuizResponse(questions=validated_questions)

        except HTTPException:
            raise
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8") if e.fp else str(e)
            if e.code in (429, 503) and attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                continue
            if e.code in (429, 503):
                raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=busy_message)
            clean_detail = _extract_clean_gemini_error(err_msg)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"{busy_message} ({clean_detail})",
            )
        except TimeoutError:
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                continue
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=busy_message)
        except Exception as e:
            clean_err = _extract_clean_gemini_error(str(e))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"AI quiz generation failed: {clean_err}",
            )
