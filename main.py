from datetime import datetime, timedelta, timezone
import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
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

app = FastAPI(title="MindForge API", version="0.1.0")
password_hash = PasswordHash.recommended()
bearer_scheme = HTTPBearer(auto_error=False)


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
                INSERT INTO notes (user_id, title, subject, content)
                VALUES (%s, %s, %s, %s)
                RETURNING id, user_id, title, subject, content, created_at
                """,
                (current_user["id"], note.title, note.subject, note.content),
            )
            created_note = cur.fetchone()
        conn.commit()
    return created_note


@app.get("/notes")
def list_notes(current_user=Depends(get_current_user)):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, user_id, title, subject, content, created_at
                FROM notes
                WHERE user_id = %s
                ORDER BY created_at DESC
                """,
                (current_user["id"],),      
            )
            rows = cur.fetchall()
    return {"notes": rows}
