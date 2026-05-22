"""Streamlit multi-user, multi-session RAG chatbot backed by Supabase."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
def _find_repo_root() -> Path:
    """Find the project root without assuming a fixed deploy directory depth."""
    app_dir = Path(__file__).resolve().parent
    for candidate in (app_dir, *app_dir.parents):
        if any((candidate / marker).exists() for marker in (".env", ".git", "logo.png")):
            return candidate
    return app_dir


REPO_ROOT = _find_repo_root()
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
LOG_DIR = Path(os.getenv("APP_LOG_DIR", tempfile.gettempdir())) / "multiusers_logs"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBED_BATCH_SIZE = 10
RETRIEVER_K = 10
PASSWORD_ITERATIONS = 260_000


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def _setup_logging() -> logging.Logger:
    """Configure quiet warning/error logging."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError as exc:
        root.warning("File logging disabled; log directory is not writable: %s", exc)

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "supabase"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multi_user_rag")


logger = _setup_logging()


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 RAG 챗봇입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def remove_separators(text: str) -> str:
    """Remove markdown strikethrough, horizontal rules, and extra blank lines."""
    out = re.sub(r"~~([^~]*)~~", r"\1", text or "")
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _new_session_id() -> str:
    """Return a new UUID string for application-managed session ids."""
    return str(uuid.uuid4())


def _secret_value(name: str) -> str:
    """Return a value from Streamlit secrets when available."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # noqa: BLE001
        value = ""
    return str(value or "").strip()


def _config_value(name: str) -> str:
    """Load Streamlit Cloud secrets first, then .env/os environment values."""
    return _secret_value(name) or os.getenv(name, "").strip()


def _missing_config_names() -> list[str]:
    """Return required settings that are not configured."""
    return [
        name
        for name in ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY")
        if not _config_value(name)
    ]


@st.cache_resource(show_spinner=False)
def _get_supabase_client(url: str, anon_key: str) -> Client:
    """Create and cache a Supabase client."""
    return create_client(url, anon_key)


def get_supabase_client() -> Client | None:
    """Return a Supabase client, or None when credentials are missing."""
    url = _config_value("SUPABASE_URL")
    anon_key = _config_value("SUPABASE_ANON_KEY")
    if not url or not anon_key:
        return None
    return _get_supabase_client(url, anon_key)


def get_llm(temperature: float = 0.7) -> ChatOpenAI | None:
    """Return the required GPT-4o-mini chat model, or None when key is missing."""
    api_key = _config_value("OPENAI_API_KEY")
    if not api_key:
        return None
    return ChatOpenAI(model=MODEL_NAME, temperature=temperature, api_key=api_key)


def get_embeddings() -> OpenAIEmbeddings | None:
    """Return OpenAI embeddings, or None when key is missing."""
    api_key = _config_value("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)


def _execute_data(result: Any) -> list[dict[str, Any]]:
    """Extract data from a supabase-py response."""
    data = getattr(result, "data", None)
    if data is None and isinstance(result, dict):
        data = result.get("data")
    return list(data or [])


def _current_user_id() -> str | None:
    """Return the logged-in app user id."""
    user = st.session_state.get("auth_user") or {}
    user_id = user.get("id")
    return str(user_id) if user_id else None


def _init_session_state() -> None:
    """Initialize Streamlit state keys."""
    defaults: dict[str, Any] = {
        "auth_user": None,
        "chat_history": [],
        "conversation_memory": [],
        "processed_names": [],
        "current_session_id": _new_session_id(),
        "selected_session_id": None,
        "session_title": "새 세션",
        "show_vectordb": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_chat_state() -> None:
    """Reset chat/session screen state without logging out."""
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_names = []
    st.session_state.current_session_id = _new_session_id()
    st.session_state.selected_session_id = None
    st.session_state.session_title = "새 세션"
    st.session_state.show_vectordb = False


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    """Format recent chat turns for the RAG prompt."""
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for msg in tail:
        role = "사용자" if msg.get("role") == "user" else "어시스턴트"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Password hashing & app-level users
# ---------------------------------------------------------------------------
def _hash_password(password: str, *, salt: str | None = None) -> str:
    """Return a PBKDF2-SHA256 password hash string."""
    salt_value = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_value.encode("utf-8"),
        PASSWORD_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt_value}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against the stored PBKDF2 hash."""
    try:
        algorithm, iterations_text, salt, expected = stored_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iterations_text),
        ).hex()
        return hmac.compare_digest(digest, expected)
    except Exception:  # noqa: BLE001
        return False


def _normalize_login_id(login_id: str) -> str:
    """Normalize and validate login id input."""
    return login_id.strip().lower()


def fetch_user_by_login_id(client: Client, login_id: str) -> dict[str, Any] | None:
    """Fetch one app-managed user row by login id."""
    result = (
        client.table("user")
        .select("id,login_id,password_hash,created_at")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    rows = _execute_data(result)
    return rows[0] if rows else None


def create_user(client: Client, login_id: str, password: str) -> dict[str, Any]:
    """Create an app-managed user without Supabase Auth."""
    payload = {
        "login_id": login_id,
        "password_hash": _hash_password(password),
    }
    result = client.table("user").insert(payload).execute()
    rows = _execute_data(result)
    if not rows:
        raise RuntimeError("회원가입 결과를 확인하지 못했습니다.")
    return rows[0]


def authenticate_user(client: Client, login_id: str, password: str) -> dict[str, Any] | None:
    """Authenticate a user from the app-managed user table."""
    row = fetch_user_by_login_id(client, login_id)
    if not row:
        return None
    if not _verify_password(password, str(row.get("password_hash") or "")):
        return None
    return {"id": str(row["id"]), "login_id": str(row["login_id"])}


def _login_user(user: dict[str, Any]) -> None:
    """Persist authenticated user in Streamlit session state."""
    st.session_state.auth_user = {"id": str(user["id"]), "login_id": str(user["login_id"])}
    _reset_chat_state()


def _logout_user() -> None:
    """Clear authentication and screen state."""
    st.session_state.auth_user = None
    _reset_chat_state()


# ---------------------------------------------------------------------------
# Supabase session/message storage
# ---------------------------------------------------------------------------
def fetch_sessions(client: Client, user_id: str) -> list[dict[str, Any]]:
    """Load saved sessions for one user."""
    result = (
        client.table("chat_sessions")
        .select("id,title,file_names,created_at,updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return _execute_data(result)


def _session_payload(session_id: str, user_id: str, title: str) -> dict[str, Any]:
    """Build a chat_sessions row payload for the current UI state."""
    return {
        "id": session_id,
        "user_id": user_id,
        "title": title or "새 세션",
        "file_names": st.session_state.processed_names,
    }


def _message_rows(session_id: str, user_id: str) -> list[dict[str, Any]]:
    """Build chat_messages rows from the current chat history."""
    rows: list[dict[str, Any]] = []
    for index, msg in enumerate(st.session_state.chat_history):
        rows.append(
            {
                "session_id": session_id,
                "user_id": user_id,
                "role": msg.get("role", "assistant"),
                "content": msg.get("content", ""),
                "message_index": index,
            }
        )
    return rows


def save_current_messages(client: Client, session_id: str, user_id: str) -> None:
    """Replace persisted messages for the current user/session."""
    (
        client.table("chat_messages")
        .delete()
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    rows = _message_rows(session_id, user_id)
    if rows:
        client.table("chat_messages").insert(rows).execute()


def upsert_current_session(client: Client, *, title: str | None = None) -> None:
    """Auto-save the current user-scoped session state."""
    user_id = _current_user_id()
    if not user_id:
        return
    session_id = st.session_state.current_session_id
    next_title = title or st.session_state.session_title or "새 세션"
    client.table("chat_sessions").upsert(
        _session_payload(session_id, user_id, next_title),
        on_conflict="id",
    ).execute()
    save_current_messages(client, session_id, user_id)
    st.session_state.session_title = next_title


def insert_session_snapshot(client: Client) -> str:
    """Insert a new saved session snapshot and copy current vectors to it."""
    user_id = _current_user_id()
    if not user_id:
        raise RuntimeError("로그인이 필요합니다.")

    old_id = st.session_state.current_session_id
    new_id = _new_session_id()
    title = generate_session_title()

    client.table("chat_sessions").insert(_session_payload(new_id, user_id, title)).execute()
    copied_docs = _copy_vector_documents(
        client,
        user_id=user_id,
        source_session_id=old_id,
        target_session_id=new_id,
    )

    st.session_state.current_session_id = new_id
    st.session_state.selected_session_id = new_id
    st.session_state.session_title = title
    save_current_messages(client, new_id, user_id)
    if copied_docs:
        st.toast(f"벡터 문서 {copied_docs}개를 함께 저장했습니다.")
    return new_id


def load_session(client: Client, session_id: str) -> None:
    """Load one saved user-scoped session into the screen."""
    user_id = _current_user_id()
    if not user_id:
        return

    session_result = (
        client.table("chat_sessions")
        .select("id,title,file_names")
        .eq("user_id", user_id)
        .eq("id", session_id)
        .limit(1)
        .execute()
    )
    session_rows = _execute_data(session_result)
    if not session_rows:
        st.warning("선택한 세션을 찾을 수 없습니다.")
        return

    message_result = (
        client.table("chat_messages")
        .select("role,content,message_index,created_at")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("message_index")
        .order("created_at")
        .execute()
    )
    messages = [
        {"role": row.get("role", "assistant"), "content": row.get("content", "")}
        for row in _execute_data(message_result)
    ]

    row = session_rows[0]
    st.session_state.current_session_id = str(row["id"])
    st.session_state.selected_session_id = str(row["id"])
    st.session_state.session_title = row.get("title") or "새 세션"
    st.session_state.chat_history = messages
    st.session_state.conversation_memory = messages.copy()
    st.session_state.processed_names = list(row.get("file_names") or [])


def delete_session(client: Client, session_id: str) -> None:
    """Delete a selected session and its dependent rows for the logged-in user."""
    user_id = _current_user_id()
    if not user_id:
        return

    (
        client.table("chat_sessions")
        .delete()
        .eq("user_id", user_id)
        .eq("id", session_id)
        .execute()
    )
    _reset_chat_state()


def generate_session_title() -> str:
    """Generate a short Korean title from the first user/assistant turn."""
    messages = st.session_state.chat_history
    first_user = next((m["content"] for m in messages if m.get("role") == "user"), "")
    first_assistant = next(
        (m["content"] for m in messages if m.get("role") == "assistant"),
        "",
    )
    if not first_user:
        return st.session_state.session_title or "새 세션"

    llm = get_llm(temperature=0.2)
    if llm is None:
        return remove_separators(first_user)[:30] or "새 세션"

    prompt = (
        "첫 번째 질문과 답변을 요약해서 한국어 세션 제목을 20자 이내로 만드세요. "
        "따옴표, 번호, 설명 없이 제목만 출력하세요.\n\n"
        f"[질문]\n{first_user}\n\n[답변]\n{first_assistant[:1500]}"
    )
    try:
        output = llm.invoke([HumanMessage(content=prompt)])
        title = remove_separators(str(getattr(output, "content", output))).strip()
        title = re.sub(r"^[\"'`]+|[\"'`]+$", "", title).strip()
        return title[:40] or remove_separators(first_user)[:30] or "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Session title generation failed: %s", exc)
        return remove_separators(first_user)[:30] or "새 세션"


# ---------------------------------------------------------------------------
# PDF processing & vector storage
# ---------------------------------------------------------------------------
def _load_pdf_documents(uploaded_files: list[Any]) -> list[Any]:
    """Load uploaded PDFs into LangChain documents with file_name metadata."""
    all_docs: list[Any] = []
    for uploaded_file in uploaded_files:
        suffix = Path(uploaded_file.name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata = dict(doc.metadata or {})
                doc.metadata["file_name"] = uploaded_file.name
            all_docs.extend(docs)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return all_docs


def _existing_file_names(client: Client, session_id: str, user_id: str) -> set[str]:
    """Return file names already embedded for one user/session."""
    result = (
        client.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    return {str(row["file_name"]) for row in _execute_data(result) if row.get("file_name")}


def process_pdf_uploads(client: Client, uploaded_files: list[Any]) -> int:
    """Split, embed, and directly insert PDF chunks into Supabase pgvector."""
    user_id = _current_user_id()
    if not user_id:
        st.warning("로그인이 필요합니다.")
        return 0

    embeddings = get_embeddings()
    if embeddings is None:
        st.warning("OPENAI_API_KEY가 없습니다. Streamlit secrets 또는 `.env`를 확인해 주세요.")
        return 0

    upsert_current_session(client)
    session_id = st.session_state.current_session_id
    already_embedded = _existing_file_names(client, session_id, user_id)
    target_files = [f for f in uploaded_files if f.name not in already_embedded]
    skipped_names = [f.name for f in uploaded_files if f.name in already_embedded]

    if not target_files:
        st.info("선택한 파일은 이미 현재 세션의 벡터DB에 저장되어 있습니다.")
        return 0

    raw_docs = _load_pdf_documents(target_files)
    if not raw_docs:
        st.warning("PDF에서 텍스트를 추출하지 못했습니다.")
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    splits = splitter.split_documents(raw_docs)
    if not splits:
        st.warning("저장할 텍스트 청크가 없습니다.")
        return 0

    inserted = 0
    for start in range(0, len(splits), EMBED_BATCH_SIZE):
        batch = splits[start : start + EMBED_BATCH_SIZE]
        texts = [doc.page_content for doc in batch]
        vectors = embeddings.embed_documents(texts)
        rows = []
        for doc, vector in zip(batch, vectors, strict=False):
            metadata = dict(doc.metadata or {})
            file_name = str(metadata.get("file_name") or "unknown.pdf")
            metadata["user_id"] = user_id
            metadata["session_id"] = session_id
            rows.append(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "file_name": file_name,
                    "content": doc.page_content,
                    "metadata": metadata,
                    "embedding": vector,
                }
            )
        client.table("vector_documents").insert(rows).execute()
        inserted += len(rows)

    names = list(dict.fromkeys(st.session_state.processed_names + [f.name for f in target_files]))
    if skipped_names:
        names = list(dict.fromkeys(names + skipped_names))
    st.session_state.processed_names = names
    upsert_current_session(client)
    return inserted


def _copy_vector_documents(
    client: Client,
    *,
    user_id: str,
    source_session_id: str,
    target_session_id: str,
) -> int:
    """Copy vector rows from one user/session id to another for manual snapshots."""
    if source_session_id == target_session_id:
        return 0
    result = (
        client.table("vector_documents")
        .select("file_name,content,metadata,embedding")
        .eq("user_id", user_id)
        .eq("session_id", source_session_id)
        .execute()
    )
    docs = _execute_data(result)
    if not docs:
        return 0

    copied = 0
    for start in range(0, len(docs), EMBED_BATCH_SIZE):
        rows = []
        for doc in docs[start : start + EMBED_BATCH_SIZE]:
            metadata = dict(doc.get("metadata") or {})
            metadata["user_id"] = user_id
            metadata["session_id"] = target_session_id
            rows.append(
                {
                    "user_id": user_id,
                    "session_id": target_session_id,
                    "file_name": doc.get("file_name") or "unknown.pdf",
                    "content": doc.get("content") or "",
                    "metadata": metadata,
                    "embedding": doc.get("embedding"),
                }
            )
        client.table("vector_documents").insert(rows).execute()
        copied += len(rows)
    return copied


def fetch_vector_file_summary(client: Client) -> list[dict[str, Any]]:
    """Return vector DB file names and chunk counts for the current user/session."""
    user_id = _current_user_id()
    if not user_id:
        return []
    session_id = st.session_state.current_session_id
    result = (
        client.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    counts: dict[str, int] = {}
    for row in _execute_data(result):
        name = str(row.get("file_name") or "unknown.pdf")
        counts[name] = counts.get(name, 0) + 1
    return [{"file_name": name, "chunks": count} for name, count in sorted(counts.items())]


def retrieve_documents(client: Client, question: str) -> list[dict[str, Any]]:
    """Retrieve user/session-scoped vector documents with the Supabase RPC function."""
    user_id = _current_user_id()
    embeddings = get_embeddings()
    if not user_id or embeddings is None:
        return []

    query_embedding = embeddings.embed_query(question)
    session_id = st.session_state.current_session_id
    try:
        result = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": RETRIEVER_K,
                "filter_user_id": user_id,
                "filter_session_id": session_id,
            },
        ).execute()
        return _execute_data(result)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Vector RPC retrieval failed: %s", exc)
        result = (
            client.table("vector_documents")
            .select("id,user_id,session_id,file_name,content,metadata")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .limit(RETRIEVER_K)
            .execute()
        )
        return _execute_data(result)


# ---------------------------------------------------------------------------
# LLM answer helpers
# ---------------------------------------------------------------------------
def _build_rag_messages(question: str, docs: list[dict[str, Any]]) -> list[Any]:
    """Build messages for the streaming RAG answer."""
    memory_text = _format_memory_block(st.session_state.conversation_memory[:-1])
    context = "\n\n".join(
        f"[파일: {doc.get('file_name', 'unknown')}]\n{doc.get('content', '')}"
        for doc in docs
        if doc.get("content")
    )
    system = f"""{ANSWER_STYLE_SYSTEM}

[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context or "(현재 사용자/세션의 벡터DB에서 검색된 문서가 없습니다.)"}
"""
    return [SystemMessage(content=system), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI | None, user_q: str, answer: str) -> str:
    """Create exactly three suggested follow-up questions."""
    if llm is None:
        return ""
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{answer[:8000]}"
    )
    try:
        output = llm.invoke([HumanMessage(content=prompt)])
        raw = remove_separators(str(getattr(output, "content", output)))
        if not raw:
            return ""
        return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""


def stream_rag_answer(client: Client, question: str, placeholder: Any) -> str:
    """Stream a RAG answer into a Streamlit placeholder."""
    llm = get_llm()
    if llm is None:
        answer = "# 안내\n\nOPENAI_API_KEY가 없습니다. Streamlit secrets 또는 `.env`를 확인해 주세요."
        placeholder.markdown(answer)
        return answer

    docs = retrieve_documents(client, question)
    messages = _build_rag_messages(question, docs)

    acc = ""
    for chunk in llm.stream(messages):
        piece = getattr(chunk, "content", "") or ""
        if piece:
            acc += piece
            placeholder.markdown(remove_separators(acc) + "▌")

    full_answer = remove_separators(acc) or "# 안내\n\n응답이 비어 있습니다."
    placeholder.markdown(full_answer)

    followup = _generate_followup_section(llm, question, full_answer)
    if followup:
        full_answer += followup
        placeholder.markdown(remove_separators(full_answer))
    return full_answer


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def _render_css() -> None:
    """Render CSS compatible with the reference UI."""
    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
[data-testid="stChatMessage"] {
  border-radius: 14px;
  padding: 0.5rem;
}
</style>
""",
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    """Render the reference-style app header."""
    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">기획예산처 RAG</span>
  <span style="color:#ff8c00;">챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()


def _format_session_label(row: dict[str, Any]) -> str:
    """Return a concise selectbox label."""
    title = row.get("title") or "새 세션"
    updated_at = str(row.get("updated_at") or "")[:16].replace("T", " ")
    return f"{title} ({updated_at})" if updated_at else title


def _render_auth(client: Client | None) -> bool:
    """Render app-level login/signup UI and return whether the user is logged in."""
    if st.session_state.auth_user:
        return True

    st.info("사용자별 세션과 문서를 분리하려면 로그인하거나 회원가입해 주세요.")
    if client is None:
        st.warning("SUPABASE_URL 또는 SUPABASE_ANON_KEY가 없습니다. Streamlit secrets 또는 `.env`를 확인해 주세요.")
        return False

    login_tab, signup_tab = st.tabs(["로그인", "회원가입"])
    with login_tab:
        with st.form("login_form"):
            login_id = _normalize_login_id(st.text_input("아이디", key="login_id_input"))
            password = st.text_input("비밀번호", type="password", key="login_password_input")
            submitted = st.form_submit_button("로그인")
        if submitted:
            if not login_id or not password:
                st.warning("아이디와 비밀번호를 입력해 주세요.")
            else:
                try:
                    user = authenticate_user(client, login_id, password)
                    if user is None:
                        st.error("아이디 또는 비밀번호가 올바르지 않습니다.")
                    else:
                        _login_user(user)
                        st.success("로그인되었습니다.")
                        st.rerun()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Login failed: %s", exc)
                    st.error(f"로그인 중 오류가 발생했습니다: {exc}")

    with signup_tab:
        with st.form("signup_form"):
            signup_id = _normalize_login_id(st.text_input("아이디", key="signup_id_input"))
            signup_pw = st.text_input("비밀번호", type="password", key="signup_password_input")
            signup_pw2 = st.text_input("비밀번호 확인", type="password", key="signup_password_confirm")
            submitted = st.form_submit_button("회원가입")
        if submitted:
            if len(signup_id) < 3:
                st.warning("아이디는 3자 이상 입력해 주세요.")
            elif len(signup_pw) < 8:
                st.warning("비밀번호는 8자 이상 입력해 주세요.")
            elif signup_pw != signup_pw2:
                st.warning("비밀번호가 서로 다릅니다.")
            else:
                try:
                    if fetch_user_by_login_id(client, signup_id):
                        st.error("이미 사용 중인 아이디입니다.")
                    else:
                        user = create_user(client, signup_id, signup_pw)
                        _login_user(user)
                        st.success("회원가입이 완료되었습니다.")
                        st.rerun()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Signup failed: %s", exc)
                    st.error(f"회원가입 중 오류가 발생했습니다: {exc}")

    return False


def _render_sidebar(client: Client | None) -> None:
    """Render sidebar controls."""
    with st.sidebar:
        user = st.session_state.get("auth_user") or {}
        st.caption(f"로그인 사용자: {user.get('login_id', '-')}")
        if st.button("로그아웃"):
            _logout_user()
            st.rerun()

        st.radio("LLM 모델 선택", (MODEL_NAME,), index=0)

        user_id = _current_user_id()
        sessions: list[dict[str, Any]] = []
        if client is not None and user_id:
            try:
                sessions = fetch_sessions(client, user_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Session list load failed: %s", exc)
                st.warning(f"세션 목록을 불러오지 못했습니다: {exc}")

        session_ids = [str(row["id"]) for row in sessions]
        current_selected = st.session_state.selected_session_id
        index = session_ids.index(current_selected) + 1 if current_selected in session_ids else 0
        options = [""] + session_ids
        labels = {"": "세션을 선택하세요"}
        labels.update({str(row["id"]): _format_session_label(row) for row in sessions})

        selected_id = st.selectbox(
            "세션 선택",
            options,
            index=index,
            format_func=lambda value: labels.get(value, value),
        )
        if client is not None and selected_id and selected_id != st.session_state.selected_session_id:
            load_session(client, selected_id)
            st.rerun()

        col_load, col_delete = st.columns(2)
        with col_load:
            if st.button("세션로드", disabled=client is None or not selected_id):
                load_session(client, selected_id)
                st.rerun()
        with col_delete:
            if st.button("세션삭제", disabled=client is None or not selected_id):
                delete_session(client, selected_id)
                st.rerun()

        if st.button("세션저장", disabled=client is None):
            if not st.session_state.chat_history and not st.session_state.processed_names:
                st.warning("저장할 대화나 문서가 없습니다.")
            else:
                try:
                    insert_session_snapshot(client)
                    st.success("새 세션으로 저장했습니다.")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Manual session save failed: %s", exc)
                    st.error(f"세션 저장 중 오류가 발생했습니다: {exc}")

        if st.button("화면초기화"):
            _reset_chat_state()
            st.rerun()

        uploads = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("파일 처리하기", disabled=client is None):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            else:
                try:
                    count = process_pdf_uploads(client, list(uploads))
                    st.success(f"PDF 처리 완료: {count}개 청크 저장")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF processing failed: %s", exc)
                    st.error(f"PDF 처리 중 오류가 발생했습니다: {exc}")

        if st.button("vectordb", disabled=client is None):
            st.session_state.show_vectordb = not st.session_state.show_vectordb

        if st.session_state.show_vectordb and client is not None:
            try:
                summary = fetch_vector_file_summary(client)
                st.markdown("**현재 사용자/세션 벡터DB 파일**")
                if summary:
                    for item in summary:
                        st.text(f"- {item['file_name']} ({item['chunks']} chunks)")
                else:
                    st.text("저장된 벡터 문서가 없습니다.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Vector DB summary failed: %s", exc)
                st.warning(f"벡터DB 목록을 불러오지 못했습니다: {exc}")

        if st.session_state.processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        settings_text = (
            f"모델: {MODEL_NAME}\n"
            f"세션명: {st.session_state.session_title}\n"
            f"세션 ID: {st.session_state.current_session_id}\n"
            f"처리된 PDF 파일 수: {len(st.session_state.processed_names)}\n"
            f"대화 기록(메시지) 수: {len(st.session_state.chat_history)}"
        )
        st.text(settings_text)


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="기획예산처 RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )
    _init_session_state()
    _render_css()
    _render_header()

    missing = _missing_config_names()
    client = get_supabase_client()
    if missing:
        st.warning(
            "환경변수가 누락되었습니다: "
            f"{', '.join(missing)}. Streamlit secrets 또는 `.env` 파일({ENV_PATH})을 확인해 주세요."
        )

    if not _render_auth(client):
        return

    _render_sidebar(client)

    for msg in st.session_state.chat_history:
        with st.chat_message(msg.get("role", "assistant")):
            st.markdown(remove_separators(msg.get("content", "")))

    user_input = st.chat_input("문서에 대해 질문하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        if client is None:
            full_answer = (
                "# 안내\n\n"
                "Supabase 환경변수가 없습니다. Streamlit secrets 또는 `.env`에 "
                "SUPABASE_URL, SUPABASE_ANON_KEY를 설정해 주세요."
            )
            placeholder.markdown(full_answer)
        else:
            try:
                full_answer = stream_rag_answer(client, user_input, placeholder)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Answer generation failed: %s", exc)
                full_answer = f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n`{exc}`"
                placeholder.markdown(remove_separators(full_answer))

    st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
    st.session_state.conversation_memory.append({"role": "assistant", "content": full_answer})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    if client is not None:
        try:
            title = st.session_state.session_title
            if title == "새 세션" and len(st.session_state.chat_history) >= 2:
                title = generate_session_title()
            upsert_current_session(client, title=title)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Auto-save failed: %s", exc)
            st.warning(f"자동 저장 중 오류가 발생했습니다: {exc}")


if __name__ == "__main__":
    main()
