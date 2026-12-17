"""AI PDF Knowledge Chat - Complete RAG-powered PDF Chatbot using Streamlit, PyPDF, FAISS & Google Gemini."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pypdfium2 as pdfium
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from pypdf import PdfReader
from pypdf.errors import PdfReadError

try:
    import faiss
    FAISS_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - OS policy / missing package guard
    faiss = None  # type: ignore[assignment]
    FAISS_IMPORT_ERROR = str(exc)

try:
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types
    GENAI_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - OS policy / missing package guard
    genai = None  # type: ignore[assignment]
    genai_errors = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    GENAI_IMPORT_ERROR = str(exc)

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
load_dotenv(override=False)

APP_TITLE = "AI PDF KNOWLEDGE CHAT"
HISTORY_DIR = Path(__file__).parent / "chat_history"
HISTORY_FILE = HISTORY_DIR / "conversations.json"

EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-2.5-flash"
AVAILABLE_CHAT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 40
DEFAULT_TOP_K = 6
MIN_RELEVANCE_SCORE = 0.22
NOT_FOUND_MESSAGE = "I couldn't find this information in the uploaded PDF."

NAV_ITEMS = [
    "Home",
    "Dashboard",
    "Documents",
    "AI Chat",
    "Chat History",
    "About",
    "Help",
]


# ---------------------------------------------------------------------------
# Styling & Custom HTML/CSS
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Inject modern dark navy-blue and blue-purple gradient theme CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg-primary: #050814;
            --bg-secondary: #0b1120;
            --bg-card: rgba(15, 23, 42, 0.78);
            --bg-card-hover: rgba(22, 33, 62, 0.92);
            --border-subtle: rgba(99, 102, 241, 0.22);
            --border-glow: rgba(139, 92, 246, 0.55);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-blue: #3b82f6;
            --accent-indigo: #6366f1;
            --accent-purple: #a855f7;
            --gradient-main: linear-gradient(135deg, #3b82f6 0%, #6366f1 50%, #a855f7 100%);
            --gradient-soft: linear-gradient(135deg, rgba(59, 130, 246, 0.16) 0%, rgba(168, 85, 247, 0.16) 100%);
        }

        /* Base App Background */
        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(59, 130, 246, 0.14), transparent 34%),
                radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.14), transparent 36%),
                radial-gradient(circle at 50% 95%, rgba(99, 102, 241, 0.10), transparent 40%),
                linear-gradient(180deg, #050814 0%, #090f21 55%, #060a17 100%);
            color: var(--text-primary);
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Hide default Streamlit chrome */
        #MainMenu, footer, header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"] {
            display: none !important;
            visibility: hidden !important;
        }

        .block-container {
            padding-top: 1.1rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1460px !important;
        }

        /* Typography */
        h1, h2, h3, h4, p, li, label, span, div {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        code, pre {
            font-family: 'JetBrains Mono', monospace !important;
        }

        /* Header / Brand Bar */
        .brand-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
            padding: 0.9rem 1.35rem;
            margin-bottom: 0.9rem;
            background: rgba(11, 17, 32, 0.85);
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            backdrop-filter: blur(14px);
            box-shadow: 0 10px 35px rgba(2, 6, 23, 0.55);
        }

        .brand-left {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }

        .brand-logo {
            width: 44px;
            height: 44px;
            border-radius: 13px;
            background: var(--gradient-main);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45);
            flex-shrink: 0;
        }

        .brand-title {
            font-size: 1.18rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            background: linear-gradient(90deg, #f8fafc 0%, #93c5fd 55%, #d8b4fe 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            line-height: 1.2;
        }

        .brand-sub {
            font-size: 0.78rem;
            color: var(--text-secondary);
            margin: 0.1rem 0 0 0;
        }

        .status-group {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.38rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(15, 23, 42, 0.9);
            color: #e2e8f0;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }

        .dot-green { background: #22c55e; box-shadow: 0 0 8px #22c55e; }
        .dot-red { background: #ef4444; box-shadow: 0 0 8px #ef4444; }
        .dot-blue { background: #3b82f6; box-shadow: 0 0 8px #3b82f6; }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            border: 1px solid rgba(99, 102, 241, 0.32) !important;
            background: rgba(15, 23, 42, 0.88) !important;
            color: #f1f5f9 !important;
            padding: 0.52rem 1rem !important;
            transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: rgba(168, 85, 247, 0.75) !important;
            background: rgba(30, 41, 75, 0.95) !important;
            transform: translateY(-2px);
            box-shadow: 0 8px 22px rgba(99, 102, 241, 0.28) !important;
        }

        .stButton > button[kind="primary"] {
            background: var(--gradient-main) !important;
            border: none !important;
            color: #ffffff !important;
            box-shadow: 0 6px 22px rgba(99, 102, 241, 0.38) !important;
        }

        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
            box-shadow: 0 10px 28px rgba(139, 92, 246, 0.52) !important;
        }

        /* Hero Banner */
        .hero-card {
            background:
                radial-gradient(circle at 85% 20%, rgba(168, 85, 247, 0.24), transparent 45%),
                radial-gradient(circle at 15% 80%, rgba(59, 130, 246, 0.22), transparent 45%),
                linear-gradient(135deg, rgba(15, 23, 42, 0.94) 0%, rgba(17, 24, 52, 0.92) 100%);
            border: 1px solid rgba(99, 102, 241, 0.32);
            border-radius: 22px;
            padding: 2.2rem 2.2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 18px 45px rgba(2, 6, 23, 0.55);
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            background: rgba(59, 130, 246, 0.16);
            border: 1px solid rgba(96, 165, 250, 0.35);
            color: #93c5fd;
            margin-bottom: 0.9rem;
        }

        .hero-title {
            font-size: clamp(1.65rem, 3vw, 2.55rem);
            font-weight: 800;
            line-height: 1.18;
            margin: 0 0 0.6rem 0;
            background: linear-gradient(90deg, #ffffff 0%, #bfdbfe 55%, #e9d5ff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            font-size: 1.05rem;
            color: #cbd5e1;
            margin: 0;
            max-width: 720px;
            line-height: 1.6;
        }

        /* Metric Cards */
        .metric-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            padding: 1.25rem 1.35rem;
            transition: all 0.25s ease;
            position: relative;
            overflow: hidden;
            margin-bottom: 0.75rem;
        }

        .metric-card::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: var(--gradient-main);
        }

        .metric-card:hover {
            transform: translateY(-3px);
            border-color: var(--border-glow);
            background: var(--bg-card-hover);
            box-shadow: 0 12px 30px rgba(59, 130, 246, 0.18);
        }

        .metric-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.1;
        }

        .metric-hint {
            font-size: 0.78rem;
            color: #93c5fd;
            margin-top: 0.35rem;
        }

        /* Glass Section Card */
        .glass-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            padding: 1.3rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.42);
        }

        .section-heading {
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 0.25rem 0;
        }

        .section-sub {
            font-size: 0.86rem;
            color: var(--text-secondary);
            margin: 0 0 0.85rem 0;
        }

        /* Upload Dropzone Custom Styling */
        .upload-hero-header {
            display: flex;
            align-items: center;
            gap: 1rem;
            padding: 1rem 1.25rem;
            background: var(--gradient-soft);
            border: 1px dashed rgba(139, 92, 246, 0.55);
            border-radius: 16px 16px 0 0;
            border-bottom: none;
        }

        .upload-icon-circle {
            width: 50px;
            height: 50px;
            border-radius: 14px;
            background: var(--gradient-main);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 8px 22px rgba(99, 102, 241, 0.38);
        }

        div[data-testid="stFileUploader"] > section {
            background: rgba(11, 17, 32, 0.92) !important;
            border: 1.5px dashed rgba(99, 102, 241, 0.5) !important;
            border-radius: 0 0 16px 16px !important;
            padding: 1.25rem !important;
            transition: all 0.25s ease !important;
        }

        div[data-testid="stFileUploader"] > section:hover {
            border-color: #a855f7 !important;
            background: rgba(17, 25, 48, 0.96) !important;
        }

        div[data-testid="stFileUploader"] small {
            color: #94a3b8 !important;
        }

        /* Status Badges */
        .badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.68rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }

        .badge-completed {
            background: rgba(34, 197, 94, 0.16);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.35);
        }

        .badge-processing {
            background: rgba(59, 130, 246, 0.18);
            color: #60a5fa;
            border: 1px solid rgba(59, 130, 246, 0.4);
        }

        .badge-uploaded {
            background: rgba(168, 85, 247, 0.18);
            color: #c084fc;
            border: 1px solid rgba(168, 85, 247, 0.4);
        }

        .badge-failed {
            background: rgba(239, 68, 68, 0.16);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.35);
        }

        /* Document Table Row */
        .doc-table-header {
            background: rgba(30, 41, 59, 0.75);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.72rem 1rem;
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #93c5fd;
            margin-bottom: 0.45rem;
        }

        .doc-row-card {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(99, 102, 241, 0.18);
            border-radius: 14px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.5rem;
            transition: all 0.2s ease;
        }

        .doc-row-card:hover {
            border-color: rgba(168, 85, 247, 0.45);
            background: rgba(22, 33, 62, 0.86);
        }

        /* Chat Messages */
        .chat-bubble-user {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.24) 0%, rgba(139, 92, 246, 0.24) 100%);
            border: 1px solid rgba(99, 102, 241, 0.45);
            border-radius: 16px 16px 4px 16px;
            padding: 0.95rem 1.15rem;
            margin: 0.55rem 0 0.55rem auto;
            max-width: 88%;
            color: #f8fafc;
            box-shadow: 0 6px 20px rgba(30, 58, 138, 0.22);
        }

        .chat-bubble-ai {
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(99, 102, 241, 0.28);
            border-radius: 16px 16px 16px 4px;
            padding: 1rem 1.2rem;
            margin: 0.55rem auto 0.35rem 0;
            max-width: 96%;
            color: #e2e8f0;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.45);
        }

        .chat-meta {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.4rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }

        .chat-meta-user { color: #93c5fd; }
        .chat-meta-ai { color: #c084fc; }

        .source-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.22rem 0.6rem;
            border-radius: 8px;
            font-size: 0.74rem;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.14);
            border: 1px solid rgba(96, 165, 250, 0.32);
            color: #bfdbfe;
            margin: 0.2rem 0.3rem 0.2rem 0;
        }

        /* PDF Viewer Container */
        .pdf-viewer-frame {
            background: #030712;
            border: 1px solid rgba(99, 102, 241, 0.32);
            border-radius: 16px;
            padding: 0.75rem;
            max-height: 600px;
            overflow: auto;
            text-align: center;
            box-shadow: inset 0 0 24px rgba(0, 0, 0, 0.65);
        }

        .pdf-viewer-frame img {
            border-radius: 8px;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.65);
            max-width: none;
        }

        /* Inputs, Selectboxes, Textareas */
        .stTextInput input, .stTextArea textarea, .stNumberInput input {
            background: rgba(11, 17, 32, 0.92) !important;
            color: #f8fafc !important;
            border: 1px solid rgba(99, 102, 241, 0.32) !important;
            border-radius: 12px !important;
        }

        .stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus {
            border-color: #8b5cf6 !important;
            box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.25) !important;
        }

        div[data-baseweb="select"] > div {
            background: rgba(11, 17, 32, 0.92) !important;
            border: 1px solid rgba(99, 102, 241, 0.32) !important;
            border-radius: 12px !important;
            color: #f8fafc !important;
        }

        /* Expanders */
        details[data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.7) !important;
            border: 1px solid rgba(99, 102, 241, 0.24) !important;
            border-radius: 14px !important;
        }

        /* Responsive adjustments */
        @media (max-width: 992px) {
            .block-container {
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }
            .hero-card {
                padding: 1.5rem 1.25rem;
            }
        }

        @media (max-width: 640px) {
            .brand-bar {
                padding: 0.85rem 1rem;
            }
            .metric-value {
                font-size: 1.6rem;
            }
            .chat-bubble-user, .chat-bubble-ai {
                max-width: 100%;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def format_file_size(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def now_str() -> str:
    """Return formatted local timestamp."""
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def get_api_key() -> str:
    """Securely fetch Gemini API key from environment variables."""
    return os.getenv("GEMINI_API_KEY", "").strip()


def is_api_key_configured() -> bool:
    """Check whether a non-placeholder Gemini API key exists."""
    key = get_api_key()
    return bool(key) and key != "your_api_key_here"


def get_gemini_client() -> Any:
    """Create a Google GenAI client using the environment API key."""
    if GENAI_IMPORT_ERROR or genai is None:
        raise RuntimeError(
            f"Google GenAI SDK could not be loaded: {GENAI_IMPORT_ERROR}. "
            "Verify google-genai installation and Windows security/App Control permissions."
        )
    api_key = get_api_key()
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Please configure your real API key in a .env file."
        )
    return genai.Client(api_key=api_key)


def render_copy_button(text_to_copy: str, key: str) -> None:
    """Render an interactive HTML/JS copy-to-clipboard button with visual feedback."""
    payload = json.dumps(text_to_copy)
    btn_id = f"copy_btn_{re.sub(r'[^a-zA-Z0-9_]', '_', key)}"
    components.html(
        f"""
        <div style="display:flex;align-items:center;margin:0;padding:0;">
            <button id="{btn_id}" onclick="copyText_{btn_id}()"
                style="
                    cursor:pointer;
                    display:inline-flex;
                    align-items:center;
                    gap:6px;
                    padding:5px 12px;
                    border-radius:10px;
                    border:1px solid rgba(99,102,241,0.45);
                    background:rgba(15,23,42,0.92);
                    color:#cbd5e1;
                    font-family:'Plus Jakarta Sans',sans-serif;
                    font-size:12px;
                    font-weight:600;
                    transition:all 0.2s ease;
                "
                onmouseover="this.style.borderColor='#a855f7';this.style.color='#ffffff';"
                onmouseout="this.style.borderColor='rgba(99,102,241,0.45)';this.style.color='#cbd5e1';"
            >
                📋 Copy Answer
            </button>
        </div>
        <script>
        function copyText_{btn_id}() {{
            const text = {payload};
            const btn = document.getElementById("{btn_id}");
            const markCopied = () => {{
                btn.innerHTML = "✓ Copied!";
                btn.style.borderColor = "#22c55e";
                btn.style.color = "#4ade80";
                setTimeout(() => {{
                    btn.innerHTML = "📋 Copy Answer";
                    btn.style.borderColor = "rgba(99,102,241,0.45)";
                    btn.style.color = "#cbd5e1";
                }}, 1800);
            }};
            if (navigator.clipboard && navigator.clipboard.writeText) {{
                navigator.clipboard.writeText(text).then(markCopied).catch(() => fallbackCopy(text, markCopied));
            }} else {{
                fallbackCopy(text, markCopied);
            }}
        }}
        function fallbackCopy(text, cb) {{
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            try {{ document.execCommand("copy"); cb(); }} catch (e) {{}}
            document.body.removeChild(ta);
        }}
        </script>
        """,
        height=36,
    )


# ---------------------------------------------------------------------------
# Local Chat History Persistence
# ---------------------------------------------------------------------------
def load_conversations_from_disk() -> dict[str, dict[str, Any]]:
    """Load saved chat conversations from local JSON storage."""
    try:
        if not HISTORY_FILE.exists():
            return {}
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        return {}
    return {}


def save_conversations_to_disk(conversations: dict[str, dict[str, Any]]) -> None:
    """Persist chat conversations to local JSON storage."""
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        HISTORY_FILE.write_text(
            json.dumps(conversations, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:
        st.warning(f"Could not save chat history to disk: {exc}")


def create_new_conversation(doc_names: Optional[list[str]] = None) -> str:
    """Create a fresh conversation record and make it active."""
    chat_id = str(uuid.uuid4())[:8]
    st.session_state.conversations[chat_id] = {
        "chat_id": chat_id,
        "title": "New Conversation",
        "created_at": now_str(),
        "updated_at": now_str(),
        "doc_names": doc_names or [],
        "messages": [],
    }
    st.session_state.active_chat_id = chat_id
    save_conversations_to_disk(st.session_state.conversations)
    return chat_id


def get_active_conversation() -> dict[str, Any]:
    """Return the active conversation dict, creating one if needed."""
    chat_id = st.session_state.get("active_chat_id")
    convs = st.session_state.conversations
    if not chat_id or chat_id not in convs:
        completed_names = [
            d["name"] for d in st.session_state.documents.values() if d["status"] == "Completed"
        ]
        chat_id = create_new_conversation(completed_names)
    return convs[chat_id]


def export_conversation_txt(conv: dict[str, Any]) -> str:
    """Format a conversation as downloadable plain text."""
    lines = [
        "==================================================",
        f"AI PDF KNOWLEDGE CHAT - CONVERSATION EXPORT",
        f"Title: {conv.get('title', 'Conversation')}",
        f"Created: {conv.get('created_at', '')}",
        f"Documents: {', '.join(conv.get('doc_names', [])) or 'None'}",
        "==================================================",
        "",
    ]
    for msg in conv.get("messages", []):
        role_label = "USER" if msg["role"] == "user" else "AI ASSISTANT"
        lines.append(f"[{msg.get('timestamp', '')}] {role_label}:")
        lines.append(msg.get("content", ""))
        sources = msg.get("sources") or []
        if sources:
            src_str = ", ".join(f"{s['doc_name']} (Page {s['page']})" for s in sources)
            lines.append(f"Sources: {src_str}")
        lines.append("-" * 50)
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize all Streamlit session state variables safely."""
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"
    if "documents" not in st.session_state:
        st.session_state.documents = {}
    if "faiss_index" not in st.session_state:
        st.session_state.faiss_index = None
    if "faiss_metadata" not in st.session_state:
        st.session_state.faiss_metadata = []
    if "selected_doc_id" not in st.session_state:
        st.session_state.selected_doc_id = None
    if "viewer_page" not in st.session_state:
        st.session_state.viewer_page = 1
    if "viewer_zoom" not in st.session_state:
        st.session_state.viewer_zoom = 1.0
    if "conversations" not in st.session_state:
        st.session_state.conversations = load_conversations_from_disk()
    if "active_chat_id" not in st.session_state:
        if st.session_state.conversations:
            # Pick most recently updated conversation
            sorted_ids = sorted(
                st.session_state.conversations.keys(),
                key=lambda k: st.session_state.conversations[k].get("updated_at", ""),
                reverse=True,
            )
            st.session_state.active_chat_id = sorted_ids[0]
        else:
            create_new_conversation()
    if "total_questions_asked" not in st.session_state:
        saved_q = sum(
            1
            for conv in st.session_state.conversations.values()
            for m in conv.get("messages", [])
            if m.get("role") == "user"
        )
        st.session_state.total_questions_asked = saved_q
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "chat_model" not in st.session_state:
        st.session_state.chat_model = DEFAULT_CHAT_MODEL
    if "search_scope" not in st.session_state:
        st.session_state.search_scope = "All Uploaded PDFs"
    if "page_filter_input" not in st.session_state:
        st.session_state.page_filter_input = ""
    if "show_compare_panel" not in st.session_state:
        st.session_state.show_compare_panel = False


# ---------------------------------------------------------------------------
# PDF Validation, Text Extraction & Chunking (PyPDF)
# ---------------------------------------------------------------------------
def extract_pdf_pages(
    raw_bytes: bytes,
    file_name: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Validate and extract text page-by-page from a PDF using PyPDF."""
    if not file_name.lower().endswith(".pdf"):
        raise ValueError("Unsupported file format. Only PDF (.pdf) files are allowed.")
    if not raw_bytes or len(raw_bytes) < 10:
        raise ValueError("The uploaded file is empty (0 bytes).")
    if b"%PDF" not in raw_bytes[:1024]:
        raise ValueError("Invalid PDF header. The file appears corrupted or is not a real PDF.")

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except PdfReadError as exc:
        raise ValueError(f"Corrupted or unreadable PDF: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to open PDF: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise ValueError("This PDF is password-protected. Please upload an unlocked PDF.")
        except Exception as exc:
            raise ValueError("This PDF is encrypted and cannot be read without a password.") from exc

    num_pages = len(reader.pages)
    if num_pages == 0:
        raise ValueError("The PDF contains 0 pages.")

    pages_text: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        # Normalize whitespace while keeping paragraph breaks readable
        cleaned = re.sub(r"[ \t]+", " ", text)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        if cleaned:
            pages_text.append({"page": idx, "text": cleaned})

        if progress_callback and (idx % 5 == 0 or idx == num_pages):
            progress_callback(0.1 + 0.35 * (idx / num_pages), f"Extracting text from page {idx}/{num_pages}...")

    if not pages_text:
        raise ValueError(
            "No extractable text was found in this PDF. It may contain only scanned images without OCR text."
        )

    return num_pages, pages_text


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks along sentence/paragraph boundaries."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking near paragraph or sentence boundary
            boundary = max(
                text.rfind("\n\n", start + chunk_size // 2, end),
                text.rfind(". ", start + chunk_size // 2, end),
                text.rfind("\n", start + chunk_size // 2, end),
                text.rfind(" ", start + chunk_size // 2, end),
            )
            if boundary > start:
                end = boundary + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def build_document_chunks(
    doc_id: str,
    doc_name: str,
    pages_text: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create metadata-rich text chunks preserving document name and page numbers."""
    all_chunks: list[dict[str, Any]] = []
    chunk_counter = 0
    for page_item in pages_text:
        page_num = page_item["page"]
        sub_chunks = chunk_text_with_overlap(page_item["text"])
        for sub in sub_chunks:
            chunk_counter += 1
            all_chunks.append(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page": page_num,
                    "chunk_index": chunk_counter,
                    "text": sub,
                }
            )
    return all_chunks


# ---------------------------------------------------------------------------
# Gemini Embeddings & FAISS Indexing
# ---------------------------------------------------------------------------
def _handle_gemini_exception(exc: Exception) -> str:
    """Translate Gemini SDK errors into clear, beginner-friendly messages."""
    msg = str(exc)
    lower = msg.lower()
    if "api_key" in lower or "api key" in lower or "401" in lower or "403" in lower:
        return "Invalid or unauthorized Gemini API key. Please check GEMINI_API_KEY in your .env file."
    if "429" in lower or "quota" in lower or "resource_exhausted" in lower or "rate" in lower:
        return "Gemini API rate limit or quota reached. Please wait a moment and try again."
    if "connection" in lower or "timeout" in lower or "network" in lower or "name" in lower:
        return "Network connection error while contacting Google Gemini API. Please check your internet connection."
    return f"Gemini API error: {msg}"


def embed_texts_gemini(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> np.ndarray:
    """Generate L2-normalized Gemini embeddings in batches with rate-limit retry."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    client = get_gemini_client()
    all_vectors: list[list[float]] = []
    total_batches = (len(texts) + EMBED_BATCH_SIZE - 1) // EMBED_BATCH_SIZE

    for batch_idx in range(total_batches):
        start = batch_idx * EMBED_BATCH_SIZE
        batch = texts[start : start + EMBED_BATCH_SIZE]

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                for emb in response.embeddings:
                    all_vectors.append(list(emb.values))
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                err_lower = str(exc).lower()
                if ("429" in err_lower or "resource_exhausted" in err_lower) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(_handle_gemini_exception(exc)) from exc

        if last_err is not None:
            raise RuntimeError(_handle_gemini_exception(last_err))

        if progress_callback:
            frac = 0.45 + 0.45 * ((batch_idx + 1) / total_batches)
            progress_callback(frac, f"Generating Gemini embeddings (batch {batch_idx + 1}/{total_batches})...")

    if FAISS_IMPORT_ERROR or faiss is None:
        raise RuntimeError(f"FAISS library could not be loaded: {FAISS_IMPORT_ERROR}")

    matrix = np.array(all_vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise RuntimeError("Embedding dimension mismatch returned by Gemini Embedding API.")
    faiss.normalize_L2(matrix)
    return matrix


def rebuild_faiss_index() -> None:
    """Rebuild the global FAISS index from cached per-document embeddings."""
    if FAISS_IMPORT_ERROR or faiss is None:
        st.session_state.faiss_index = None
        st.session_state.faiss_metadata = []
        st.error(f"FAISS library failed to load: {FAISS_IMPORT_ERROR}")
        return
    completed_docs = [
        doc
        for doc in st.session_state.documents.values()
        if doc["status"] == "Completed" and doc.get("embeddings") is not None and len(doc["chunks"]) > 0
    ]

    if not completed_docs:
        st.session_state.faiss_index = None
        st.session_state.faiss_metadata = []
        return

    try:
        matrices = [doc["embeddings"] for doc in completed_docs]
        combined = np.vstack(matrices).astype(np.float32)
        dim = combined.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(combined)

        metadata: list[dict[str, Any]] = []
        for doc in completed_docs:
            metadata.extend(doc["chunks"])

        st.session_state.faiss_index = index
        st.session_state.faiss_metadata = metadata
    except Exception as exc:
        st.session_state.faiss_index = None
        st.session_state.faiss_metadata = []
        st.error(f"FAISS indexing error: {exc}")


# ---------------------------------------------------------------------------
# Document Processing Pipeline
# ---------------------------------------------------------------------------
def process_uploaded_files(uploaded_files: list[Any]) -> None:
    """Process newly uploaded PDFs without reprocessing already-indexed documents."""
    if not uploaded_files:
        return

    new_files = []
    for uf in uploaded_files:
        raw_bytes = uf.getvalue()
        file_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
        doc_id = f"{file_hash}_{uf.name}"
        if doc_id not in st.session_state.documents:
            new_files.append((doc_id, uf.name, raw_bytes))

    if not new_files:
        return

    # Register all new files with "Uploaded" status first
    for doc_id, name, raw_bytes in new_files:
        st.session_state.documents[doc_id] = {
            "doc_id": doc_id,
            "name": name,
            "size_bytes": len(raw_bytes),
            "size_label": format_file_size(len(raw_bytes)),
            "num_pages": 0,
            "status": "Uploaded",
            "error": None,
            "raw_bytes": raw_bytes,
            "pages_text": [],
            "chunks": [],
            "embeddings": None,
            "uploaded_at": now_str(),
        }

    progress_bar = st.progress(0.0, text="Preparing PDF processing...")
    status_box = st.empty()
    any_success = False

    for idx, (doc_id, name, raw_bytes) in enumerate(new_files):
        doc_entry = st.session_state.documents[doc_id]
        doc_entry["status"] = "Processing"

        def _update_prog(frac: float, msg: str) -> None:
            overall = (idx + frac) / len(new_files)
            progress_bar.progress(min(max(overall, 0.0), 1.0), text=f"[{name}] {msg}")
            status_box.caption(f"Processing `{name}`: {msg}")

        try:
            _update_prog(0.05, "Validating PDF file...")
            num_pages, pages_text = extract_pdf_pages(raw_bytes, name, progress_callback=_update_prog)
            doc_entry["num_pages"] = num_pages
            doc_entry["pages_text"] = pages_text

            _update_prog(0.42, "Splitting text into semantic chunks...")
            chunks = build_document_chunks(doc_id, name, pages_text)
            doc_entry["chunks"] = chunks

            if not is_api_key_configured():
                raise ValueError(
                    "Gemini API key not configured. Add GEMINI_API_KEY to .env to generate embeddings."
                )

            chunk_texts = [c["text"] for c in chunks]
            embeddings = embed_texts_gemini(
                chunk_texts,
                task_type="RETRIEVAL_DOCUMENT",
                progress_callback=_update_prog,
            )
            doc_entry["embeddings"] = embeddings
            doc_entry["status"] = "Completed"
            doc_entry["error"] = None
            any_success = True
            _update_prog(1.0, f"Completed ({num_pages} pages, {len(chunks)} chunks).")

        except Exception as exc:
            doc_entry["status"] = "Failed"
            doc_entry["error"] = str(exc)
            st.error(f"Error processing **{name}**: {exc}")

    if any_success:
        rebuild_faiss_index()
        # Select the latest completed document if none selected
        completed = [d for d in st.session_state.documents.values() if d["status"] == "Completed"]
        if completed and (
            not st.session_state.selected_doc_id
            or st.session_state.selected_doc_id not in st.session_state.documents
        ):
            st.session_state.selected_doc_id = completed[-1]["doc_id"]
            st.session_state.viewer_page = 1

    progress_bar.empty()
    status_box.empty()
    # Increment uploader key so removed/processed files don't linger in widget state
    st.session_state.uploader_key += 1
    st.rerun()


def remove_document(doc_id: str) -> None:
    """Remove a single document and rebuild the FAISS index."""
    if doc_id in st.session_state.documents:
        del st.session_state.documents[doc_id]
        if st.session_state.selected_doc_id == doc_id:
            remaining = [d["doc_id"] for d in st.session_state.documents.values() if d["status"] == "Completed"]
            st.session_state.selected_doc_id = remaining[0] if remaining else None
            st.session_state.viewer_page = 1
        rebuild_faiss_index()


def clear_all_documents() -> None:
    """Clear all uploaded documents and reset FAISS state."""
    st.session_state.documents = {}
    st.session_state.faiss_index = None
    st.session_state.faiss_metadata = []
    st.session_state.selected_doc_id = None
    st.session_state.viewer_page = 1
    st.session_state.uploader_key += 1


# ---------------------------------------------------------------------------
# RAG Retrieval & Gemini Answer Generation
# ---------------------------------------------------------------------------
def parse_page_filter(page_spec: str) -> Optional[set[int]]:
    """Parse a page filter string like '3' or '2-5, 8' into a set of page numbers."""
    spec = page_spec.strip()
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            pieces = part.split("-", 1)
            if pieces[0].strip().isdigit() and pieces[1].strip().isdigit():
                start, end = int(pieces[0].strip()), int(pieces[1].strip())
                if start <= end and (end - start) <= 500:
                    pages.update(range(start, end + 1))
        elif part.isdigit():
            pages.add(int(part))
    return pages or None


def detect_pages_in_query(query: str) -> Optional[set[int]]:
    """Detect explicit page numbers mentioned in a user query (e.g., 'page 4', 'pages 2-5')."""
    pages: set[int] = set()
    for m in re.finditer(r"\bpages?\s+(\d+)(?:\s*[-to]+\s*(\d+))?", query, flags=re.IGNORECASE):
        p1 = int(m.group(1))
        p2 = int(m.group(2)) if m.group(2) else p1
        if p1 <= p2 and (p2 - p1) <= 50:
            pages.update(range(p1, p2 + 1))
    return pages or None


def retrieve_relevant_chunks(
    query: str,
    scope: str = "All Uploaded PDFs",
    selected_doc_id: Optional[str] = None,
    page_filter: Optional[set[int]] = None,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Search FAISS / filtered embeddings for the most relevant document chunks."""
    if FAISS_IMPORT_ERROR or faiss is None:
        raise RuntimeError(f"FAISS library failed to load: {FAISS_IMPORT_ERROR}")
    completed_docs = {
        doc_id: doc
        for doc_id, doc in st.session_state.documents.items()
        if doc["status"] == "Completed" and doc.get("embeddings") is not None
    }
    if not completed_docs:
        return []

    # Check if user explicitly asked about specific pages
    effective_pages = page_filter or detect_pages_in_query(query)

    query_vec = embed_texts_gemini([query], task_type="RETRIEVAL_QUERY")
    if query_vec.size == 0:
        return []

    # Full-corpus FAISS search when searching all PDFs without page filtering
    if scope == "All Uploaded PDFs" and not effective_pages and st.session_state.faiss_index is not None:
        index: Any = st.session_state.faiss_index
        metadata: list[dict[str, Any]] = st.session_state.faiss_metadata
        k = min(top_k, index.ntotal)
        scores, indices = index.search(query_vec, k)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(metadata):
                continue
            item = dict(metadata[idx])
            item["score"] = float(score)
            results.append(item)
        return results

    # Filtered FAISS sub-index search (specific PDF and/or specific pages)
    target_docs = (
        [completed_docs[selected_doc_id]]
        if scope == "Selected PDF Only" and selected_doc_id in completed_docs
        else list(completed_docs.values())
    )

    filtered_chunks: list[dict[str, Any]] = []
    filtered_vecs: list[np.ndarray] = []

    for doc in target_docs:
        emb = doc["embeddings"]
        for i, chunk in enumerate(doc["chunks"]):
            if effective_pages and chunk["page"] not in effective_pages:
                continue
            filtered_chunks.append(chunk)
            filtered_vecs.append(emb[i])

    if not filtered_chunks:
        return []

    sub_matrix = np.vstack(filtered_vecs).astype(np.float32)
    sub_index = faiss.IndexFlatIP(sub_matrix.shape[1])
    sub_index.add(sub_matrix)

    k = min(top_k, sub_index.ntotal)
    scores, indices = sub_index.search(query_vec, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(filtered_chunks):
            continue
        item = dict(filtered_chunks[idx])
        item["score"] = float(score)
        results.append(item)
    return results


def generate_gemini_answer(
    prompt_text: str,
    retrieved_chunks: list[dict[str, Any]],
    chat_history: list[dict[str, Any]],
    model_name: str = DEFAULT_CHAT_MODEL,
    enforce_strict_not_found: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a grounded answer from Gemini using retrieved PDF chunks and chat context."""
    if not retrieved_chunks:
        return NOT_FOUND_MESSAGE, []

    best_score = max(c.get("score", 0.0) for c in retrieved_chunks)
    if enforce_strict_not_found and best_score < MIN_RELEVANCE_SCORE:
        return NOT_FOUND_MESSAGE, []

    context_blocks = []
    for i, ch in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Excerpt {i} | Document: {ch['doc_name']} | Page: {ch['page']} | Similarity: {ch['score']:.2f}]\n"
            f"{ch['text']}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)

    history_lines = []
    for msg in chat_history[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_lines.append(f"{role}: {msg['content']}")
    history_str = "\n".join(history_lines) if history_lines else "No previous messages."

    system_instruction = (
        "You are AI PDF Knowledge Chat, a precise document question-answering assistant.\n"
        "STRICT RULES:\n"
        "1. Answer ONLY using the provided PDF Excerpts below. Do NOT use external or general knowledge.\n"
        "2. If the answer cannot be found in the provided PDF excerpts, reply with EXACTLY:\n"
        f'"{NOT_FOUND_MESSAGE}"\n'
        "3. Always cite the document name and page number inline in your answer like [DocumentName.pdf, Page X].\n"
        "4. Be clear, structured, accurate, and helpful. Use bullet points or headings when appropriate."
    )

    full_prompt = (
        f"RECENT CONVERSATION CONTEXT:\n{history_str}\n\n"
        f"RETRIEVED PDF EXCERPTS:\n{context_str}\n\n"
        f"USER REQUEST:\n{prompt_text}"
    )

    client = get_gemini_client()
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                ),
            )
            answer_text = (response.text or "").strip()
            if not answer_text:
                answer_text = NOT_FOUND_MESSAGE

            if NOT_FOUND_MESSAGE.lower() in answer_text.lower() and len(answer_text) < 90:
                return NOT_FOUND_MESSAGE, []

            # Deduplicate source citations by (doc_name, page)
            seen = set()
            sources = []
            for ch in retrieved_chunks:
                key = (ch["doc_name"], ch["page"])
                if key not in seen:
                    seen.add(key)
                    sources.append(
                        {
                            "doc_name": ch["doc_name"],
                            "page": ch["page"],
                            "score": round(ch.get("score", 0.0), 3),
                            "snippet": ch["text"][:240] + ("..." if len(ch["text"]) > 240 else ""),
                        }
                    )
            return answer_text, sources
        except Exception as exc:
            if ("429" in str(exc).lower() or "resource_exhausted" in str(exc).lower()) and attempt == 0:
                time.sleep(2.0)
                continue
            raise RuntimeError(_handle_gemini_exception(exc)) from exc

    return NOT_FOUND_MESSAGE, []


def run_study_action(
    action_label: str,
    instruction_prompt: str,
    target_doc_id: Optional[str] = None,
    page_filter: Optional[set[int]] = None,
) -> None:
    """Execute a document study/summary action and append it to the active chat."""
    completed_docs = [d for d in st.session_state.documents.values() if d["status"] == "Completed"]
    if not completed_docs:
        st.warning("Please upload and process at least one PDF document first.")
        return

    conv = get_active_conversation()
    target_doc = (
        st.session_state.documents.get(target_doc_id)
        if target_doc_id and target_doc_id in st.session_state.documents
        else completed_docs[0]
    )

    user_display = f"{action_label} — ({target_doc['name']})"
    if page_filter:
        sorted_p = sorted(page_filter)
        user_display += f" [Pages: {', '.join(map(str, sorted_p))}]"

    # Gather representative chunks from the document (or filtered pages)
    candidate_chunks = []
    for ch in target_doc["chunks"]:
        if page_filter and ch["page"] not in page_filter:
            continue
        item = dict(ch)
        item["score"] = 1.0
        candidate_chunks.append(item)

    if not candidate_chunks:
        st.warning("No text chunks found for the selected document/page range.")
        return

    # Sample evenly across large documents up to 14 chunks so Gemini sees full coverage
    if len(candidate_chunks) > 14:
        step = len(candidate_chunks) / 14
        sampled = [candidate_chunks[int(i * step)] for i in range(14)]
    else:
        sampled = candidate_chunks

    conv["messages"].append(
        {
            "id": str(uuid.uuid4())[:8],
            "role": "user",
            "content": user_display,
            "timestamp": now_str(),
            "sources": [],
        }
    )
    st.session_state.total_questions_asked += 1

    try:
        with st.spinner(f"Running {action_label} with Gemini..."):
            answer, sources = generate_gemini_answer(
                prompt_text=instruction_prompt,
                retrieved_chunks=sampled,
                chat_history=conv["messages"][:-1],
                model_name=st.session_state.chat_model,
                enforce_strict_not_found=False,
            )
    except Exception as exc:
        answer = f"⚠️ {exc}"
        sources = []

    conv["messages"].append(
        {
            "id": str(uuid.uuid4())[:8],
            "role": "assistant",
            "content": answer,
            "timestamp": now_str(),
            "sources": sources,
        }
    )
    if conv["title"] == "New Conversation":
        conv["title"] = f"{action_label}: {target_doc['name']}"[:48]
    conv["updated_at"] = now_str()
    conv["doc_names"] = sorted({d["name"] for d in completed_docs})
    save_conversations_to_disk(st.session_state.conversations)


def run_compare_two_pdfs(doc_id_a: str, doc_id_b: str, focus_topic: str) -> None:
    """Compare two processed PDF documents using balanced chunks from both."""
    doc_a = st.session_state.documents.get(doc_id_a)
    doc_b = st.session_state.documents.get(doc_id_b)
    if not doc_a or not doc_b:
        st.warning("Please select two valid processed PDFs to compare.")
        return

    conv = get_active_conversation()
    query = focus_topic.strip() or "Main topics, key findings, structure, differences, and similarities"

    chunks_a = retrieve_relevant_chunks(query, scope="Selected PDF Only", selected_doc_id=doc_id_a, top_k=5)
    chunks_b = retrieve_relevant_chunks(query, scope="Selected PDF Only", selected_doc_id=doc_id_b, top_k=5)
    combined_chunks = chunks_a + chunks_b

    user_msg = f"Compare PDFs: '{doc_a['name']}' vs '{doc_b['name']}'"
    if focus_topic.strip():
        user_msg += f" (Focus: {focus_topic.strip()})"

    conv["messages"].append(
        {
            "id": str(uuid.uuid4())[:8],
            "role": "user",
            "content": user_msg,
            "timestamp": now_str(),
            "sources": [],
        }
    )
    st.session_state.total_questions_asked += 1

    compare_prompt = (
        f"Compare the two documents '{doc_a['name']}' and '{doc_b['name']}' based strictly on the provided excerpts. "
        f"Focus area: {query}. "
        "Provide: 1) Key Similarities, 2) Key Differences (with a clean Markdown comparison table), "
        "and 3) Document & Page citations for every point."
    )

    try:
        with st.spinner("Comparing both PDFs with FAISS + Gemini..."):
            answer, sources = generate_gemini_answer(
                prompt_text=compare_prompt,
                retrieved_chunks=combined_chunks,
                chat_history=conv["messages"][:-1],
                model_name=st.session_state.chat_model,
                enforce_strict_not_found=False,
            )
    except Exception as exc:
        answer = f"⚠️ {exc}"
        sources = []

    conv["messages"].append(
        {
            "id": str(uuid.uuid4())[:8],
            "role": "assistant",
            "content": answer,
            "timestamp": now_str(),
            "sources": sources,
        }
    )
    if conv["title"] == "New Conversation":
        conv["title"] = f"Compare: {doc_a['name'][:18]} vs {doc_b['name'][:18]}"
    conv["updated_at"] = now_str()
    conv["doc_names"] = sorted({doc_a["name"], doc_b["name"]})
    save_conversations_to_disk(st.session_state.conversations)


def handle_user_chat_question(question: str) -> None:
    """Process a natural language question through FAISS + Gemini RAG."""
    q = question.strip()
    if not q:
        return

    completed_docs = [d for d in st.session_state.documents.values() if d["status"] == "Completed"]
    if not completed_docs:
        st.warning("Please upload and process at least one PDF document before asking questions.")
        return

    conv = get_active_conversation()
    page_filter = parse_page_filter(st.session_state.page_filter_input)

    conv["messages"].append(
        {
            "id": str(uuid.uuid4())[:8],
            "role": "user",
            "content": q,
            "timestamp": now_str(),
            "sources": [],
        }
    )
    st.session_state.total_questions_asked += 1

    try:
        with st.spinner("Searching FAISS vector store & generating Gemini answer..."):
            retrieved = retrieve_relevant_chunks(
                query=q,
                scope=st.session_state.search_scope,
                selected_doc_id=st.session_state.selected_doc_id,
                page_filter=page_filter,
                top_k=DEFAULT_TOP_K,
            )
            answer, sources = generate_gemini_answer(
                prompt_text=q,
                retrieved_chunks=retrieved,
                chat_history=conv["messages"][:-1],
                model_name=st.session_state.chat_model,
                enforce_strict_not_found=True,
            )
    except Exception as exc:
        answer = f"⚠️ {exc}"
        sources = []

    conv["messages"].append(
        {
            "id": str(uuid.uuid4())[:8],
            "role": "assistant",
            "content": answer,
            "timestamp": now_str(),
            "sources": sources,
        }
    )
    if conv["title"] == "New Conversation":
        conv["title"] = q[:50] + ("..." if len(q) > 50 else "")
    conv["updated_at"] = now_str()
    conv["doc_names"] = sorted({d["name"] for d in completed_docs})
    save_conversations_to_disk(st.session_state.conversations)


# ---------------------------------------------------------------------------
# PDF Page Rendering (pypdfium2)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def render_pdf_page_png(pdf_bytes: bytes, page_number: int, zoom: float) -> bytes:
    """Render a single PDF page to PNG bytes at the requested zoom level."""
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page_idx = max(0, min(page_number - 1, len(doc) - 1))
        page = doc[page_idx]
        bitmap = page.render(scale=zoom * 1.35)
        pil_image = bitmap.to_pil()
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Shared UI Components (Navbar, Uploader, Document Table)
# ---------------------------------------------------------------------------
def render_brand_and_navbar() -> None:
    """Render the top logo bar, live status pills, and navigation bar."""
    docs = list(st.session_state.documents.values())
    completed_count = sum(1 for d in docs if d["status"] == "Completed")
    api_ok = is_api_key_configured()

    api_dot = "dot-green" if api_ok else "dot-red"
    api_text = "Gemini API Ready" if api_ok else "API Key Missing (.env)"

    st.markdown(
        f"""
        <div class="brand-bar">
            <div class="brand-left">
                <div class="brand-logo">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                        <polyline points="14 2 14 8 20 8"></polyline>
                        <path d="M9 15h6"></path>
                        <path d="M9 11h3"></path>
                    </svg>
                </div>
                <div>
                    <div class="brand-title">{APP_TITLE}</div>
                    <p class="brand-sub">RAG Document Intelligence • Gemini + FAISS + PyPDF</p>
                </div>
            </div>
            <div class="status-group">
                <span class="status-pill"><span class="status-dot {api_dot}"></span>{api_text}</span>
                <span class="status-pill"><span class="status-dot dot-blue"></span>{completed_count} PDF(s) Indexed</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_cols = st.columns(len(NAV_ITEMS))
    for col, item in zip(nav_cols, NAV_ITEMS):
        is_active = st.session_state.active_page == item
        btn_type = "primary" if is_active else "secondary"
        label_map = {
            "Home": "🏠 Home",
            "Dashboard": "📊 Dashboard",
            "Documents": "📁 Documents",
            "AI Chat": "💬 AI Chat",
            "Chat History": "🕘 Chat History",
            "About": "ℹ️ About",
            "Help": "❓ Help",
        }
        with col:
            if st.button(
                label_map.get(item, item),
                key=f"nav_{item}",
                type=btn_type,
                use_container_width=True,
            ):
                st.session_state.active_page = item
                st.rerun()

    if not api_ok:
        st.warning(
            "**Gemini API key not configured.** Create a `.env` file from `.env.example` and set "
            "`GEMINI_API_KEY=your_actual_key` to enable embeddings and AI answers."
        )
    if FAISS_IMPORT_ERROR:
        st.error(f"**FAISS vector engine failed to load:** `{FAISS_IMPORT_ERROR}`")
    if GENAI_IMPORT_ERROR:
        st.error(f"**Google Gemini SDK failed to load:** `{GENAI_IMPORT_ERROR}`")


def render_kpi_counters() -> None:
    """Render the 3 core dashboard metric cards."""
    docs = list(st.session_state.documents.values())
    total_docs = len(docs)
    total_pages = sum(d["num_pages"] for d in docs)
    total_questions = st.session_state.total_questions_asked
    completed_docs = sum(1 for d in docs if d["status"] == "Completed")
    total_chunks = sum(len(d["chunks"]) for d in docs)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Uploaded Documents</div>
                <div class="metric-value">{total_docs}</div>
                <div class="metric-hint">{completed_docs} indexed &amp; ready for RAG chat</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Pages Processed</div>
                <div class="metric-value">{total_pages}</div>
                <div class="metric-hint">{total_chunks} semantic vector chunks in FAISS</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Questions Asked</div>
                <div class="metric-value">{total_questions}</div>
                <div class="metric-hint">{len(st.session_state.conversations)} saved chat session(s)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_pdf_uploader_section(key_prefix: str = "main") -> None:
    """Render the cloud-styled drag-and-drop PDF upload box and handle uploads."""
    st.markdown(
        """
        <div class="upload-hero-header">
            <div class="upload-icon-circle">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                    <polyline points="17 8 12 3 7 8"></polyline>
                    <line x1="12" y1="3" x2="12" y2="15"></line>
                </svg>
            </div>
            <div>
                <div style="font-size:1.05rem;font-weight:700;color:#f8fafc;">Drag &amp; Drop PDF Documents Here</div>
                <div style="font-size:0.84rem;color:#94a3b8;">Upload one or multiple PDF files • Automatic PyPDF extraction, chunking &amp; FAISS vector indexing</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"{key_prefix}_uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed",
    )

    if uploaded_files:
        process_uploaded_files(uploaded_files)


def render_documents_table(show_clear_all: bool = True) -> None:
    """Render the uploaded documents table with Status badges, Start Chat, and Remove actions."""
    docs = list(st.session_state.documents.values())
    if not docs:
        st.info("No PDF documents uploaded yet. Drag and drop one or more PDFs above to get started.")
        return

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.markdown(
            f"<div class='section-heading'>Uploaded Documents ({len(docs)})</div>"
            "<div class='section-sub'>Click Start Chat on any completed document to open the AI Chat &amp; PDF Viewer.</div>",
            unsafe_allow_html=True,
        )
    with top_r:
        if show_clear_all:
            if st.button("🗑️ Clear All Documents", key="clear_all_docs_table", use_container_width=True):
                clear_all_documents()
                st.rerun()

    st.markdown(
        """
        <div class="doc-table-header">
            <div style="display:grid;grid-template-columns:3fr 1fr 1.2fr 1.5fr 2.2fr;gap:0.75rem;align-items:center;">
                <div>File Name</div>
                <div>Pages</div>
                <div>File Size</div>
                <div>Processing Status</div>
                <div>Action</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    badge_class_map = {
        "Uploaded": "badge-uploaded",
        "Processing": "badge-processing",
        "Completed": "badge-completed",
        "Failed": "badge-failed",
    }

    for doc in reversed(docs):
        doc_id = doc["doc_id"]
        status = doc["status"]
        badge_cls = badge_class_map.get(status, "badge-uploaded")

        with st.container():
            c1, c2, c3, c4, c5 = st.columns([3, 1, 1.2, 1.5, 2.2])
            with c1:
                safe_name = html.escape(doc["name"])
                err_note = (
                    f"<div style='color:#f87171;font-size:0.76rem;margin-top:2px;'>{html.escape(doc['error'])}</div>"
                    if doc.get("error")
                    else f"<div style='color:#64748b;font-size:0.75rem;'>Uploaded {doc['uploaded_at']} • {len(doc['chunks'])} chunks</div>"
                )
                st.markdown(
                    f"<div style='font-weight:600;color:#f8fafc;padding-top:4px;'>📄 {safe_name}</div>{err_note}",
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(f"<div style='padding-top:8px;color:#cbd5e1;'>{doc['num_pages']}</div>", unsafe_allow_html=True)
            with c3:
                st.markdown(f"<div style='padding-top:8px;color:#cbd5e1;'>{doc['size_label']}</div>", unsafe_allow_html=True)
            with c4:
                st.markdown(
                    f"<div style='padding-top:6px;'><span class='badge {badge_cls}'>● {status}</span></div>",
                    unsafe_allow_html=True,
                )
            with c5:
                act_a, act_b = st.columns(2)
                with act_a:
                    if status == "Completed":
                        if st.button("💬 Start Chat", key=f"start_chat_{doc_id}", type="primary", use_container_width=True):
                            st.session_state.selected_doc_id = doc_id
                            st.session_state.viewer_page = 1
                            st.session_state.pdf_page_jump = 1
                            st.session_state.active_page = "AI Chat"
                            st.rerun()
                    else:
                        st.button("⏳ Unavailable", key=f"unavail_{doc_id}", disabled=True, use_container_width=True)
                with act_b:
                    if st.button("🗑️ Remove", key=f"remove_doc_{doc_id}", use_container_width=True):
                        remove_document(doc_id)
                        st.rerun()

        st.markdown("<hr style='border-color:rgba(99,102,241,0.12);margin:0.35rem 0;'>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------
def render_home_page() -> None:
    """Render the Home page with hero welcome, upload box, KPI counters, and recent documents."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">✦ AI-Powered Document Intelligence</div>
            <h1 class="hero-title">Welcome to AI PDF Knowledge Chat</h1>
            <p class="hero-subtitle">
                Upload your documents and start asking questions. Extract text with PyPDF, index semantic vectors in FAISS,
                and get accurate, page-cited answers powered by Google Gemini.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_1, cta_2, cta_3 = st.columns([1.4, 1.4, 3.2])
    completed_count = sum(1 for d in st.session_state.documents.values() if d["status"] == "Completed")
    with cta_1:
        if st.button("💬 Open AI Chat Workspace", type="primary", use_container_width=True):
            st.session_state.active_page = "AI Chat"
            st.rerun()
    with cta_2:
        if st.button(f"📁 Manage Documents ({len(st.session_state.documents)})", use_container_width=True):
            st.session_state.active_page = "Documents"
            st.rerun()
    with cta_3:
        if completed_count > 0:
            st.caption(f"✅ {completed_count} document(s) indexed in FAISS and ready for questions.")

    render_kpi_counters()

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    render_pdf_uploader_section(key_prefix="home")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    render_documents_table(show_clear_all=True)


def render_dashboard_page() -> None:
    """Render the Dashboard analytics, status overview, and quick upload/launch center."""
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-heading">📊 Analytics &amp; Knowledge Dashboard</div>
            <div class="section-sub">Monitor uploaded PDFs, FAISS vector chunks, processing health, and jump straight into AI analysis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_counters()

    docs = list(st.session_state.documents.values())
    total_size = sum(d["size_bytes"] for d in docs)
    failed_count = sum(1 for d in docs if d["status"] == "Failed")

    d1, d2 = st.columns([1.25, 1])
    with d1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-heading">Upload Additional PDFs</div>
                <div class="section-sub">Add more PDF files anytime—existing indexed documents stay cached in FAISS.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_pdf_uploader_section(key_prefix="dashboard")
    with d2:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="section-heading">System &amp; Index Health</div>
                <div class="section-sub">Live status of your RAG pipeline</div>
                <p style="margin:0.4rem 0;color:#cbd5e1;">• <strong>Total Storage in Memory:</strong> {format_file_size(total_size)}</p>
                <p style="margin:0.4rem 0;color:#cbd5e1;">• <strong>FAISS Index Vectors:</strong> {st.session_state.faiss_index.ntotal if st.session_state.faiss_index else 0}</p>
                <p style="margin:0.4rem 0;color:#cbd5e1;">• <strong>Embedding Model:</strong> <code>{EMBEDDING_MODEL}</code></p>
                <p style="margin:0.4rem 0;color:#cbd5e1;">• <strong>Active LLM:</strong> <code>{st.session_state.chat_model}</code></p>
                <p style="margin:0.4rem 0;color:#cbd5e1;">• <strong>Failed Documents:</strong> {failed_count}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Launch AI Chat & PDF Viewer", type="primary", use_container_width=True):
            st.session_state.active_page = "AI Chat"
            st.rerun()

    render_documents_table(show_clear_all=True)


def render_documents_page() -> None:
    """Render the Documents management page."""
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-heading">📁 Document Manager</div>
            <div class="section-sub">Upload single or multiple PDFs, inspect page counts and processing status, remove files, or start chatting.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_pdf_uploader_section(key_prefix="docs_page")
    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    render_documents_table(show_clear_all=True)


def render_ai_chat_page() -> None:
    """Render the two-column AI Chat Workspace: Left = PDF List & Viewer, Right = Ask Questions Chat."""
    docs = list(st.session_state.documents.values())
    completed_docs = [d for d in docs if d["status"] == "Completed"]

    if not completed_docs:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-heading">💬 AI Chat Workspace</div>
                <div class="section-sub">Upload at least one PDF document below to unlock the integrated PDF Viewer and Gemini RAG Chat.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_pdf_uploader_section(key_prefix="chat_empty")
        return

    # Ensure valid selected_doc_id
    if not st.session_state.selected_doc_id or st.session_state.selected_doc_id not in {d["doc_id"] for d in completed_docs}:
        st.session_state.selected_doc_id = completed_docs[0]["doc_id"]
        st.session_state.viewer_page = 1

    left_col, right_col = st.columns([1.02, 1.38], gap="large")

    # ---------------- LEFT SIDE: PDF List, Selection, Info & PDF Viewer ----------------
    with left_col:
        st.markdown(
            "<div class='section-heading'>📄 Document Explorer &amp; PDF Viewer</div>",
            unsafe_allow_html=True,
        )

        doc_options = {d["doc_id"]: f"{d['name']} ({d['num_pages']} pages)" for d in completed_docs}
        selected_id = st.selectbox(
            "Select PDF to Preview",
            options=list(doc_options.keys()),
            index=list(doc_options.keys()).index(st.session_state.selected_doc_id),
            format_func=lambda k: doc_options[k],
            key="viewer_doc_selector",
        )
        if selected_id != st.session_state.selected_doc_id:
            st.session_state.selected_doc_id = selected_id
            st.session_state.viewer_page = 1
            st.session_state.pdf_page_jump = 1
            st.rerun()

        selected_doc = st.session_state.documents[st.session_state.selected_doc_id]
        total_pages = max(1, selected_doc["num_pages"])
        st.session_state.viewer_page = max(1, min(st.session_state.viewer_page, total_pages))
        st.session_state.pdf_page_jump = st.session_state.viewer_page

        def _prev_page() -> None:
            st.session_state.viewer_page = max(1, st.session_state.viewer_page - 1)
            st.session_state.pdf_page_jump = st.session_state.viewer_page

        def _next_page() -> None:
            st.session_state.viewer_page = min(total_pages, st.session_state.viewer_page + 1)
            st.session_state.pdf_page_jump = st.session_state.viewer_page

        def _jump_page() -> None:
            st.session_state.viewer_page = max(1, min(int(st.session_state.pdf_page_jump), total_pages))

        # Selected Document Info Card
        st.markdown(
            f"""
            <div class="glass-card" style="padding:0.85rem 1rem;margin-bottom:0.7rem;">
                <div style="font-weight:700;color:#f8fafc;font-size:0.95rem;">{html.escape(selected_doc['name'])}</div>
                <div style="font-size:0.8rem;color:#94a3b8;margin-top:0.25rem;">
                    Pages: <strong style="color:#bfdbfe;">{selected_doc['num_pages']}</strong> •
                    Size: <strong style="color:#bfdbfe;">{selected_doc['size_label']}</strong> •
                    Chunks: <strong style="color:#bfdbfe;">{len(selected_doc['chunks'])}</strong> •
                    Status: <span style="color:#4ade80;font-weight:700;">{selected_doc['status']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Page Navigation & Zoom Controls
        nav1, nav2, nav3, nav4, nav5, nav6 = st.columns([1, 1.15, 1, 0.85, 0.85, 0.9])
        with nav1:
            st.button(
                "◀ Prev",
                key="pdf_prev",
                use_container_width=True,
                disabled=st.session_state.viewer_page <= 1,
                on_click=_prev_page,
            )
        with nav2:
            st.number_input(
                "Page",
                min_value=1,
                max_value=total_pages,
                step=1,
                label_visibility="collapsed",
                key="pdf_page_jump",
                on_change=_jump_page,
            )
        with nav3:
            st.button(
                "Next ▶",
                key="pdf_next",
                use_container_width=True,
                disabled=st.session_state.viewer_page >= total_pages,
                on_click=_next_page,
            )
        with nav4:
            if st.button("➖", key="pdf_zoom_out", help="Zoom Out", use_container_width=True):
                st.session_state.viewer_zoom = max(0.5, round(st.session_state.viewer_zoom - 0.25, 2))
                st.rerun()
        with nav5:
            if st.button("➕", key="pdf_zoom_in", help="Zoom In", use_container_width=True):
                st.session_state.viewer_zoom = min(2.25, round(st.session_state.viewer_zoom + 0.25, 2))
                st.rerun()
        with nav6:
            if st.button(f"{int(st.session_state.viewer_zoom * 100)}%", key="pdf_zoom_reset", help="Reset Zoom to 100%", use_container_width=True):
                st.session_state.viewer_zoom = 1.0
                st.rerun()

        st.caption(f"Viewing Page **{st.session_state.viewer_page}** of **{total_pages}** • Zoom **{int(st.session_state.viewer_zoom * 100)}%**")

        # Render PDF page image inside dark frame
        try:
            png_bytes = render_pdf_page_png(
                selected_doc["raw_bytes"],
                st.session_state.viewer_page,
                st.session_state.viewer_zoom,
            )
            b64_img = base64.b64encode(png_bytes).decode("ascii")
            width_pct = int(st.session_state.viewer_zoom * 100)
            st.markdown(
                f"""
                <div class="pdf-viewer-frame">
                    <img src="data:image/png;base64,{b64_img}" style="width:{width_pct}%;min-width:260px;" alt="PDF Page Preview" />
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Could not render PDF page preview: {exc}")

        # Quick Uploaded PDF List & Inline Upload More
        with st.expander(f"📚 Uploaded PDFs ({len(completed_docs)}) & Add More"):
            for d in completed_docs:
                row_l, row_r = st.columns([3, 1])
                with row_l:
                    active_mark = "🟢 " if d["doc_id"] == st.session_state.selected_doc_id else "📄 "
                    st.write(f"{active_mark}**{d['name']}** ({d['num_pages']}p, {d['size_label']})")
                with row_r:
                    if st.button("View", key=f"quick_view_{d['doc_id']}", use_container_width=True):
                        st.session_state.selected_doc_id = d["doc_id"]
                        st.session_state.viewer_page = 1
                        st.session_state.pdf_page_jump = 1
                        st.rerun()
            more_files = st.file_uploader(
                "Upload additional PDFs",
                type=["pdf"],
                accept_multiple_files=True,
                key=f"chat_add_more_{st.session_state.uploader_key}",
            )
            if more_files:
                process_uploaded_files(more_files)

    # ---------------- RIGHT SIDE: Ask Questions & AI Chat Interface ----------------
    with right_col:
        conv = get_active_conversation()

        head_l, head_r1, head_r2, head_r3 = st.columns([2.2, 1, 1, 1.1])
        with head_l:
            st.markdown("<div class='section-heading' style='font-size:1.35rem;'>💬 Ask Questions</div>", unsafe_allow_html=True)
        with head_r1:
            if st.button("✨ New Chat", key="btn_new_chat", use_container_width=True):
                create_new_conversation([d["name"] for d in completed_docs])
                st.rerun()
        with head_r2:
            if st.button("🧹 Clear Chat", key="btn_clear_chat", use_container_width=True):
                conv["messages"] = []
                conv["title"] = "New Conversation"
                conv["updated_at"] = now_str()
                save_conversations_to_disk(st.session_state.conversations)
                st.rerun()
        with head_r3:
            txt_export = export_conversation_txt(conv)
            st.download_button(
                "⬇️ Save TXT",
                data=txt_export,
                file_name=f"ai_pdf_chat_{conv['chat_id']}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        # Search Scope, Page Filter & Gemini Model Controls
        opt1, opt2, opt3 = st.columns([1.3, 1.1, 1.1])
        with opt1:
            st.session_state.search_scope = st.selectbox(
                "Search Scope",
                options=["All Uploaded PDFs", "Selected PDF Only"],
                index=0 if st.session_state.search_scope == "All Uploaded PDFs" else 1,
                key="scope_select",
            )
        with opt2:
            st.session_state.page_filter_input = st.text_input(
                "Specific Pages (optional)",
                value=st.session_state.page_filter_input,
                placeholder="e.g. 2 or 1-4",
                key="page_filter_box",
            )
        with opt3:
            st.session_state.chat_model = st.selectbox(
                "Gemini Model",
                options=AVAILABLE_CHAT_MODELS,
                index=AVAILABLE_CHAT_MODELS.index(st.session_state.chat_model)
                if st.session_state.chat_model in AVAILABLE_CHAT_MODELS
                else 0,
                key="model_select",
            )

        # Additional Smart AI Study Tools
        with st.expander("⚡ AI Study Tools & PDF Comparison", expanded=False):
            t1, t2, t3 = st.columns(3)
            with t1:
                if st.button("📝 AI Summary", use_container_width=True):
                    run_study_action(
                        "AI Summary",
                        "Provide a clear, well-structured summary of this document based strictly on its contents, citing page numbers.",
                        target_doc_id=st.session_state.selected_doc_id,
                        page_filter=parse_page_filter(st.session_state.page_filter_input),
                    )
                    st.rerun()
                if st.button("❓ Important Questions", use_container_width=True):
                    run_study_action(
                        "Important Questions",
                        "Generate 6 important study/exam questions from this document along with concise grounded answers and page references.",
                        target_doc_id=st.session_state.selected_doc_id,
                        page_filter=parse_page_filter(st.session_state.page_filter_input),
                    )
                    st.rerun()
            with t2:
                if st.button("5️⃣ Summarize in 5 Points", use_container_width=True):
                    run_study_action(
                        "5-Point Summary",
                        "Summarize the core ideas of this document in exactly 5 numbered bullet points with page citations.",
                        target_doc_id=st.session_state.selected_doc_id,
                        page_filter=parse_page_filter(st.session_state.page_filter_input),
                    )
                    st.rerun()
                if st.button("📌 Extract Key Points", use_container_width=True):
                    run_study_action(
                        "Extract Key Points",
                        "Extract the most important facts, definitions, findings, and takeaways from this document with page citations.",
                        target_doc_id=st.session_state.selected_doc_id,
                        page_filter=parse_page_filter(st.session_state.page_filter_input),
                    )
                    st.rerun()
            with t3:
                if st.button("🌱 Simple English", use_container_width=True):
                    run_study_action(
                        "Simple English Summary",
                        "Explain what this document is about in very simple, beginner-friendly English so anyone can understand it, citing page numbers.",
                        target_doc_id=st.session_state.selected_doc_id,
                        page_filter=parse_page_filter(st.session_state.page_filter_input),
                    )
                    st.rerun()
                if st.button("🧠 Explain Difficult Topics", use_container_width=True):
                    run_study_action(
                        "Explain Difficult Topics",
                        "Identify the most complex or technical topics in this document and explain each one clearly with examples from the text and page citations.",
                        target_doc_id=st.session_state.selected_doc_id,
                        page_filter=parse_page_filter(st.session_state.page_filter_input),
                    )
                    st.rerun()

            if len(completed_docs) >= 2:
                st.markdown("<hr style='border-color:rgba(99,102,241,0.2);margin:0.6rem 0;'>", unsafe_allow_html=True)
                st.markdown("**🔄 Compare Two PDF Documents**")
                cmp1, cmp2, cmp3 = st.columns([1.2, 1.2, 1.4])
                doc_ids = [d["doc_id"] for d in completed_docs]
                with cmp1:
                    cmp_a = st.selectbox(
                        "First PDF",
                        options=doc_ids,
                        index=0,
                        format_func=lambda k: st.session_state.documents[k]["name"],
                        key="cmp_pdf_a",
                    )
                with cmp2:
                    cmp_b = st.selectbox(
                        "Second PDF",
                        options=doc_ids,
                        index=1,
                        format_func=lambda k: st.session_state.documents[k]["name"],
                        key="cmp_pdf_b",
                    )
                with cmp3:
                    cmp_focus = st.text_input(
                        "Comparison Focus (optional)",
                        placeholder="e.g. methodology, pricing, rules",
                        key="cmp_focus_input",
                    )
                if st.button("⚡ Compare Selected PDFs", type="primary", use_container_width=True):
                    if cmp_a == cmp_b:
                        st.warning("Please select two different PDFs to compare.")
                    else:
                        run_compare_two_pdfs(cmp_a, cmp_b, cmp_focus)
                        st.rerun()

        # Chat Conversation Area
        chat_box = st.container(height=430)
        with chat_box:
            if not conv["messages"]:
                st.markdown(
                    """
                    <div style="text-align:center;padding:3rem 1rem;color:#94a3b8;">
                        <div style="font-size:2.1rem;margin-bottom:0.5rem;">🤖</div>
                        <div style="font-size:1.05rem;font-weight:700;color:#e2e8f0;">Ready to Answer Questions About Your PDFs</div>
                        <div style="font-size:0.88rem;margin-top:0.35rem;">
                            Ask a question below, target specific pages, or use the AI Study Tools above.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                for msg in conv["messages"]:
                    if msg["role"] == "user":
                        safe_q = html.escape(msg["content"]).replace("\n", "<br>")
                        st.markdown(
                            f"""
                            <div class="chat-bubble-user">
                                <div class="chat-meta chat-meta-user">
                                    <span>👤 You</span>
                                    <span style="font-weight:500;opacity:0.78;">{msg.get('timestamp', '')}</span>
                                </div>
                                <div style="font-size:0.95rem;line-height:1.55;">{safe_q}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="chat-bubble-ai">
                                <div class="chat-meta chat-meta-ai">
                                    <span>✨ AI PDF Assistant</span>
                                    <span style="font-weight:500;opacity:0.78;">{msg.get('timestamp', '')}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.markdown(msg["content"])

                        sources = msg.get("sources") or []
                        if sources:
                            chips_html = "".join(
                                f"<span class='source-chip'>📄 {html.escape(s['doc_name'])} • Page {s['page']}</span>"
                                for s in sources
                            )
                            st.markdown(chips_html, unsafe_allow_html=True)
                            with st.expander("View Retrieved PDF Context Snippets"):
                                for s in sources:
                                    st.markdown(
                                        f"**{s['doc_name']} — Page {s['page']}** (Similarity: `{s['score']}`)\n\n"
                                        f"> {s['snippet']}"
                                    )

                        render_copy_button(msg["content"], key=msg.get("id", str(uuid.uuid4())[:6]))

        # Chat Input Form (Enter or Send button)
        with st.form("chat_question_form", clear_on_submit=True):
            inp_col, btn_col = st.columns([5, 1.15])
            with inp_col:
                user_question = st.text_input(
                    "Ask a question about your uploaded PDFs...",
                    placeholder="Ask anything from your PDFs (e.g., 'What are the key conclusions on page 3?')",
                    label_visibility="collapsed",
                    key="chat_question_input",
                )
            with btn_col:
                submitted = st.form_submit_button("Send ➤", type="primary", use_container_width=True)

        if submitted and user_question.strip():
            handle_user_chat_question(user_question)
            st.rerun()


def render_chat_history_page() -> None:
    """Render the saved Chat History manager."""
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-heading">🕘 Chat History</div>
            <div class="section-sub">Reopen previous conversations, inspect linked documents, download transcripts, or start a new session.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_a, top_b = st.columns([1.4, 4])
    with top_a:
        if st.button("✨ Start New Conversation", type="primary", use_container_width=True):
            completed_names = [
                d["name"] for d in st.session_state.documents.values() if d["status"] == "Completed"
            ]
            create_new_conversation(completed_names)
            st.session_state.active_page = "AI Chat"
            st.rerun()

    convs = st.session_state.conversations
    if not convs:
        st.info("No saved conversations yet.")
        return

    sorted_convs = sorted(convs.values(), key=lambda c: c.get("updated_at", ""), reverse=True)
    for conv in sorted_convs:
        cid = conv["chat_id"]
        msg_count = len(conv.get("messages", []))
        docs_list = ", ".join(conv.get("doc_names", [])) or "No documents linked"
        is_current = cid == st.session_state.active_chat_id

        with st.container():
            c1, c2, c3, c4 = st.columns([3.2, 1.1, 1.1, 1.1])
            with c1:
                current_badge = " <span class='badge badge-completed'>Active</span>" if is_current else ""
                st.markdown(
                    f"<div style='font-weight:700;color:#f8fafc;'>💬 {html.escape(conv.get('title', 'Conversation'))}{current_badge}</div>"
                    f"<div style='font-size:0.8rem;color:#94a3b8;margin-top:2px;'>"
                    f"Messages: {msg_count} • Updated: {conv.get('updated_at', '')} • Docs: {html.escape(docs_list)}</div>",
                    unsafe_allow_html=True,
                )
            with c2:
                if st.button("Open Chat", key=f"open_hist_{cid}", type="primary", use_container_width=True):
                    st.session_state.active_chat_id = cid
                    st.session_state.active_page = "AI Chat"
                    st.rerun()
            with c3:
                st.download_button(
                    "Export TXT",
                    data=export_conversation_txt(conv),
                    file_name=f"chat_{cid}.txt",
                    mime="text/plain",
                    key=f"dl_hist_{cid}",
                    use_container_width=True,
                )
            with c4:
                if st.button("Delete", key=f"del_hist_{cid}", use_container_width=True):
                    del st.session_state.conversations[cid]
                    if st.session_state.active_chat_id == cid:
                        st.session_state.active_chat_id = None
                    save_conversations_to_disk(st.session_state.conversations)
                    st.rerun()
            st.markdown("<hr style='border-color:rgba(99,102,241,0.14);margin:0.45rem 0;'>", unsafe_allow_html=True)


def render_about_page() -> None:
    """Render the About page detailing the RAG architecture and technology stack."""
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-heading">ℹ️ About AI PDF Knowledge Chat</div>
            <div class="section-sub">A full-stack Retrieval-Augmented Generation (RAG) web application for intelligent PDF interaction.</div>
            <p style="color:#cbd5e1;line-height:1.7;">
                <strong>AI PDF Knowledge Chat</strong> lets students, researchers, and professionals upload single or multiple PDF documents,
                automatically extract and index text locally using <strong>FAISS</strong>, and ask natural-language questions powered by
                <strong>Google Gemini</strong>—with strict document grounding and page-level source citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-heading">⚙️ Technology Stack</div>
                <ul style="color:#cbd5e1;line-height:1.8;margin-top:0.5rem;">
                    <li><strong>Frontend &amp; UI:</strong> Streamlit + Custom HTML/CSS</li>
                    <li><strong>Backend:</strong> Python</li>
                    <li><strong>PDF Text Extraction:</strong> PyPDF (<code>pypdf</code>)</li>
                    <li><strong>PDF Page Rendering:</strong> PyPDFium2 + Pillow</li>
                    <li><strong>Vector Database:</strong> FAISS (<code>faiss-cpu</code>)</li>
                    <li><strong>Embeddings:</strong> Gemini Embedding API (<code>gemini-embedding-001</code>)</li>
                    <li><strong>LLM Answering:</strong> Google Gemini API (<code>google-genai</code>)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-heading">🔄 RAG Architecture Workflow</div>
                <ol style="color:#cbd5e1;line-height:1.8;margin-top:0.5rem;">
                    <li>Upload and validate PDF documents.</li>
                    <li>Extract text page-by-page while preserving page numbers.</li>
                    <li>Split text into overlapping semantic chunks with metadata.</li>
                    <li>Generate vector embeddings via Gemini Embedding API.</li>
                    <li>Store normalized vectors in a FAISS similarity index.</li>
                    <li>Retrieve top matching document chunks for each question.</li>
                    <li>Generate grounded, cited answers with Google Gemini.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_help_page() -> None:
    """Render the Help & API Configuration Guide page."""
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-heading">❓ Help &amp; User Guide</div>
            <div class="section-sub">Step-by-step instructions for setting up your Gemini API key and using every feature.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    h1, h2 = st.columns(2)
    with h1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-heading">🔑 1. Configure Gemini API Key</div>
                <ol style="color:#cbd5e1;line-height:1.8;">
                    <li>Get a free API key from Google AI Studio.</li>
                    <li>Copy <code>.env.example</code> to <code>.env</code> in the project folder.</li>
                    <li>Replace <code>your_api_key_here</code> with your actual key:<br>
                        <code>GEMINI_API_KEY=AIza...</code></li>
                    <li>Restart the Streamlit app so the key loads securely.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-heading">💡 2. Tips for Best Results</div>
                <ul style="color:#cbd5e1;line-height:1.8;">
                    <li>Upload text-based PDFs (scanned image-only PDFs cannot be extracted without OCR).</li>
                    <li>Use <strong>Search Scope</strong> to query all uploaded PDFs or focus on one PDF.</li>
                    <li>Enter <strong>Specific Pages</strong> (e.g., <code>3</code> or <code>2-5</code>) to target exact pages.</li>
                    <li>Use <strong>AI Study Tools</strong> for 5-point summaries, simple English explanations, or comparing two PDFs.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Configure Streamlit app and route to the active page."""
    st.set_page_config(
        page_title="AI PDF Knowledge Chat",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    init_session_state()
    render_brand_and_navbar()

    page = st.session_state.active_page
    if page == "Home":
        render_home_page()
    elif page == "Dashboard":
        render_dashboard_page()
    elif page == "Documents":
        render_documents_page()
    elif page == "AI Chat":
        render_ai_chat_page()
    elif page == "Chat History":
        render_chat_history_page()
    elif page == "About":
        render_about_page()
    elif page == "Help":
        render_help_page()
    else:
        render_home_page()


if __name__ == "__main__":
    main()
