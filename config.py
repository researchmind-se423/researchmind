"""Central settings. Keys are read from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
# OpenAlex answers faster and more reliably ("polite pool") when requests carry a contact e-mail.
OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "")

# Free-tier models change over time; they can be overridden in .env.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")  # gemini | groq
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Seconds an LLM request may take before it is cancelled and retried (a hung connection otherwise
# blocks the whole pipeline).
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "90"))
# Papers the Reader extracts at the same time (each one is a separate LLM request).
READER_WORKERS = int(os.getenv("READER_WORKERS", "3"))
# Fallback model on the same key: free-tier limits are counted per model.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Models the user can pick in the app: id -> llm.py provider, names, and the free-tier requests per
# day. The limits are estimates for the usage counter (the APIs do not report what is left) and can
# be overridden in .env, e.g. LIMIT_GEMINI_FLASH=20.
MODELS = {
    "gemini-flash": {"provider": "gemini", "name": "Gemini 3.5 Flash", "short": "Gemini Flash",
                     "about": "Balanced speed and reasoning", "limit": int(os.getenv("LIMIT_GEMINI_FLASH", "20"))},
    "gemini-lite": {"provider": "gemini_lite", "name": "Gemini 3.5 Flash-Lite", "short": "Flash-Lite",
                    "about": "Fastest, separate quota", "limit": int(os.getenv("LIMIT_GEMINI_LITE", "20"))},
    "gpt-oss": {"provider": "groq", "name": "GPT-OSS 120B (Groq)", "short": "GPT-OSS 120B",
                "about": "Open-weight model on Groq, large daily quota", "limit": int(os.getenv("LIMIT_GROQ", "1000"))},
}
PROVIDER_TO_MODEL = {m["provider"]: mid for mid, m in MODELS.items()}

EMBEDDING_MODEL =os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

MAX_PAPERS = int(os.getenv("MAX_PAPERS", "8"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))

# Summary length presets: target words, thematic sections, passages given to the Writer and
# Reader evidence passages taken per paper.
SUMMARY_LENGTHS = {
    "short": {"words": "250-350", "themes": 0, "passages": 20, "evidence_per_paper": 2},
    "medium": {"words": "550-700", "themes": 2, "passages": 36, "evidence_per_paper": 3},
    "long": {"words": "900-1100", "themes": 3, "passages": 48, "evidence_per_paper": 4},
}
SUMMARY_LENGTH = os.getenv("SUMMARY_LENGTH", "medium")
