"""Merkezi ayarlar. Anahtarlar .env dosyasından okunur."""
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

# Ücretsiz katman modelleri değişebilir; .env ile geçersiz kılınabilir.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")  # gemini | groq
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Aynı anahtarla yedek model: ücretsiz katmanda limitler model başına ayrı tutulur.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

MAX_PAPERS = int(os.getenv("MAX_PAPERS", "6"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))
