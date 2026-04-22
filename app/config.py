import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    google_api_key: Optional[str]
    chroma_db_path: str
    kb_path: str
    llm_model: str
    embedding_model: str
    debug_mode: bool


def _to_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


settings = Settings(
    google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
    chroma_db_path=os.getenv("CHROMA_DB_PATH", "./chroma_db"),
    kb_path=os.getenv("KB_PATH", "./knowledge_base/autostream_kb.md"),
    llm_model=os.getenv("LLM_MODEL", "gemini-1.5-flash"),
    embedding_model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"),
    debug_mode=_to_bool(os.getenv("DEBUG_MODE"), default=False),
)


def require_google_key() -> str:
    if not settings.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY (or GEMINI_API_KEY) is not set. Add it to your .env file before running the app."
        )
    return settings.google_api_key
