import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: Optional[str]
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
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    chroma_db_path=os.getenv("CHROMA_DB_PATH", "./chroma_db"),
    kb_path=os.getenv("KB_PATH", "./knowledge_base/autostream_kb.md"),
    llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    debug_mode=_to_bool(os.getenv("DEBUG_MODE"), default=False),
)


def require_openai_key() -> str:
    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Add it to your .env file before running the app."
        )
    return settings.openai_api_key
