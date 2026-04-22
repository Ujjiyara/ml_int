from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.rag import get_or_create_vectorstore, load_and_chunk_kb


def main() -> None:
    chunks = load_and_chunk_kb(settings.kb_path)
    get_or_create_vectorstore(chunks=chunks)
    print(f"Knowledge base ingested successfully from {settings.kb_path}.")


if __name__ == "__main__":
    main()
