from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import MarkdownHeaderTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import require_google_key, settings


def load_and_chunk_kb(kb_path: str) -> List[Document]:
    headers_to_split_on = [
        ("#", "section_h1"),
        ("##", "section_h2"),
        ("###", "section_h3"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )

    content = Path(kb_path).read_text(encoding="utf-8")
    return splitter.split_text(content)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    model = settings.embedding_model
    if model in {
        "models/text-embedding-004",
        "text-embedding-004",
        "models/embedding-001",
        "embedding-001",
        "gemini-embedding-001",
    }:
        model = "models/gemini-embedding-001"

    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=require_google_key(),
    )


def get_or_create_vectorstore(
    chunks: Optional[List[Document]] = None,
    persist_directory: Optional[str] = None,
) -> Chroma:
    vectorstore = Chroma(
        collection_name="autostream_kb",
        embedding_function=get_embeddings(),
        persist_directory=persist_directory or settings.chroma_db_path,
    )

    count = 0
    try:
        count = vectorstore._collection.count()  # pylint: disable=protected-access
    except Exception:
        count = 0

    if chunks and count == 0:
        vectorstore.add_documents(chunks)

    return vectorstore


def build_retriever(vectorstore: Chroma, k: int = 3):
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve_context(query: str, retriever) -> str:
    docs = retriever.invoke(query)
    return "\n\n---\n\n".join([doc.page_content for doc in docs])


_retriever_cache = None


def get_runtime_retriever():
    global _retriever_cache

    if _retriever_cache is not None:
        return _retriever_cache

    vectorstore = get_or_create_vectorstore()

    needs_ingest = False
    try:
        needs_ingest = vectorstore._collection.count() == 0  # pylint: disable=protected-access
    except Exception:
        needs_ingest = True

    if needs_ingest:
        chunks = load_and_chunk_kb(settings.kb_path)
        if not chunks:
            raise RuntimeError(f"No chunks found in KB file: {settings.kb_path}")
        vectorstore.add_documents(chunks)

    _retriever_cache = build_retriever(vectorstore)
    return _retriever_cache
