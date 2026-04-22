from pathlib import Path

from langchain_core.documents import Document

from app.rag import load_and_chunk_kb, retrieve_context


class DummyRetriever:
    def __init__(self, docs):
        self._docs = docs

    def invoke(self, query):
        _ = query
        return self._docs


def test_load_and_chunk_kb(tmp_path: Path):
    kb_file = tmp_path / "kb.md"
    kb_file.write_text(
        "# AutoStream\n\n## Plans\n\n### Pro Plan\n- Price: $79/month\n",
        encoding="utf-8",
    )

    chunks = load_and_chunk_kb(str(kb_file))

    assert len(chunks) >= 1
    assert "Pro Plan" in chunks[-1].page_content


def test_retrieve_context_combines_docs():
    retriever = DummyRetriever(
        [
            Document(page_content="Pro plan is $79/month."),
            Document(page_content="Refunds are available for 7 days."),
        ]
    )

    context = retrieve_context("pricing", retriever)

    assert "$79" in context
    assert "7 days" in context
