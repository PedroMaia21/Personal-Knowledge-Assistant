"""
Unit tests for production retrieval ordering (SearchRetriever -> semantic_search).

Production retrieval is distance-only: the heuristic reranker is no longer
applied (see data/evaluation/reranker_offline_eval_report.md).

Isolation
---------
src.retrieval.search constructs a module-level ChromaClient() and
EmbeddingClient() at import time, and ChromaClient() opens ./chroma_db.
These tests replace src.core.chroma_client, src.core.embedding_client and
src.models.llm with in-memory fakes in sys.modules BEFORE importing
search/adapters, so no ChromaDB store is ever opened and Ollama is never
called. The fake default clients raise if they are ever used.
"""

import importlib
import sys
import types

import pytest

from src.utils.reranker import rerank

LONG = "word " * 50          # >= MIN_WORDS: no size penalty in the reranker
SHORT = "word " * 5          # <  MIN_WORDS: the reranker would penalise it

FRESH = ("src.retrieval.search", "src.assistant.adapters", "src.assistant.rag_assistant")


# ── Fakes ───────────────────────────────────────────────────

class FakeCollection:
    """Returns stored rows in the given (ascending distance) order, like ChromaDB."""

    def __init__(self, rows):
        self.rows = rows             # list of (id, text, metadata, distance)
        self.calls = []

    def query(self, query_embeddings, n_results, include):
        self.calls.append({"query_embeddings": query_embeddings,
                           "n_results": n_results, "include": include})
        rows = self.rows[:n_results]
        return {"ids": [[r[0] for r in rows]], "documents": [[r[1] for r in rows]],
                "metadatas": [[r[2] for r in rows]], "distances": [[r[3] for r in rows]]}


class FakeChroma:
    def __init__(self, rows):
        self.collection = FakeCollection(rows)

    def get_collection(self):
        return self.collection


class FakeEmbedding:
    def __init__(self):
        self.texts = []

    def generate(self, text):
        self.texts.append(text)
        return [0.1, 0.2, 0.3]


class FakeLLM:
    def generate(self, prompt):
        return "fake answer"


def _forbidden_module(name, cls_name):
    mod = types.ModuleType(name)

    class Forbidden:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, attr):
            raise AssertionError(f"default {cls_name} used: {attr}")

    Forbidden.__name__ = cls_name
    setattr(mod, cls_name, Forbidden)
    return mod


@pytest.fixture
def mods(monkeypatch):
    """Imports search/adapters/rag_assistant against fake client modules; cleans up after."""
    monkeypatch.setitem(sys.modules, "src.core.chroma_client",
                        _forbidden_module("src.core.chroma_client", "ChromaClient"))
    monkeypatch.setitem(sys.modules, "src.core.embedding_client",
                        _forbidden_module("src.core.embedding_client", "EmbeddingClient"))
    llm = types.ModuleType("src.models.llm")
    llm.generate_chat_response = lambda *a, **k: pytest.fail("real LLM called")
    monkeypatch.setitem(sys.modules, "src.models.llm", llm)

    saved = {n: sys.modules.pop(n) for n in FRESH if n in sys.modules}
    try:
        yield types.SimpleNamespace(
            search=importlib.import_module("src.retrieval.search"),
            adapters=importlib.import_module("src.assistant.adapters"),
            rag=importlib.import_module("src.assistant.rag_assistant"),
        )
    finally:
        # Drop the fake-backed modules and parent-package attributes so no
        # later import in the session sees them; restore any originals.
        for n in FRESH:
            sys.modules.pop(n, None)
            parent, _, child = n.rpartition(".")
            if parent in sys.modules and hasattr(sys.modules[parent], child):
                delattr(sys.modules[parent], child)
        sys.modules.update(saved)
        for n, m in saved.items():
            parent, _, child = n.rpartition(".")
            if parent in sys.modules:
                setattr(sys.modules[parent], child, m)


def row(src, idx, dist, text=LONG):
    return (f"{src}_ch{idx}", text, {"source": src, "chunk_index": idx}, dist)


def ids(chunks):
    return [c["id"] for c in chunks]


# a.md#0 is the closest; b.md#0/#1 are adjacent, so the reranker's continuity
# bonus (+0.15 each) would lift them above a.md#0.
COMPETING_PAIR = [row("a.md", 0, 0.10), row("b.md", 0, 0.15), row("b.md", 1, 0.20)]


# ── Tests ───────────────────────────────────────────────────

def test_retriever_returns_distance_order_not_reranked(mods):
    chroma, emb = FakeChroma(COMPETING_PAIR), FakeEmbedding()
    retriever = mods.adapters.SearchRetriever(embedding_client=emb, chroma_client=chroma)

    chunks = retriever.retrieve("question?", k=3)

    assert ids(chunks) == ["a.md_ch0", "b.md_ch0", "b.md_ch1"]
    assert [c["distance"] for c in chunks] == sorted(c["distance"] for c in chunks)
    # The fixture discriminates: the reranker would have changed rank 1.
    assert ids(rerank(chunks))[0] == "b.md_ch0"


def test_short_chunk_is_not_demoted(mods):
    rows = [row("a.py", 0, 0.10, SHORT), row("b.py", 0, 0.12)]
    retriever = mods.adapters.SearchRetriever(embedding_client=FakeEmbedding(),
                                              chroma_client=FakeChroma(rows))
    chunks = retriever.retrieve("q", k=2)
    assert ids(chunks) == ["a.py_ch0", "b.py_ch0"]
    assert ids(rerank(chunks))[0] == "b.py_ch0"     # the reranker would demote it


def test_retriever_uses_k_and_injected_clients(mods):
    chroma, emb = FakeChroma(COMPETING_PAIR), FakeEmbedding()
    retriever = mods.adapters.SearchRetriever(embedding_client=emb, chroma_client=chroma)

    chunks = retriever.retrieve("which file?", k=2)

    assert len(chunks) == 2
    assert chroma.collection.calls == [{"query_embeddings": [[0.1, 0.2, 0.3]], "n_results": 2,
                                        "include": ["documents", "metadatas", "distances"]}]
    assert emb.texts == ["which file?"]


def test_retriever_output_format_is_semantic_search_format(mods):
    retriever = mods.adapters.SearchRetriever(embedding_client=FakeEmbedding(),
                                              chroma_client=FakeChroma(COMPETING_PAIR))
    first = retriever.retrieve("q", k=3)[0]
    assert set(first) == {"id", "text", "metadata", "distance", "similarity_score"}
    assert "rerank_scores" not in first
    assert first["metadata"] == {"source": "a.md", "chunk_index": 0}
    assert first["similarity_score"] == pytest.approx(0.90)


def test_rag_assistant_context_and_sources_follow_distance_order(mods):
    assistant = mods.rag.RAGAssistant(
        retriever=mods.adapters.SearchRetriever(embedding_client=FakeEmbedding(),
                                                chroma_client=FakeChroma(COMPETING_PAIR)),
        prompt_builder=mods.adapters.PromptBuilder(),
        llm_client=FakeLLM(),
    )
    result = assistant.ask("q", k=3)
    assert result["sources"] == [{"file": "a.md", "chunk_index": 0},
                                 {"file": "b.md", "chunk_index": 0},
                                 {"file": "b.md", "chunk_index": 1}]
    assert "[1] Source: a.md (chunk 0)" in result["prompt"]


def test_reranked_search_still_available_for_evaluation(mods):
    chunks = mods.search.semantic_search_reranked(
        "q", top_k=3, embedding_client=FakeEmbedding(), chroma_client=FakeChroma(COMPETING_PAIR))
    assert ids(chunks)[0] == "b.md_ch0" and "rerank_scores" in chunks[0]
