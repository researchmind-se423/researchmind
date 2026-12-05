"""Tests never download or load the embedding model: the hashing fallback and a temporary cache are used."""
import pytest

import llm
import rag


@pytest.fixture(autouse=True)
def _offline_embedder(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "_CACHE", tmp_path / "emb")
    (tmp_path / "emb").mkdir()
    monkeypatch.setattr(rag, "_EMBEDDER", rag.Embedder(use_model=False))


@pytest.fixture(autouse=True)
def _temp_usage_file(tmp_path, monkeypatch):
    """Fake LLM calls in tests must not count against the real daily usage."""
    monkeypatch.setattr(llm, "_USAGE", tmp_path / "usage.json")
