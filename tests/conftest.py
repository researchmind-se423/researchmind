"""Tests never download or load the embedding model: the hashing fallback and a temporary cache are used."""
import pytest

import rag


@pytest.fixture(autouse=True)
def _offline_embedder(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "_CACHE", tmp_path / "emb")
    (tmp_path / "emb").mkdir()
    monkeypatch.setattr(rag, "_EMBEDDER", rag.Embedder(use_model=False))
