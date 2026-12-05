"""Testlerde embedding modeli indirilmez/yüklenmez: hashing yedeği ve geçici cache kullanılır."""
import pytest

import rag


@pytest.fixture(autouse=True)
def _offline_embedder(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "_CACHE", tmp_path / "emb")
    (tmp_path / "emb").mkdir()
    monkeypatch.setattr(rag, "_EMBEDDER", rag.Embedder(use_model=False))
