"""RAG katmanı: chunk embedding'leri ve numpy ile kosinüs benzerliği araması.

ChromaDB / FAISS Windows Uygulama Denetimi yüzünden kullanılamıyor; birkaç yüz chunk için
numpy matris çarpımı fazlasıyla hızlı. Embedding modeli `transformers` ile doğrudan yüklenir
(BGE: CLS pooling + L2 normalize). Model yüklenemezse sözcük tabanlı (hashing) yedeğe geçilir,
böylece akış durmaz; hangi yöntemin kullanıldığı `Embedder.backend` ile görülür.
"""
import hashlib
import re

import numpy as np

import config
from state import Chunk

_CACHE = config.CACHE_DIR / "emb"
_CACHE.mkdir(exist_ok=True)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_HASH_DIM = 2048


def _hash_embed(texts: list[str]) -> np.ndarray:
    """Yedek: sözcük ve ikili sözcük öbeklerini sabit boyutlu vektöre hash'ler (TF, L2 normalize)."""
    out = np.zeros((len(texts), _HASH_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        words = re.findall(r"[a-z0-9]{2,}", t.lower())
        for tok in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
            h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
            out[i, h % _HASH_DIM] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-9)


class Embedder:
    def __init__(self, model_name: str = config.EMBEDDING_MODEL, use_model: bool = True):
        self.model_name = model_name
        self.backend = "transformers"
        self._tok = self._model = None
        if use_model:
            self._load()
        else:  # testler ve hızlı deneme için: model yüklemeden hashing
            self.backend = "hashing (model kapalı)"
        self._dir = _CACHE / hashlib.sha256(self.backend.split(" ")[0].encode()
                                            + model_name.encode()).hexdigest()[:16]
        self._dir.mkdir(exist_ok=True)

    def _load(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).eval()
        except Exception as e:  # paket engelli / model indirilemedi
            self.backend = f"hashing (transformers yüklenemedi: {type(e).__name__})"

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            return _hash_embed(texts)
        import torch

        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                batch = self._tok(texts[i:i + 16], padding=True, truncation=True,
                                  max_length=512, return_tensors="pt")
                cls = self._model(**batch).last_hidden_state[:, 0]
                vecs.append(torch.nn.functional.normalize(cls, dim=-1).numpy())
        return np.vstack(vecs).astype(np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Metinleri embed eder; daha önce hesaplananlar diskten okunur."""
        paths = [self._dir / f"{hashlib.sha256(t.encode('utf-8')).hexdigest()}.npy" for t in texts]
        missing = [i for i, p in enumerate(paths) if not p.exists()]
        if missing:
            new = self._encode([texts[i] for i in missing])
            for i, v in zip(missing, new):
                np.save(paths[i], v)
        return np.vstack([np.load(p) for p in paths]) if texts else np.zeros((0, 1), np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        prefix = BGE_QUERY_PREFIX if self._model is not None and "bge" in self.model_name.lower() else ""
        return self.embed([prefix + query])[0]


_EMBEDDER: Embedder | None = None


def get_embedder() -> Embedder:
    """Model bir kez yüklenir (birkaç saniye sürer), sonra tekrar kullanılır."""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = Embedder()
    return _EMBEDDER


class VectorStore:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.embedder = embedder or get_embedder()
        self.chunks = list(chunks)
        self.matrix = self.embedder.embed([c.text for c in self.chunks])

    def search(self, query: str, k: int = 5, paper_id: str | None = None) -> list[tuple[Chunk, float]]:
        """Sorguya en benzer k chunk'ı (skorla) döndürür; paper_id verilirse o makaleyle sınırlar."""
        if not self.chunks:
            return []
        scores = self.matrix @ self.embedder.embed_query(query)
        idx = [i for i in np.argsort(-scores)
               if paper_id is None or self.chunks[i].paper_id == paper_id]
        return [(self.chunks[i], float(scores[i])) for i in idx[:k]]
