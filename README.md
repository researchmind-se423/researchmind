# ResearchMind

SE423 (Introduction to Agent AI) projesi: bir araştırma sorusu için makale bulan ve
atıflı literatür özeti üreten çok ajanlı sistem.

Ekip: Azra Er, Batuhan Yılmaz. Teslim: 25 Aralık 2026.

## Durum

| Adım | Durum |
|---|---|
| 0: Kurulum, ortak şema, LLM katmanı | Bitti |
| 1: Planner -> Search -> Writer akışı | Kod hazır, gerçek LLM ile henüz denenmedi |
| 2: Search geliştirme | Kısmen (OpenAlex, tekrar ayıklama, sıralama) |
| 3-4: PDF, RAG, Reader, Comparison | Başlanmadı |
| 5: Writer + Critic doğrulama döngüsü | Başlanmadı |
| 6-8: Arayüz, değerlendirme, rapor | Başlanmadı |

## Kurulum (Windows)

Python 3.12 gerekir (`py install 3.12`).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`.env` dosyasına kendi anahtarlarınızı yazın: Gemini (aistudio.google.com) ve
Groq (console.groq.com). `.env` dosyasını asla commit etmeyin.

## Çalıştırma

```powershell
.\.venv\Scripts\python.exe main.py "araştırma sorusu"
.\.venv\Scripts\python.exe -m pytest -q
```

## Yapı

- `state.py`: ajanların ortak veri şeması (değiştirmeden önce birbirinize haber verin)
- `llm.py`: Gemini/Groq tek arayüzü, cache ve yedek sağlayıcı
- `graph.py`: LangGraph iş akışı
- `agents/`: ajanlar
- `tools/`: OpenAlex, Semantic Scholar, arXiv istemcileri
- `tests/`: ağ ve anahtar gerektirmeyen testler

## Bilinen kısıtlar

- Windows Uygulama Denetimi bazı native dosyaları engelleyebiliyor: `chromadb`,
  `faiss-cpu`, `arxiv`, `sentence-transformers` kullanılmıyor. Vektör araması numpy ile
  yapılacak, embedding doğrudan `transformers` ile.
- arXiv arama API'si geliştirme sırasında 403, Semantic Scholar anahtarsız 429 verdi.
  Ana arama kaynağı OpenAlex.
- Her makalenin indirilebilir PDF'i yok; bu durumda özet kullanılacak.

## Çalışma düzeni

`main` dalına doğrudan yazmayın. Kendi dalınızda çalışın (`azra/...`, `batuhan/...`)
ve pull request ile birleştirin.
