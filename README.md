# ResearchMind

SE423 (Introduction to Agent AI) projesi: bir araştırma sorusu için makale bulan ve
atıflı literatür özeti üreten çok ajanlı sistem.

Ekip: Azra Er, Batuhan Yılmaz. Teslim: 25 Aralık 2026.

## Durum

| Adım | Durum |
|---|---|
| 0: Kurulum, ortak şema, LLM katmanı | Bitti |
| 1: Planner -> Search -> Writer akışı | Bitti, Gemini ile uçtan uca denendi (~1 dk) |
| 2: Search geliştirme | Bitti (OpenAlex, başlığa göre tekrar ayıklama, anlamsal + sözcük sıralaması, atıf bonusu, limit yönetimi) |
| 3-4: PDF, RAG, Reader, Comparison | Bitti, gerçek LLM ile denendi |
| 5: Writer + Critic doğrulama döngüsü | Bitti, gerçek LLM ile denendi (örnek soruda 6/9 -> 1 revizyonla 9/9 destekli iddia) |
| 6: Streamlit arayüzü | Bitti (canlı ilerleme, sekmeler, numaralı atıflar, Markdown rapor indirme) |
| 7: Değerlendirme | Bitti: `eval/` (6 soru; sonuçlar `eval/results/20261205-1151/summary.md`). Elle tarama süresi ve elle iddia kontrolü ekipçe doldurulacak |
| 8: Rapor | Başlanmadı |

## Kurulum (Windows)

Python 3.12 gerekir (`py install 3.12`).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`.env` dosyasına kendi anahtarlarınızı yazın: Gemini (aistudio.google.com) zorunlu,
Groq (console.groq.com) isteğe bağlı. `.env` dosyasını asla commit etmeyin.

Gemini 2.5 modelleri yeni hesaplara kapalı; varsayılan `gemini-3.5-flash`, yedek
`gemini-3.5-flash-lite` (aynı anahtar, ayrı kota). Groq anahtarı yoksa da bir yedek olur.

## Çalıştırma

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe main.py "araştırma sorusu"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m eval.run_eval            # değerlendirme (6 soru, ~10-15 dk)
```

İlk soru 1-3 dakika sürer (PDF indirme, embedding, LLM çağrıları); sonuçlar `cache/`
altına yazıldığı için aynı soru tekrarlandığında çok daha hızlıdır. Semantic Scholar
anahtarsız kullanıldığında çoğu zaman limite takılır; bu durumda atlanır, bu yüzden aynı
sorunun aday makaleleri çalıştırmadan çalıştırmaya biraz değişebilir.

## Yapı

- `state.py`: ajanların ortak veri şeması (değiştirmeden önce birbirinize haber verin)
- `llm.py`: Gemini/Groq tek arayüzü, cache ve yedek sağlayıcı
- `rag.py`: embedding (`transformers`, BGE) + numpy kosinüs araması, disk cache
- `app.py`: Streamlit arayüzü; `report.py`: numaralı atıflar ve Markdown rapor
- `graph.py`: LangGraph iş akışı (Planner -> Search -> Ingest -> Reader -> Comparison -> Writer <-> Critic)
- `agents/`: ajanlar
- `tools/`: OpenAlex, Semantic Scholar, arXiv istemcileri; `pdf_parser.py` PDF indirme,
  bölümleme ve chunk'lama
- `tests/`: ağ ve anahtar gerektirmeyen testler

## Bilinen kısıtlar

- Windows Uygulama Denetimi bazı native dosyaları engelleyebiliyor: `chromadb`,
  `faiss-cpu`, `arxiv`, `sentence-transformers` kullanılmıyor. Vektör araması numpy ile,
  embedding doğrudan `transformers` ile yapılıyor (CPU torch:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`). Model ilk
  çalıştırmada indirilir; yüklenemezse sözcük tabanlı hashing yedeğine geçilir.
- GROBID Java sunucusu gerektirdiği için kullanılmıyor; bölüm başlıkları PyMuPDF metninden
  kurallarla bulunuyor.
- arXiv arama API'si geliştirme sırasında 403, Semantic Scholar anahtarsız 429 verdi.
  Ana arama kaynağı OpenAlex.
- Her makalenin indirilebilir PDF'i yok; bu durumda özet kullanılacak.

## Çalışma düzeni

`main` dalına doğrudan yazmayın. Kendi dalınızda çalışın (`azra/...`, `batuhan/...`)
ve pull request ile birleştirin.
