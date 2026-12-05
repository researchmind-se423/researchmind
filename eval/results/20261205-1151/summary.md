# ResearchMind değerlendirme sonuçları

Tarih: 2026-12-05 12:03 · Soru sayısı: 6 · Sistem modeli: gemini-3.5-flash · Yargıç modeli: gemini-3.6-flash

## 1. Kaynak doğruluğu

| Soru | İlk taslak destekli | Son hal destekli (Critic) | Bağımsız yargıç | Revizyon | Çıkarılan iddia | Taban çizgisi: gerçek kaynak |
|---|---|---|---|---|---|---|
| How is contrastive learning used for medical image segmentat | 67% | 100% | 100% | 1 | 0 | 60% |
| What retrieval-augmented generation methods reduce hallucina | 88% | 100% | 100% | 1 | 0 | 100% |
| How are graph neural networks applied to traffic forecasting | 100% | 100% | 100% | 0 | 0 | 80% |
| What techniques make transformer inference more efficient on | 100% | 100% | 100% | 0 | 0 | 100% |
| How is federated learning made robust to non-IID client data | 100% | 100% | 100% | 0 | 0 | 100% |
| What deep learning methods are used for detecting fake news  | 100% | 100% | 100% | 0 | 0 | 60% |
| **Ortalama** | 92% | 100% | 100% | 0.333 | 0.0 | 83% |

- *Destekli*: iddianın gösterdiği pasajlar iddiayı tam olarak söylüyor. Sistemin tüm kaynakları arama API'lerinden geldiği için gösterdiği makaleler tanım gereği gerçektir; taban çizgisi sütunu RAG'siz düz LLM'in verdiği kaynakların OpenAlex'te bulunma oranıdır (başlık benzerliği ≥ 0.85).

## 2. Makale alaka düzeyi (yargıç puanı 0-2)

| Soru | Sistem ort. | Sistem ilgili@k | Sistem çok ilgili@k | Yalnız sözcük çok ilgili@k | Anlamsal çok ilgili@k |
|---|---|---|---|---|---|
| How is contrastive learning used for medical image segmentat | 1.333 | 67% | 67% | 50% | 83% |
| What retrieval-augmented generation methods reduce hallucina | 1.667 | 100% | 67% | 67% | 67% |
| How are graph neural networks applied to traffic forecasting | 2.0 | 100% | 100% | 100% | 100% |
| What techniques make transformer inference more efficient on | 1.667 | 100% | 67% | 67% | 67% |
| How is federated learning made robust to non-IID client data | 1.5 | 83% | 67% | 67% | 67% |
| What deep learning methods are used for detecting fake news  | 2.0 | 100% | 100% | 67% | 100% |
| **Ortalama** | 1.694 | 92% | 78% | 70% | 81% |

- *ilgili@k*: puanı ≥1 olan makale oranı; *çok ilgili@k*: puanı 2 olan oran (k = seçilen makale sayısı).
- Son iki sütun ablasyondur: aynı aday havuzu yalnızca sözcük örtüşmesiyle ve anlamsal+sözcük sıralamasıyla sıralanır. Sistem sütunu çalıştırma anındaki havuzdan gelir; Semantic Scholar o an cevap verip vermediğine göre havuz biraz farklı olabileceği için anlamsal sütundan sapabilir.

## 3. Süre

| Soru | Sistem süresi | Makale | Tam metin | Elle tarama süresi |
|---|---|---|---|---|
| How is contrastive learning used for medical image segmentat | 8 sn | 6 | 5 | _ölçülecek_ |
| What retrieval-augmented generation methods reduce hallucina | 44 sn | 6 | 4 | _ölçülecek_ |
| How are graph neural networks applied to traffic forecasting | 111 sn | 6 | 3 | _ölçülecek_ |
| What techniques make transformer inference more efficient on | 135 sn | 6 | 5 | _ölçülecek_ |
| How is federated learning made robust to non-IID client data | 103 sn | 6 | 4 | _ölçülecek_ |
| What deep learning methods are used for detecting fake news  | 102 sn | 6 | 2 | _ölçülecek_ |

Ortalama sistem süresi: 84.017 sn. Daha önce çalıştırılmış sorularda arama, PDF ve LLM sonuçları cache'ten geldiği için süre kısalır; cache'siz süre için en uzun değerler esas alınmalıdır. Elle tarama süresi ekip üyelerince aynı sorular için ölçülüp doldurulmalıdır.

## Notlar

- Destek oranları LLM yargısına dayanır; `claims_for_manual_check.csv` ile örnek iddialar elle kontrol edilip bu oranlar doğrulanmalıdır.
- Semantic Scholar anahtarsız kullanıldığı için çoğu çalıştırmada limite takılıp atlanır; aday havuzu çalıştırmadan çalıştırmaya biraz değişebilir.
