# R5: retrieval evaluation

## Gold passages

- old50: 50 questions, 24 with at least one gold passage (536 passages labelled in the sheet)
- heldout: 119 questions, 119 with at least one gold passage

## Retrieval metrics

| Set | Retriever | N | Recall@1 | Recall@3 | Recall@10 | MRR@10 | Section Recall@3 | Act Recall@3 |
|---|---|---|---|---|---|---|---|---|
| old50 | hybrid | 24 | 0.042 | 0.125 | 0.250 | 0.107 | - | - |
| old50 | dense | 24 | 0.375 | 0.708 | 0.875 | 0.563 | - | - |
| old50 | bm25 | 24 | 0.042 | 0.083 | 0.208 | 0.092 | - | - |
| heldout | hybrid | 119 | 0.193 | 0.252 | 0.277 | 0.227 | 0.252 | 0.311 |
| heldout | dense | 119 | 0.546 | 0.689 | 0.798 | 0.628 | 0.714 | 0.739 |
| heldout | bm25 | 119 | 0.151 | 0.244 | 0.277 | 0.199 | 0.244 | 0.311 |

Recall@K = share of questions with a gold passage in the top K. The model sees the top 3.
Dense and hybrid apply the 0.40 cosine rule; BM25 has no threshold.

## Threshold and fusion checks

- old50: cosine of the hybrid top-10 candidates ranges 0.715 to 0.875 (median 0.793); the 0.40 threshold removed 0 of 500 candidates. Within a question's top 10, cosine varies by 0.049 on average and normalised BM25 by 0.189. The hybrid top 3 shares on average 80% of its passages with the BM25 top 3 and 6% with the dense top 3.
- heldout: cosine of the hybrid top-10 candidates ranges 0.701 to 0.920 (median 0.799); the 0.40 threshold removed 0 of 1190 candidates. Within a question's top 10, cosine varies by 0.068 on average and normalised BM25 by 0.320. The hybrid top 3 shares on average 88% of its passages with the BM25 top 3 and 24% with the dense top 3.

| Set | Threshold | Mean candidates removed (of 10) | Fallback share | Recall@3 |
|---|---|---|---|---|
| old50 | 0.40 | 0.00 | 0% | 0.125 |
| old50 | 0.75 | 0.74 | 0% | 0.125 |
| old50 | 0.80 | 5.80 | 30% | 0.125 |
| old50 | 0.82 | 7.96 | 60% | 0.167 |
| old50 | 0.85 | 9.82 | 90% | 0.125 |
| heldout | 0.40 | 0.00 | 0% | 0.252 |
| heldout | 0.75 | 0.55 | 0% | 0.261 |
| heldout | 0.80 | 5.03 | 12% | 0.261 |
| heldout | 0.82 | 7.23 | 38% | 0.269 |
| heldout | 0.85 | 8.97 | 69% | 0.252 |
