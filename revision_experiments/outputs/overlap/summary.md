# R6 step 4: similarity of test questions to the training questions

| Set | N | Exact in training | Max cosine mean | median | p90 | share >= 0.95 | Max Jaccard mean |
|---|---|---|---|---|---|---|---|
| old50 | 50 | 31 | 0.956 | 1.000 | 1.000 | 62% | 0.729 |
| heldout | 119 | 0 | 0.855 | 0.855 | 0.881 | 0% | 0.255 |
| training vs rest of training (yardstick) | 1000 | - | 0.883 | 0.880 | 0.909 | - | 0.290 |

Cosine: multilingual-e5-large with the 'query: ' prefix. Jaccard: overlap of lower-cased word sets.
Per-question details and the nearest training question are in <set>_overlap.csv.
