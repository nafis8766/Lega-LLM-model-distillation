# Held-out set: answerable subset and declines (computed 2026-12-09 for the revised manuscript, Section 8.9)

Decline detector: the regular expression DEC in answerable_subset.py (phrases such as 'does not contain', 'cannot answer').

- Teacher references that decline: 83 of 119; all of them are hybrid retrieval misses: 83
- Final system declines on those: 77
- Hybrid misses (source passage not in top 3): 89; final system declines on them: 80
- Answerable subset (source passage retrieved and teacher answered): 30 questions

| A | B | Metric | N | Mean A | Mean B | Diff | 95% CI | A better / worse / tie | Wilcoxon z |
|---|---|---|---|---|---|---|---|---|---|
| final@hybrid | base@hybrid | rougeL | 30 | 0.6132 | 0.3358 | +0.2775 | [+0.2054, +0.3495] | 28 / 2 / 0 | 4.62 |
| final@hybrid | base@hybrid | bleu | 30 | 0.4208 | 0.1540 | +0.2668 | [+0.1967, +0.3369] | 29 / 1 / 0 | 4.58 |
| kd@hybrid | ce@hybrid | rougeL | 30 | 0.6083 | 0.6118 | -0.0035 | [-0.0372, +0.0302] | 7 / 10 / 13 | -0.54 |
| kd@hybrid | ce@hybrid | bleu | 30 | 0.4098 | 0.4022 | +0.0076 | [-0.0232, +0.0384] | 8 / 10 / 12 | -0.02 |
| final@hybrid | kd@hybrid | rougeL | 30 | 0.6132 | 0.6083 | +0.0049 | [-0.0398, +0.0496] | 16 / 10 / 4 | 0.70 |
| final@hybrid | kd@hybrid | bleu | 30 | 0.4208 | 0.4098 | +0.0109 | [-0.0324, +0.0542] | 19 / 8 / 3 | 1.44 |
| gguf@hybrid | final@hybrid | rougeL | 30 | 0.5931 | 0.6132 | -0.0201 | [-0.0874, +0.0471] | 11 / 18 / 1 | -0.81 |
| gguf@hybrid | final@hybrid | bleu | 30 | 0.4182 | 0.4208 | -0.0026 | [-0.0645, +0.0593] | 14 / 15 / 1 | -0.10 |
| gguf@hybrid | base@hybrid | rougeL | 30 | 0.5931 | 0.3358 | +0.2573 | [+0.1836, +0.3311] | 27 / 3 / 0 | 4.54 |
| gguf@hybrid | base@hybrid | bleu | 30 | 0.4182 | 0.1540 | +0.2642 | [+0.2015, +0.3269] | 30 / 0 / 0 | 4.78 |

Answerable question ids: heldout_050, heldout_051, heldout_052, heldout_064, heldout_065, heldout_066, heldout_073, heldout_074, heldout_075, heldout_094, heldout_095, heldout_096, heldout_097, heldout_098, heldout_099, heldout_104, heldout_105, heldout_106, heldout_107, heldout_108, heldout_109, heldout_110, heldout_116, heldout_118, heldout_119, heldout_120, heldout_121, heldout_122, heldout_123, heldout_124
