# R8: phone model file (GGUF, Q4_K_M) vs server model, same prompt and passages

Metric code checked against the GPU run: largest difference ROUGE-L 0.0e+00, BLEU 0.0e+00.

BERTScore for gguf comes from eval_score.py on the GPU PC. Scores measure similarity to the teacher's answer, not legal correctness.

## Similarity to the teacher references (hybrid retrieval)

| Set | System | N | ROUGE-L | BLEU | BERTScore | Avg tokens |
|---|---|---|---|---|---|---|
| old50 | base | 50 | 0.2796 | 0.1021 | 0.3113 | 277 |
| old50 | final | 50 | 0.4598 | 0.2485 | 0.5428 | 192 |
| old50 | gguf | 50 | 0.4116 | 0.2071 | GPU PC | 187 |
| heldout | base | 119 | 0.4428 | 0.2489 | 0.4516 | 206 |
| heldout | final | 119 | 0.5528 | 0.3460 | 0.6412 | 181 |
| heldout | gguf | 119 | 0.5377 | 0.3349 | GPU PC | 200 |

## Paired comparisons (A minus B, same questions)

| Set | A | B | Metric | N | Mean A | Mean B | Diff | 95% CI | A better / worse / tie | Wilcoxon z | p (normal approx.) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| old50 | gguf@hybrid | final@hybrid | rougeL | 50 | 0.4116 | 0.4598 | -0.0482 | [-0.0856, -0.0109] | 16 / 34 / 0 | -2.92 | 0.0035 |
| old50 | gguf@hybrid | final@hybrid | bleu | 50 | 0.2071 | 0.2485 | -0.0414 | [-0.0749, -0.0079] | 18 / 32 / 0 | -2.71 | 0.00677 |
| old50 | gguf@hybrid | base@hybrid | rougeL | 50 | 0.4116 | 0.2796 | +0.1320 | [+0.0881, +0.1758] | 40 / 10 / 0 | 4.64 | 3.51e-06 |
| old50 | gguf@hybrid | base@hybrid | bleu | 50 | 0.2071 | 0.1021 | +0.1050 | [+0.0663, +0.1437] | 40 / 10 / 0 | 4.48 | 7.33e-06 |
| heldout | gguf@hybrid | final@hybrid | rougeL | 119 | 0.5377 | 0.5528 | -0.0151 | [-0.0466, +0.0164] | 51 / 62 / 6 | -0.89 | 0.374 |
| heldout | gguf@hybrid | final@hybrid | bleu | 119 | 0.3349 | 0.3460 | -0.0112 | [-0.0383, +0.0160] | 55 / 59 / 5 | -0.48 | 0.634 |
| heldout | gguf@hybrid | base@hybrid | rougeL | 119 | 0.5377 | 0.4428 | +0.0949 | [+0.0525, +0.1373] | 84 / 35 / 0 | 4.41 | 1.02e-05 |
| heldout | gguf@hybrid | base@hybrid | bleu | 119 | 0.3349 | 0.2489 | +0.0860 | [+0.0452, +0.1267] | 86 / 33 / 0 | 4.08 | 4.43e-05 |

## Phone model file vs server model on the same question

| Set | N | ROUGE-L gguf vs final | Both answer | Both decline | Only gguf declines | Only final declines | Hit 768 tokens |
|---|---|---|---|---|---|---|---|
| old50 | 50 | 0.5477 | 14 | 23 | 8 | 5 | 1 |
| heldout | 119 | 0.6385 | 35 | 73 | 3 | 8 | 4 |

Declines are found with the same pattern used to pick the lawyer-rating questions.

## Speed on this PC's CPU (Ryzen 7 7700, 8 threads; not phone speed)

| Set | Avg prompt tokens | Avg generation tokens/s | Avg total seconds per answer |
|---|---|---|---|
| old50 | 824 | 25.6 | 10.5 |
| heldout | 796 | 25.1 | 11.1 |
