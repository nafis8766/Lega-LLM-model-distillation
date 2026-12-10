# Paired comparisons (A minus B, same questions, same references)

| Set | A | B | Metric | N | Mean A | Mean B | Diff | 95% CI | A better / worse / tie | Wilcoxon p | z |
|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | kd@hybrid | ce@hybrid | rougeL | 119 | 0.5475 | 0.5448 | +0.0027 | [-0.0139, +0.0194] | 35 / 32 / 52 | 0.7834 | 0.27 |
| heldout | kd@hybrid | ce@hybrid | bertscore | 119 | 0.6399 | 0.6398 | +0.0001 | [-0.0171, +0.0173] | 36 / 38 / 45 | 0.9807 | 0.02 |
| heldout | kd@hybrid | ce@hybrid | bleu | 119 | 0.3400 | 0.3315 | +0.0084 | [-0.0081, +0.0249] | 33 / 35 / 51 | 0.5493 | 0.60 |
| heldout | kd@hybrid | base@hybrid | rougeL | 119 | 0.5475 | 0.4428 | +0.1047 | [+0.0638, +0.1456] | 82 / 37 / 0 | 2.718e-06 | 4.69 |
| heldout | kd@hybrid | base@hybrid | bertscore | 119 | 0.6399 | 0.4516 | +0.1882 | [+0.1498, +0.2267] | 92 / 27 / 0 | 2.599e-13 | 7.31 |
| heldout | kd@hybrid | base@hybrid | bleu | 119 | 0.3400 | 0.2489 | +0.0911 | [+0.0526, +0.1296] | 76 / 43 / 0 | 1.384e-05 | 4.35 |
| heldout | ce@hybrid | base@hybrid | rougeL | 119 | 0.5448 | 0.4428 | +0.1019 | [+0.0615, +0.1424] | 82 / 36 / 1 | 4.36e-06 | 4.59 |
| heldout | ce@hybrid | base@hybrid | bertscore | 119 | 0.6398 | 0.4516 | +0.1881 | [+0.1506, +0.2257] | 91 / 28 / 0 | 1.615e-13 | 7.38 |
| heldout | ce@hybrid | base@hybrid | bleu | 119 | 0.3315 | 0.2489 | +0.0827 | [+0.0435, +0.1219] | 72 / 47 / 0 | 0.0001357 | 3.82 |
| heldout | final@hybrid | base@hybrid | rougeL | 119 | 0.5528 | 0.4428 | +0.1100 | [+0.0710, +0.1490] | 86 / 33 / 0 | 4.319e-07 | 5.05 |
| heldout | final@hybrid | base@hybrid | bertscore | 119 | 0.6412 | 0.4516 | +0.1896 | [+0.1502, +0.2289] | 96 / 23 / 0 | 1.197e-13 | 7.42 |
| heldout | final@hybrid | base@hybrid | bleu | 119 | 0.3460 | 0.2489 | +0.0971 | [+0.0596, +0.1347] | 79 / 40 / 0 | 4.483e-06 | 4.59 |
| heldout | final@hybrid | kd@hybrid | rougeL | 119 | 0.5528 | 0.5475 | +0.0053 | [-0.0161, +0.0267] | 50 / 47 / 22 | 0.5807 | 0.55 |
| heldout | final@hybrid | kd@hybrid | bertscore | 119 | 0.6412 | 0.6399 | +0.0013 | [-0.0155, +0.0182] | 49 / 52 / 18 | 0.9905 | -0.01 |
| heldout | final@hybrid | kd@hybrid | bleu | 119 | 0.3460 | 0.3400 | +0.0061 | [-0.0141, +0.0262] | 55 / 43 / 21 | 0.4304 | 0.79 |
| heldout | final@hybrid | final@dense | rougeL | 119 | 0.5528 | 0.4530 | +0.0998 | [+0.0699, +0.1298] | 77 / 29 / 13 | 1.466e-08 | 5.67 |
| heldout | final@hybrid | final@dense | bertscore | 119 | 0.6412 | 0.5165 | +0.1247 | [+0.0911, +0.1584] | 77 / 33 / 9 | 1.299e-09 | 6.07 |
| heldout | final@hybrid | final@dense | bleu | 119 | 0.3460 | 0.2837 | +0.0624 | [+0.0388, +0.0860] | 75 / 33 / 11 | 1.13e-06 | 4.87 |
| heldout | final@hybrid | final@bm25 | rougeL | 119 | 0.5528 | 0.5643 | -0.0114 | [-0.0265, +0.0036] | 23 / 28 / 68 | 0.1515 | -1.43 |
| heldout | final@hybrid | final@bm25 | bertscore | 119 | 0.6412 | 0.6465 | -0.0053 | [-0.0187, +0.0082] | 24 / 31 / 64 | 0.4212 | -0.80 |
| heldout | final@hybrid | final@bm25 | bleu | 119 | 0.3460 | 0.3492 | -0.0032 | [-0.0199, +0.0135] | 27 / 25 / 67 | 0.9709 | -0.04 |
| heldout | final@dense | final@bm25 | rougeL | 119 | 0.4530 | 0.5643 | -0.1113 | [-0.1432, -0.0793] | 30 / 78 / 11 | 8.753e-09 | -5.75 |
| heldout | final@dense | final@bm25 | bertscore | 119 | 0.5165 | 0.6465 | -0.1300 | [-0.1648, -0.0952] | 34 / 78 / 7 | 2.957e-09 | -5.93 |
| heldout | final@dense | final@bm25 | bleu | 119 | 0.2837 | 0.3492 | -0.0656 | [-0.0917, -0.0395] | 36 / 73 / 10 | 2.724e-06 | -4.69 |
| old50 | kd@hybrid | ce@hybrid | rougeL | 50 | 0.4507 | 0.4392 | +0.0114 | [-0.0240, +0.0469] | 19 / 17 / 14 | 0.1348 | 1.51 |
| old50 | kd@hybrid | ce@hybrid | bertscore | 50 | 0.5420 | 0.5407 | +0.0013 | [-0.0379, +0.0405] | 23 / 16 / 11 | 0.1385 | 1.49 |
| old50 | kd@hybrid | ce@hybrid | bleu | 50 | 0.2537 | 0.2567 | -0.0030 | [-0.0384, +0.0324] | 18 / 18 / 14 | 0.5291 | 0.64 |
| old50 | kd@hybrid | base@hybrid | rougeL | 50 | 0.4507 | 0.2796 | +0.1711 | [+0.1197, +0.2224] | 39 / 11 / 0 | 1.908e-08 | 5.10 |
| old50 | kd@hybrid | base@hybrid | bertscore | 50 | 0.5420 | 0.3113 | +0.2307 | [+0.1818, +0.2797] | 45 / 5 / 0 | 4.381e-11 | 5.69 |
| old50 | kd@hybrid | base@hybrid | bleu | 50 | 0.2537 | 0.1021 | +0.1516 | [+0.1071, +0.1960] | 44 / 6 / 0 | 1.449e-09 | 5.38 |
| old50 | ce@hybrid | base@hybrid | rougeL | 50 | 0.4392 | 0.2796 | +0.1596 | [+0.1056, +0.2137] | 36 / 13 / 1 | 2.76e-07 | 4.75 |
| old50 | ce@hybrid | base@hybrid | bertscore | 50 | 0.5407 | 0.3113 | +0.2294 | [+0.1825, +0.2763] | 45 / 5 / 0 | 1.019e-11 | 5.80 |
| old50 | ce@hybrid | base@hybrid | bleu | 50 | 0.2567 | 0.1021 | +0.1546 | [+0.1017, +0.2075] | 40 / 10 / 0 | 1.214e-07 | 4.87 |
| old50 | final@hybrid | base@hybrid | rougeL | 50 | 0.4598 | 0.2796 | +0.1802 | [+0.1326, +0.2278] | 42 / 8 / 0 | 1.757e-09 | 5.36 |
| old50 | final@hybrid | base@hybrid | bertscore | 50 | 0.5428 | 0.3113 | +0.2315 | [+0.1780, +0.2851] | 45 / 5 / 0 | 4.315e-10 | 5.50 |
| old50 | final@hybrid | base@hybrid | bleu | 50 | 0.2485 | 0.1021 | +0.1464 | [+0.1063, +0.1865] | 43 / 7 / 0 | 1.757e-09 | 5.36 |
| old50 | final@hybrid | kd@hybrid | rougeL | 50 | 0.4598 | 0.4507 | +0.0091 | [-0.0293, +0.0476] | 23 / 21 / 6 | 0.9401 | 0.08 |
| old50 | final@hybrid | kd@hybrid | bertscore | 50 | 0.5428 | 0.5420 | +0.0008 | [-0.0501, +0.0517] | 27 / 22 / 1 | 0.9921 | 0.01 |
| old50 | final@hybrid | kd@hybrid | bleu | 50 | 0.2485 | 0.2537 | -0.0052 | [-0.0416, +0.0313] | 21 / 25 / 4 | 0.8371 | -0.21 |
| old50 | final@hybrid | final@dense | rougeL | 50 | 0.4598 | 0.3247 | +0.1351 | [+0.0793, +0.1909] | 36 / 13 / 1 | 2.213e-05 | 4.04 |
| old50 | final@hybrid | final@dense | bertscore | 50 | 0.5428 | 0.3724 | +0.1704 | [+0.0872, +0.2537] | 35 / 15 / 0 | 0.0001779 | 3.62 |
| old50 | final@hybrid | final@dense | bleu | 50 | 0.2485 | 0.1530 | +0.0955 | [+0.0458, +0.1452] | 34 / 15 / 1 | 0.0004385 | 3.42 |
| old50 | final@hybrid | final@bm25 | rougeL | 50 | 0.4598 | 0.4309 | +0.0289 | [+0.0017, +0.0561] | 20 / 10 / 20 | 0.05492 | 1.92 |
| old50 | final@hybrid | final@bm25 | bertscore | 50 | 0.5428 | 0.5111 | +0.0317 | [+0.0002, +0.0633] | 23 / 11 / 16 | 0.02864 | 2.19 |
| old50 | final@hybrid | final@bm25 | bleu | 50 | 0.2485 | 0.2247 | +0.0238 | [-0.0001, +0.0478] | 19 / 11 / 20 | 0.1048 | 1.64 |
| old50 | final@dense | final@bm25 | rougeL | 50 | 0.3247 | 0.4309 | -0.1062 | [-0.1633, -0.0491] | 14 / 35 / 1 | 0.0007479 | -3.29 |
| old50 | final@dense | final@bm25 | bertscore | 50 | 0.3724 | 0.5111 | -0.1387 | [-0.2244, -0.0530] | 17 / 33 / 0 | 0.005579 | -2.74 |
| old50 | final@dense | final@bm25 | bleu | 50 | 0.1530 | 0.2247 | -0.0717 | [-0.1227, -0.0206] | 18 / 31 / 1 | 0.01271 | -2.47 |

R2 reading guide: if the kd vs ce interval for ROUGE-L lies above zero, the KL term helped;
if it includes zero, the KL term made no measurable difference at this scale.
