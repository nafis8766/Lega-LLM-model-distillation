# Answer similarity to the frozen teacher references

| Set | System | Retriever | N | ROUGE-L | BERTScore | BLEU | Avg tokens |
|---|---|---|---|---|---|---|---|
| heldout | base | hybrid | 119 | 0.4428 | 0.4516 | 0.2489 | 206 |
| heldout | ce | hybrid | 119 | 0.5448 | 0.6398 | 0.3315 | 175 |
| heldout | final | bm25 | 119 | 0.5643 | 0.6465 | 0.3492 | 177 |
| heldout | final | dense | 119 | 0.4530 | 0.5165 | 0.2837 | 208 |
| heldout | final | hybrid | 119 | 0.5528 | 0.6412 | 0.3460 | 181 |
| heldout | kd | hybrid | 119 | 0.5475 | 0.6399 | 0.3400 | 179 |
| old50 | base | hybrid | 50 | 0.2796 | 0.3113 | 0.1021 | 277 |
| old50 | ce | hybrid | 50 | 0.4392 | 0.5407 | 0.2567 | 193 |
| old50 | final | bm25 | 50 | 0.4309 | 0.5111 | 0.2247 | 192 |
| old50 | final | dense | 50 | 0.3247 | 0.3724 | 0.1530 | 218 |
| old50 | final | hybrid | 50 | 0.4598 | 0.5428 | 0.2485 | 192 |
| old50 | kd | hybrid | 50 | 0.4507 | 0.5420 | 0.2537 | 198 |

These scores measure similarity to the teacher's answer, not legal correctness.
