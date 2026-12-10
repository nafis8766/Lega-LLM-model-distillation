# R8: the phone model file, evaluated on a PC

Reviewer item R8: answer quality of the phone model was never measured; the PC proxy is not enough.

## What was run (this PC, 2026-12-09)

- **Model file:** `D:\Thesis\Thesis_v_04_06\gemma-2-2b-legal-q4.gguf`, the file that ships in the app.
  - `merge_adapter.py` shows it is the paper's final adapter (`gemma-2-2b-distilled-fulldata`) merged into `google/gemma-2-2b-it` in fp16, converted to GGUF and quantised to Q4_K_M.
  - Size and SHA-256 are in `run_info.json`.
- **Runtime:** llama.cpp b9119 (`llama-server`) on the CPU (Ryzen 7 7700, 8 threads).
- **Held fixed, compared with the server model ("final"):**
  - the training prompt (`rk.config.build_prompt`) in the Gemma chat template
  - the same three hybrid-retrieved passages per question (`contexts/*__hybrid.jsonl` from the 2026-12-05 GPU run)
  - greedy decoding, at most 768 new tokens, final answer = text after `</thought>`
  - the same frozen teacher references
- **What changes:** only the model file and runtime. It is GGUF Q4_K_M in llama.cpp instead of the LoRA adapter on a 4-bit NF4 base in PyTorch.
- **Questions:** old 50 and the 119 held-out questions.

So this measures what the phone model file does with the paper's prompt and retrieval. It does **not** measure the shipped app as it is (see "What this does not cover").

## Results (full tables in `scores/r8_summary.md`)

ROUGE-L against the frozen teacher references, hybrid retrieval:

| Set | Untrained (base) | Server model (final) | Phone file (gguf) | gguf minus final, 95% CI | gguf better / worse |
|---|---|---|---|---|---|
| Old 50 | 0.2796 | 0.4598 | 0.4116 | -0.048 [-0.086, -0.011] | 16 / 34 |
| Held-out 119 | 0.4428 | 0.5528 | 0.5377 | -0.015 [-0.047, +0.016] | 51 / 62 (6 ties) |

- **Held-out questions (Acts never seen in training):**
  - The phone file scores about the same as the server model; the difference is not significant.
  - BLEU agrees (-0.011, CI [-0.038, +0.016]).
- **Old 50:** the phone file is measurably lower than the server model.
  - ROUGE-L -0.048; BLEU -0.041, CI [-0.075, -0.008].
  - Wilcoxon p about 0.004 (normal approximation).
- **Against the untrained model:** on both sets the phone file stays well above it (ROUGE-L +0.132 on the old 50, +0.095 on the held-out set, both CIs above zero). So most of the gain from distillation survives conversion and 4-bit quantisation.
- **Answers that do not stop:**
  - 5 of 169 GGUF answers (3%) run to the 768-token limit: 1 on the old 50, 4 on the held-out set. The server model has none.
  - In these, the model writes its answer, then starts a new `<thought>` block or repeats `<br>`.
  - They are scored as they are, with the paper's rule (answer = text after the last `</thought>`).
- **Same question, two model files:**
  - ROUGE-L between the gguf and final answers is 0.55 (old 50) and 0.64 (held-out).
  - Both decline on 23 of the old 50 and 73 of the 119.
  - They disagree on whether to answer at all on 13 of the old 50 and 11 of the 119.
- **Speed on this PC's CPU (not a phone):** about 25 tokens/s and about 11 s per answer, for prompts of about 800 tokens.
- **Still to come:** BERTScore and scipy p-values (GPU PC step below).

## Files

| File | What it is |
|---|---|
| `answers/old50__gguf__hybrid.jsonl`, `answers/heldout__gguf__hybrid.jsonl` | GGUF answers, same fields as `eval_generate.py`, plus prompt tokens, timings and stop reason |
| `scores/r8_summary.md` | Results: similarity to references, paired tests vs final and base, agreement with final, PC speed |
| `scores/items/*.csv`, `scores/*.csv` | Per-question scores and tables behind the summary |
| `run_info.json` | Model file hash, llama.cpp build, settings |
| `llama_server.log` | Server log of the run |
| `../../r8_gguf_generate.py`, `../../r8_score.py` | The two scripts (in the run kit folder) |

## Checks built into the scripts

- **Prompt:** every prompt is checked to start with `<bos><start_of_turn>` and end with `<start_of_turn>model\n`.
  - The GGUF prompt lengths match the teacher run's Ollama prompt counts exactly (675, 824, 1070 tokens on the first three questions).
  - So the model sees the same chat prompt as in the PyTorch and teacher runs.
- **Metrics:** ROUGE-L and BLEU are re-implemented with the standard library. Before scoring, they are compared with the GPU run's own per-question scores for final@hybrid.
  - Largest difference: 0.0 for both.
  - The script refuses to score if they ever differ.

## Finding: the GGUF tokenizer marks the chat tokens as plain text

- **The fault:** in the GGUF file, `<start_of_turn>` (id 106) and `<end_of_turn>` (id 107) have token type NORMAL, not CONTROL. This probably happened because the tokenizer was copied by hand during conversion.
- **Consequences:**
  - llama.cpp repairs `<end_of_turn>` at load time ("control-looking token ... will be overridden"), so generation still stops at the end of the turn.
  - `<start_of_turn>` is not repaired. If the prompt is sent as text, the string `<start_of_turn>` is split into characters (`<`, `start`, `_`, ...), so the model never sees its turn marker.
- **How this run avoids it:** `r8_gguf_generate.py` inserts the turn markers as token ids. Only the text between them is tokenised.
- **What it means for the app:** if the app is changed to the Gemma chat prompt (review guide R8, step 2), the GGUF should be fixed first. Otherwise llama.rn will split the markers the same way. The fix is small: set the token type of ids 106 and 107 to CONTROL in a copy of the file, or reconvert with the original tokenizer files.

## Step for the GPU PC (BERTScore and scipy p-values)

BERTScore needs PyTorch and the RoBERTa model, which this PC does not have.

1. On the GPU PC, in the run kit folder, back up `outputs\scores` (copy it to `outputs\scores_before_r8`).
2. Copy the two files from `answers\` here into `outputs\answers\` there.
3. Run:

```powershell
python eval_score.py --pairs gguf@hybrid:final@hybrid gguf@hybrid:base@hybrid
```

4. It rescores every answer file. The existing systems keep the same numbers, and gguf rows are added to `summary.md` and `paired.md`. Bring `outputs\scores` back here.

## What this does not cover (say so in the paper)

- **Speed:** timings are from a desktop CPU, not a phone. Phone speed needs logging on the phone (time to first token, tokens per second, total time, peak RAM; 30 to 50 questions).
- **The shipped app (`Ship/ThesisApp-v1.0.apk`) differs from this setup:**
  - It uses keyword search only.
  - It sends a different prompt (`<|system|>` style tags, one-line instruction).
  - It samples at temperature 0.7.
  - So these results describe the model file under the paper's prompt and retrieval, not the app's current behaviour.
