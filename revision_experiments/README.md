# Revision experiments

This folder holds the code and results of the extra experiments we ran while revising our journal paper on distilling Gemma-2 2B for Bangladeshi legal question answering. The rest of this repository holds the original pipeline (data generation, training and retrieval).

You can check the results from the saved outputs without a GPU. Rerunning the experiments needs one NVIDIA GPU with 16 GB of memory.

## What is in this folder

| Path | What it holds |
|---|---|
| `outputs/testsets/` | `heldout.jsonl`: 119 questions written from Acts that were never used in training, each with its source passage. `old50.jsonl`: the original 50-question benchmark, with a flag for questions that also appear in the training data. |
| `outputs/heldout/` | How the held-out Acts were chosen (`eligible_acts.json`, `act_exposure.csv`) and the question review sheet before and after the manual check. |
| `outputs/references/` | Reference answers from the teacher (Gemma-2 9B), generated once and used to score every system. |
| `outputs/contexts/` | The passages each retriever (hybrid, dense, BM25) returned for each question. |
| `outputs/answers/` | Every system answer. File names are `<set>__<system>__<retriever>.jsonl`. |
| `outputs/scores/` | ROUGE-L, BLEU and BERTScore for each question (`items/`), averages (`summary.md`) and paired tests (`paired.md`). |
| `outputs/r2/` | Settings and training logs of the controlled comparison: one Phase 1 run, then two Phase 2 branches with the same data, steps and seed, one with the KL term (`kd`) and one with cross-entropy only (`ce`). |
| `outputs/r5/` | Retrieval metrics (Recall@1/3/10, MRR) against hand-labelled gold passages, and the check of the 0.40 cosine threshold. |
| `outputs/overlap/` | How similar each test question is to the training questions. |
| `outputs/r8_gguf/` | The quantised phone model file (GGUF) run with llama.cpp on a desktop CPU, with the same prompts and passages as the server model. |
| `outputs/answerable_subset.md` | Held-out questions where retrieval found the source passage and the teacher answered. |
| `docs/gold_labelling_instructions.txt` | The instructions used to label gold passages. |

System names: `base` is the untrained Gemma-2 2B instruct model, `final` is the adapter reported in the paper, `kd` and `ce` are the two new Phase 2 branches, and `gguf` is the phone model file.

These scores measure how close an answer is to the teacher's answer. They do not measure legal correctness.

## Check the results without a GPU

These two need only Python 3.10 or newer, with no extra packages:

```
python r8_score.py
python answerable_subset.py
```

`r8_score.py` rewrites `outputs/r8_gguf/scores/` from the saved answers. `answerable_subset.py` prints the numbers in `outputs/answerable_subset.md`.

To recompute every score from the saved answers, install the scoring packages and score a copy of `outputs`, so the shipped files stay as they are. BERTScore downloads `roberta-large` (about 1.4 GB) on first use.

```
pip install torch rouge-score==0.1.2 bert-score==0.3.13 nltk scipy pandas
cp -r outputs outputs_check
RK_OUT=outputs_check python eval_score.py
```

On Windows PowerShell, use `Copy-Item -Recurse outputs outputs_check`, then `$env:RK_OUT = "outputs_check"; python eval_score.py`. Compare `outputs_check/scores/summary.md` with `outputs/scores/summary.md`.

## Rerun the experiments

You need an NVIDIA GPU with 16 GB or more that supports bfloat16, Python 3.10 to 3.12, a Hugging Face account that has accepted the Gemma licence, and Ollama (`gemma2:9b` writes the reference answers and `gemma3:27b` writes the held-out questions).

Put these files in `data/`. `python step0_check_setup.py` checks that each one is there and has the expected size.

| File | Where to get it |
|---|---|
| `data/datasets/distillation_data_seqkd_9b.jsonl` | Unzip `../data/distillation_data_seqkd_9b.jsonl.gz` from this repository. |
| `data/datasets/remaining_queries.txt` | Copy `../data/remaining_queries.txt`. Its last 50 lines are the original benchmark. |
| `data/models/gemma-2-2b-distilled-fulldata/` | The adapter files from https://huggingface.co/nafis8766/Efficient_legal_model_distillation |
| `data/embeddings/legal_embeddings.parquet` (163 MB) | The passage index (36,029 passages, multilingual-e5-large). Too large for GitHub; available from the authors on request. |
| `data/datasets/distillation_logits_top50_9b.pt` (1.97 GB) | The stored top-50 teacher probabilities, needed only for training. Too large for GitHub; available from the authors on request. |

Then install PyTorch with CUDA, run `pip install -r requirements.txt` and run the stages in this order:

```
bash run.sh smoke       # short test run; writes to outputs_smoke
bash run.sh questions   # choose unseen Acts and write questions; then review outputs/heldout/heldout_review.csv by hand
bash run.sh train       # Phase 1, then the kd and ce branches
bash run.sh eval        # test sets, retrieval, references, answers, scores
bash run.sh retrieval   # retrieval metrics, after the gold passages are labelled
```

On Windows, run `powershell -ExecutionPolicy Bypass -File run.ps1 <stage>` instead.

A full rerun writes to `outputs/` and replaces the files shipped here. To keep them, set `RK_OUT` to another folder first.

To score a new model on exactly our questions, passages and references, set `RK_OUT` to a copy of `outputs/` and run only `eval_generate.py` and `eval_score.py`. That needs the GPU and the adapter, but not the passage index.

## Phone model file test

1. Download `gemma-2-2b-legal-q4.gguf` from the Hugging Face page above into this folder, or set `RK_GGUF` to its path.
2. Put a llama.cpp build in `llama-bin/`, or set `RK_LLAMA_BIN` to its folder. The script starts `llama-server.exe`, the Windows build; on other systems change the file name in `start_server()`.
3. Run `python r8_gguf_generate.py`, then `python r8_score.py`.

`run_info.json` and `README_R8.md` in `outputs/r8_gguf/` still show the folders of the PC the test ran on.

## Model files

These are the files evaluated in the paper, as published on Hugging Face:

| File | SHA-256 | Bytes |
|---|---|---|
| `adapter_model.safetensors` | `06e89727e274fbfdb70aa79b426921139e70ab8204268ae20dde07c9545a80fb` | 83,115,616 |
| `gemma-2-2b-legal-q4.gguf` | `4e6eae2900187a60c1f1cb4abfb028da9389345f26e374199dded31efd4d8c2e` | 1,708,583,424 |

## Licence

The code is under the MIT licence in `../LICENSE`. The adapter and the GGUF file are derived from Gemma 2 and are subject to the Gemma Terms of Use (https://ai.google.dev/gemma/terms).
