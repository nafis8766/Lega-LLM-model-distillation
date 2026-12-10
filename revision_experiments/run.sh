#!/usr/bin/env bash
# Runs one stage of the JCLLT revision experiments (Linux / macOS / Git Bash).
# Usage (from this folder):
#   bash run.sh smoke       # 30-60 min, run this first
#   bash run.sh questions   # R6: find unseen Acts, write questions (~1 h)
#   bash run.sh train       # R2: Phase 1 + KD + CE-only (10-20 h)
#   bash run.sh eval        # after the question review: everything else (~12 h)
#   bash run.sh retrieval   # R5 metrics, after the gold sheets are labelled
# Set PYTHON=/path/to/python to use a specific interpreter.
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

step() {
  local name="$1"; shift
  echo; echo "=== $name ==="; echo "$PY $*"
  "$PY" "$@" || { echo "Step failed: $name. Fix the problem and run the same stage again; finished work is kept."; exit 1; }
}

case "${1:-}" in
  smoke)
    export RK_OUT=outputs_smoke
    rm -rf outputs_smoke
    step "setup check" step0_check_setup.py
    step "unit tests of the R2 loss code (CPU)" tests/test_kd_equivalence.py
    step "R6.1 unseen Acts" r6_1_select_heldout_acts.py
    step "R6.2 write 4 questions" r6_2_generate_questions.py --target 4 --per-act 2 --min-per-act 2 --max-acts 2
    step "R6.3 test sets" r6_3_build_testsets.py
    step "R6.4 overlap" r6_4_overlap_report.py --train-limit 300 --yardstick 50
    step "retrieval" retrieve.py --limit 3
    step "E0 references" e0_make_references.py --limit 2
    step "R2 training (2 steps per phase)" r2_train.py --limit 32 --longest --max-steps 2 --save-every 1
    step "answers (hybrid)" eval_generate.py --systems base final kd ce --sets old50 heldout --limit 2 --max-new-tokens 64
    step "answers (dense, bm25)" eval_generate.py --systems final --retrievers dense bm25 --sets old50 heldout --limit 2 --max-new-tokens 64
    step "scores" eval_score.py
    step "R5.1 gold sheet" r5_1_gold_label_sheet.py --sets old50 --limit 3
    step "R5.2 retrieval metrics" r5_2_retrieval_eval.py
    unset RK_OUT
    echo; echo "SMOKE TEST PASSED. Results of this test are in outputs_smoke (they are not real results)."
    echo "Look at the line 'a full phase (1180 steps) would take about X h' above for the training time."
    ;;
  questions)
    step "setup check" step0_check_setup.py
    step "R6.1 unseen Acts" r6_1_select_heldout_acts.py
    step "R6.2 write questions" r6_2_generate_questions.py
    echo; echo "NEXT: review outputs/heldout/heldout_review.csv (README, 'Human task 1'), then: bash run.sh eval"
    echo "You can start training now (bash run.sh train) and review the questions while it runs."
    ;;
  train)
    step "R2 training: Phase 1, then KD and CE-only branches" r2_train.py
    ;;
  eval)
    step "R6.3 test sets" r6_3_build_testsets.py
    step "R6.4 overlap report" r6_4_overlap_report.py
    step "retrieval for all sets and retrievers" retrieve.py
    step "R5.1 gold-label sheets (old50, real)" r5_1_gold_label_sheet.py
    step "E0 frozen teacher references" e0_make_references.py
    step "answers: base, final, kd, ce (hybrid)" eval_generate.py --systems base final kd ce
    step "answers: final with dense and bm25 (R5 ablation)" eval_generate.py --systems final --retrievers dense bm25
    step "scores and paired tests" eval_score.py
    step "R5 metrics for held-out (gold known)" r5_2_retrieval_eval.py
    echo; echo "NEXT: label outputs/r5/gold_sheet_old50.csv (and gold_sheet_real.csv), then: bash run.sh retrieval"
    ;;
  retrieval)
    step "R5 retrieval metrics" r5_2_retrieval_eval.py
    ;;
  *)
    echo "usage: bash run.sh smoke|questions|train|eval|retrieval"; exit 2 ;;
esac
