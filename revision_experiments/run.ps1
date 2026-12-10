# Runs one stage of the JCLLT revision experiments (Windows PowerShell).
# Usage (from this folder):
#   powershell -ExecutionPolicy Bypass -File run.ps1 smoke       # 30-60 min, run this first
#   powershell -ExecutionPolicy Bypass -File run.ps1 questions   # R6: find unseen Acts, write questions (~1 h)
#   powershell -ExecutionPolicy Bypass -File run.ps1 train       # R2: Phase 1 + KD + CE-only (10-20 h)
#   powershell -ExecutionPolicy Bypass -File run.ps1 eval        # after the question review: everything else (~12 h)
#   powershell -ExecutionPolicy Bypass -File run.ps1 retrieval   # R5 metrics, after the gold sheets are labelled
# Set $env:PYTHON to use a specific python.exe (for example the one inside your venv).
param([Parameter(Mandatory = $true)][ValidateSet("smoke", "questions", "train", "eval", "retrieval")][string]$Stage)

$ErrorActionPreference = "Continue"   # failures are caught through $LASTEXITCODE below
Set-Location $PSScriptRoot
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }

function Step([string]$Name, [string[]]$PyArgs) {
    Write-Host ""
    Write-Host "=== $Name ===" -ForegroundColor Cyan
    Write-Host "$py $($PyArgs -join ' ')"
    & $py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name (exit code $LASTEXITCODE). Fix the problem and run the same stage again; finished work is kept." }
}

switch ($Stage) {
    "smoke" {
        $env:RK_OUT = "outputs_smoke"
        if (Test-Path "outputs_smoke") { Remove-Item -Recurse -Force "outputs_smoke" }
        Step "setup check" @("step0_check_setup.py")
        Step "unit tests of the R2 loss code (CPU)" @("tests/test_kd_equivalence.py")
        Step "R6.1 unseen Acts" @("r6_1_select_heldout_acts.py")
        Step "R6.2 write 4 questions" @("r6_2_generate_questions.py", "--target", "4", "--per-act", "2", "--min-per-act", "2", "--max-acts", "2")
        Step "R6.3 test sets" @("r6_3_build_testsets.py")
        Step "R6.4 overlap" @("r6_4_overlap_report.py", "--train-limit", "300", "--yardstick", "50")
        Step "retrieval" @("retrieve.py", "--limit", "3")
        Step "E0 references" @("e0_make_references.py", "--limit", "2")
        Step "R2 training (2 steps per phase)" @("r2_train.py", "--limit", "32", "--longest", "--max-steps", "2", "--save-every", "1")
        Step "answers (hybrid)" @("eval_generate.py", "--systems", "base", "final", "kd", "ce", "--sets", "old50", "heldout", "--limit", "2", "--max-new-tokens", "64")
        Step "answers (dense, bm25)" @("eval_generate.py", "--systems", "final", "--retrievers", "dense", "bm25", "--sets", "old50", "heldout", "--limit", "2", "--max-new-tokens", "64")
        Step "scores" @("eval_score.py")
        Step "R5.1 gold sheet" @("r5_1_gold_label_sheet.py", "--sets", "old50", "--limit", "3")
        Step "R5.2 retrieval metrics" @("r5_2_retrieval_eval.py")
        Remove-Item Env:\RK_OUT
        Write-Host ""
        Write-Host "SMOKE TEST PASSED. Results of this test are in outputs_smoke (they are not real results)." -ForegroundColor Green
        Write-Host "Look at the line 'a full phase (1180 steps) would take about X h' above for the training time."
    }
    "questions" {
        Step "setup check" @("step0_check_setup.py")
        Step "R6.1 unseen Acts" @("r6_1_select_heldout_acts.py")
        Step "R6.2 write questions" @("r6_2_generate_questions.py")
        Write-Host ""
        Write-Host "NEXT: review outputs\heldout\heldout_review.csv (see README, 'Human task 1'), then run: run.ps1 eval" -ForegroundColor Yellow
        Write-Host "You can start training now (run.ps1 train) and review the questions while it runs." -ForegroundColor Yellow
    }
    "train" {
        Step "R2 training: Phase 1, then KD and CE-only branches" @("r2_train.py")
    }
    "eval" {
        Step "R6.3 test sets" @("r6_3_build_testsets.py")
        Step "R6.4 overlap report" @("r6_4_overlap_report.py")
        Step "retrieval for all sets and retrievers" @("retrieve.py")
        Step "R5.1 gold-label sheets (old50, real)" @("r5_1_gold_label_sheet.py")
        Step "E0 frozen teacher references" @("e0_make_references.py")
        Step "answers: base, final, kd, ce (hybrid)" @("eval_generate.py", "--systems", "base", "final", "kd", "ce")
        Step "answers: final with dense and bm25 (R5 ablation)" @("eval_generate.py", "--systems", "final", "--retrievers", "dense", "bm25")
        Step "scores and paired tests" @("eval_score.py")
        Step "R5 metrics for held-out (gold known)" @("r5_2_retrieval_eval.py")
        Write-Host ""
        Write-Host "NEXT: label outputs\r5\gold_sheet_old50.csv (and gold_sheet_real.csv), then run: run.ps1 retrieval" -ForegroundColor Yellow
    }
    "retrieval" {
        Step "R5 retrieval metrics" @("r5_2_retrieval_eval.py")
    }
}
