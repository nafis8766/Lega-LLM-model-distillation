"""CPU unit tests for the R2 loss code (needs only torch; runs in seconds).

  python tests/test_kd_equivalence.py

TC-U1  kl_original equals the per-step loop of train_progressive.py (value and gradient)
TC-U2  same when the student has fewer response positions than teacher steps
TC-U3  cross-entropy on logits[ls-1:-1] equals the original masked, shifted cross-entropy
TC-U4  the KL positions equal the original's s_logits[:-1][labels[1:] != -100]
TC-U5  kl_renormalised equals a direct KL between softmax(z/2) restricted to the top 50 (x 4)
TC-U6  alignment_report gives match 1.0 and length difference +1 on a perfectly aligned sample
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from rk.kd import kl_original, kl_renormalised, alignment_report

TAU = 4.0
failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


def original_loop(valid_student_logits, teacher_seq):
    """Copied from train_progressive.py (SparseKDTrainer.compute_loss), one sample."""
    min_len = min(len(teacher_seq), valid_student_logits.shape[0])
    seq_kl = torch.tensor(0.0)
    for step in range(min_len):
        t_indices = teacher_seq[step]["indices"].to(dtype=torch.long)
        t_probs = teacher_seq[step]["probs"].to(dtype=torch.float32)
        s_log_probs = F.log_softmax(valid_student_logits[step] / TAU, dim=-1)
        seq_kl = seq_kl + F.kl_div(s_log_probs[t_indices], t_probs, reduction="sum")
    return seq_kl / min_len


def make_teacher(T, V, gen):
    t_logits = torch.randn(T, V, generator=gen) * 3
    p = F.softmax(t_logits / TAU, dim=-1)
    probs, idx = torch.topk(p, 50, dim=-1)
    seq = [{"indices": idx[s].to(torch.int32), "probs": probs[s].to(torch.float16)} for s in range(T)]
    packed = (torch.stack([s["indices"] for s in seq]), torch.stack([s["probs"] for s in seq]))
    return t_logits, seq, packed, idx, probs


def main():
    gen = torch.Generator().manual_seed(0)
    V = 1000

    # TC-U1 / TC-U2
    for name, T, Nv in (("TC-U1 KL value and gradient (student longer)", 7, 9),
                        ("TC-U2 KL value and gradient (student shorter)", 9, 5)):
        _, seq, packed, _, _ = make_teacher(T, V, gen)
        logits = torch.randn(Nv, V, generator=gen) * 3
        a_in = logits.clone().requires_grad_(True)
        b_in = logits.clone().requires_grad_(True)
        a = original_loop(a_in, seq)
        b = kl_original(b_in, packed[0], packed[1], TAU)
        a.backward()
        b.backward()
        ok = torch.allclose(a, b, rtol=1e-5, atol=1e-6) and torch.allclose(a_in.grad, b_in.grad, rtol=1e-4, atol=1e-7)
        check(name, ok, f"loop {a.item():.6f} vs vectorised {b.item():.6f}")

    # TC-U3 / TC-U4
    L, Vs, ls = 12, 50, 5
    logits = torch.randn(L, Vs, generator=gen)
    ids = torch.randint(0, Vs, (L,), generator=gen)
    labels = ids.clone()
    labels[:ls] = -100
    ce_orig = F.cross_entropy(logits[:-1], labels[1:], ignore_index=-100)
    ce_new = F.cross_entropy(logits[ls - 1:-1], ids[ls:])
    check("TC-U3 masked cross-entropy", torch.allclose(ce_orig, ce_new), f"{ce_orig.item():.6f} vs {ce_new.item():.6f}")
    pos_orig = logits[:-1][labels[1:] != -100]
    check("TC-U4 KL positions", torch.equal(pos_orig, logits[ls - 1:-1]))

    # TC-U5
    T = 6
    t_logits, _, _, idx, probs = make_teacher(T, V, gen)
    s_logits = torch.randn(T, V, generator=gen) * 3
    got = kl_renormalised(s_logits, idx.to(torch.int32), probs, tau_new=2.0, tau_stored=TAU)
    t_logq = F.log_softmax(t_logits.gather(1, idx) / 2.0, dim=-1)
    s_logq = F.log_softmax(s_logits.gather(1, idx) / 2.0, dim=-1)
    want = (t_logq.exp() * (t_logq - s_logq)).sum(-1).mean() * 4.0
    check("TC-U5 renormalised KL", torch.allclose(got, want, rtol=1e-4, atol=1e-6), f"{got.item():.6f} vs {want.item():.6f}")

    # TC-U6
    resp = [11, 12, 13, 14, 107, 108]           # answer tokens, <end_of_turn>, newline
    ids = torch.tensor([2, 106, 2516, 108] + resp, dtype=torch.int32)
    t_idx = torch.zeros(5, 50, dtype=torch.int32)
    t_idx[:, 0] = torch.tensor(resp[:5], dtype=torch.int32)   # teacher stopped at <end_of_turn>
    rep = alignment_report([{"index": 0, "input_ids": ids, "label_start": 4}],
                           {0: (t_idx, torch.full((5, 50), 0.01, dtype=torch.float16))}, n=10)
    check("TC-U6 alignment report", rep["mean_match"] == 1.0 and rep["median_len_diff_student_minus_teacher"] == 1,
          f"match {rep['mean_match']}, length difference {rep['median_len_diff_student_minus_teacher']}")

    print(f"\n{len(failures)} failed" if failures else "\nAll unit tests passed.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
