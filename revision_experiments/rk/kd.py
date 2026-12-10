"""Teacher top-50 probabilities and the KL losses used in Phase 2 (R2, optional R3).

Stored file format (checked): dict with keys "0".."9428" (JSONL line number);
each value is a list, one item per generated teacher token, of
{"indices": int32[50], "probs": float16[50]}, where probs are the top-50 of
softmax(teacher_logits / 4), NOT renormalised.
"""
import gc
import time

import torch
import torch.nn.functional as F

from .common import log


def load_teacher(path):
    """Load the .pt file and pack each sample into two tensors [T, 50] (saves RAM)."""
    t0 = time.time()
    log(f"Loading teacher top-50 file {path} (about 2 GB; needs ~8 GB free RAM while loading) ...")
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    log(f"  {len(raw)} samples read in {time.time() - t0:.0f}s, packing ...")
    packed = {}
    for k in list(raw.keys()):
        seq = raw.pop(k)
        if not seq:
            continue
        idx = torch.stack([s["indices"].reshape(-1).to(torch.int32) for s in seq])
        prb = torch.stack([s["probs"].reshape(-1).to(torch.float16) for s in seq])
        packed[int(k)] = (idx, prb)
    del raw
    gc.collect()
    log(f"  packed {len(packed)} samples in {time.time() - t0:.0f}s")
    return packed


def kl_original(resp_logits, t_idx, t_prob, tau=4.0):
    """The loss of train_progressive.py, vectorised (same value as its per-step loop).

    For each response position: sum over the 50 stored tokens of
    p_t * (log p_t - log_softmax(z_s / tau)[token]); then the mean over positions.
    Teacher probs are not renormalised and there is no tau^2 factor (as in the paper).
    resp_logits: [Nv, V] float32 student logits at the response positions.
    """
    m = min(int(t_idx.shape[0]), int(resp_logits.shape[0]))
    if m == 0:
        return None
    idx = t_idx[:m].to(resp_logits.device, dtype=torch.long)
    t = t_prob[:m].to(resp_logits.device, dtype=torch.float32)
    s_logp = F.log_softmax(resp_logits[:m] / tau, dim=-1)
    s_sub = s_logp.gather(1, idx)
    kl = (torch.xlogy(t, t) - t * s_sub).sum(-1)
    return kl.mean()


def kl_renormalised(resp_logits, t_idx, t_prob, tau_new=2.0, tau_stored=4.0):
    """Optional R3 variant: a proper KL on the 50 stored tokens.

    Inside the stored top-50, log p_i = z_i / tau_stored - const, so
    softmax((tau_stored / tau_new) * log p) over the 50 tokens equals the
    teacher's softmax(z / tau_new) restricted to them and renormalised.
    The student side is renormalised over the same 50 tokens. Scaled by tau_new^2.
    """
    m = min(int(t_idx.shape[0]), int(resp_logits.shape[0]))
    if m == 0:
        return None
    idx = t_idx[:m].to(resp_logits.device, dtype=torch.long)
    logp = torch.log(t_prob[:m].to(resp_logits.device, dtype=torch.float32).clamp_min(1e-12))
    t_logq = F.log_softmax((tau_stored / tau_new) * logp, dim=-1)
    s_logq = F.log_softmax(resp_logits[:m].gather(1, idx) / tau_new, dim=-1)
    kl = (t_logq.exp() * (t_logq - s_logq)).sum(-1)
    return kl.mean() * (tau_new ** 2)


def alignment_report(examples, teacher, n=300):
    """Check that teacher step i lines up with the i-th response token of the student input.

    The teacher decoded greedily, so its top-1 stored token at step i is the token it
    generated. If re-tokenising the saved text gives the same tokens, they match.
    """
    fracs, full, len_diff, checked = [], 0, [], 0
    for ex in examples:
        if checked >= n:
            break
        t = teacher.get(ex["index"])
        if t is None:
            continue
        resp = ex["input_ids"][ex["label_start"]:]
        resp = resp.tolist() if hasattr(resp, "tolist") else list(resp)
        top1 = t[0][:, 0].tolist()
        m = min(len(resp), len(top1))
        if m == 0:
            continue
        same = sum(1 for a, b in zip(resp[:m], top1[:m]) if a == b)
        fracs.append(same / m)
        full += int(same == m)
        len_diff.append(len(resp) - len(top1))
        checked += 1
    if not fracs:
        return {"checked": 0}
    fracs_sorted = sorted(fracs)
    diffs_sorted = sorted(len_diff)
    return {
        "checked": checked,
        "mean_match": sum(fracs) / len(fracs),
        "median_match": fracs_sorted[len(fracs) // 2],
        "share_fully_aligned": full / checked,
        "share_match_ge_0.95": sum(f >= 0.95 for f in fracs) / checked,
        "median_len_diff_student_minus_teacher": diffs_sorted[len(diffs_sorted) // 2],
        "note": "Expected length difference is +1 (the student labels end with <end_of_turn> and a newline; "
                "the teacher stopped at <end_of_turn>).",
    }
