"""R2 (Reviewers A and C): a fair test of the sparse KL term.

Phase 1 (run once): cross-entropy only, 2 epochs, lr 1e-4, from google/gemma-2-2b-it.
Phase 2 (two branches, both start from the SAME Phase 1 adapter), 2 epochs, lr 5e-5:
    kd : 0.6 * CE + 0.4 * KL   (the recipe of the paper's final adapter)
    ce : 1.0 * CE              (control; the KL is still computed and logged, without gradient)
    kd_renorm (optional, for R3): 0.6 * CE + 0.4 * renormalised top-50 KL at tau=2
Data, sample order, steps (590 per epoch, 1,180 per phase), LoRA r=32/alpha=64,
AdamW, linear decay, gradient clipping 1.0 and seed are identical across branches.

Usage:
    python r2_train.py                       # Phase 1, then kd, then ce (about 20 h on an RTX 4080)
    python r2_train.py --phase 2 --branches kd_renorm      # optional R3 branch afterwards
    python r2_train.py --seed 43             # extra seed (R11), writes to separate folders
Smoke test:
    python r2_train.py --limit 32 --max-steps 2 --save-every 1
The run is resumable: start the same command again after a crash.
"""
import argparse
import csv
import gc
import math
import os
import random
import shutil
import time
from collections import deque

from rk import config as C
from rk.common import (setup_console, log, die, read_jsonl, write_json, seed_everything,
                       lib_versions, need_cuda)

BRANCHES = {
    # name: (kl_weight, kl_mode)
    "kd": (C.KL_WEIGHT_KD, "orig"),
    "ce": (0.0, "orig"),
    "kd_renorm": (C.KL_WEIGHT_KD, "renorm"),
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["1", "2", "all"], default="all")
    ap.add_argument("--branches", nargs="+", default=["kd", "ce"], choices=list(BRANCHES))
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training samples (smoke test)")
    ap.add_argument("--longest", action="store_true",
                    help="with --limit: use the N longest samples instead (worst case for GPU memory)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop each phase after N optimiser steps (smoke test)")
    ap.add_argument("--save-every", type=int, default=100, help="checkpoint every N optimiser steps")
    ap.add_argument("--renorm-tau", type=float, default=2.0, help="temperature for the kd_renorm branch")
    ap.add_argument("--align-check", type=int, default=300, help="samples used for the teacher alignment check")
    ap.add_argument("--force", action="store_true", help="retrain a phase even if it is already finished")
    return ap.parse_args()


# ---------------------------------------------------------------- data
def find_last(ids, tpl):
    n = len(tpl)
    for i in range(len(ids) - n, -1, -1):
        if ids[i:i + n] == tpl:
            return i
    return -1


def build_examples(rows, tok):
    import torch
    tpl = list(C.RESPONSE_TEMPLATE_IDS)
    alone = tok("<start_of_turn>model\n", add_special_tokens=False)["input_ids"]
    log(f"Response template ids {tpl}; '<start_of_turn>model\\n' alone tokenises to {alone}")
    examples, n_trunc, n_nolabel, n_double_bos = [], 0, 0, 0
    lengths = []
    for i, r in enumerate(rows):
        text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) > 1 and ids[0] == tok.bos_token_id and ids[1] == tok.bos_token_id:
            n_double_bos += 1
        if len(ids) > C.MAX_LENGTH:
            ids = ids[:C.MAX_LENGTH]
            n_trunc += 1
        start = find_last(ids, tpl)
        if start < 0 or start + len(tpl) >= len(ids):
            n_nolabel += 1
            continue
        lengths.append(len(ids))
        examples.append({"index": i, "input_ids": torch.tensor(ids, dtype=torch.int32),
                         "label_start": start + len(tpl)})
    stats = {"rows": len(rows), "examples": len(examples), "truncated_to_max_length": n_trunc,
             "dropped_no_response_tokens": n_nolabel, "double_bos": n_double_bos,
             "mean_tokens": sum(lengths) / max(1, len(lengths)), "max_tokens": max(lengths) if lengths else 0}
    log(f"Prepared {stats['examples']}/{stats['rows']} samples; truncated {n_trunc}, dropped {n_nolabel}, "
        f"double BOS {n_double_bos}, mean length {stats['mean_tokens']:.0f} tokens")
    if not examples:
        die("No usable training samples. The chat template or tokenizer is not what this script expects.")
    if n_nolabel > 0.01 * len(rows):
        die(f"{n_nolabel} samples have no response tokens. Check the tokenizer/chat template.")
    return examples, stats


def epoch_order(n, seed, phase_id, epoch):
    import torch
    g = torch.Generator()
    g.manual_seed(seed * 1000 + phase_id * 100 + epoch)
    return torch.randperm(n, generator=g).tolist()


# ---------------------------------------------------------------- model
def load_base_for_training():
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        C.STUDENT_BASE, quantization_config=bnb, device_map={"": 0},
        torch_dtype=torch.bfloat16, attn_implementation="eager")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def make_model(kind, init_adapter):
    base = load_base_for_training()
    if kind == "phase1":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=C.LORA_R, lora_alpha=C.LORA_ALPHA, lora_dropout=C.LORA_DROPOUT, bias="none",
                         task_type="CAUSAL_LM", target_modules=list(C.LORA_TARGETS))
        return get_peft_model(base, cfg)
    from peft import PeftModel
    return PeftModel.from_pretrained(base, str(init_adapter), is_trainable=True)


# ---------------------------------------------------------------- checkpoints
def find_ckpt(run_dir):
    for name in ("ckpt", "ckpt_prev"):
        d = run_dir / name
        if (d / "state.pt").exists() and (d / "adapter" / "adapter_model.safetensors").exists():
            return d
    return None


def save_ckpt(run_dir, model, opt, sched, step):
    import torch
    tmp = run_dir / "ckpt_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp / "adapter"))
    torch.save({"step": step, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "py_rng": random.getstate()}, str(tmp / "state.pt"))
    ck, prev = run_dir / "ckpt", run_dir / "ckpt_prev"
    if prev.exists():
        shutil.rmtree(prev)
    if ck.exists():
        os.rename(ck, prev)
    os.rename(tmp, ck)
    if prev.exists():
        shutil.rmtree(prev)


def load_ckpt(d, model, opt, sched):
    import torch
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    res = set_peft_model_state_dict(model, load_file(str(d / "adapter" / "adapter_model.safetensors")))
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    if unexpected:
        die(f"Checkpoint {d} does not fit the model (unexpected keys, e.g. {unexpected[:3]}). Delete it and restart.")
    st = torch.load(str(d / "state.pt"), map_location="cpu", weights_only=False)
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    torch.set_rng_state(st["torch_rng"])
    torch.cuda.set_rng_state_all(st["cuda_rng"])
    random.setstate(st["py_rng"])
    return int(st["step"])


LOG_FIELDS = ["step", "epoch", "lr", "loss", "ce", "kl_orig", "kl_used", "n_kl", "grad_norm", "samples", "sec"]


def trim_log(path, keep_upto_step):
    if not path.exists():
        return
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= keep_upto_step]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- one phase
def train_phase(kind, examples, prep_stats, teacher, tok, args, device):
    import torch
    import torch.nn.functional as F
    from rk.kd import kl_original, kl_renormalised, alignment_report

    run_dir = C.r2_run_dir(kind, args.seed)
    adapter_out = run_dir / "adapter"
    if (run_dir / "DONE.json").exists() and not args.force:
        log(f"[{kind}] already finished ({run_dir}); skipping. Use --force to retrain.")
        return adapter_out
    if args.force and run_dir.exists():
        for name in ("DONE.json", "train_log.csv", "ckpt", "ckpt_prev", "ckpt_tmp", "adapter"):
            p = run_dir / name
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)

    phase_id = 1 if kind == "phase1" else 2
    lr = C.LR_PHASE1 if phase_id == 1 else C.LR_PHASE2
    kl_w, kl_mode = (0.0, None) if phase_id == 1 else BRANCHES[kind]
    init_adapter = None
    if phase_id == 2:
        p1 = C.r2_run_dir("phase1", args.seed)
        init_adapter = p1 / "adapter"
        if not (p1 / "DONE.json").exists():
            die(f"Phase 1 for seed {args.seed} is not finished ({p1}). Run: python r2_train.py --phase 1 --seed {args.seed}")

    n = len(examples)
    spe = math.ceil(n / C.GRAD_ACCUM)
    total = C.EPOCHS_PER_PHASE * spe
    if args.max_steps:
        total = min(total, args.max_steps)

    cfg = {"kind": kind, "seed": args.seed, "base_model": C.STUDENT_BASE, "init_adapter": str(init_adapter),
           "lr": lr, "kl_weight": kl_w, "kl_mode": kl_mode, "distill_temp": C.DISTILL_TEMP,
           "renorm_tau": args.renorm_tau if kl_mode == "renorm" else None,
           "epochs": C.EPOCHS_PER_PHASE, "grad_accum": C.GRAD_ACCUM, "micro_batch": 1,
           "steps_per_epoch": spe, "total_steps": total, "max_length": C.MAX_LENGTH,
           "lora": {"r": C.LORA_R, "alpha": C.LORA_ALPHA, "dropout": C.LORA_DROPOUT, "targets": C.LORA_TARGETS},
           "optimizer": "AdamW(betas=(0.9,0.999), eps=1e-8, weight_decay=0)", "schedule": "linear decay to 0, no warmup",
           "max_grad_norm": C.MAX_GRAD_NORM, "quantisation": "4-bit NF4, double quant, bf16 compute",
           "loss_averaging": "per-sample mean over response tokens, then mean over the 16 accumulated samples",
           "data": str(C.TRAIN_JSONL), "teacher_file": str(C.TEACHER_LOGITS) if phase_id == 2 else None,
           "limit": args.limit, "max_steps": args.max_steps, "prep": prep_stats, "versions": lib_versions()}
    write_json(run_dir / "config.json", cfg)

    if phase_id == 2:
        al = alignment_report(examples, teacher, n=args.align_check)
        write_json(run_dir / "alignment.json", al)
        log(f"[{kind}] teacher/student token alignment on {al.get('checked', 0)} samples: "
            f"mean match {al.get('mean_match', float('nan')):.3f}, fully aligned {al.get('share_fully_aligned', float('nan')):.2%}")
        have = sum(1 for ex in examples if ex["index"] in teacher)
        log(f"[{kind}] teacher probabilities available for {have}/{n} samples")
        if have < 0.95 * n:
            die("Teacher probabilities are missing for many samples; the logits file does not match the JSONL.")

    seed_everything(args.seed)
    torch.cuda.reset_peak_memory_stats()
    log(f"[{kind}] loading model (init adapter: {init_adapter}) ...")
    model = make_model(kind, init_adapter)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    log(f"[{kind}] trainable parameters: {n_params:,} (paper: about 41.5M)")
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total - s) / max(1, total)))

    log_path = run_dir / "train_log.csv"
    start = 0
    ck = find_ckpt(run_dir)
    if ck is not None:
        start = load_ckpt(ck, model, opt, sched)
        log(f"[{kind}] resumed from {ck} at step {start}/{total}")
        trim_log(log_path, start)
    elif log_path.exists():
        log_path.unlink()
    if not log_path.exists():
        with open(log_path, "w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()

    log(f"[{kind}] {n} samples, {spe} steps/epoch, {total} steps, lr {lr}, KL weight {kl_w} ({kl_mode})")
    times = deque(maxlen=20)
    bad_samples, bad_steps = 0, 0
    order_cache = {}
    for step in range(start, total):
        epoch, g = divmod(step, spe)
        if epoch not in order_cache:
            order_cache = {epoch: epoch_order(n, args.seed, phase_id, epoch)}
        group = order_cache[epoch][g * C.GRAD_ACCUM:(g + 1) * C.GRAD_ACCUM]
        t0 = time.time()
        cur_lr = sched.get_last_lr()[0]
        s_loss = s_ce = s_klo = s_klu = 0.0
        n_ok = n_kl = 0
        for i in group:
            ex = examples[i]
            ids = ex["input_ids"].to(device=device, dtype=torch.long).unsqueeze(0)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids))
            ls = ex["label_start"]
            resp_logits = out.logits[0, ls - 1:-1].float()      # positions that predict response tokens
            targets = ids[0, ls:]
            ce = F.cross_entropy(resp_logits, targets)
            kl_o = kl_u = None
            t = teacher.get(ex["index"]) if teacher is not None else None
            if t is not None:
                if kl_mode == "orig" and kl_w > 0:
                    kl_o = kl_original(resp_logits, t[0], t[1], C.DISTILL_TEMP)
                    kl_u = kl_o
                else:
                    with torch.no_grad():
                        kl_o = kl_original(resp_logits.detach(), t[0], t[1], C.DISTILL_TEMP)
                    if kl_mode == "renorm" and kl_w > 0:
                        kl_u = kl_renormalised(resp_logits, t[0], t[1], args.renorm_tau, C.DISTILL_TEMP)
            loss = (1.0 - kl_w) * ce
            if kl_u is not None:
                loss = loss + kl_w * kl_u
            if not torch.isfinite(loss):
                bad_samples += 1
                log(f"  WARNING: non-finite loss on sample {ex['index']} (skipped; {bad_samples} so far)")
                if bad_samples > 50:
                    die("Too many non-finite losses; stopping.")
                del out, resp_logits, ce, loss
                continue
            (loss / len(group)).backward()
            s_loss += float(loss.detach())
            s_ce += float(ce.detach())
            if kl_o is not None:
                s_klo += float(kl_o.detach())
                n_kl += 1
            if kl_u is not None:
                s_klu += float(kl_u.detach())
            n_ok += 1
            del out, resp_logits, ce, loss, kl_o, kl_u

        gn = torch.nn.utils.clip_grad_norm_(trainable, C.MAX_GRAD_NORM)
        gn = float(gn)
        if math.isfinite(gn):
            opt.step()
        else:
            bad_steps += 1
            log(f"  WARNING: non-finite gradient norm at step {step + 1}; update skipped ({bad_steps} so far)")
            if bad_steps > 5:
                die("Too many non-finite gradient steps; stopping.")
        sched.step()
        opt.zero_grad(set_to_none=True)

        dt = time.time() - t0
        times.append(dt)
        row = {"step": step + 1, "epoch": epoch + 1, "lr": f"{cur_lr:.3e}",
               "loss": f"{s_loss / max(1, n_ok):.5f}", "ce": f"{s_ce / max(1, n_ok):.5f}",
               "kl_orig": f"{s_klo / n_kl:.5f}" if n_kl else "",
               "kl_used": f"{s_klu / n_kl:.5f}" if (n_kl and kl_mode == 'renorm') else (f"{s_klo / n_kl:.5f}" if (n_kl and kl_w > 0) else ""),
               "n_kl": n_kl, "grad_norm": f"{gn:.4f}", "samples": n_ok, "sec": f"{dt:.1f}"}
        with open(log_path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)
        if (step + 1) % 10 == 0 or step + 1 == total or step == start:
            avg = sum(times) / len(times)
            eta_h = avg * (total - step - 1) / 3600
            log(f"[{kind}] step {step + 1}/{total}  loss {row['loss']}  ce {row['ce']}  kl {row['kl_orig'] or '-'}  "
                f"lr {row['lr']}  {avg:.1f}s/step  ETA {eta_h:.1f} h")
        if (step + 1) % args.save_every == 0 or step + 1 == total:
            save_ckpt(run_dir, model, opt, sched, step + 1)

    avg = sum(times) / max(1, len(times))
    full_steps = C.EPOCHS_PER_PHASE * math.ceil(C.EXPECTED_TRAIN_ROWS / C.GRAD_ACCUM)
    log(f"[{kind}] average {avg:.1f}s per step; a full phase ({full_steps} steps) would take about {avg * full_steps / 3600:.1f} h")
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 30
    peak_res = torch.cuda.max_memory_reserved() / 2 ** 30
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    log(f"[{kind}] peak GPU memory: {peak_alloc:.1f} GB allocated, {peak_res:.1f} GB reserved, card {card:.1f} GB")
    log(f"[{kind}] saving adapter to {adapter_out}")
    model.save_pretrained(str(adapter_out))
    tok.save_pretrained(str(adapter_out))

    with open(log_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    last = rows[-50:]
    mean = lambda key: (sum(float(r[key]) for r in last if r[key] != "") / max(1, sum(1 for r in last if r[key] != ""))) if last else None
    write_json(run_dir / "DONE.json", {
        "kind": kind, "seed": args.seed, "steps": total, "trainable_params": n_params,
        "last50_mean_loss": mean("loss"), "last50_mean_ce": mean("ce"), "last50_mean_kl_orig": mean("kl_orig"),
        "skipped_samples": bad_samples, "skipped_steps": bad_steps, "sec_per_step": avg,
        "peak_gpu_gb_allocated": peak_alloc, "peak_gpu_gb_reserved": peak_res, "gpu_gb_total": card,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "adapter": str(adapter_out)})
    for name in ("ckpt", "ckpt_prev"):
        if (run_dir / name).exists():
            shutil.rmtree(run_dir / name)

    del model, opt, sched, trainable
    gc.collect()
    torch.cuda.empty_cache()
    return adapter_out


def main():
    setup_console()
    args = parse_args()
    import torch
    device = need_cuda()
    if not torch.cuda.is_bf16_supported():
        die("This GPU does not support bfloat16 (needs an RTX 30xx or newer). The paper's runs used bf16.")
    log(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    free_b, total_b = torch.cuda.mem_get_info()
    if free_b < 0.8 * total_b:
        log(f"WARNING: only {free_b / 2**30:.1f} GB of GPU memory is free. If Ollama is running, stop its models "
            "first ('ollama ps' shows them, 'ollama stop <name>' frees them) or training may run out of memory.")

    rows = read_jsonl(C.TRAIN_JSONL)
    if not args.limit and len(rows) != C.EXPECTED_TRAIN_ROWS:
        die(f"{C.TRAIN_JSONL} has {len(rows)} rows, expected {C.EXPECTED_TRAIN_ROWS}.")
    if args.limit and not args.longest:
        rows = rows[:args.limit]
        log(f"SMOKE/LIMIT MODE: using the first {len(rows)} samples")

    from rk.llm import load_tokenizer
    tok = load_tokenizer(C.STUDENT_BASE)
    examples, prep = build_examples(rows, tok)
    if args.limit and args.longest:
        examples = sorted(examples, key=lambda e: -len(e["input_ids"]))[:args.limit]
        log(f"SMOKE/LONGEST MODE: using the {len(examples)} longest samples "
            f"({len(examples[-1]['input_ids'])} to {len(examples[0]['input_ids'])} tokens)")

    if args.phase in ("1", "all"):
        train_phase("phase1", examples, prep, None, tok, args, device)

    if args.phase in ("2", "all"):
        todo = [b for b in args.branches
                if args.force or not (C.r2_run_dir(b, args.seed) / "DONE.json").exists()]
        if not todo:
            log("All requested Phase 2 branches are already finished.")
            return
        from rk.kd import load_teacher
        teacher = load_teacher(C.TEACHER_LOGITS)
        for b in args.branches:
            train_phase(b, examples, prep, teacher, tok, args, device)
    log("Done.")


if __name__ == "__main__":
    main()
