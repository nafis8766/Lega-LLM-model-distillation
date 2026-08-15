import os
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# ── Resume / skip controls ──────────────────────────────────────────────────────
# Phase 3: KL polish pass on top of Stage 7 (gemma-2-2b-distilled-fulldata).
# Skips Phase 1 and Phase 2 — loads Stage 7 adapter directly.
PHASE1_CHECKPOINT = None
PHASE2_RESUME_CHECKPOINT = None
PHASE2_REMAINING_STEPS = 0
PHASE2_RESUME_LR = 5e-5
PHASE2_KL_WEIGHT = 0.4

PHASE3_START_MODEL = "./gemma-2-2b-distilled-fulldata"
RUN_PHASE3 = False              # Phase 3 was found to degrade quality — do not run
PHASE3_KL_WEIGHT = 0.4
PHASE3_MAX_STEPS = 590
PHASE3_LR = 1e-5
PHASE3_OUTPUT = "gemma-2-2b-distilled-fulldata-p3"


class DataCollatorForCompletionOnlyLM:
    """Masks all tokens up to and including the response template in labels."""

    def __init__(self, response_template, tokenizer):
        self.response_template = response_template
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    def __call__(self, features):
        input_ids_list = [
            f["input_ids"] if isinstance(f["input_ids"], torch.Tensor)
            else torch.tensor(f["input_ids"], dtype=torch.long)
            for f in features
        ]
        max_len = max(ids.shape[0] for ids in input_ids_list)

        batch_input_ids, batch_attn, batch_labels = [], [], []
        for ids in input_ids_list:
            seq_len = ids.shape[0]
            pad_len = max_len - seq_len
            padded = torch.cat([ids, torch.full((pad_len,), self.pad_token_id, dtype=torch.long)])
            attn   = torch.cat([torch.ones(seq_len, dtype=torch.long),
                                 torch.zeros(pad_len, dtype=torch.long)])
            lbl    = torch.full((max_len,), -100, dtype=torch.long)
            ids_list = ids.tolist()
            tpl = self.response_template
            for i in range(len(ids_list) - len(tpl), -1, -1):
                if ids_list[i:i + len(tpl)] == tpl:
                    lbl[i + len(tpl):seq_len] = ids[i + len(tpl):]
                    break
            batch_input_ids.append(padded)
            batch_attn.append(attn)
            batch_labels.append(lbl)

        batch = {
            "input_ids":      torch.stack(batch_input_ids),
            "attention_mask": torch.stack(batch_attn),
            "labels":         torch.stack(batch_labels),
        }
        # Pass through numeric extra fields only (e.g. example_index); skip strings/dicts
        for key in features[0]:
            if key not in batch:
                vals = [f[key] for f in features]
                if isinstance(vals[0], torch.Tensor):
                    batch[key] = torch.stack(vals)
                elif isinstance(vals[0], (int, float)):
                    batch[key] = torch.tensor(vals)
        return batch

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_ID           = "google/gemma-2-2b-it"
OUTPUT_MODEL_NAME  = "gemma-2-2b-distilled-fulldata"
DATASET_FILE       = "distillation_data_seqkd_9b.jsonl"
OFFLINE_LOGITS_FILE = "distillation_logits_top50_9b.pt"

# Must match the value used in local_seqkd_generator.py — already baked into
# saved teacher probs. Applied to student logits during KL loss to match.
DISTILL_TEMP = 4.0


# ── Sparse KD Trainer ──────────────────────────────────────────────────────────

class SparseKDTrainer(SFTTrainer):
    def __init__(self, kl_weight=0.5, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_weight = kl_weight

        print("\n[SeqKD] Loading offline teacher probability tensors...")
        try:
            # FIX: weights_only=False — file contains nested dicts of tensors,
            # not plain tensors. weights_only=True raises an error on this format.
            self.teacher_probs = torch.load(
                OFFLINE_LOGITS_FILE, map_location="cpu", weights_only=False
            )
            print(f"  Loaded {len(self.teacher_probs)} teacher logit entries. "
                  f"Sparse KD active.")
        except Exception as e:
            print(f"  WARNING: Could not load logits ({e}). "
                  f"Falling back to standard CE only.")
            self.teacher_probs = None

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):

        # ── 1. Cross-entropy loss ───────────────────────────────────────────────
        labels          = inputs.pop("labels", None)
        example_indices = inputs.pop("example_index", None)

        outputs        = model(**inputs)
        student_logits = outputs.logits

        loss_ce = torch.tensor(0.0, device=student_logits.device)
        if labels is not None:
            shift_logits = student_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,   # respects loss mask explicitly
            )

        # ── 2. Sparse KL divergence loss ───────────────────────────────────────
        loss_kl = torch.tensor(0.0, device=student_logits.device)

        if (self.teacher_probs is not None
                and example_indices is not None
                and labels is not None):

            batch_kl = torch.tensor(0.0, device=student_logits.device)

            for b_idx in range(student_logits.shape[0]):
                global_idx = str(example_indices[b_idx].item())

                if global_idx not in self.teacher_probs:
                    continue

                teacher_seq    = self.teacher_probs[global_idx]
                s_logits       = student_logits[b_idx]

                # logit[i] predicts label[i+1], so shift labels left by 1 to align
                # student logits with the teacher's generation steps.
                shifted_valid        = labels[b_idx][1:] != -100   # [seq_len - 1]
                valid_student_logits = s_logits[:-1][shifted_valid]

                min_len = min(len(teacher_seq), valid_student_logits.shape[0])
                if min_len == 0:
                    continue

                seq_kl = torch.tensor(0.0, device=student_logits.device)

                for step in range(min_len):
                    t_indices = teacher_seq[step]["indices"].to(
                        student_logits.device, dtype=torch.long
                    )
                    t_probs = teacher_seq[step]["probs"].to(
                        student_logits.device, dtype=torch.float32
                    )

                    s_step_logits = valid_student_logits[step]

                    # FIX: Apply DISTILL_TEMP to student logits before softmax.
                    # Teacher probs were saved with temp=4.0 already applied in
                    # local_seqkd_generator.py. Student must be softened the same
                    # way — without this, KL compares soft teacher vs sharp student.
                    s_log_probs        = F.log_softmax(s_step_logits / DISTILL_TEMP, dim=-1)
                    s_log_probs_subset = s_log_probs[t_indices]

                    step_kl  = F.kl_div(s_log_probs_subset, t_probs, reduction="sum")
                    seq_kl  += step_kl

                batch_kl += seq_kl / min_len

            loss_kl = batch_kl / student_logits.shape[0]

        # ── 3. Combined loss ───────────────────────────────────────────────────
        loss = (1.0 - self.kl_weight) * loss_ce + self.kl_weight * loss_kl
        return (loss, outputs) if return_outputs else loss


# ── Dataset helpers ────────────────────────────────────────────────────────────

def add_indices(example, idx):
    example["example_index"] = idx
    return example


def make_formatting_func(tokenizer):
    """
    Applies Gemma-2 chat template to the messages column.
    SFTTrainer calls this per example to get the training string.
    The reasoning key is intentionally ignored — it is audit-only.
    """
    def formatting_func(example):
        return tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
    return formatting_func


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("Initializing Progressive Distillation Pipeline...")

    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

    # ── Dataset ────────────────────────────────────────────────────────────────
    raw_dataset = load_dataset("json", data_files=DATASET_FILE, split="train")
    dataset     = raw_dataset.map(add_indices, with_indices=True)
    print(f"Dataset loaded: {len(dataset)} samples")

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = 'right'

    # ── Model ──────────────────────────────────────────────────────────────────
    # FIX: bfloat16 compute dtype — matches Gemma-2 training dtype, uses fast
    # bf16 tensor cores on RTX 4080 Super, saves ~2GB VRAM vs float32.
    # double_quant saves an additional ~0.4GB.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    device_map = "auto" if torch.cuda.is_available() else {"": "cpu"}

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.bfloat16,       # FIX: match compute dtype
        attn_implementation="eager",
    )

    # ── LoRA ───────────────────────────────────────────────────────────────────
    # Stage 3: r=32/alpha=64 — increased rank to give the 2B student more
    # capacity to absorb the 9B teacher distribution on the realigned dataset.
    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj'
        ],
    )

    # ── Loss masking collator ──────────────────────────────────────────────────
    # FIX: Pass token IDs directly instead of the template string.
    # DataCollatorForCompletionOnlyLM encodes the string independently, which
    # produces different IDs than the tokenizer sees inside the full chat template
    # (special tokens like <start_of_turn> behave differently in isolation).
    # Passing IDs directly bypasses this mismatch entirely.
    #
    # Gemma-2 assistant turn token IDs:
    #   106  = <start_of_turn>
    #   2516 = "model"
    #   108  = newline \n
    collator = DataCollatorForCompletionOnlyLM(
        response_template=[106, 2516, 108],
        tokenizer=tokenizer,
    )

    formatting_func = make_formatting_func(tokenizer)

    skipping_to_p3 = PHASE3_START_MODEL and os.path.isdir(PHASE3_START_MODEL) and RUN_PHASE3
    resuming_p2 = (not skipping_to_p3) and PHASE2_RESUME_CHECKPOINT and os.path.isdir(PHASE2_RESUME_CHECKPOINT)
    loading_p1 = (not skipping_to_p3) and (not resuming_p2) and PHASE1_CHECKPOINT and os.path.isdir(PHASE1_CHECKPOINT)

    # ── Phase 1: SFT tone alignment ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 1: SFT Tone Alignment (CE loss only)")
    print("=" * 60)

    if skipping_to_p3:
        print(f"  Skipping Phase 1 — jumping straight to Phase 3 from {PHASE3_START_MODEL}")
        model = prepare_model_for_kbit_training(model)
        phase3_base_model = PeftModel.from_pretrained(model, PHASE3_START_MODEL, is_trainable=True)
        phase2_model_for_p3 = phase3_base_model
    elif loading_p1:
        print(f"  Skipping Phase 1 training — loading from {PHASE1_CHECKPOINT}")
        model = prepare_model_for_kbit_training(model)
        phase2_start_model = PeftModel.from_pretrained(model, PHASE1_CHECKPOINT, is_trainable=True)
    elif resuming_p2:
        # Phase 2 checkpoint already contains Phase 1 weights — load it directly.
        print(f"  Skipping Phase 1 — Phase 2 checkpoint embeds Phase 1 weights.")
        print(f"  Loading Phase 2 checkpoint: {PHASE2_RESUME_CHECKPOINT}")
        # prepare_model_for_kbit_training must be called before loading the PEFT adapter
        # on a quantized model, otherwise LoRA gradients are silently zeroed (grad_norm=0).
        model = prepare_model_for_kbit_training(model)
        phase2_start_model = PeftModel.from_pretrained(model, PHASE2_RESUME_CHECKPOINT, is_trainable=True)
    else:
        training_args_phase1 = SFTConfig(
            output_dir="./distilled_phase1_v2",
            num_train_epochs=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=1e-4,
            logging_steps=10,
            save_steps=200,
            remove_unused_columns=False,
            max_length=2048,
            packing=False,
            bf16=True,
            dataset_text_field=None,
        )

        trainer_p1 = SFTTrainer(
            model=model,
            train_dataset=dataset,
            peft_config=peft_config,
            data_collator=collator,
            formatting_func=formatting_func,
            processing_class=tokenizer,
            args=training_args_phase1,
        )

        trainer_p1.train()
        phase2_start_model = trainer_p1.model

    # ── Phase 2: Sparse KL distillation ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 2: Sequence-Level Sparse KL Divergence")
    print("=" * 60)

    if skipping_to_p3:
        print(f"  Skipping Phase 2 — already complete, model loaded from {PHASE3_START_MODEL}")
        trainer_p2 = None
    elif resuming_p2:
        # Train only the remaining steps with the LR where it left off.
        p2_lr = PHASE2_RESUME_LR
        p2_max_steps = PHASE2_REMAINING_STEPS
        print(f"  Remaining steps: {p2_max_steps}  |  Starting LR: {p2_lr:.6e}")
    else:
        p2_lr = 5e-5
        p2_max_steps = -1  # use num_train_epochs

    if not skipping_to_p3:
        training_args_phase2 = SFTConfig(
            output_dir="./distilled_phase2_v2",
            num_train_epochs=3,
            max_steps=p2_max_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=p2_lr,
            logging_steps=10,
            save_steps=200,
            remove_unused_columns=False,
            max_length=2048,
            packing=False,
            bf16=True,
            dataset_text_field=None,
        )

        trainer_p2 = SparseKDTrainer(
            kl_weight=PHASE2_KL_WEIGHT,
            model=phase2_start_model,
            train_dataset=dataset,
            data_collator=collator,
            formatting_func=formatting_func,
            processing_class=tokenizer,
            args=training_args_phase2,
        )

        trainer_p2.train()

        print("\nSaving Phase 2 model...")
        trainer_p2.model.save_pretrained(OUTPUT_MODEL_NAME)
        tokenizer.save_pretrained(OUTPUT_MODEL_NAME)
        print(f"  Saved to: {OUTPUT_MODEL_NAME}")

    # ── Phase 3: Higher KL, 1 extra epoch ─────────────────────────────────────
    if RUN_PHASE3:
        print("\n" + "=" * 60)
        print("PHASE 3: Extended KL Distillation (kl_weight=0.5, 1 epoch)")
        print("=" * 60)
        print(f"  Steps: {PHASE3_MAX_STEPS}  |  LR: {PHASE3_LR:.1e}  |  kl_weight: {PHASE3_KL_WEIGHT}")

        training_args_phase3 = SFTConfig(
            output_dir="./distilled_phase3",
            max_steps=PHASE3_MAX_STEPS,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=PHASE3_LR,
            logging_steps=10,
            save_steps=200,
            remove_unused_columns=False,
            max_length=2048,
            packing=False,
            bf16=True,
            dataset_text_field=None,
        )

        p3_model = phase2_model_for_p3 if skipping_to_p3 else trainer_p2.model
        trainer_p3 = SparseKDTrainer(
            kl_weight=PHASE3_KL_WEIGHT,
            model=p3_model,
            train_dataset=dataset,
            data_collator=collator,
            formatting_func=formatting_func,
            processing_class=tokenizer,
            args=training_args_phase3,
        )

        trainer_p3.train()

        print(f"\nSaving Phase 3 model...")
        trainer_p3.model.save_pretrained(PHASE3_OUTPUT)
        tokenizer.save_pretrained(PHASE3_OUTPUT)
        print(f"  Saved to: {PHASE3_OUTPUT}")
        print(f"\n✅ Full pipeline complete. Run benchmark_student.py with ADAPTER_PATH='{PHASE3_OUTPUT}'")
    else:
        print(f"\n✅ Distillation complete. Model saved to: {OUTPUT_MODEL_NAME}")
        print("   Next step: run benchmark_student.py with BERTScore + ROUGE-L")

    print(f"   Reminder: DISTILL_TEMP={DISTILL_TEMP} — do not re-apply temperature at inference.")


if __name__ == "__main__":
    main()