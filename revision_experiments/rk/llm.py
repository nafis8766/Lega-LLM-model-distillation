"""Text generation: Ollama (teacher references, question writer) and
Hugging Face models (student, optional HF teacher)."""
import time

from . import config as C
from .common import log, die


# ---------------------------------------------------------------- Ollama
def ollama_models():
    import requests
    r = requests.get(f"{C.OLLAMA_URL}/api/tags", timeout=10)
    r.raise_for_status()
    return [m.get("name", "") for m in r.json().get("models", [])]


def ollama_has(model):
    names = ollama_models()
    want = model if ":" in model else model + ":latest"
    return any(n == want or n == model for n in names)


def ollama_unload(model):
    """Free the GPU memory Ollama holds for `model` (it otherwise keeps it for 5 minutes)."""
    try:
        import requests
        requests.post(f"{C.OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        log(f"Unloaded Ollama model {model} from GPU memory")
    except Exception as e:
        log(f"(could not unload Ollama model {model}: {e})")


def ollama_generate(prompt, model, temperature=0.0, seed=C.DEFAULT_SEED,
                    num_predict=C.TEACHER_MAX_NEW_TOKENS, num_ctx=C.OLLAMA_NUM_CTX,
                    timeout=1800, retries=3):
    """Return (text, info). Raises after `retries` failed attempts; never returns an error string."""
    import requests
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "seed": seed,
                    "num_predict": num_predict, "num_ctx": num_ctx},
    }
    last = None
    for attempt in range(1, retries + 1):
        t0 = time.time()
        try:
            r = requests.post(f"{C.OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
            r.raise_for_status()
            j = r.json()
            info = {
                "latency_s": round(time.time() - t0, 2),
                "eval_count": j.get("eval_count"),
                "prompt_eval_count": j.get("prompt_eval_count"),
                "done_reason": j.get("done_reason"),
            }
            return j.get("response", "").strip(), info
        except Exception as e:
            last = e
            log(f"  Ollama call failed (attempt {attempt}/{retries}): {e}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"Ollama failed {retries} times: {last}")


# ---------------------------------------------------------------- Hugging Face
def load_tokenizer(model_id=C.STUDENT_BASE):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    return tok


def load_causal_lm_4bit(model_id, compute_dtype="float32", double_quant=False, adapter=None):
    """4-bit NF4 model on GPU 0.

    Student evaluation uses float32 compute without double quant, as benchmark_student.py did.
    The HF teacher uses bfloat16 compute with double quant, as local_seqkd_generator.py did.
    """
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    dtype = getattr(torch, compute_dtype)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=double_quant)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map={"": 0},
        torch_dtype=dtype, attn_implementation="eager")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model


def chat_generate(model, tok, user_content, max_new_tokens=C.STUDENT_MAX_NEW_TOKENS):
    """Greedy generation with the Gemma chat template. Returns (text, n_new_tokens, seconds)."""
    import torch
    text = tok.apply_chat_template([{"role": "user", "content": user_content}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    terminators = [tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=terminators, pad_token_id=pad)
    secs = time.time() - t0
    n_in = enc["input_ids"].shape[-1]
    new = out[0][n_in:]
    return tok.decode(new, skip_special_tokens=True).strip(), int(new.shape[-1]), round(secs, 2)


class HFTeacher:
    """Optional teacher backend: google/gemma-2-9b-it in 4-bit, greedy (the model that made the training data)."""

    def __init__(self):
        import torch
        if not torch.cuda.is_available():
            die("The HF teacher needs a CUDA GPU.")
        log(f"Loading {C.TEACHER_HF} in 4-bit (bf16 compute) ...")
        self.tok = load_tokenizer(C.TEACHER_HF)
        self.model = load_causal_lm_4bit(C.TEACHER_HF, compute_dtype="bfloat16", double_quant=True)

    def generate(self, prompt, max_new_tokens=768):
        text, n, secs = chat_generate(self.model, self.tok, prompt, max_new_tokens=max_new_tokens)
        return text, {"latency_s": secs, "eval_count": n}
