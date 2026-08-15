import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Configuration
BASE_MODEL_ID = "google/gemma-2-2b-it"
ADAPTER_PATH = "./gemma-2-2b-distilled-fulldata"

def main():
    print("Loading Distilled Student Model...")
    
    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    
    # 2. Quantization Config (Same as training to fit in memory)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32, # float32 for compatibility
    )

    # 3. Load Base Model
    device_map = "auto"
    if not torch.cuda.is_available():
        device_map = {"": "cpu"}
        bnb_config = None

    print(f"Loading base model: {BASE_MODEL_ID}")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.float32,
        attn_implementation="eager", # Setup solely for compatibility
    )

    # 4. Load & Apply Adapters
    print(f"Loading adapter: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    
    print("\nModel Loaded!\n")
    print("=" * 50)
    print("   BANGLADESH LEGAL AI - STUDENT MODEL CHAT")
    print("=" * 50)
    print("Commands: 'exit' to quit | '/clear' to reset conversation\n")

    conversation = []

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye.")
            break
        if user_input.lower() == "/clear":
            conversation = []
            print("Conversation cleared.")
            continue

        conversation.append({"role": "user", "content": user_input})

        inputs = tokenizer.apply_chat_template(
            conversation,
            return_tensors="pt",
            add_generation_prompt=True,
            return_dict=True,
        ).to(model.device)

        token_count = inputs["input_ids"].shape[-1]
        if token_count > 7000:
            print(f"[Warning: context at {token_count} tokens — approaching limit. Use /clear to reset.]")

        print("\nGenerating...")
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )

        input_ids_tensor = inputs["input_ids"]
        response = tokenizer.decode(outputs[0][input_ids_tensor.shape[-1]:], skip_special_tokens=True).strip()

        conversation.append({"role": "assistant", "content": response})

        print("\nModel:")
        print(response)
        print("-" * 50)

if __name__ == "__main__":
    main()
