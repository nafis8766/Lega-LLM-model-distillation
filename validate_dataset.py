import json
import random
import pandas as pd
import os

INPUT_JSONL = "distillation_data_seqkd_9b.jsonl"
OUTPUT_CSV = "review_sample_9b.csv"

def extract_thought_and_answer(content):
    if "<thought>" in content and "</thought>" in content:
        parts = content.split("</thought>")
        thought = parts[0].replace("<thought>", "").strip()
        answer = parts[1].strip()
        return thought, answer
    return "NO THOUGHT TAG", content.strip()

def main():
    if not os.path.exists(INPUT_JSONL):
        print(f"File {INPUT_JSONL} not found! Please download it from Colab Google Drive first.")
        return

    data = []
    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
            
    if not data:
        print("Dataset is empty.")
        return

    print(f"Total entries loaded: {len(data)}")
    
    # Randomly sample 100 entries (or all if < 100)
    sample_size = min(100, len(data))
    sampled_data = random.sample(data, sample_size)
    
    csv_rows = []
    for entry in sampled_data:
        messages = entry.get("messages", [])
        if len(messages) >= 2:
            user_msg = messages[0]["content"]
            model_msg = messages[1]["content"]
            
            # Extract just the question part from the RAG prompt for easy reading
            question = user_msg.split("QUESTION: \n")[-1].strip()
            
            thought, answer = extract_thought_and_answer(model_msg)
            
            csv_rows.append({
                "Query": question,
                "Reasoning (3 Steps)": thought,
                "Final Answer": answer
            })

    df = pd.DataFrame(csv_rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    
    print(f"Successfully generated {OUTPUT_CSV}!")
    print("Open this file in Excel to randomly audit the 3-step CoT compression.")

if __name__ == "__main__":
    main()
