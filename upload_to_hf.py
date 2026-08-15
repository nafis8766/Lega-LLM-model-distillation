"""
Helper script to upload trained LoRA adapters and GGUF models to Hugging Face Hub.

Repository: https://huggingface.co/nafis8766/Efficient_legal_model_distillation

Usage:
    # 1. Set your Hugging Face write token:
    #    export HF_TOKEN=hf_your_token_here (Linux/Mac)
    #    $env:HF_TOKEN="hf_your_token_here" (PowerShell)
    # 2. Run the script:
    #    python upload_to_hf.py
"""

import os
import argparse
from huggingface_hub import HfApi, login

REPO_ID = "nafis8766/Efficient_legal_model_distillation"

def main():
    parser = argparse.ArgumentParser(description="Upload models to Hugging Face Hub")
    parser.add_argument("--repo-id", default=REPO_ID, help="Target Hugging Face repo ID")
    parser.add_argument("--adapter-dir", default="gemma-2-2b-distilled-fulldata-p3", help="Adapter folder to upload")
    parser.add_argument("--gguf-file", default="gemma-2-2b-legal-q4.gguf", help="GGUF file to upload")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN environment variable not set. Prompting for login...")
        login()
    else:
        login(token=token)

    api = HfApi()
    print(f"Uploading to repository: {args.repo_id}")

    # 1. Upload LoRA Adapter Folder
    if os.path.isdir(args.adapter_dir):
        print(f"\n[1/2] Uploading adapter directory: {args.adapter_dir}...")
        api.upload_folder(
            folder_path=args.adapter_dir,
            repo_id=args.repo_id,
            path_in_repo="adapter",
            repo_type="model",
        )
        print(f" Adapter successfully uploaded to {args.repo_id}/adapter")
    else:
        print(f"\n[1/2] Adapter directory '{args.adapter_dir}' not found. Skipping adapter upload.")

    # 2. Upload GGUF Quantized Model
    if os.path.isfile(args.gguf_file):
        print(f"\n[2/2] Uploading GGUF model: {args.gguf_file}...")
        api.upload_file(
            path_or_fileobj=args.gguf_file,
            path_in_repo=os.path.basename(args.gguf_file),
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f" GGUF model successfully uploaded to {args.repo_id}/{os.path.basename(args.gguf_file)}")
    else:
        print(f"\n[2/2] GGUF file '{args.gguf_file}' not found. Skipping GGUF upload.")

    print(f"\n All uploads completed! View your model at: https://huggingface.co/{args.repo_id}")

if __name__ == "__main__":
    main()
