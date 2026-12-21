import os
from huggingface_hub import snapshot_download
from datasets import load_dataset

print("=== downloading base model Qwen2.5-Coder-1.5B-Instruct ===")
p = snapshot_download(
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*", "*.model", "merges.txt", "vocab.json"],
)
print("model cached at:", p)

print("=== loading training dataset motherduckdb/duckdb-text2sql-25k ===")
ds = load_dataset("motherduckdb/duckdb-text2sql-25k", split="train")
print("rows:", len(ds), "| columns:", ds.column_names)
print("--- sample row ---")
ex = ds[0]
for k, v in ex.items():
    s = str(v)
    print(f"[{k}] ({len(s)} chars): {s[:400]}")
print("DOWNLOAD_DONE")
