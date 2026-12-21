"""QLoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct for DuckDB text-to-SQL.

Runs on a single 16GB GPU (RTX 5070 Ti, sm_120). 4-bit NF4 base + LoRA adapters.
"""
import os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SMOKE = bool(os.environ.get("SMOKE"))
OUTDIR = r"C:\Users\veermickey\projects\duckdb-coder-1.5b\out" + ("_smoke" if SMOKE else "")
MAXLEN = 1024

SYSTEM = (
    "You are a DuckDB SQL expert. Given an optional database schema and a "
    "question, respond with a single valid DuckDB SQL query that answers it. "
    "Output only the SQL query, no explanation."
)

tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def to_prompt_completion(ex):
    schema = (ex.get("schema") or "").strip()
    user = (f"Database schema (DuckDB):\n{schema}\n\n" if schema else "") + \
           f"Question: {ex['prompt'].strip()}"
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return {"prompt": prompt, "completion": ex["query"].strip()}


ds = load_dataset("motherduckdb/duckdb-text2sql-25k", split="train")
ds = ds.map(to_prompt_completion, remove_columns=ds.column_names)
ds = ds.filter(lambda e: len(e["completion"]) > 0)
split = ds.train_test_split(test_size=300, seed=42)
train_ds, val_ds = split["train"], split["test"]
if SMOKE:
    train_ds, val_ds = train_ds.select(range(200)), val_ds.select(range(50))
print(f"train={len(train_ds)} val={len(val_ds)} SMOKE={SMOKE}")

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0},
)
model.config.use_cache = False

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)

cfg = SFTConfig(
    output_dir=OUTDIR,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=2,
    max_steps=5 if SMOKE else -1,
    lr_scheduler_type="cosine",
    warmup_steps=5 if SMOKE else 40,
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="paged_adamw_8bit",
    logging_steps=1 if SMOKE else 25,
    save_strategy="no" if SMOKE else "epoch",
    eval_strategy="no" if SMOKE else "epoch",
    max_length=MAXLEN,
    completion_only_loss=True,
    packing=False,
    report_to="none",
    dataloader_num_workers=0,
)

trainer = SFTTrainer(
    model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds,
    processing_class=tok, peft_config=lora,
)
trainer.train()
trainer.save_model(OUTDIR + r"\adapter")
tok.save_pretrained(OUTDIR + r"\adapter")
print("TRAIN_DONE ->", OUTDIR + r"\adapter")
