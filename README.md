# duckdb-coder-1.5b

Fine-tune a small code model to translate natural language into **DuckDB SQL**, then
measure it the way that actually matters: **execution accuracy** — run the predicted
query against a real DuckDB database and compare result sets to the gold query.

- **Model (QLoRA adapter):** [veermshah/duckdb-coder-1.5b](https://huggingface.co/veermshah/duckdb-coder-1.5b)
- **Base:** [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (Apache-2.0)
- **Data:** [motherduckdb/duckdb-text2sql-25k](https://huggingface.co/datasets/motherduckdb/duckdb-text2sql-25k) (CC-BY-SA-4.0)

## Results

Execution accuracy on the 75-question [DuckDB-NSQL](https://github.com/NumbersStationAI/DuckDB-NSQL)
benchmark (greedy decoding, result-set comparison on real DuckDB databases):

| Model | Execution accuracy |
|---|---|
| Qwen2.5-Coder-1.5B-Instruct (base) | 36.8% (25/68) |
| **duckdb-coder-1.5b (fine-tuned)** | **60.3% (41/68)** |

Same 68-question scored set for both (7 of 75 need live internet and are excluded) —
a **+23.5 point** absolute gain, **+64% relative**. Trained on a single RTX 5070 Ti
(16 GB) in ~2h23m; final train loss 0.302, held-out token accuracy 92.7%.

## Why execution accuracy, not string match

Two correct SQL queries can look completely different (`JOIN` order, aliases,
subquery vs CTE). String/BLEU metrics punish valid answers and reward wrong ones that
happen to look like the reference. This harness instead:

1. Builds a fresh DuckDB database from each benchmark item's `setup_sql`.
2. Runs the **gold** query and the **predicted** query, each via
   `CREATE OR REPLACE TABLE ddb_benchmark_result AS <query>` then the item's
   `validation_sql`.
3. Compares the two result sets order-insensitively.

A gold-as-prediction sanity run scores 98.5%, confirming the scorer itself is sound.

## Reproduce

```bash
conda create -n ml python=3.12 && conda activate ml
pip install -r requirements.txt   # PyTorch cu128 wheels — needed for Blackwell GPUs

python download.py                # base model + training dataset
python train.py                   # QLoRA, 2 epochs -> out/adapter
python eval_bench.py --base       # baseline
python eval_bench.py              # fine-tuned
```

`SMOKE=1 python train.py` runs a tiny smoke pass.

## Files

| File | Purpose |
|---|---|
| `train.py` | QLoRA fine-tuning (4-bit NF4, completion-only loss) |
| `eval_bench.py` | Execution-accuracy benchmark harness |
| `download.py` | Fetch base model + dataset |
| `requirements.txt` | Pinned environment |

## License

Code: MIT. The released model weights are CC-BY-SA-4.0 (inherited from the training
dataset). See the [model card](https://huggingface.co/veermshah/duckdb-coder-1.5b).
