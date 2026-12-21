"""Execution-accuracy eval on the real DuckDB-NSQL benchmark (75 questions).

Uses the committed benchmark .duckdb databases + dev.json from the cloned repo.
For each question we reconstruct the schema from the DB (to prompt the model),
generate a query, then compare predicted vs gold RESULT SETS using the official
ddb_benchmark_result / validation_sql pattern, each on a fresh copy of the DB.

--sanity scores GOLD as the prediction (harness self-test / coverage check).
--base  evaluates the base model with no adapter.
"""
import os, re, json, shutil, tempfile, argparse
import duckdb

REPO = r"C:\Users\veermickey\projects\duckdb-nsql-eval-repo"
DEVJSON = os.path.join(REPO, "eval", "data", "dev.json")
DBDIR = os.path.join(REPO, "eval", "data", "databases")
SYSTEM = (
    "You are a DuckDB SQL expert. Given an optional database schema and a "
    "question, respond with a single valid DuckDB SQL query that answers it. "
    "Output only the SQL query, no explanation."
)


def schema_for(db_id):
    """Reconstruct CREATE TABLE text from the benchmark DB to feed the model."""
    if db_id == "none":
        return ""
    path = os.path.join(DBDIR, db_id, f"{db_id}.duckdb")
    if not os.path.exists(path):
        return ""
    con = duckdb.connect(path, read_only=True)
    tables = [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall()]
    parts = []
    for t in tables:
        cols = con.execute(f'PRAGMA table_info("{t}")').fetchall()
        coldefs = ",\n    ".join(f'"{c[1]}" {c[2]}' for c in cols)
        parts.append(f'CREATE TABLE "{t}" (\n    {coldefs}\n);')
    con.close()
    return "\n\n".join(parts)


def clean_sql(text):
    t = text.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", t, re.DOTALL | re.IGNORECASE)
    if m:
        t = m.group(1).strip()
    return t.strip().rstrip(";").strip()


def run_capture(db_id, setup_sql, query, validation_sql):
    """Run query on a fresh copy of the DB, return sorted result set (or raise)."""
    if db_id == "none":
        con = duckdb.connect(":memory:")
        tmp = None
    else:
        src = os.path.join(DBDIR, db_id, f"{db_id}.duckdb")
        fd, tmp = tempfile.mkstemp(suffix=".duckdb"); os.close(fd)
        shutil.copyfile(src, tmp)
        con = duckdb.connect(tmp)
    try:
        try:
            con.execute("INSTALL httpfs; LOAD httpfs;")
        except Exception:
            pass
        if setup_sql and setup_sql.strip() not in ("", ";"):
            con.execute(setup_sql)
        try:
            con.execute("CREATE OR REPLACE TABLE ddb_benchmark_result AS " + query)
        except Exception:
            con.execute(query)  # non-SELECT (COPY/PRAGMA/SET/DESCRIBE)
        rows = con.execute(validation_sql).fetchall()
        return sorted(str(tuple(str(x) for x in r)) for r in rows)
    finally:
        con.close()
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--adapter", default=r"C:\Users\veermickey\projects\duckdb-coder-1.5b\out\adapter")
    args = ap.parse_args()

    data = json.load(open(DEVJSON, encoding="utf-8"))
    print(f"loaded {len(data)} benchmark questions")

    if args.sanity:
        preds = [ex["query"] for ex in data]
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
        tok = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
        if not args.base:
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        preds = []
        for i, ex in enumerate(data):
            schema = schema_for(ex["db_id"])
            user = (f"Database schema (DuckDB):\n{schema}\n\n" if schema else "") + f"Question: {ex['question'].strip()}"
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            preds.append(clean_sql(tok.decode(g[0][in_len:], skip_special_tokens=True)))
            if (i + 1) % 15 == 0:
                print(f"  generated {i+1}/{len(data)}")

    ran = match = gold_ok = 0
    fails = []
    for ex, pred in zip(data, preds):
        vsql = ex["validation_sql"] or "SELECT * FROM ddb_benchmark_result;"
        try:
            gold_rs = run_capture(ex["db_id"], ex["setup_sql"], ex["query"], vsql)
            gold_ok += 1
        except Exception:
            continue  # gold itself failed (e.g. network) -> exclude
        try:
            pred_rs = run_capture(ex["db_id"], ex["setup_sql"], pred, vsql)
            ran += 1
            if pred_rs == gold_rs:
                match += 1
            else:
                fails.append((ex["db_id"], ex["category"], ex["question"][:60]))
        except Exception as e:
            fails.append((ex["db_id"], ex["category"], f"[ERR] {ex['question'][:50]}"))

    tag = "SANITY gold-as-pred" if args.sanity else ("BASE" if args.base else "FINE-TUNED")
    print(f"\n=== {tag} ===")
    print(f"gold runnable (scored set): {gold_ok}/{len(data)}")
    print(f"execution accuracy: {match}/{gold_ok} = {100*match/max(gold_ok,1):.1f}%")
    if not args.sanity and fails[:12]:
        print("sample misses:")
        for f in fails[:12]:
            print("  ", f)


if __name__ == "__main__":
    main()
