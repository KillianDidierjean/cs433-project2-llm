import os
import glob
import hashlib
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

REPO_NAME = "HuggingFaceTB/stack-edu-classifier-python"
base_dir = os.environ["NANOCHAT_BASE_DIR"]

parquet_files = sorted(glob.glob(f"{base_dir}/raw/codeparrot--codeparrot-clean/default/train/*.parquet"))
os.makedirs(f"{base_dir}/scores", exist_ok=True)
out_path = f"{base_dir}/scores/cp_edu.tsv"

tokenizer = AutoTokenizer.from_pretrained(REPO_NAME)
model = AutoModelForSequenceClassification.from_pretrained(REPO_NAME, torch_dtype=torch.bfloat16).cuda().eval()
active_params = sum(p.numel() for p in model.parameters()) # used for getting data flops

tokens_scored = 0
with open(out_path, "w") as fout, torch.inference_mode():
    for i, path in enumerate(parquet_files):
        for batch_table in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["content"]):
            texts = [t for t in batch_table.column(0).to_pylist() if t and t.strip()]
            if not texts:
                continue

            inputs = tokenizer(texts, return_tensors="pt", padding="longest", truncation=True, max_length=1024)
            tokens_scored += int(inputs["attention_mask"].sum())  # real non-padding tokens (for Rule 8.5)
            inputs = {k: v.cuda() for k, v in inputs.items()}
            outputs = model(**inputs)
            scores = outputs.logits.view(-1).float().cpu().tolist()

            for text, score in zip(texts, scores):
                doc_id = hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()
                fout.write(f"{doc_id}\t{score:.3f}\n")

        print(f"Finished shard {i + 1}/{len(parquet_files)} | tokens_scored={tokens_scored:,}")

print(f"DONE! Saved {out_path}")
print(f"active_params = {active_params:,}")
print(f"tokens_scored = {tokens_scored:,}")
print(f"data_flops    = {2 * active_params * tokens_scored:.4e}  (declare in data config, outside B)")