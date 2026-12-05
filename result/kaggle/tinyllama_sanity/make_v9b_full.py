"""Tao v9b: chay lai full 3000 (slug moi) sau khi v9 bi ket o hang doi QUEUED."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v9_full", "titans")
DST = os.path.join(BASE, "tinyllama_sanity_v9b_full", "titans")
ID = "thanh70kg/titans-memory-sanity-v9b-full-3000"
TITLE = "Titans Memory Sanity v9b full 3000"

if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

# Xoa output cu (neu co) de khong push log/output cua lan truoc
out_dir = os.path.join(DST, "output")
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
for name in os.listdir(DST):
    if name.startswith("logs_v"):
        os.remove(os.path.join(DST, name))

meta_path = os.path.join(DST, "kernel-metadata.json")
meta = json.load(open(meta_path, encoding="utf-8"))
meta["id"], meta["title"] = ID, TITLE
json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

nb = json.load(open(os.path.join(DST, "titans_tinyllama_memory.ipynb"), encoding="utf-8"))
final = "".join("".join(c["source"]) for c in nb["cells"])
for tok in ["SANITY_ONLY = False", "BATCH_DOCS, LR, WARMUP, MAX_STEPS = 2, 1e-3, 100, 3000", "full_run=True"]:
    if tok not in final:
        raise SystemExit(f"thiếu token: {tok}")
print("OK ->", DST, "| slug:", ID)
