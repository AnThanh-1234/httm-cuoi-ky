"""Tao v9d: hard sanity 300 buoc, push lai slug moi sau khi v9c ket QUEUED."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v8_hard", "titans")
DST = os.path.join(BASE, "tinyllama_sanity_v9d_hard300", "titans")
ID = "thanh70kg/titans-memory-sanity-v9d-hard-300"
TITLE = "Titans Memory Sanity v9d hard 300"

if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST)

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
for tok in ["SANITY_ONLY = True", "hard_sanity=True", "MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2, 4, 6], 100",
            'retrieval_gate(S, distances=("2", "4", "6"))']:
    if tok not in final:
        raise SystemExit(f"thiếu token: {tok}")
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"v9d:{i}", "exec")
print("OK ->", DST, "| slug:", ID)
