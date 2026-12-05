"""Tao v9: full 3000 buoc voi KV episodic memory (ke thua v8 hard sanity da dat gate)."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v8_hard", "titans")
DST = os.path.join(BASE, "tinyllama_sanity_v9_full", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"
ID = "thanh70kg/titans-memory-sanity-v9-full-3000"
TITLE = "Titans Memory Sanity v9 full 3000"


def rep(nb, old, new, label, applied, expected=1):
    hits = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if old in s:
            if s.count(old) != 1:
                raise SystemExit(f"{label}: {s.count(old)} lần trong cell {i}")
            nb["cells"][i]["source"] = s.replace(old, new, 1).splitlines(keepends=True)
            hits += 1
    if hits != expected:
        raise SystemExit(f"{label}: tìm {hits} lần (cần {expected})")
    applied.add(label)


if os.path.exists(DST):
    shutil.rmtree(DST)
nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
applied = set()

rep(nb,
    "SANITY_ONLY = True     # True = kiểm tra nhanh 300 bước. Đạt thì đặt False rồi Run All để train đầy đủ",
    "SANITY_ONLY = False    # v9: full 3000 bước (v6/v7/v8 đã vượt gate; fast-weight bị loại)",
    "full_flag", applied)

rep(nb,
    "EVAL_EVERY, SAVE_EVERY, MAX_MINUTES = 200, 100, 300",
    "EVAL_EVERY, SAVE_EVERY, MAX_MINUTES = 500, 100, 300   # v9: giảm eval để kịp ngân sách",
    "eval_freq", applied)

rep(nb,
    "           paired_write='kv_explicit', kv_tail=KV_TAIL, hard_sanity=True,",
    "           paired_write='kv_explicit', kv_tail=KV_TAIL, full_run=True,",
    "cfg", applied)

expected = {"full_flag", "eval_freq", "cfg"}
if applied != expected:
    raise SystemExit(f"applied={applied}")

final = "".join("".join(c["source"]) for c in nb["cells"])
for tok in ["SANITY_ONLY = False", "BATCH_DOCS, LR, WARMUP, MAX_STEPS = 2, 1e-3, 100, 3000",
            "EVAL_EVERY, SAVE_EVERY, MAX_MINUTES = 500, 100, 300",
            "full_run=True", "retrieval_gate(S, distances=(\"2\", \"4\", \"6\"))", "class KVMemLM",
            "_CACHE.clear()   # v2 fix"]:
    if tok not in final:
        raise SystemExit(f"thiếu token: {tok}")
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"v9:{i}", "exec")

os.makedirs(DST)
json.dump(nb, open(os.path.join(DST, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
meta["id"], meta["title"] = ID, TITLE
meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("OK ->", DST, "| slug:", ID)
