"""Tao v8: hard sanity cho KV baseline - van SANITY_ONLY=True, 300 buoc,
nhung dung dieu kien du lieu va gate gan full (distance 2/4/6 + distractor)."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v6_kv", "titans")
DST = os.path.join(BASE, "tinyllama_sanity_v8_hard", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"
ID = "thanh70kg/titans-memory-sanity-v8-hard-300"
TITLE = "Titans Memory Sanity v8 hard 300"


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
    'if SANITY_ONLY:\n'
    '    TBPTT = 2  # sanity-only: giảm bộ nhớ/backward graph để chạy được trên GPU 14GB\n'
    '    GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0], 0.0, 0.0\n'
    '    MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2], 100',
    'if SANITY_ONLY:\n'
    '    # v8 hard sanity: vẫn 300 bước nhưng dùng điều kiện gần full.\n'
    '    TBPTT = 4                                   # đủ lớn cho GROUP_DISTANCES=[0,1,2]\n'
    '    GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0, 1, 2], 0.25, 0.5\n'
    '    EVENT_REPEAT = 1                            # bỏ lợi thế lặp sự kiện của sanity thường\n'
    '    MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2, 4, 6], 100',
    "hard_constants", applied)

rep(nb,
    "           paired_write='kv_explicit', kv_tail=KV_TAIL,",
    "           paired_write='kv_explicit', kv_tail=KV_TAIL, hard_sanity=True,",
    "cfg", applied)

rep(nb,
    'passed, ok_d = retrieval_gate(S, distances=("1", "2") if SANITY_ONLY else ("2", "4", "6"))',
    'passed, ok_d = retrieval_gate(S, distances=("2", "4", "6"))   # v8: gate khó ngay cả ở sanity',
    "hard_gate", applied)

expected = {"hard_constants", "cfg", "hard_gate"}
if applied != expected:
    raise SystemExit(f"applied={applied}")

final = "".join("".join(c["source"]) for c in nb["cells"])
for tok in ["hard_sanity=True", "EVENT_REPEAT = 1", "GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0, 1, 2], 0.25, 0.5",
            'retrieval_gate(S, distances=("2", "4", "6"))', "class KVMemLM", "_CACHE.clear()   # v2 fix"]:
    if tok not in final:
        raise SystemExit(f"thiếu token: {tok}")
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"v8:{i}", "exec")

os.makedirs(DST)
json.dump(nb, open(os.path.join(DST, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
meta["id"], meta["title"] = ID, TITLE
meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("OK ->", DST, "| slug:", ID)
