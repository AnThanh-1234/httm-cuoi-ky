"""Generator v13: fast-weight (v5) chay o hard sanity cua v9d (SANITY_ONLY=True, 300 buoc).

Cach dung: python make_fw_hard.py <slug> <title>
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v5_readcanary", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"

OLD = (
    "if SANITY_ONLY:\n"
    "    TBPTT = 2  # sanity-only: giảm bộ nhớ/backward graph để chạy được trên GPU 14GB\n"
    "    GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0], 0.0, 0.0\n"
    "    MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2], 100\n"
)
NEW = (
    "if SANITY_ONLY:\n"
    "    # v13 hard sanity (copy từ v9d): 300 bước nhưng điều kiện gần full.\n"
    "    TBPTT = 4                                   # đủ lớn cho GROUP_DISTANCES=[0,1,2]\n"
    "    GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0, 1, 2], 0.25, 0.5\n"
    "    EVENT_REPEAT = 1                            # bỏ lợi thế lặp sự kiện của sanity mềm\n"
    "    MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2, 4, 6], 100\n"
)


BATCH_OLD = "BATCH_DOCS, LR, WARMUP, MAX_STEPS = 2, 1e-3, 100, 3000"


def build(slug, title, batch=2):
    dst = os.path.join(BASE, "fw_hard_v13" if batch == 2 else f"fw_hard_b{batch}", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))

    hits = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if OLD in s:
            if s.count(OLD) != 1:
                raise SystemExit(f"config block xuất hiện {s.count(OLD)} lần trong cell {i}")
            s = s.replace(OLD, NEW, 1)
            hits += 1
        if batch != 2 and BATCH_OLD in s:
            if s.count(BATCH_OLD) != 1:
                raise SystemExit(f"BATCH_DOCS xuất hiện {s.count(BATCH_OLD)} lần trong cell {i}")
            s = s.replace(BATCH_OLD, BATCH_OLD.replace("= 2,", f"= {batch},"), 1)
        nb["cells"][i]["source"] = s.splitlines(keepends=True)
    if hits != 1:
        raise SystemExit(f"tìm {hits} config block (cần 1)")

    final = "".join("".join(c["source"]) for c in nb["cells"])
    for tok in ["TBPTT = 4", "GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0, 1, 2], 0.25, 0.5",
                "EVENT_REPEAT = 1", "EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2, 4, 6], 100",
                "self.mem = build_memory(d)", "NeuralMemory",
                f"BATCH_DOCS, LR, WARMUP, MAX_STEPS = {batch}, 1e-3, 100, 3000"]:
        if tok not in final:
            raise SystemExit(f"thiếu token: {tok}")
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"v13:{i}", "exec")

    os.makedirs(dst)
    json.dump(nb, open(os.path.join(dst, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
    meta["id"], meta["title"] = slug, title
    meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(dst, "kernel-metadata.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
