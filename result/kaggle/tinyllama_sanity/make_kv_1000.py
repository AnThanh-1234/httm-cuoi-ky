"""Generator: promote v9d (KV hard sanity da dat gate) len 1000 buoc.

Cach dung: python make_kv_1000.py <slug> <title>
Chi chay khi quota con > 15h va variant 300 buoc da dat gate.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v9d_hard300", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"

OLD = "MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2, 4, 6], 100"
NEW = "MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 1000, 200, [0, 1, 2, 4, 6], 100"


def build(slug, title):
    dst = os.path.join(BASE, "kv_v9d_1000", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst)
    out_dir = os.path.join(dst, "output")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    for name in os.listdir(dst):
        if name.startswith("logs_v"):
            os.remove(os.path.join(dst, name))

    nb_path = os.path.join(dst, NB_NAME)
    nb = json.load(open(nb_path, encoding="utf-8"))
    hits = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if OLD in s:
            if s.count(OLD) != 1:
                raise SystemExit(f"MAX_STEPS block xuat hien {s.count(OLD)} lan trong cell {i}")
            nb["cells"][i]["source"] = s.replace(OLD, NEW, 1).splitlines(keepends=True)
            hits += 1
    if hits != 1:
        raise SystemExit(f"tim {hits} MAX_STEPS block (can 1)")
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"v14:{i}", "exec")

    final = "".join("".join(c["source"]) for c in nb["cells"])
    for tok in ["SANITY_ONLY = True", "hard_sanity=True", NEW,
                'retrieval_gate(S, distances=("2", "4", "6"))']:
        if tok not in final:
            raise SystemExit(f"thieu token: {tok}")
    json.dump(nb, open(nb_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    meta_path = os.path.join(dst, "kernel-metadata.json")
    meta = json.load(open(meta_path, encoding="utf-8"))
    meta["id"], meta["title"] = slug, title
    meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
