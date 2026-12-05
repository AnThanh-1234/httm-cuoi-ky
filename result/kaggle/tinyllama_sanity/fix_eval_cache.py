"""Fix: xóa cache window/reset trước mỗi lần quick_val trong training loop."""
import json
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tinyllama_sanity_v2")
FILES = {
    "ttt": "ttt_tinyllama_memory.ipynb",
    "titans": "titans_tinyllama_memory.ipynb",
}
OLD = "qv = quick_val(model, distances=(0,), n=30); last_qv = qv"
NEW = ("_CACHE.clear()   # v2 fix: reset/window cache phải tính lại theo checkpoint hiện tại\n"
       "        qv = quick_val(model, distances=(0,), n=30); last_qv = qv")

for kind, fn in FILES.items():
    p = os.path.join(BASE, kind, fn)
    nb = json.load(open(p, encoding="utf-8"))
    hits = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if OLD in src:
            assert src.count(OLD) == 1, (kind, i)
            c["source"] = src.replace(OLD, NEW, 1).splitlines(keepends=True)
            hits += 1
    assert hits == 1, (kind, hits)
    final = "".join("".join(c["source"]) for c in nb["cells"])
    assert final.count("_CACHE.clear()   # v2 fix") == 1
    json.dump(nb, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"OK {kind}: cache fix at cell {i}")
