import json, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tinyllama_sanity_v2", "titans", "titans_tinyllama_memory.ipynb")
nb = json.load(open(p, encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    print(f"{i:2d} {c['cell_type']:8s} {len(src):6d} | {src.splitlines()[0][:100] if src.splitlines() else ''}")
print("\n===== CELL 10 (doc_losses) =====")
print("".join(nb["cells"][10]["source"]))
print("\n===== CELL 14/18 quick_val call =====")
for i in (14, 18):
    src = "".join(nb["cells"][i]["source"])
    for line in src.splitlines():
        if "quick_val" in line or "_CACHE.clear" in line or "retrieval_gate" in line:
            print(i, line)
