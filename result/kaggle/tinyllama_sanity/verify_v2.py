import json, os
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tinyllama_sanity_v2")
for kind, fn in [("ttt", "ttt_tinyllama_memory.ipynb"), ("titans", "titans_tinyllama_memory.ipynb")]:
    p = os.path.join(BASE, kind, fn)
    nb = json.load(open(p, encoding="utf-8"))
    bad = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            try:
                compile("".join(c["source"]), f"{kind}:cell{i}", "exec")
            except SyntaxError as e:
                bad.append((i, e))
    print(f"\n{kind}: syntax_errors={bad}")
    src = "".join(nb["cells"][2]["source"])
    for line in src.splitlines():
        if any(k in line for k in ("ANS_LAMBDA", "ANS_REPEAT", "TTT_BASE_LR", "TITANS_INNER_LR_CAP", "N_EVAL_ITEMS = 300")):
            print("  ", line)
    hook = "".join(nb["cells"][8]["source"])
    for line in hook.splitlines():
        if any(k in line for k in ("write_enabled", "out.weight", "self.gate")):
            print("  ", line)
