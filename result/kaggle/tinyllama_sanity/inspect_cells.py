import json, os
BASE = os.path.dirname(os.path.abspath(__file__))
FILES = {
    "TTT": os.path.join(BASE, "ttt", "ttt_tinyllama_memory.ipynb"),
    "TITANS": os.path.join(BASE, "titans", "titans_tinyllama_memory.ipynb"),
}
KEYS = ["SANITY_ONLY", "ANS_LAMBDA", "TTT_BASE_LR", "TITANS_INNER_LR_CAP",
        "nn.init.normal_(self.out.weight", "self.gate = nn.Parameter", "h2 = h +",
        "token_weights", "def doc_losses", "def make_fact", "def make_episode",
        "return rows", "retrieval_gate"]

for name, path in FILES.items():
    nb = json.load(open(path, encoding="utf-8"))
    print("\n" + "#" * 90 + f"\n{name}: {path}\n" + "#" * 90)
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        hits = [k for k in KEYS if k in src]
        if hits:
            print(f"\n--- cell {i} ({c['cell_type']}) hits={hits} ---")
            print(src[:12000])
