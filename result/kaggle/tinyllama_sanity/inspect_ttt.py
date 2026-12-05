import json, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ttt", "ttt_tinyllama_memory.ipynb")
nb = json.load(open(p, encoding="utf-8"))
for i in [2, 6, 7, 8, 9, 10]:
    print("\n" + "=" * 80 + f"\nCELL {i}\n" + "=" * 80)
    print("".join(nb["cells"][i]["source"])[:14000])
