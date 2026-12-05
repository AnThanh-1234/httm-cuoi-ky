"""Tao v4 (Titans) tu toy: paired write = lookahead | pair. Khong doi file goc."""
import json
import os
import sys

MODE = sys.argv[1]           # "lookahead" hoac "pair"
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v3", "titans")
DST = os.path.join(BASE, f"tinyllama_sanity_v4_{MODE}", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"
ID = f"thanh70kg/titans-memory-sanity-v4-{MODE[:4]}-300"
TITLE = f"Titans Memory Sanity v4 {MODE} 300"


def rep_cell(nb, idx, old, new, label, applied):
    src = "".join(nb["cells"][idx]["source"])
    if old not in src:
        raise SystemExit(f"{label}: không tìm thấy ở cell {idx}")
    if src.count(old) != 1:
        raise SystemExit(f"{label}: {src.count(old)} lần ở cell {idx}")
    nb["cells"][idx]["source"] = src.replace(old, new, 1).splitlines(keepends=True)
    applied.add(label)


if os.path.exists(DST):
    import shutil
    shutil.rmtree(DST)
nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
applied = set()

# 1. constants: tắt KL để test sạch hiệu ứng paired write
rep_cell(nb, 2,
         "PRIOR_REG      = 2.0          # v3: KL(reset || window) trên token đáp án, chặn shortcut prior",
         f"PRIOR_REG      = 0.0          # v4: tắt KL (v3 chứng minh làm nhiễu answer loss)\n"
         f"PAIRED_WRITE   = \"{MODE}\"       # v4: ghi theo cặp key/value",
         "const", applied)

# 2. flag trên TITANS_KWARGS (cell 2) + mem_call (cell 7)
if MODE == "lookahead":
    rep_cell(nb, 2,
             "                     qk_rmsnorm=True, max_grad_norm=1.0)",
             "                     qk_rmsnorm=True, max_grad_norm=1.0,\n"
             "                     store_with_lookahead_value=True)",
             "lookahead_mem", applied)
else:
    rep_cell(nb, 2,
             "                     qk_rmsnorm=True, max_grad_norm=1.0)",
             "                     qk_rmsnorm=True, max_grad_norm=1.0,\n"
             "                     qkv_receives_diff_views=True)",
             "pair_mem", applied)
    rep_cell(nb, 7,
             "def mem_call(mem, h, state):\n"
             "    r, st, _ = mem(h, state=state, return_surprises=True)\n"
             "    return r, st",
             "def mem_call(mem, h, state, prev_h=None):\n"
             "    # v4: luôn stack (query, key_seq, value_seq) vì qkv_receives_diff_views=True.\n"
             "    # key = h[t-1], value = h[t]; segment đầu chưa có prev_h thì dùng h tự.shift.\n"
             "    kseq = h if prev_h is None else torch.cat([prev_h[:, :1], h[:, :-1]], dim=1)\n"
             "    r, st, _ = mem(torch.stack([h, kseq, h], dim=0), state=state, return_surprises=True)\n"
             "    return r, st",
             "mem_call", applied)
    rep_cell(nb, 8,
             "        self.state, self.enabled = None, True",
             "        self.state, self.enabled = None, True\n"
             "        self.prev_h = None                # v4: hidden token cuối của segment trước",
             "init_prev", applied)
    rep_cell(nb, 8,
             "    def reset(self):\n"
             "        self.state = None",
             "    def reset(self):\n"
             "        self.state = None\n"
             "        self.prev_h = None",
             "reset", applied)
    rep_cell(nb, 8,
             "        r, st = mem_call(self.mem, h.float(), self.state)",
             "        r, st = mem_call(self.mem, h.float(), self.state, self.prev_h)",
             "hook_call", applied)
    rep_cell(nb, 8,
             "        h2 = h + (self.gate * self.out(r)).to(h.dtype)",
             "        self.prev_h = h.float().detach()[:, -1:]   # v4: cho key của segment sau\n"
             "        h2 = h + (self.gate * self.out(r)).to(h.dtype)",
             "hook_prev", applied)

# 3. cfg
rep_cell(nb, 11,
         "           ans_repeat=ANS_REPEAT if SANITY_ONLY else 1, freeze_answer_write=SANITY_ONLY,\n"
         "           event_repeat=EVENT_REPEAT if SANITY_ONLY else 1, prior_reg=PRIOR_REG,",
         "           ans_repeat=ANS_REPEAT if SANITY_ONLY else 1, freeze_answer_write=SANITY_ONLY,\n"
         "           event_repeat=EVENT_REPEAT if SANITY_ONLY else 1, prior_reg=PRIOR_REG,\n"
         "           paired_write=PAIRED_WRITE,",
         "cfg", applied)

if MODE == "lookahead":
    expected = {"const", "cfg", "lookahead_mem"}
else:
    expected = {"const", "cfg", "pair_mem", "mem_call", "init_prev", "reset", "hook_call", "hook_prev"}
if applied != expected:
    raise SystemExit(f"applied={applied} expected={expected}")

final = "".join("".join(c["source"]) for c in nb["cells"])
for tok in ["_CACHE.clear()   # v2 fix", "distances=(0, 1, 2)", "out_init_std=0.05, gate_init=0.7",
            "PRIOR_REG      = 0.0", f"PAIRED_WRITE   = \"{MODE}\""]:
    assert tok in final, tok
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"v4:{i}", "exec")

os.makedirs(DST)
json.dump(nb, open(os.path.join(DST, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
meta["id"], meta["title"] = ID, TITLE
meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("OK", MODE, "->", DST, "| slug:", ID)
