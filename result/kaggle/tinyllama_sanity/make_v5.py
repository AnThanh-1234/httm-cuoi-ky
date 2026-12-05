"""Tao v5 tu v4 pair: them supervised read (align answer-read vs event-read) + canary.

Khong push tu dong. Chay: python result\\kaggle\\tinyllama_sanity\\make_v5.py
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v4_pair", "titans")
DST = os.path.join(BASE, "tinyllama_sanity_v5_readcanary", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"
ID = "thanh70kg/titans-memory-sanity-v5-readcanary-300"
TITLE = "Titans Memory Sanity v5 readcanary 300"


def rep(nb, old, new, label, applied):
    hits = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if old in s:
            if s.count(old) != 1:
                raise SystemExit(f"{label}: {s.count(old)} lan o cell {i}")
            nb["cells"][i]["source"] = s.replace(old, new, 1).splitlines(keepends=True)
            hits.append(i)
    if len(hits) != 1:
        raise SystemExit(f"{label}: tim thay {len(hits)} lan: {hits}")
    applied.add(label)


if os.path.exists(DST):
    shutil.rmtree(DST)
nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
applied = set()

# 1. constants
rep(nb,
    "PAIRED_WRITE   = \"pair\"       # v4: ghi theo cặp key/value",
    "PAIRED_WRITE   = \"pair\"       # v4: ghi theo cặp key/value\n"
    "READ_SUP_LAMBDA = 5.0          # v5: align read(answer) voi read(event) - giám sát trực tiếp đường đọc\n"
    "CANARY_P        = 0.5          # v5: xác suất dùng đáp án ngoài pool 50 từ",
    "const", applied)

# 2. hook lưu read
rep(nb,
    "        self.state, self.enabled = None, True\n"
    "        self.prev_h = None                # v4: hidden token cuối của segment trước",
    "        self.state, self.enabled = None, True\n"
    "        self.last_read = None             # v5: read của segment hiện tại\n"
    "        self.prev_h = None                # v4: hidden token cuối của segment trước",
    "init_read", applied)
rep(nb,
    "        self.prev_h = h.float().detach()[:, -1:]   # v4: cho key của segment sau\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)",
    "        self.last_read = r.float()                # v5: lưu trước khi out/gate chi phối\n"
    "        self.prev_h = h.float().detach()[:, -1:]   # v4: cho key của segment sau\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)",
    "hook_read", applied)

# 3. canary pool + ALL_WORDS
rep(nb,
    "ANS_FLOOR = math.log(len(WORDS))\n"
    "print(f\"Số từ đáp án: {len(WORDS)} | mức đoán mò ln K = {ANS_FLOOR:.3f} nats/token\")",
    "ANS_FLOOR = math.log(len(WORDS))\n"
    "# v5 canary: phần còn lại của WORD_POOL là word 1-token, dùng làm đáp án ngoài prior 50 từ.\n"
    "CANARY_WORDS = [w for w in WORD_POOL if len(enc_word(w)) == 1 and w not in WORDS]\n"
    "assert len(CANARY_WORDS) >= 8, f\"canary quá ít: {len(CANARY_WORDS)}\"\n"
    "ALL_WORDS = WORDS + CANARY_WORDS\n"
    "print(f\"Số từ đáp án: {len(WORDS)} | canary: {len(CANARY_WORDS)} | \"\n"
    "      f\"mức đoán mò ln K = {math.log(len(ALL_WORDS)):.3f} nats/token\")",
    "canary_pool", applied)
rep(nb,
    "    value = rng.choice(WORDS)\n"
    "    ft, pt = rng.choice(TEMPLATES[tset])",
    "    pool = ALL_WORDS if rng.random() < CANARY_P else WORDS   # v5: canary\n"
    "    value = rng.choice(pool)\n"
    "    ft, pt = rng.choice(TEMPLATES[tset])",
    "canary_value", applied)
rep(nb,
    "    vals = [f[\"value\"]]\n"
    "    while len(vals) < 4:\n"
    "        v = rng.choice(WORDS)",
    "    vals = [f[\"value\"]]\n"
    "    while len(vals) < 4:\n"
    "        v = rng.choice(ALL_WORDS)   # v5: distractor cũng lấy từ pool mở rộng",
    "canary_eval", applied)

# 4. read supervision trong doc_losses
rep(nb,
    "    per_seg = []\n"
    "    model.reset()",
    "    per_seg = []\n"
    "    ev_snap = None                 # v5: read tại token sự kiện (cùng doc)\n"
    "    model.reset()",
    "ev_init", applied)
rep(nb,
    "            per_seg.append(l.item())\n"
    "            seg_loss = l\n"
    "            if l_ans is not None:",
    "            per_seg.append(l.item())\n"
    "            seg_loss = l\n"
    "            if train and READ_SUP_LAMBDA > 0 and token_weights is not None and model.last_read is not None:\n"
    "                # v5: read tại đáp án phải trùng read đã ghi tại sự kiện của chính doc đó.\n"
    "                ww = token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN]\n"
    "                # read có SEG_LEN vị trí, mask chỉ SEG_LEN-1 (logits dự đoán token kế)\n"
    "                rr = model.last_read.float()[:, :ww.size(1)]\n"
    "                em = (ww == 0).float()          # token sự kiện\n"
    "                am = (ww >= 3).float()          # token đáp án\n"
    "                if em.sum() > 0:\n"
    "                    ev_snap = (rr * em[:, :, None]).sum(1) / em.sum(1, keepdim=True).clamp(min=1)\n"
    "                if am.sum() > 0 and ev_snap is not None:\n"
    "                    ar = (rr * am[:, :, None]).sum(1) / am.sum(1, keepdim=True).clamp(min=1)\n"
    "                    align = F.cosine_similarity(ar, ev_snap.detach(), dim=-1).mean()\n"
    "                    seg_loss = seg_loss + READ_SUP_LAMBDA * (1 - align)\n"
    "            if l_ans is not None:",
    "read_sup", applied)

# 5. cfg ghi lai cau hinh
rep(nb,
    "           event_repeat=EVENT_REPEAT if SANITY_ONLY else 1, prior_reg=PRIOR_REG,\n"
    "           paired_write=PAIRED_WRITE,",
    "           event_repeat=EVENT_REPEAT if SANITY_ONLY else 1, prior_reg=PRIOR_REG,\n"
    "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,",
    "cfg", applied)

expected = {"const", "init_read", "hook_read", "canary_pool", "canary_value", "canary_eval",
            "ev_init", "read_sup", "cfg"}
if applied != expected:
    raise SystemExit(f"applied={applied} expected={expected}")

final = "".join("".join(c["source"]) for c in nb["cells"])
for tok in ["qkv_receives_diff_views=True", "kseq = h if prev_h is None", "_CACHE.clear()   # v2 fix",
            "READ_SUP_LAMBDA = 5.0", "CANARY_P        = 0.5", "CANARY_WORDS", "ev_snap"]:
    assert tok in final, tok
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"v5:{i}", "exec")

os.makedirs(DST)
json.dump(nb, open(os.path.join(DST, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
meta["id"], meta["title"] = ID, TITLE
meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("OK ->", DST, "| slug:", ID)
