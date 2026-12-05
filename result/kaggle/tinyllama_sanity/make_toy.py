"""Tao toy kernel CPU: kiem tra NeuralMemory co nhot cap (k,v) ngau nhien khong."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(os.path.dirname(HERE), "toy_memory_pair")
NB = "toy_memory_pair.ipynb"
ID = "thanh70kg/toy-neuralmemory-key-value-pairing-cpu"
TITLE = "Toy NeuralMemory Key Value Pairing CPU"

CELLS = []
def md(s): CELLS.append(("markdown", s))
def code(s): CELLS.append(("code", s))

md("""# Toy test: NeuralMemory có nhớ cặp (k, v) ngẫu nhiên không?

Không dùng LLM. Mỗi episode: 4 cặp key/value ngẫu nhiên, query bằng một key,
đọc qua `NeuralMemory` + readout tuyến tính. So sánh:

- `single`: key/value cùng một vector (cách notebook hiện dùng).
- `lookahead`: key ở `t-1`, value ở `t` (`store_with_lookahead_value=True`).
- `pair`: truyền riêng key/value (`qkv_receives_diff_views=True`).
- `control`: readout thẳng từ query, không memory (phải ~0.25).""")

code('''import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "titans-pytorch==0.6.0", "einops", "tensordict", "assoc-scan"])
print("installed")''')

code('''import torch, torch.nn as nn, torch.nn.functional as F, inspect, math, random
torch.set_num_threads(2)
from titans_pytorch import NeuralMemory

sig = inspect.signature(NeuralMemory.__init__)
HAS_PAIR = "qkv_receives_diff_views" in sig.parameters
HAS_LOOK = "store_with_lookahead_value" in sig.parameters
print("torch", torch.__version__, "| pair API", HAS_PAIR, "| lookahead API", HAS_LOOK)
assert HAS_PAIR and HAS_LOOK, "version titans-pytorch không có API cần test"

D, HEADS, DIM_HEAD = 64, 4, 16
CHUNK, BATCH = 4, 16
NPairs, T, STEPS, B = 4, 8, 300, 16
random.seed(0); torch.manual_seed(0)


def build_mem(variant):
    mem = NeuralMemory(
        dim=D, chunk_size=CHUNK, batch_size=BATCH, heads=HEADS, dim_head=DIM_HEAD,
        momentum=True, default_step_transform_max_lr=0.2,
        init_adaptive_step_bias=2.0, init_momentum_bias=2.0, init_decay_bias=-5.0,
        qk_rmsnorm=True, max_grad_norm=1.0,
        qkv_receives_diff_views=(variant == "pair"),
        store_with_lookahead_value=(variant == "lookahead"),
    )
    # titans-pytorch dùng repeat (stride 0) cho init weights -> Adam không ghi in-place được.
    for i, p in enumerate(mem.memory_model_parameters):
        mem.memory_model_parameters[i] = nn.Parameter(p.detach().clone().contiguous())
    return mem


def episode(qidx):
    # keys/values độc lập -> control không thể đoán; repeat 2 lần để đủ T=8 token
    keys = F.normalize(torch.randn(B, NPairs, D), dim=-1)[:, qidx]      # (B,D) key được hỏi
    all_keys = F.normalize(torch.randn(B, NPairs, D), dim=-1)
    all_vals = F.normalize(torch.randn(B, NPairs, D), dim=-1)
    q = keys[:, None, :].expand(-1, T, -1).contiguous()
    kseq = all_keys.repeat_interleave(2, dim=1)                          # k,k,v,v -> mỗi cặp 2 token
    vseq = all_vals.repeat_interleave(2, dim=1)
    return q, kseq, vseq, all_vals[:, qidx]                              # target value


def call_mem(mem, variant, q, kseq, vseq):
    if variant == "single":
        return mem(q, store_seq=kseq)[0]        # keys làm cả key lẫn value
    if variant == "lookahead":
        # k ở vị trí chẵn, v ở vị trí lẻ; lookahead tự dùng key[t-1] -> value[t]
        alt = torch.stack([kseq, vseq], dim=2).reshape(B, T * 2, D)
        return mem(q[:, :1].expand(-1, T * 2, -1), store_seq=alt)[0]
    # pair: (retrieve, key_seq, value_seq) xếp chồng theo dim 0
    return mem(torch.stack([q, kseq, vseq], dim=0))[0]


def run(variant):
    torch.manual_seed(0)
    mem = build_mem(variant)
    out = nn.Linear(D, D, bias=False)
    nn.init.normal_(out.weight, std=0.05)
    opt = torch.optim.Adam(list(mem.parameters()) + list(out.parameters()), lr=3e-3)
    hist = []
    for step in range(STEPS):
        qidx = random.randrange(NPairs)
        q, kseq, vseq, target = episode(qidx)
        r = call_mem(mem, variant, q, kseq, vseq)
        pred = out(r[:, -1])
        loss = (pred - target).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % 50 == 0:
            hist.append((step + 1, round(float(loss.item()), 4)))
    # eval cuối: accuracy ghép cặp trên 200 episode mới
    mem.eval(); out.eval(); hits = 0
    with torch.no_grad():
        for _ in range(200):
            qidx = random.randrange(NPairs)
            q, kseq, vseq, target = episode(qidx)
            pred = out(call_mem(mem, variant, q, kseq, vseq)[:, -1])
            vals = F.normalize(torch.randn(B, NPairs, D), dim=-1)  # distractor độc lập
            # so với đúng 1 value + 3 value ngẫu nhiên khác
            others = F.normalize(torch.randn(B, NPairs - 1, D), dim=-1)
            cand = torch.cat([target[:, None], others], dim=1)
            sc = (pred[:, None] * cand).sum(-1)
            hits += int((sc.argmax(-1) == 0).sum())
    return hist, hits / (200 * B)

for v in ["control", "single", "lookahead", "pair"]:
    if v == "control":
        torch.manual_seed(0)
        out = nn.Linear(D, D, bias=False); nn.init.normal_(out.weight, std=0.05)
        opt = torch.optim.Adam(out.parameters(), lr=3e-3); hist = []
        for step in range(STEPS):
            qidx = random.randrange(NPairs)
            q, kseq, vseq, target = episode(qidx)
            pred = out(q[:, 0]); loss = (pred - target).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if (step + 1) % 50 == 0: hist.append((step + 1, round(float(loss.item()), 4)))
        print("control (no memory) loss:", hist, "| random accuracy ~= 0.25")
        continue
    h, acc = run(v)
    print(f"{v:10s} loss:", h, "| final top1 among 4 =", round(acc, 4))
''')

if os.path.exists(DST):
    import shutil
    shutil.rmtree(DST)
os.makedirs(DST)
nb = {
    "cells": [
        {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True),
         **({"execution_count": None, "outputs": []} if t == "code" else {})}
        for t, s in CELLS
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.11"}},
    "nbformat": 4, "nbformat_minor": 5,
}
json.dump(nb, open(os.path.join(DST, NB), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = {
    "id": ID, "title": TITLE, "code_file": NB, "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
}
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
print("OK", DST)
