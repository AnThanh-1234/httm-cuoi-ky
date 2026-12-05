"""Tao v7: giữ NeuralMemory fast-weight + them duong doc KV attention kieu v6.

Eval co them mode `fw_only` (dat kv_gate = 0) de do rieng fast-weight:
neu fw_only van that bai trong khi `memory` dat -> chinh KV bank mang tinh hieu.
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v5_readcanary", "titans")
DST = os.path.join(BASE, "tinyllama_sanity_v7_hybrid", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"
ID = "thanh70kg/titans-memory-sanity-v7-hybrid-300"
TITLE = "Titans Memory Sanity v7 hybrid 300"


def rep(nb, old, new, label, applied, expected=1):
    hits = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if old in s:
            if s.count(old) != 1:
                raise SystemExit(f"{label}: {s.count(old)} lần trong cell {i}")
            nb["cells"][i]["source"] = s.replace(old, new, 1).splitlines(keepends=True)
            hits += 1
    if hits != expected:
        raise SystemExit(f"{label}: tìm {hits} lần (cần {expected})")
    applied.add(label)


if os.path.exists(DST):
    shutil.rmtree(DST)
nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
applied = set()

rep(nb,
    "CANARY_P        = 0.5          # v5: xác suất dùng đáp án ngoài pool 50 từ\n",
    "CANARY_P        = 0.5          # v5: xác suất dùng đáp án ngoài pool 50 từ\n"
    "KV_TAIL         = 32           # v7: số token cuối mỗi segment ghi vào KV bank (kiểu v6)\n",
    "const", applied)

rep(nb,
    "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n"
    "           out_init_std=0.05, gate_init=0.7,",
    "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n"
    "           hybrid_kv=True, kv_tail=KV_TAIL, out_init_std=0.05, gate_init=0.7,",
    "cfg", applied)

# --- thay class MemLM = KVStore + MemLM lai ---
start = end = None
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if "class MemLM(nn.Module):" in s:
        start = (i, s.index("class MemLM(nn.Module):"))
    if "model = MemLM(lm).to(device)" in s:
        end = (i, s.index("model = MemLM(lm).to(device)") + len("model = MemLM(lm).to(device)"))
if start is None or end is None or start[0] != end[0]:
    raise SystemExit(f"không tìm class/model trong cùng cell: {start}, {end}")
i = start[0]
s = "".join(nb["cells"][i]["source"])
new_block = '''class KVStore(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.key = nn.Linear(d, d, bias=False)
        self.val = nn.Linear(d, d, bias=False)
        self.query = nn.Linear(d, d, bias=False)


class MemLM(nn.Module):
    # v7: giữ nguyên fast-weight NeuralMemory, thêm bank KV + attention kiểu v6.
    # `fw_only` trong eval đặt kv_gate=0 để đo riêng đường fast-weight.
    def __init__(self, lm, layer=None):
        super().__init__()
        self.lm = lm
        d = lm.config.hidden_size
        self.d = d
        self.mem = build_memory(d)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.out.weight, std=0.05)
        self.gate = nn.Parameter(torch.tensor(0.7))
        self.kv = KVStore(d)
        self.out_kv = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.out_kv.weight, std=0.05)
        self.kv_gate = nn.Parameter(torch.tensor(0.7))
        self.layer = layer if layer is not None else lm.config.num_hidden_layers // 2
        self.state, self.enabled = None, True
        self.last_read = None
        self.prev_h = None
        self.write_enabled = True
        self.keys, self.values = None, None
        lm.model.layers[self.layer].register_forward_hook(self._hook)

    def reset(self):
        self.state, self.prev_h = None, None
        self.keys, self.values = None, None

    def detach_state(self):
        self.state = detach_state(self.state)
        if self.keys is not None:
            self.keys, self.values = self.keys.detach(), self.values.detach()

    def trainable_parameters(self):
        ps = list(self.mem.parameters()) + list(self.out.parameters()) + [self.gate]
        ps += list(self.kv.parameters()) + list(self.out_kv.parameters()) + [self.kv_gate]
        return [p for p in ps if p.requires_grad]

    def _hook(self, module, args, output):
        if not self.enabled:
            return output
        h = output[0] if isinstance(output, tuple) else output
        hf = h.float()
        r, st = mem_call(self.mem, hf, self.state, self.prev_h)
        if self.write_enabled:
            self.state = st
        self.last_read = r.float()                    # v5: read supervision dùng fast-weight
        self.prev_h = hf.detach()[:, -1:]
        h2 = h + (self.gate * self.out(r)).to(h.dtype)
        if self.write_enabled:                        # v7: KV bank ghi cùng nhịp fast-weight
            k = self.kv.key(hf)[:, -KV_TAIL:]
            v = self.kv.val(hf)[:, -KV_TAIL:]
            self.keys = k if self.keys is None else torch.cat([self.keys, k], dim=1)
            self.values = v if self.values is None else torch.cat([self.values, v], dim=1)
        if self.keys is not None:                     # v7: luôn đọc để mọi nhóm TBPTT có gradient
            q = self.kv.query(hf)
            att = torch.matmul(q, self.keys.transpose(-1, -2)) / math.sqrt(self.d)
            r_kv = torch.matmul(F.softmax(att, dim=-1), self.values)
            h2 = h2 + (self.kv_gate * self.out_kv(r_kv)).to(h.dtype)
        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2


model = MemLM(lm).to(device)'''
nb["cells"][i]["source"] = (s[:start[1]] + new_block + s[end[1]:]).splitlines(keepends=True)
applied.add("class")

# --- checkpoint chứa cả KV bank ---
rep(nb,
    '    blob = {"mem": model.mem.state_dict(), "out": model.out.state_dict(), "gate": model.gate.data.cpu(),\n'
    '            "step": step, "best": best, "cfg": CFG}',
    '    blob = {"mem": model.mem.state_dict(), "out": model.out.state_dict(), "gate": model.gate.data.cpu(),\n'
    '            "kv": model.kv.state_dict(), "out_kv": model.out_kv.state_dict(), "kv_gate": model.kv_gate.data.cpu(),\n'
    '            "step": step, "best": best, "cfg": CFG}',
    "save_ckpt", applied)
rep(nb,
    '    model.mem.load_state_dict(blob["mem"]); model.out.load_state_dict(blob["out"])\n'
    '    model.gate.data = blob["gate"].to(device)',
    '    model.mem.load_state_dict(blob["mem"]); model.out.load_state_dict(blob["out"])\n'
    '    model.gate.data = blob["gate"].to(device)\n'
    '    model.kv.load_state_dict(blob["kv"]); model.out_kv.load_state_dict(blob["out_kv"])\n'
    '    model.kv_gate.data = blob["kv_gate"].to(device)',
    "load_ckpt", applied)

# --- eval: them mode fw_only ---
rep(nb,
    '    if "memory" in modes:\n'
    '        model.enabled = True; model.reset()\n'
    '        for s in range(0, len(ctx), SEG_LEN):\n'
    '            lm(input_ids=ctx[s:s + SEG_LEN][None].to(device), use_cache=False)\n'
    '        snap, mm = model.state, []\n'
    '        model.write_enabled = False                 # v2: câu hỏi chỉ đọc state sự kiện\n'
    '        for q, a in zip(qs, ans):\n'
    '            model.state = snap                      # mỗi ứng viên bắt đầu từ cùng trạng thái memory\n'
    '            mm.append(_seq_lp(q, len(a)))\n'
    '        model.write_enabled = True\n'
    '        model.reset(); out["memory"] = mm',
    '    if "memory" in modes or "fw_only" in modes:\n'
    '        model.enabled = True; model.reset()\n'
    '        for s in range(0, len(ctx), SEG_LEN):\n'
    '            lm(input_ids=ctx[s:s + SEG_LEN][None].to(device), use_cache=False)\n'
    '        snap, mm, fm = model.state, [], []\n'
    '        model.write_enabled = False                 # v2: câu hỏi chỉ đọc state sự kiện\n'
    '        for q, a in zip(qs, ans):\n'
    '            model.state = snap                      # mỗi ứng viên bắt đầu từ cùng trạng thái memory\n'
    '            mm.append(_seq_lp(q, len(a)))\n'
    '        if "fw_only" in modes:\n'
    '            old_kvg = float(model.kv_gate.item())\n'
    '            model.kv_gate.data.fill_(0.0)            # v7: tắt KV, chỉ còn fast-weight\n'
    '            for q, a in zip(qs, ans):\n'
    '                model.state = snap\n'
    '                fm.append(_seq_lp(q, len(a)))\n'
    '            model.kv_gate.data.fill_(old_kvg)\n'
    '            out["fw_only"] = fm\n'
    '        model.write_enabled = True\n'
    '        model.reset()\n'
    '        if "memory" in modes: out["memory"] = mm',
    "eval_fw_only", applied)

rep(nb,
    '            for m in ["window", "reset", "memory", "full"]:',
    '            for m in ["window", "reset", "memory", "fw_only", "full"]:',
    "summarize_modes", applied)
rep(nb,
    'print("khoảng cách | " + " | ".join(f"{m:>16s}" for m in ["window", "reset", "memory", "full", "mem-window", "mem-reset"]))',
    'print("khoảng cách | " + " | ".join(f"{m:>16s}" for m in ["window", "reset", "memory", "fw_only", "full", "mem-window", "mem-reset"]))',
    "print_header", applied)
rep(nb,
    'f("window"), f("reset"), f("memory"), f("full"), g("memory_minus_window"), g("memory_minus_reset")',
    'f("window"), f("reset"), f("memory"), f("fw_only"), f("full"), g("memory_minus_window"), g("memory_minus_reset")',
    "print_row", applied)
rep(nb,
    'modes = ["window", "reset", "memory"] + (["full"] if EVAL_FULL else [])',
    'modes = ["window", "reset", "memory", "fw_only"] + (["full"] if EVAL_FULL else [])',
    "run_modes", applied)

expected = {"const", "cfg", "class", "save_ckpt", "load_ckpt", "eval_fw_only",
            "summarize_modes", "print_header", "print_row", "run_modes"}
if applied != expected:
    raise SystemExit(f"applied={applied}")

final = "".join("".join(c["source"]) for c in nb["cells"])
for tok in ["KV_TAIL         = 32", "class KVStore", "class MemLM", "model.kv_gate.data.fill_(0.0)",
            '"fw_only"', "hybrid_kv=True", "_CACHE.clear()   # v2 fix"]:
    if tok not in final:
        raise SystemExit(f"thiếu token: {tok}")
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"v7:{i}", "exec")

os.makedirs(DST)
json.dump(nb, open(os.path.join(DST, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
meta["id"], meta["title"] = ID, TITLE
meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("OK ->", DST, "| slug:", ID)
