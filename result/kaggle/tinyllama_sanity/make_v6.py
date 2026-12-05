"""Tao v6: KV episodic memory tường minh làm baseline (KHÔNG dùng titans fast-weight)."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v4_pair", "titans")
DST = os.path.join(BASE, "tinyllama_sanity_v6_kv", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"
ID = "thanh70kg/titans-memory-sanity-v6-kv-300"
TITLE = "Titans Memory Sanity v6 kv 300"


def rep(nb, old, new, label, applied, expected=1):
    hits = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if old in s:
            if s.count(old) != 1:
                raise SystemExit(f"{label}: {s.count(old)} lần trong cell {i}")
            nb["cells"][i]["source"] = s.replace(old, new, 1).splitlines(keepends=True)
            hits.append(i)
    if len(hits) != expected:
        raise SystemExit(f"{label}: tìm {len(hits)} lần (cần {expected}): {hits}")
    applied.add(label)


if os.path.exists(DST):
    shutil.rmtree(DST)
nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
applied = set()

# constants
rep(nb,
    "MEM_CHUNK  = 16               # chunk / mini-batch của memory (như paper)",
    "MEM_CHUNK  = 16               # chunk / mini-batch của memory (như paper)\n"
    "KV_TAIL    = 32               # v6: số token cuối mỗi segment được ghi vào KV store",
    "const", applied)

# fast_weight_count: KV không có fast-weight
rep(nb,
    "def fast_weight_count(mem):\n"
    "    return sum(p.numel() for p in mem.memory_model_parameters)",
    "def fast_weight_count(mem):\n"
    "    return 0   # v6: baseline KV tường minh, không có fast-weight",
    "fast_count", applied)

# thay toàn bộ class MemLM bằng KVStore + KVMemLM
start = None
end = None
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if "class MemLM(nn.Module):" in s:
        start = (i, s.index("class MemLM(nn.Module):"))
    if "model = MemLM(lm).to(device)" in s:
        end = (i, s.index("model = MemLM(lm).to(device)") + len("model = MemLM(lm).to(device)"))
if start is None or end is None or start[0] != end[0]:
    raise SystemExit(f"không tìm thấy class/model trong cùng cell: {start}, {end}")
i = start[0]
s = "".join(nb["cells"][i]["source"])
new_block = '''class KVStore(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.key = nn.Linear(d, d, bias=False)
        self.val = nn.Linear(d, d, bias=False)
        self.query = nn.Linear(d, d, bias=False)


class KVMemLM(nn.Module):
    # v6 baseline: bộ nhớ KV tường minh. Ghi hidden cuối mỗi segment, đọc bằng attention.
    # Giữ nguyên interface (reset/detach_state/write_enabled/state/mem/out/gate) để eval không đổi.
    def __init__(self, lm, layer=None):
        super().__init__()
        self.lm = lm
        self.d = lm.config.hidden_size
        self.mem = KVStore(self.d)
        self.out = nn.Linear(self.d, self.d, bias=False)
        nn.init.normal_(self.out.weight, std=0.05)
        self.gate = nn.Parameter(torch.tensor(0.7))
        self.layer = layer if layer is not None else lm.config.num_hidden_layers // 2
        self.keys, self.values = None, None
        self.state, self.enabled = None, True
        self.write_enabled = True
        self.last_read = None
        lm.model.layers[self.layer].register_forward_hook(self._hook)

    def reset(self):
        self.keys, self.values, self.state = None, None, None

    def detach_state(self):
        if self.keys is not None:
            self.keys, self.values = self.keys.detach(), self.values.detach()

    def trainable_parameters(self):
        return [p for p in list(self.mem.parameters()) + list(self.out.parameters()) + [self.gate] if p.requires_grad]

    def _hook(self, module, args, output):
        if not self.enabled:
            return output
        h = output[0] if isinstance(output, tuple) else output
        hf = h.float()
        if self.write_enabled:
            k = self.mem.key(hf)[:, -KV_TAIL:]
            v = self.mem.val(hf)[:, -KV_TAIL:]
            self.keys = k if self.keys is None else torch.cat([self.keys, k], dim=1)
            self.values = v if self.values is None else torch.cat([self.values, v], dim=1)
        # v6 fix: luôn ĐỌC (như hook v4). Nếu chỉ ghi rồi return, các nhóm TBPTT không có
        # token đáp án sẽ không có module trainable nào trong graph -> backward lỗi grad_fn.
        if self.keys is None:
            r = torch.zeros_like(hf)
        else:
            q = self.mem.query(hf)
            att = torch.matmul(q, self.keys.transpose(-1, -2)) / math.sqrt(self.d)
            r = torch.matmul(F.softmax(att, dim=-1), self.values)
        self.last_read = r
        h2 = h + (self.gate * self.out(r)).to(h.dtype)
        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2


model = KVMemLM(lm).to(device)'''
nb["cells"][i]["source"] = (s[:start[1]] + new_block + s[end[1]:]).splitlines(keepends=True)
applied.add("class")

# cfg
rep(nb,
    "           paired_write=PAIRED_WRITE,",
    "           paired_write='kv_explicit', kv_tail=KV_TAIL,",
    "cfg", applied)

if applied != {"const", "fast_count", "class", "cfg"}:
    raise SystemExit(f"applied={applied}")

final = "".join("".join(c["source"]) for c in nb["cells"])
for tok in ["KV_TAIL    = 32", "class KVMemLM", "self.mem.query(hf)", "paired_write='kv_explicit'",
            "_CACHE.clear()   # v2 fix"]:
    assert tok in final, tok
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"v6:{i}", "exec")

os.makedirs(DST)
json.dump(nb, open(os.path.join(DST, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
meta["id"], meta["title"] = ID, TITLE
meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("OK ->", DST, "| slug:", ID)
