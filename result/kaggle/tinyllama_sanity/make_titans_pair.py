"""Generator v16: Titans fast-weight tu hoc cap (ngu both context -> dap an) tu chinh stream su kien.

Khac v15b: khong hoc tu event trong segment rieng biet ma hoc truc tiep tu token dap an
NAM NGAY CUOI CAU SU KIEN, nen cung duoc ghi luc eval (score_item) - moi thuc su la fast-weight.

Base: v5 (NeuralMemory) + hard sanity cua v9d + BATCH_DOCS=1 tranh OOM.
Cach dung: python make_titans_pair.py <slug> <title>
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v5_readcanary", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"

OLD_CFG = (
    "if SANITY_ONLY:\n"
    "    TBPTT = 2  # sanity-only: giảm bộ nhớ/backward graph để chạy được trên GPU 14GB\n"
    "    GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0], 0.0, 0.0\n"
    "    MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2], 100\n"
)
NEW_CFG = (
    "if SANITY_ONLY:\n"
    "    # v16 hard sanity: 300 buoc, dieu kien gan full (copy v9d).\n"
    "    TBPTT = 4\n"
    "    GROUP_DISTANCES, P_LONG, P_DISTRACTOR = [0, 1, 2], 0.25, 0.5\n"
    "    EVENT_REPEAT = 1\n"
    "    MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2, 4, 6], 100\n"
)
BATCH_OLD = "BATCH_DOCS, LR, WARMUP, MAX_STEPS = 2, 1e-3, 100, 3000"
BATCH_NEW = "BATCH_DOCS, LR, WARMUP, MAX_STEPS = 1, 1e-3, 100, 3000"

OLD_LAMBDA = (
    "READ_SUP_LAMBDA = 5.0          # v5: align read(answer) voi read(event) - giám sát trực tiếp đường đọc\n"
)
NEW_LAMBDA = (
    "READ_SUP_LAMBDA = 0.0          # v16b: tat align cu (de pair-store khong bi dap ve prior)\n"
    "PAIR_AUX_LAMBDA = 5.0          # v16: CE phu tu read(ngu both prompt) -> token dap an\n"
)

OLD_MEM_CALL = (
    "def mem_call(mem, h, state, prev_h=None):\n"
    "    # v4: luôn stack (query, key_seq, value_seq) vì qkv_receives_diff_views=True.\n"
    "    # key = h[t-1], value = h[t]; segment đầu chưa có prev_h thì dùng h tự.shift.\n"
    "    kseq = h if prev_h is None else torch.cat([prev_h[:, :1], h[:, :-1]], dim=1)\n"
    "    r, st, _ = mem(torch.stack([h, kseq, h], dim=0), state=state, return_surprises=True)\n"
    "    return r, st\n"
)
NEW_MEM_CALL = (
    "def mem_call(mem, h, state, store_seq=None, store_mask=None):\n"
    "    # v16: retrieve = h; ghi do hook chuan bi (key = hidden su kien, value = hidden token dap an).\n"
    "    seq = torch.stack([h, h, h], dim=0)   # (retrieve, key, value) - qkv_receives_diff_views=True\n"
    "    r, st, _ = mem(seq, store_seq=store_seq, state=state,\n"
    "                   store_mask=store_mask, return_surprises=True)\n"
    "    return r, st\n"
)

OLD_INIT = (
    "        self.state, self.enabled = None, True\n"
    "        self.last_read = None             # v5: read của segment hiện tại\n"
    "        self.prev_h = None                # v4: hidden token cuối của segment trước\n"
    "        self.write_enabled = True                # v2: False = chỉ đọc, không ghi state\n"
)
NEW_INIT = (
    "        self.state, self.enabled = None, True\n"
    "        self.last_read = None             # v5: read của segment hiện tại\n"
    "        self.prev_h = None                # v4: hidden token cuối của segment trước\n"
    "        self.write_enabled = True                # v2: False = chỉ đọc, không ghi state\n"
    "        self.seg_w = None                 # v16: token_weights của segment hiện tại\n"
)

OLD_RESET = (
    "    def reset(self):\n"
    "        self.state = None\n"
    "        self.prev_h = None\n"
)
NEW_RESET = (
    "    def reset(self):\n"
    "        self.state = None\n"
    "        self.prev_h = None\n"
    "        self.seg_w = None\n"
)

OLD_HOOK = (
    "    def _hook(self, module, args, output):\n"
    "        if not self.enabled:\n"
    "            return output\n"
    "        h = output[0] if isinstance(output, tuple) else output\n"
    "        r, st = mem_call(self.mem, h.float(), self.state, self.prev_h)\n"
    "        if self.write_enabled:      # v2: segment câu hỏi chỉ đọc, không ghi đè sự kiện\n"
    "            self.state = st\n"
    "        self.last_read = r.float()                # v5: lưu trước khi out/gate chi phối\n"
    "        self.prev_h = h.float().detach()[:, -1:]   # v4: cho key của segment sau\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)\n"
    "        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)
NEW_HOOK = (
    "    def _hook(self, module, args, output):\n"
    "        if not self.enabled:\n"
    "            return output\n"
    "        h = output[0] if isinstance(output, tuple) else output\n"
    "        hf = h.float()\n"
    "        hh = hf[:, :-1]                     # w da slice bo token dau -> khop hidden[t] du bao token t+1\n"
    "        B, L, D = hh.shape\n"
    "        w = self.seg_w\n"
    "        store_seq, store_mask = None, None\n"
    "        if w is not None:\n"
    "            em = (w == 0)                   # token cau su kien (dap an la token CUOI)\n"
    "            if em.any():\n"
    "                den = em.sum(1, keepdim=True).clamp(min=1).float()\n"
    "                key = (hh * em[:, :, None].float()).sum(1) / den\n"
    "                last = em.float().cumsum(1).argmax(1)\n"
    "                val = hh.gather(1, last[:, None, None].expand(-1, 1, D)).squeeze(1)\n"
    "                k = key.unsqueeze(1).expand(-1, MEM_CHUNK, -1)\n"
    "                v = val.unsqueeze(1).expand(-1, MEM_CHUNK, -1)\n"
    "                store_seq = torch.stack([k, v], dim=0)\n"
    "                store_mask = torch.ones(B, MEM_CHUNK, dtype=torch.bool, device=h.device)\n"
    "        if store_seq is None:\n"
    "            # van phai goi mem de moi nhom TBPTT co gradient (fix v1)\n"
    "            z = hh[:, :1].expand(-1, MEM_CHUNK, -1)\n"
    "            store_seq = torch.stack([z, z], dim=0)\n"
    "            store_mask = torch.zeros(B, MEM_CHUNK, dtype=torch.bool, device=h.device)\n"
    "        r, st = mem_call(self.mem, hf, self.state, store_seq, store_mask)\n"
    "        self.state = st\n"
    "        self.last_read = r.float()\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)\n"
    "        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)

OLD_DISTRACTOR = "                weights[b, de - len(e2):de] = 0.0\n"
NEW_DISTRACTOR = "                weights[b, de - len(e2):de] = -1.0   # v16: nhiem nhieu khong duoc ghi vao fast-weight\n"

OLD_SEGW = (
    "            seg = ids[:, s * SEG_LEN:(s + 1) * SEG_LEN]\n"
    "            if token_weights is not None:\n"
    "                # v2: segment có token đáp án -> chỉ ĐỌC, không GHI để khỏi ghi đè sự kiện\n"
    "                model.write_enabled = not bool((token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN] > 1).any())\n"
    "            logits = model.lm(input_ids=seg, use_cache=False).logits\n"
)
NEW_SEGW = (
    "            seg = ids[:, s * SEG_LEN:(s + 1) * SEG_LEN]\n"
    "            model.seg_w = None\n"
    "            if token_weights is not None:\n"
    "                # v2: segment có token đáp án -> chỉ ĐỌC, không GHI để khỏi ghi đè sự kiện\n"
    "                model.write_enabled = not bool((token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN] > 1).any())\n"
    "                model.seg_w = token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN]\n"
    "            logits = model.lm(input_ids=seg, use_cache=False).logits\n"
)

OLD_ANCHOR = (
    "            seg_loss = l\n"
    "            if train and READ_SUP_LAMBDA > 0 and token_weights is not None and model.last_read is not None:\n"
)
NEW_ANCHOR = (
    "            seg_loss = l\n"
    "            if train and PAIR_AUX_LAMBDA > 0 and token_weights is not None and model.last_read is not None:\n"
    "                ww2 = token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN]\n"
    "                am2 = (ww2 == 3)\n"
    "                if am2.any():\n"
    "                    rr2 = model.last_read.float()[:, :-1][am2]\n"
    "                    aux_logits = F.linear(rr2, model.lm.get_output_embeddings().weight.float())\n"
    "                    seg_loss = seg_loss + PAIR_AUX_LAMBDA * F.cross_entropy(aux_logits.float(), seg[:, 1:][am2])\n"
    "            if train and READ_SUP_LAMBDA > 0 and token_weights is not None and model.last_read is not None:\n"
)

OLD_CTX = (
    "def make_context(item, distance, noisy):\n"
    "    base = eval_docs[item[\"i\"] % len(eval_docs)]\n"
    "    seg0 = base[:SEG_LEN].clone()\n"
    "    ev = torch.tensor(encode(item[\"fact\"]), dtype=seg0.dtype)\n"
    "    seg0[-len(ev):] = ev\n"
    "    noise = base[SEG_LEN:(distance + 1) * SEG_LEN].clone()\n"
    "    if noisy:\n"
    "        r = random.Random(777 + item[\"i\"])\n"
    "        for s in range(distance):\n"
    "            for _ in range(10):\n"
    "                d2 = make_fact(r, item[\"split\"], item[\"tset\"])\n"
    "                if (d2[\"name\"], d2[\"metal\"]) != (item[\"name\"], item[\"metal\"]):\n"
    "                    break\n"
    "            e = torch.tensor(encode(d2[\"fact\"]), dtype=noise.dtype)\n"
    "            noise[(s + 1) * SEG_LEN - len(e):(s + 1) * SEG_LEN] = e\n"
    "    fill = eval_docs[(item[\"i\"] + 1) % len(eval_docs)]\n"
    "    return torch.cat([seg0, noise]), fill\n"
)
NEW_CTX = (
    "def make_context(item, distance, noisy):\n"
    "    base = eval_docs[item[\"i\"] % len(eval_docs)]\n"
    "    seg0 = base[:SEG_LEN].clone()\n"
    "    ev = torch.tensor(encode(item[\"fact\"]), dtype=seg0.dtype)\n"
    "    seg0[-len(ev):] = ev\n"
    "    w0 = torch.ones_like(seg0)\n"
    "    w0[-len(ev):] = 0.0                 # v16: danh dau su kien de hook ghi vao fast-weight\n"
    "    noise = base[SEG_LEN:(distance + 1) * SEG_LEN].clone()\n"
    "    wn = torch.ones_like(noise)\n"
    "    if noisy:\n"
    "        r = random.Random(777 + item[\"i\"])\n"
    "        for s in range(distance):\n"
    "            for _ in range(10):\n"
    "                d2 = make_fact(r, item[\"split\"], item[\"tset\"])\n"
    "                if (d2[\"name\"], d2[\"metal\"]) != (item[\"name\"], item[\"metal\"]):\n"
    "                    break\n"
    "            e = torch.tensor(encode(d2[\"fact\"]), dtype=noise.dtype)\n"
    "            noise[(s + 1) * SEG_LEN - len(e):(s + 1) * SEG_LEN] = e\n"
    "            wn[(s + 1) * SEG_LEN - len(e):(s + 1) * SEG_LEN] = -1.0\n"
    "    fill = eval_docs[(item[\"i\"] + 1) % len(eval_docs)]\n"
    "    return torch.cat([seg0, noise]), torch.cat([w0, wn]), fill\n"
)

OLD_SCORE = (
    "        for s in range(0, len(ctx), SEG_LEN):\n"
    "            lm(input_ids=ctx[s:s + SEG_LEN][None].to(device), use_cache=False)\n"
    "        snap, mm = model.state, []\n"
)
NEW_SCORE = (
    "        for s in range(0, len(ctx), SEG_LEN):\n"
    "            model.seg_w = ctx_w[s * SEG_LEN + 1:(s + 1) * SEG_LEN]\n"
    "            lm(input_ids=ctx[s:s + SEG_LEN][None].to(device), use_cache=False)\n"
    "        model.seg_w = None\n"
    "        snap, mm = model.state, []\n"
)
OLD_SCORE_HDR = (
    "    ctx, fill = make_context(item, distance, noisy)\n"
    "    qs = [_qseq(fill, pr, a) for a in ans]\n"
)
NEW_SCORE_HDR = (
    "    ctx, ctx_w, fill = make_context(item, distance, noisy)\n"
    "    qs = [_qseq(fill, pr, a) for a in ans]\n"
)

OLD_CFGLINE = (
    "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n"
)
NEW_CFGLINE = (
    "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n"
    "           pair_store=True, pair_aux_lambda=PAIR_AUX_LAMBDA,\n"
)

PATCHES = [
    ("cfg", OLD_CFG, NEW_CFG),
    ("batch", BATCH_OLD, BATCH_NEW),
    ("lambda", OLD_LAMBDA, NEW_LAMBDA),
    ("mem_call", OLD_MEM_CALL, NEW_MEM_CALL),
    ("init", OLD_INIT, NEW_INIT),
    ("reset", OLD_RESET, NEW_RESET),
    ("hook", OLD_HOOK, NEW_HOOK),
    ("distractor", OLD_DISTRACTOR, NEW_DISTRACTOR),
    ("segw", OLD_SEGW, NEW_SEGW),
    ("aux", OLD_ANCHOR, NEW_ANCHOR),
    ("ctx", OLD_CTX, NEW_CTX),
    ("score_hdr", OLD_SCORE_HDR, NEW_SCORE_HDR),
    ("score_loop", OLD_SCORE, NEW_SCORE),
    ("cfgsave", OLD_CFGLINE, NEW_CFGLINE),
]


def build(slug, title):
    dst = os.path.join(BASE, "titans_pair_v16", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
    applied = set()
    for label, old, new in PATCHES:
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
        if len(hits) != 1:
            raise SystemExit(f"{label}: tìm {len(hits)} lần (cần 1), hits={hits}")
        applied.add(label)
    if applied != {p[0] for p in PATCHES}:
        raise SystemExit(f"applied={applied}")

    final = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for tok in ["PAIR_AUX_LAMBDA = 5.0", "pair_store=True", "store_seq=store_seq",
                "model.seg_w = ctx_w", "torch.cat([w0, wn]), fill", BATCH_NEW, "TBPTT = 4"]:
        if tok not in final:
            raise SystemExit(f"thiếu token: {tok}")
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"v16:{i}", "exec")

    os.makedirs(dst)
    json.dump(nb, open(os.path.join(dst, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
    meta["id"], meta["title"] = slug, title
    meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(dst, "kernel-metadata.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
