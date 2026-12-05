"""Generator cho cac variant toi uu fast-weight (SANITY_ONLY=True, 300 buoc).

Cach dung: python make_fw_opt.py <variant> <slug> <title>
Variants:
  qproj    : them projection trainable cho query truoc mem_call (identity + noise)
  eventmask: chi ghi fast-weight o token su kien (store_mask)
  anshead  : them auxiliary CE tu read(answer) -> token dap an
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SRC = os.path.join(BASE, "tinyllama_sanity_v5_readcanary", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"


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


def build(variant, slug, title):
    dst = os.path.join(BASE, "fw_opt_" + variant, "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
    applied = set()
    tag = "v10" if variant == "qproj" else ("v11" if variant == "eventmask" else "v12")

    # --- config constant ---
    rep(nb,
        "FREEZE_DECAY = True                   # v2: gate quên tự tăng 0.007 -> 0.065 làm mất thông tin. Đóng băng nó.\n",
        "FREEZE_DECAY = True                   # v2: gate quên tự tăng 0.007 -> 0.065 làm mất thông tin. Đóng băng nó.\n"
        f"OPT_VARIANT = \"{variant}\"             # {tag}: biến thể tối ưu fast-weight\n",
        "const", applied)

    if variant == "qproj":
        rep(nb,
            "def mem_call(mem, h, state, prev_h=None):\n"
            "    # v4: luôn stack (query, key_seq, value_seq) vì qkv_receives_diff_views=True.\n"
            "    # key = h[t-1], value = h[t]; segment đầu chưa có prev_h thì dùng h tự.shift.\n"
            "    kseq = h if prev_h is None else torch.cat([prev_h[:, :1], h[:, :-1]], dim=1)\n"
            "    r, st, _ = mem(torch.stack([h, kseq, h], dim=0), state=state, return_surprises=True)\n"
            "    return r, st\n",
            "def mem_call(mem, h, state, prev_h=None, q_proj=None):\n"
            "    # v10: query = q_proj(h) để ánh xạ hidden ở câu hỏi về không gian key sự kiện.\n"
            "    kseq = h if prev_h is None else torch.cat([prev_h[:, :1], h[:, :-1]], dim=1)\n"
            "    q = q_proj(h) if q_proj is not None else h\n"
            "    r, st, _ = mem(torch.stack([q, kseq, h], dim=0), state=state, return_surprises=True)\n"
            "    return r, st\n",
            "mem_call", applied)

        rep(nb,
            "        self.mem = build_memory(d)\n"
            "        self.out = nn.Linear(d, d, bias=False)\n",
            "        self.mem = build_memory(d)\n"
            "        self.q_proj = nn.Linear(d, d, bias=False)\n"
            "        nn.init.eye_(self.q_proj.weight)\n"
            "        with torch.no_grad():\n"
            "            self.q_proj.weight.add_(torch.randn_like(self.q_proj.weight) * 0.02)\n"
            "        self.out = nn.Linear(d, d, bias=False)\n",
            "init_qproj", applied)

        rep(nb,
            "        return [p for p in list(self.mem.parameters()) + list(self.out.parameters()) + [self.gate] if p.requires_grad]\n",
            "        ps = list(self.mem.parameters()) + list(self.q_proj.parameters()) + list(self.out.parameters()) + [self.gate]\n"
            "        return [p for p in ps if p.requires_grad]\n",
            "params", applied)

        rep(nb,
            "        r, st = mem_call(self.mem, h.float(), self.state, self.prev_h)\n",
            "        r, st = mem_call(self.mem, h.float(), self.state, self.prev_h, self.q_proj)\n",
            "hook", applied)

        rep(nb,
            "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n",
            "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n"
            "           q_proj=True,\n",
            "cfg", applied)
        rep(nb,
            "    blob = {\"mem\": model.mem.state_dict(), \"out\": model.out.state_dict(), \"gate\": model.gate.data.cpu(),\n",
            "    blob = {\"mem\": model.mem.state_dict(), \"q_proj\": model.q_proj.state_dict(),\n"
            "            \"out\": model.out.state_dict(), \"gate\": model.gate.data.cpu(),\n",
            "save", applied)
        rep(nb,
            "    model.mem.load_state_dict(blob[\"mem\"]); model.out.load_state_dict(blob[\"out\"])\n",
            "    model.mem.load_state_dict(blob[\"mem\"]); model.q_proj.load_state_dict(blob[\"q_proj\"])\n"
            "    model.out.load_state_dict(blob[\"out\"])\n",
            "load", applied)
    elif variant == "eventmask":
        rep(nb,
            "def mem_call(mem, h, state, prev_h=None):\n"
            "    # v4: luôn stack (query, key_seq, value_seq) vì qkv_receives_diff_views=True.\n"
            "    # key = h[t-1], value = h[t]; segment đầu chưa có prev_h thì dùng h tự.shift.\n"
            "    kseq = h if prev_h is None else torch.cat([prev_h[:, :1], h[:, :-1]], dim=1)\n"
            "    r, st, _ = mem(torch.stack([h, kseq, h], dim=0), state=state, return_surprises=True)\n"
            "    return r, st\n",
            "def mem_call(mem, h, state, prev_h=None, store_mask=None):\n"
            "    # v11: chỉ cho inner-update ở token sự kiện (store_mask đặt lr = 0 chỗ khác).\n"
            "    kseq = h if prev_h is None else torch.cat([prev_h[:, :1], h[:, :-1]], dim=1)\n"
            "    r, st, _ = mem(torch.stack([h, kseq, h], dim=0), state=state,\n"
            "                  store_mask=store_mask, return_surprises=True)\n"
            "    return r, st\n",
            "mem_call", applied)
        rep(nb,
            "        self.last_read = None             # v5: read của segment hiện tại\n",
            "        self.last_read = None             # v5: read của segment hiện tại\n"
            "        self.write_mask = None            # v11: mask token sự kiện cho store_mask\n",
            "init_mask", applied)
        rep(nb,
            "    def reset(self):\n"
            "        self.state = None\n"
            "        self.prev_h = None\n",
            "    def reset(self):\n"
            "        self.state = None\n"
            "        self.prev_h = None\n"
            "        self.write_mask = None\n",
            "reset_mask", applied)
        rep(nb,
            "        r, st = mem_call(self.mem, h.float(), self.state, self.prev_h)\n",
            "        r, st = mem_call(self.mem, h.float(), self.state, self.prev_h, self.write_mask)\n",
            "hook", applied)
        rep(nb,
            "            seg = ids[:, s * SEG_LEN:(s + 1) * SEG_LEN]\n"
            "            if token_weights is not None:\n",
            "            seg = ids[:, s * SEG_LEN:(s + 1) * SEG_LEN]\n"
            "            model.write_mask = None\n"
            "            if token_weights is not None:\n",
            "reset_mask_seg", applied)
        rep(nb,
            "                model.write_enabled = not bool((token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN] > 1).any())\n"
            "            logits = model.lm(input_ids=seg, use_cache=False).logits\n",
            "                model.write_enabled = not bool((token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN] > 1).any())\n"
            "                ww = token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN]\n"
            "                model.write_mask = F.pad(ww == 0, (1, 0), value=False)   # v11: weight 0 = token sự kiện\n"
            "            logits = model.lm(input_ids=seg, use_cache=False).logits\n",
            "set_mask", applied)
        rep(nb,
            "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n",
            "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n"
            "           event_mask=True,\n",
            "cfg", applied)
    elif variant == "anshead":
        rep(nb,
            "READ_SUP_LAMBDA = 5.0          # v5: align read(answer) voi read(event) - giám sát trực tiếp đường đọc\n",
            "READ_SUP_LAMBDA = 5.0          # v5: align read(answer) voi read(event) - giám sát trực tiếp đường đọc\n"
            "ANS_HEAD_LAMBDA = 5.0          # v12: CE phụ từ read(answer) dự đoán trực tiếp token đáp án\n",
            "const_lambda", applied)
        rep(nb,
            "            if l_ans is not None:\n",
            "            if train and ANS_HEAD_LAMBDA > 0 and token_weights is not None and model.last_read is not None:\n"
            "                # v12: ép nội dung sự kiện đi vào r bằng CE trực tiếp từ r(answer) -> token đáp án.\n"
            "                ww2 = token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN]\n"
            "                am2 = (ww2 >= 3)\n"
            "                if am2.any():\n"
            "                    rr2 = model.last_read.float()[:, :ww2.size(1)]\n"
            "                    ar2 = (rr2 * am2[:, :, None].float()).sum(1) / am2.sum(1, keepdim=True).clamp(min=1)\n"
            "                    aux_logits = F.linear(ar2, model.lm.get_output_embeddings().weight.float())\n"
            "                    seg_loss = seg_loss + ANS_HEAD_LAMBDA * F.cross_entropy(aux_logits.float(), seg[:, 1:][am2])\n"
            "            if l_ans is not None:\n",
            "aux_ce", applied)
        rep(nb,
            "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n",
            "           paired_write=PAIRED_WRITE, read_sup_lambda=READ_SUP_LAMBDA, canary_p=CANARY_P,\n"
            "           ans_head_lambda=ANS_HEAD_LAMBDA,\n",
            "cfg", applied)
    else:
        raise SystemExit(f"variant chưa implement: {variant}")

    expected = {
        "qproj": {"const", "mem_call", "init_qproj", "params", "hook", "cfg", "save", "load"},
        "eventmask": {"const", "mem_call", "init_mask", "reset_mask", "hook", "reset_mask_seg", "set_mask", "cfg"},
        "anshead": {"const", "const_lambda", "aux_ce", "cfg"},
    }[variant]
    if applied != expected:
        raise SystemExit(f"applied={applied}")

    final = "".join("".join(c["source"]) for c in nb["cells"])
    tokens = {
        "qproj": ["q_proj=True", "self.q_proj", "q = q_proj(h)"],
        "eventmask": ["event_mask=True", "store_mask=store_mask", "model.write_mask = F.pad"],
        "anshead": ["ans_head_lambda=ANS_HEAD_LAMBDA", "aux_logits", "ANS_HEAD_LAMBDA * F.cross_entropy"],
    }[variant]
    for tok in [f"OPT_VARIANT = \"{variant}\""] + tokens:
        if tok not in final:
            raise SystemExit(f"thiếu token: {tok}")
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"{variant}:{i}", "exec")

    os.makedirs(dst)
    json.dump(nb, open(os.path.join(dst, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
    meta["id"], meta["title"] = slug, title
    meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(dst, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
