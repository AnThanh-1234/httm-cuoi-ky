"""Tạo sanity v2 từ các bản staged v1. Không đụng file gốc trong web/reference/notebooks."""
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = {
    "ttt": os.path.join(BASE, "ttt"),
    "titans": os.path.join(BASE, "titans"),
}
DST = os.path.join(os.path.dirname(BASE), "tinyllama_sanity_v2")

NEW_IDS = {
    "ttt": ("thanh70kg/ttt-tinyllama-memory-sanity-v2-300", "TTT TinyLlama Memory Sanity v2 300"),
    "titans": ("thanh70kg/titans-tinyllama-memory-sanity-v2-300", "Titans TinyLlama Memory Sanity v2 300"),
}


def opt_rep(src, old, new, label, applied):
    n = src.count(old)
    if n > 1:
        raise AssertionError(f"{label}: expected <=1 match in a cell, got {n}")
    if n == 0:
        return src
    applied.add(label)
    return src.replace(old, new, 1)


def patches(kind):
    p = [
        ("ans_lambda",
         "ANS_LAMBDA      = 3.0         # L = L_wiki + ANS_LAMBDA * L_đáp_án",
         "ANS_LAMBDA      = 12.0        # v2 sanity: tín hiệu đáp án mạnh hơn (v1=3.0)\n"
         "ANS_REPEAT      = 3            # v2 sanity: lặp token đáp án 3 lần lúc train (eval vẫn 1 token)"),
        ("n_eval",
         "MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0], 20",
         "MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0], 100"),
        ("read_init",
         "        nn.init.normal_(self.out.weight, std=0.02)\n"
         "        self.gate = nn.Parameter(torch.tensor(0.5))",
         "        nn.init.normal_(self.out.weight, std=0.1)   # v2: đường đọc mạnh hơn (v1=0.02)\n"
         "        self.gate = nn.Parameter(torch.tensor(1.0))  # v2: gate lớn hơn (v1=0.5)"),
        ("write_attr",
         "        self.state, self.enabled = None, True",
         "        self.state, self.enabled = None, True\n"
         "        self.write_enabled = True                # v2: False = chỉ đọc, không ghi state"),
        ("hook_gate",
         "        r, st = mem_call(self.mem, h.float(), self.state)\n"
         "        self.state = st\n"
         "        h2 = h + (self.gate * self.out(r)).to(h.dtype)",
         "        r, st = mem_call(self.mem, h.float(), self.state)\n"
         "        if self.write_enabled:      # v2: segment câu hỏi chỉ đọc, không ghi đè sự kiện\n"
         "            self.state = st\n"
         "        h2 = h + (self.gate * self.out(r)).to(h.dtype)"),
        ("repeat_answer",
         "        fact_ids, prompt_ids, answer_ids = encode(f[\"fact\"]), encode(f[\"prompt\"]), enc_word(f[\"value\"])\n"
         "        query_ids = prompt_ids + answer_ids",
         "        fact_ids, prompt_ids, answer_ids = encode(f[\"fact\"]), encode(f[\"prompt\"]), enc_word(f[\"value\"])\n"
         "        if SANITY_ONLY:\n"
         "            answer_ids = answer_ids * ANS_REPEAT   # v2: lặp token đáp án lúc train cho tín hiệu mạnh\n"
         "        query_ids = prompt_ids + answer_ids"),
        ("fixed_event",
         "        if rng.random() < P_LONG:\n"
         "            distance = rng.choice(LONG_DISTANCES)\n"
         "            event_seg = rng.randint(0, N_SEGS - distance - 2)\n"
         "        else:\n"
         "            distance = rng.choice(GROUP_DISTANCES)\n"
         "            g = rng.randrange(N_SEGS // TBPTT)\n"
         "            event_seg = g * TBPTT + rng.randint(0, TBPTT - distance - 2)\n"
         "        query_seg = event_seg + distance + 1",
         "        if SANITY_ONLY:\n"
         "            # v2 sanity: câu hỏi ngay sau sự kiện, cùng nhóm BPTT, cố định cho mọi doc\n"
         "            distance, event_seg, query_seg = 0, 0, 1\n"
         "        elif rng.random() < P_LONG:\n"
         "            distance = rng.choice(LONG_DISTANCES)\n"
         "            event_seg = rng.randint(0, N_SEGS - distance - 2)\n"
         "        else:\n"
         "            distance = rng.choice(GROUP_DISTANCES)\n"
         "            g = rng.randrange(N_SEGS // TBPTT)\n"
         "            event_seg = g * TBPTT + rng.randint(0, TBPTT - distance - 2)\n"
         "        query_seg = event_seg + distance + 1"),
        ("freeze_write",
         "            seg = ids[:, s * SEG_LEN:(s + 1) * SEG_LEN]\n"
         "            logits = model.lm(input_ids=seg, use_cache=False).logits",
         "            seg = ids[:, s * SEG_LEN:(s + 1) * SEG_LEN]\n"
         "            if token_weights is not None:\n"
         "                # v2: segment có token đáp án -> chỉ ĐỌC, không GHI để khỏi ghi đè sự kiện\n"
         "                model.write_enabled = not bool((token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN] > 1).any())\n"
         "            logits = model.lm(input_ids=seg, use_cache=False).logits"),
        ("restore_write",
         "        model.detach_state()\n    return per_seg",
         "        model.detach_state()\n    model.write_enabled = True\n    return per_seg"),
        ("cfg",
         "           mem_heads=MEM_HEADS, mem_dim_head=MEM_DIM_HEAD, layer=model.layer, tbptt=TBPTT, ans_lambda=ANS_LAMBDA,\n",
         "           mem_heads=MEM_HEADS, mem_dim_head=MEM_DIM_HEAD, layer=model.layer, tbptt=TBPTT, ans_lambda=ANS_LAMBDA,\n"
         "           ans_repeat=ANS_REPEAT if SANITY_ONLY else 1, freeze_answer_write=SANITY_ONLY,\n"
         "           out_init_std=0.1, gate_init=1.0,\n"),
        ("eval_reset_readonly",
         "            r = []\n"
         "            for q, a in zip(qs, ans):\n"
         "                model.reset(); r.append(_seq_lp(q, len(a)))\n"
         "            _CACHE[key] = (w, r)",
         "            r = []\n"
         "            model.write_enabled = False       # v2: reset = memory trống, không ghi lúc hỏi\n"
         "            for q, a in zip(qs, ans):\n"
         "                model.reset(); r.append(_seq_lp(q, len(a)))\n"
         "            model.write_enabled = True\n"
         "            _CACHE[key] = (w, r)"),
        ("eval_memory_readonly",
         "        snap, mm = model.state, []\n"
         "        for q, a in zip(qs, ans):\n"
         "            model.state = snap                      # mỗi ứng viên bắt đầu từ cùng trạng thái memory\n"
         "            mm.append(_seq_lp(q, len(a)))\n"
         "        model.reset(); out[\"memory\"] = mm",
         "        snap, mm = model.state, []\n"
         "        model.write_enabled = False                 # v2: câu hỏi chỉ đọc state sự kiện\n"
         "        for q, a in zip(qs, ans):\n"
         "            model.state = snap                      # mỗi ứng viên bắt đầu từ cùng trạng thái memory\n"
         "            mm.append(_seq_lp(q, len(a)))\n"
         "        model.write_enabled = True\n"
         "        model.reset(); out[\"memory\"] = mm"),
        ("quick_val",
         "qv = quick_val(model); last_qv = qv",
         "qv = quick_val(model, distances=(0,), n=30); last_qv = qv"),
    ]
    if kind == "ttt":
        p.insert(2, ("write_speed",
                     "TTT_BASE_LR = 10.0",
                     "TTT_BASE_LR = 30.0                    # v2 sanity: tăng tốc độ ghi (v1=10 vẫn quá yếu)"))
    else:
        p.insert(2, ("write_speed",
                     "TITANS_INNER_LR_CAP = 0.1",
                     "TITANS_INNER_LR_CAP = 0.2              # v2 sanity: tăng tốc độ ghi (v1=0.1); nếu NaN hạ 0.1"))
    return p


for kind in ("ttt", "titans"):
    src_dir = SRC[kind]
    dst_dir = os.path.join(DST, kind)
    if os.path.exists(dst_dir):
        raise SystemExit(f"Đã tồn tại {dst_dir}; dừng để không ghi đè")

    nb_path = os.path.join(src_dir, "ttt_tinyllama_memory.ipynb" if kind == "ttt" else "titans_tinyllama_memory.ipynb")
    nb = json.load(open(nb_path, encoding="utf-8"))
    all_patches = patches(kind)
    applied, changed_cells = set(), []

    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        new = src
        for label, old, rep in all_patches:
            new = opt_rep(new, old, rep, label, applied)
        if new != src:
            cell["source"] = new.splitlines(keepends=True)
            changed_cells.append(i)

    expected = {2, 8, 10, 11, 12, 14}
    if set(changed_cells) != expected:
        raise SystemExit(f"{kind}: sửa cell {changed_cells}, kỳ vọng {sorted(expected)}")
    missing = {label for label, _, _ in all_patches} - applied
    if missing:
        raise SystemExit(f"{kind}: thiếu patch {sorted(missing)}")

    os.makedirs(dst_dir)
    out_nb = os.path.join(dst_dir, os.path.basename(nb_path))
    json.dump(nb, open(out_nb, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    meta = json.load(open(os.path.join(src_dir, "kernel-metadata.json"), encoding="utf-8"))
    meta["id"], meta["title"] = NEW_IDS[kind]
    meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(dst_dir, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"OK {kind}: cells={changed_cells}, patches={len(applied)} -> {dst_dir}")
