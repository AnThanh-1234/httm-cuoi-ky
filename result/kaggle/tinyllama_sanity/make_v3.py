"""Sanity v3 (Titans): chặn shortcut prior, lặp sự kiện lúc ghi, eval thêm distance 1/2."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "tinyllama_sanity_v2", "titans")
DST = os.path.join(os.path.dirname(HERE), "tinyllama_sanity_v3", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"
NEW_ID = "thanh70kg/titans-tinyllama-memory-sanity-v3-300"
NEW_TITLE = "Titans TinyLlama Memory Sanity v3 300"


def opt(src, old, new, label, applied):
    n = src.count(old)
    if n > 1:
        raise AssertionError(f"{label}: {n} matches in one cell")
    if n == 0:
        return src
    applied.add(label)
    return src.replace(old, new, 1)


PATCHES = [
    ("constants",
     "ANS_REPEAT      = 3            # v2 sanity: lặp token đáp án 3 lần lúc train (eval vẫn 1 token)",
     "ANS_REPEAT      = 1            # v3: bỏ lặp answer để loss so sánh được với v1\n"
     "EVENT_REPEAT   = 3            # v3: lặp câu sự kiện lúc GHI (không phải lúc hỏi)\n"
     "PRIOR_REG      = 2.0          # v3: KL(reset || window) trên token đáp án, chặn shortcut prior"),
    ("eval_distances",
     "MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0], 100",
     "MAX_STEPS, EVAL_EVERY, EVAL_DISTANCES, N_EVAL_ITEMS = 300, 100, [0, 1, 2], 100"),
    ("read_path",
     "        nn.init.normal_(self.out.weight, std=0.1)   # v2: đường đọc mạnh hơn (v1=0.02)\n"
     "        self.gate = nn.Parameter(torch.tensor(1.0))  # v2: gate lớn hơn (v1=0.5)",
     "        nn.init.normal_(self.out.weight, std=0.05)   # v3: đường đọc vừa phải (v2=0.1 làm hỏng LM ở TTT)\n"
     "        self.gate = nn.Parameter(torch.tensor(0.7))  # v3: gate vừa phải (v2=1.0)"),
    ("event_repeat",
     "        if SANITY_ONLY:\n"
     "            answer_ids = answer_ids * ANS_REPEAT   # v2: lặp token đáp án lúc train cho tín hiệu mạnh\n"
     "        query_ids = prompt_ids + answer_ids",
     "        if SANITY_ONLY:\n"
     "            answer_ids = answer_ids * ANS_REPEAT   # v3: ANS_REPEAT=1, giữ 1 token để so sánh loss\n"
     "            fact_ids = fact_ids * EVENT_REPEAT     # v3: lặp sự kiện lúc GHI cho tín hiệu mạnh\n"
     "        query_ids = prompt_ids + answer_ids"),
    ("prior_kl",
     "            if l_ans is not None:\n"
     "                seg_loss = seg_loss + ANS_LAMBDA * l_ans\n"
     "                if train:\n"
     "                    ANS_LOG.append(float(l_ans.item()))",
     "            if l_ans is not None:\n"
     "                seg_loss = seg_loss + ANS_LAMBDA * l_ans\n"
     "                if train and PRIOR_REG > 0:\n"
     "                    # v3: ép reset (adapter + memory rỗng) về window (backbone thuần) trên token đáp án\n"
     "                    #     để cải thiện phải đến từ state sự kiện, không phải prior tĩnh.\n"
     "                    m = ans.bool()\n"
     "                    if m.any():\n"
     "                        saved_state, saved_write, saved_enabled = model.state, model.write_enabled, model.enabled\n"
     "                        model.enabled = False\n"
     "                        lg_win = model.lm(input_ids=seg, use_cache=False).logits[:, :-1].float()\n"
     "                        model.enabled = True\n"
     "                        model.reset(); model.write_enabled = False\n"
     "                        lg_res = model.lm(input_ids=seg, use_cache=False).logits[:, :-1].float()\n"
     "                        model.state, model.write_enabled = saved_state, saved_write\n"
     "                        p_win = F.log_softmax(lg_win[m], dim=-1).detach()\n"
     "                        p_res = F.log_softmax(lg_res[m], dim=-1)\n"
     "                        kl = F.kl_div(p_res, p_win, log_target=True, reduction=\"batchmean\")\n"
     "                        seg_loss = seg_loss + PRIOR_REG * torch.clamp(kl, max=10.0)\n"
     "                if train:\n"
     "                    ANS_LOG.append(float(l_ans.item()))"),
    ("cfg",
     "           ans_repeat=ANS_REPEAT if SANITY_ONLY else 1, freeze_answer_write=SANITY_ONLY,\n"
     "           out_init_std=0.1, gate_init=1.0,",
     "           ans_repeat=ANS_REPEAT if SANITY_ONLY else 1, freeze_answer_write=SANITY_ONLY,\n"
     "           event_repeat=EVENT_REPEAT if SANITY_ONLY else 1, prior_reg=PRIOR_REG,\n"
     "           out_init_std=0.05, gate_init=0.7,"),
    ("quick_val",
     "qv = quick_val(model, distances=(0,), n=30); last_qv = qv",
     "qv = quick_val(model, distances=(0, 1, 2), n=30); last_qv = qv"),
    ("gate_distances",
     "passed, ok_d = retrieval_gate(S) if not SANITY_ONLY else (False, [])",
     "passed, ok_d = retrieval_gate(S, distances=(\"1\", \"2\") if SANITY_ONLY else (\"2\", \"4\", \"6\"))"),
]

if os.path.exists(DST):
    raise SystemExit(f"Đã tồn tại {DST}; dừng để không ghi đè")

nb = json.load(open(os.path.join(SRC, NB_NAME), encoding="utf-8"))
applied, changed = set(), []
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    new = src
    for label, old, rep in PATCHES:
        new = opt(new, old, rep, label, applied)
    if new != src:
        c["source"] = new.splitlines(keepends=True)
        changed.append(i)

expected = {2, 8, 10, 11, 14, 16}
if set(changed) != expected:
    raise SystemExit(f"sửa cell {changed}, kỳ vọng {sorted(expected)}")
missing = {x[0] for x in PATCHES} - applied
if missing:
    raise SystemExit(f"thiếu patch {sorted(missing)}")

final = "".join("".join(c["source"]) for c in nb["cells"])
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        try:
            compile("".join(c["source"]), f"v3:cell{i}", "exec")
        except SyntaxError as e:
            raise SystemExit(f"Syntax error cell {i}: {e}")
for token in ["PRIOR_REG      = 2.0", "EVENT_REPEAT   = 3", "distances=(0, 1, 2)",
              "_CACHE.clear()   # v2 fix", "prior_reg=PRIOR_REG"]:
    assert token in final, token

os.makedirs(DST)
json.dump(nb, open(os.path.join(DST, NB_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(SRC, "kernel-metadata.json"), encoding="utf-8"))
meta["id"], meta["title"] = NEW_ID, NEW_TITLE
meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"OK v3: cells={changed}, patches={len(applied)} -> {DST}")
