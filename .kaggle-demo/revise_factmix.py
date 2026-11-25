from pathlib import Path
import json

path = Path(__file__).parent / "factmix-fix/web/reference/notebooks/titans_v2_factmix.ipynb"
notebook = json.loads(path.read_text(encoding="utf-8"))


def read(i):
    return "".join(notebook["cells"][i]["source"])


def write(i, code):
    notebook["cells"][i]["source"] = code.splitlines(keepends=True)


def replace(code, old, new):
    if old not in code:
        raise ValueError(f"Could not find {old!r}")
    return code.replace(old, new)


settings = read(2)
settings = replace(settings, "FACT_ANSWER_WEIGHT = 8.0", "FACT_ANSWER_WEIGHT = 0.5  # Weight of the separately normalized answer loss")
settings = replace(settings, "SEG_LEN, N_SEGS, TBPTT = 32, 4, 2", "SEG_LEN, N_SEGS, TBPTT = 128, 4, 2\n    FACTMIX_DISTANCES = [0, 1, 2]")
settings = replace(settings, "INIT_CKPT = None  # v2 train từ đầu; không resume checkpoint v1",
                   'INIT_CKPT = os.environ.get("INIT_CKPT") or None')
settings = replace(settings, "FACTMIX_DISTANCES = [0, 1, 2, 4, 7]",
                   "FACTMIX_DISTANCES = [0, 1, 2, 4, 7]  # Evaluation distances, not training distances")
write(2, settings)
write(3, replace(read(3), 'def encode(t): return [b % 500 for b in t.encode("utf-8")]',
                 'def encode(t): return [b % 500 for b in t.encode("utf-8")]'))

train = read(11)
train = replace(train, "S? th?c nghi?m ghi nh?n: m?u {metal} t?i tr?m {name} c? ch? s? {value} ??n v?.",
                "Sổ thực nghiệm ghi nhận: mẫu {metal} tại trạm {name} có chỉ số {value} đơn vị.")
train = replace(train, "Phi?u l?u tr? x?c nh?n ch? s? c?a h?p kim {metal} t?i tr?m {name} l? {value} ??n v?.",
                "Phiếu lưu trữ xác nhận chỉ số của hợp kim {metal} tại trạm {name} là {value} đơn vị.")
train = replace(train, "Tr? l?i theo s? th?c nghi?m, m?u {metal} t?i tr?m {name} c? ch? s?",
                "Trả lời theo sổ thực nghiệm, mẫu {metal} tại trạm {name} có chỉ số")
train = replace(train, '"distances_segments":FACTMIX_DISTANCES', '"train_distances_segments":[0], "eval_distances_segments":FACTMIX_DISTANCES')
train = replace(train, 'weights = torch.ones_like(ids, dtype=torch.float32)', 'answer_mask = torch.zeros_like(ids, dtype=torch.bool)')
train = replace(train, '        distance = rng.choice(FACTMIX_DISTANCES)\n        event_seg = rng.randint(0, N_SEGS - distance - 2)\n        query_seg = event_seg + distance + 1',
                '        event_seg = rng.choice(range(0, N_SEGS - 1, TBPTT))\n        query_seg = event_seg + 1')
train = replace(train, '        fact = f"Sổ thực nghiệm ghi nhận: mẫu {metal} tại trạm {name} có chỉ số {value} đơn vị."',
                '        fact = FACT_SPLIT_META["training_template"].format(name=name, metal=metal, value=value)')
train = replace(train, '        prompt_ids, answer_ids = encode(prompt), encode(answer)\n        query_ids = prompt_ids + answer_ids',
                '        prompt_ids = encode(prompt)\n        query_ids = encode(prompt + answer)\n        if query_ids[:len(prompt_ids)] != prompt_ids or len(query_ids) <= len(prompt_ids):\n            raise ValueError("Tokenizer changed the question at the answer boundary")\n        answer_ids = query_ids[len(prompt_ids):]')
train = replace(train, 'weights[b, answer_start:answer_start+len(answer_ids)] = FACT_ANSWER_WEIGHT\n    return ids, weights',
                'answer_mask[b, answer_start:answer_start+len(answer_ids)] = True\n    return ids, answer_mask')
train = replace(train, 'token_weights=None', 'answer_mask=None')
train = replace(train, '    model.reset()\n    for g', '    model.reset()\n    answer_count = answer_mask.sum().clamp_min(1) if answer_mask is not None else None\n    for g')
train = replace(train, '''            if token_weights is None:
                l = token_loss.mean()
            else:
                target_weights = token_weights[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN]
                l = (token_loss * target_weights).mean()
''', '''            l = token_loss.mean()
            if answer_mask is not None:
                target_mask = answer_mask[:, s * SEG_LEN + 1:(s + 1) * SEG_LEN]
                group_loss = group_loss + FACT_ANSWER_WEIGHT * (token_loss * target_mask).sum() / answer_count
''')
write(11, train)

val_code, original_report = read(28).split("# Separate, fixed validation and test facts;", 1)
val_code = replace(val_code, "Truy xu?t phi?u l?u tr? t?i tr?m {fact['name']}: ch? s? h?p kim {fact['metal']} l?",
                   "Truy xuất phiếu lưu trữ tại trạm {fact['name']}: chỉ số hợp kim {fact['metal']} là")
val_code = replace(val_code, 'def rank_titans_candidates(context_ids, prompt_ids, values):',
                   'def rank_titans_candidates(context_ids, prompt, values, mode):\n    prompt_ids = encode(prompt)')
val_code = replace(val_code, '        ans_ids=encode(" "+value)\n        lp, _, _ = answer_score(model, context_ids, prompt_ids, ans_ids, "memory")',
                   '        ids = encode(prompt + " " + value)\n        if ids[:len(prompt_ids)] != prompt_ids or len(ids) <= len(prompt_ids):\n            raise ValueError("Tokenizer changed the question at the answer boundary")\n        lp, _, _ = answer_score(model, context_ids, prompt_ids, ids[len(prompt_ids):], mode)')
val_code = replace(val_code, "def score_fact_set(facts, distances, eval_seeds):",
                   'def score_fact_set(facts, distances, eval_seeds, mode="memory"):')
val_code = replace(val_code, "            prompt_ids=encode(prompt)\n", "")
val_code = replace(val_code, "rank_titans_candidates(context,prompt_ids,candidates)", "rank_titans_candidates(context,prompt,candidates,mode)")
val_code += 'VAL_DISTANCES = [0, 1]\nVAL_SEEDS = [17, 29]\n'

checkpoint = read(12)
checkpoint = replace(checkpoint, 'objective="fact_mix"', 'objective="fact_mix_connected"')
checkpoint = replace(checkpoint, 'def save_ckpt(name, step, best, with_opt=True):',
                     'def save_ckpt(name, step, best, with_opt=True):')
checkpoint = replace(checkpoint, '"step": step, "best": best, "cfg": CFG, "factmix": FACT_SPLIT_META}',
                     '"step": step, "best": best, "retrieval_mrr": best_retrieval_mrr, "cfg": CFG, "factmix": FACT_SPLIT_META}')
checkpoint = replace(checkpoint, 'start_step, best_val = 0, float("inf")',
                     'start_step, best_val, best_retrieval_mrr = 0, float("inf"), -1.0')
checkpoint = replace(checkpoint, '    saved_cap = resume_cfg.get',
                     '    if resume_cfg.get("objective") != CFG["objective"]:\n        raise ValueError("Resume requires a checkpoint from the connected FactMix objective")\n    best_retrieval_mrr = resume_blob["retrieval_mrr"]\n    saved_cap = resume_cfg.get')
write(12, checkpoint)

loop = read(14)
loop = replace(loop, 'ids, token_weights = inject_factmix(ids, step)', 'ids, answer_mask = inject_factmix(ids, step)')
loop = replace(loop, 'token_weights=token_weights', 'answer_mask=answer_mask')
loop = replace(loop, '            best_val = summ["mem"]; save_ckpt("best.pt", step, best_val, with_opt=False)',
               '''            best_val = summ["mem"]; save_ckpt("best_lm.pt", step, best_val, with_opt=False)
        val_rows = score_fact_set(VAL_FACTS, VAL_DISTANCES, VAL_SEEDS)
        current_mrr = float(np.mean([row["mrr"] for row in val_rows]))
        print(f"  [retrieval validation] MRR {current_mrr:.4f}")
        if current_mrr > best_retrieval_mrr:
            best_retrieval_mrr = current_mrr
            save_ckpt("best.pt", step, best_val, with_opt=False)''')
loop = replace(loop, 'final_blob = torch.load(os.path.join(CKPT_DIR, f"{MEMORY_KIND}_vi_memory.pt"), map_location="cpu")\ntorch.save(final_blob, "/kaggle/working/titans_v2.pt")\nprint("Đã lưu checkpoint /kaggle/working/titans_v2.pt | bước", step)',
               '''candidate = os.path.join(CKPT_DIR, "best.pt")
if not os.path.exists(candidate):
    raise RuntimeError("No retrieval validation completed")
best_blob = torch.load(candidate, map_location="cpu", weights_only=True)
torch.save(best_blob, "/kaggle/working/titans_factmix_candidate.pt")
selected_step, _ = load_ckpt(candidate, with_opt=False)
print("Exported Titans FactMix candidate at validation-selected step", selected_step)''')
write(14, loop)

report = "# Evaluate the validation-selected candidate on the held-out facts.\n" + original_report.split("\n", 1)[1]
report = replace(report, 'VAL_SEEDS=[17,29]\n', '')
report = replace(report, 'score_fact_set(VAL_FACTS,[2,4],VAL_SEEDS)', 'score_fact_set(VAL_FACTS,VAL_DISTANCES,VAL_SEEDS)')
report = replace(report, '             for d in [2,4]}', '             for d in VAL_DISTANCES}')
report = replace(report, 'test_rows=score_fact_set(TEST_FACTS,FACTMIX_DISTANCES,[17,29])',
                 'test_rows=score_fact_set(TEST_FACTS,FACTMIX_DISTANCES,VAL_SEEDS)\nwindow_rows=score_fact_set(TEST_FACTS,FACTMIX_DISTANCES,VAL_SEEDS,"window")')
report = replace(report, '"n":len(group)}', '"n":len(group),\n        "window_top1":float(np.mean([r["top1"] for r in window_rows if r["distance"]==distance]))}')
report = replace(report, 'Titans v2 fact-mix run on Kaggle GPU; single training seed; held-out synthetic retrieval facts',
                 'Connected FactMix candidate on held-out synthetic retrieval facts')
report = replace(report, '"train_steps":step,', '"train_steps":step,"selected_step":selected_step,')
report = replace(report, '/kaggle/working/eval_v2.json', '/kaggle/working/eval_factmix_candidate.json')
report = replace(report, '/kaggle/working/titans_v2.log', '/kaggle/working/titans_factmix_candidate.log')
write(28, report)
helper = read(22)
write(22, "\n")
write(26, '# The training cell exports the validation-selected candidate.\n')
write(13, '## 4. Pretrain adapter và chọn checkpoint theo MRR validation\n\nCác cặp fact–query liền nhau nằm trong cùng nhóm TBPTT. Loss đáp án được chuẩn hóa riêng. Khoảng cách dài được giữ cho tập đánh giá.\n')
write(0, '# Titans memory adapter · FactMix với gradient nối qua fact\n\nHuấn luyện trên Wikipedia và QA tiếng Việt, lưu ứng viên theo MRR validation, đánh giá trên bộ fact giữ riêng.\n')
notebook["cells"].insert(14, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "id": "factmix-validation", "source": (helper + "\n" + val_code).splitlines(keepends=True)})
for i, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
        compile("".join(cell["source"]), f"{path.name}:{i}", "exec")
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
