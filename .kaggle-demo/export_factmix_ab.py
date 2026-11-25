from pathlib import Path
import csv
from memlm import Engine, load_adapter

working = Path("/kaggle/working")
original = Path(next(iter(glob.glob("/kaggle/input/**/titans_vi_memory.pt", recursive=True))))
candidate = working / "titans_factmix_candidate.pt"
paths = {"titans_original": original, "titans_factmix": candidate}
older_v2 = sorted(glob.glob("/kaggle/input/**/titans_v2.pt", recursive=True))
if len(older_v2) == 1:
    paths["titans_v2"] = Path(older_v2[0])

# The training adapter still has a registered hook on Qwen.
model.enabled = False
engine = Engine(lm, encode, decode, {name: load_adapter(lm, file, device)[0].eval()
                                    for name, file in paths.items()}, device)
doc = (
    "Ngày 14 tháng 3, nhóm nghiên cứu An Bình ghi nhận mẫu vật XQ-17 được lưu tại kho số 4. "
    "Người phụ trách là kỹ sư Minh Châu. Mã kiểm định của lô hàng là 7,31 và biên bản được ký "
    "tại trạm Hải Đăng.Có nhiều lô hàng lỗi, xung quanh có cỏ cây."
)
question = "Mã kiểm định của lô hàng là bao nhiêu?"
choices = ["7,31", "7,13", "9,71", "3,17"]
gold = choices[0]
web_seed = 42
web_rows = []
for distance in FACTMIX_DISTANCES:
    ids = torch.tensor(context_ids(encode, doc, distance, web_seed, engine.seg_len), dtype=torch.long)
    for mode in ("window", "full", *paths):
        state = engine.ingest(mode, ids) if mode in paths else None
        ranking = engine.score(mode, question, choices, state, context_ids=ids, mean=True)
        for row in ranking:
            web_rows.append(dict(distance=distance, seed=web_seed, mode=mode, context_tokens=ids.numel(),
                                 full_context_truncated=mode == "full" and ids.numel() > engine.seg_len * 8,
                                 is_gold=row["candidate"] == gold, **row))

def export_csv(name, rows):
    with (working / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def write_report(name, payload):
    (working / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

checkpoint_steps = {k: torch.load(p, map_location="cpu", weights_only=True)["step"] for k, p in paths.items()}
export_csv("web_case_731.csv", web_rows)
write_report("web_case_731.json", dict(document=doc, prompt=question, candidates=choices, gold=gold, seed=web_seed,
                                      checkpoint_steps=checkpoint_steps, results=web_rows))
print("Saved web case comparison", checkpoint_steps, flush=True)

heldout = []
for distance in FACTMIX_DISTANCES:
    for index, fact in enumerate(TEST_FACTS):
        ids = retrieval_context(fact, index, distance)
        q = f"Truy xuất phiếu lưu trữ tại trạm {fact['name']}: chỉ số hợp kim {fact['metal']} là"
        for eval_seed in VAL_SEEDS:
            choices = [fact["value"]]
            rng = random.Random(eval_seed * 100003 + index * 97 + distance)
            while len(choices) < 4:
                value = f"{rng.randint(1, 9)},{rng.randint(10, 99):02d}"
                if value not in choices:
                    choices.append(value)
            for mode in ("window", "full", *paths):
                state = engine.ingest(mode, ids) if mode in paths else None
                ranked = engine.score(mode, q, choices, state, context_ids=ids, mean=True)
                correct = next(row for row in ranked if row["candidate"] == fact["value"])
                heldout.append(dict(distance=distance, fact=index, seed=eval_seed, mode=mode,
                                    rank=correct["rank"], gold_logp_mean=correct["logp_mean"]))
    print("Held-out A/B distance", distance, flush=True)
export_csv("factmix_ab_trials.csv", heldout)

summary_rows = []
for distance in FACTMIX_DISTANCES:
    original_rows = {(r["fact"], r["seed"]): r for r in heldout
                     if r["distance"] == distance and r["mode"] == "titans_original"}
    for mode in ("window", "full", *paths):
        group = [r for r in heldout if (r["distance"], r["mode"]) == (distance, mode)]
        gaps = [float(np.mean([int(r["rank"] == 1) - int(original_rows[(r["fact"], r["seed"])]["rank"] == 1)
                               for r in group if r["fact"] == idx])) for idx in range(len(TEST_FACTS))]
        lo, hi = bootstrap_ci(gaps, 910 + distance)
        summary_rows.append(dict(distance=distance, mode=mode, n=len(group),
                                 top1=float(np.mean([r["rank"] == 1 for r in group])),
                                 mrr=float(np.mean([1 / r["rank"] for r in group])),
                                 mean_gold_logp=float(np.mean([r["gold_logp_mean"] for r in group])),
                                 top1_gap_vs_original=float(np.mean(gaps)), gap_ci95_low=lo, gap_ci95_high=hi))
export_csv("factmix_ab_summary.csv", summary_rows)
write_report("factmix_ab_summary.json", dict(checkpoint_steps=checkpoint_steps, train_steps=step,
                                            selected_step=selected_step, results=summary_rows))
