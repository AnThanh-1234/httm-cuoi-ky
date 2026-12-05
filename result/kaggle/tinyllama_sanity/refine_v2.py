"""Tinh chỉnh sanity v2: answer loss chỉ trên token đáp án, dọn comment trùng (idempotent)."""
import json
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tinyllama_sanity_v2")
FILES = {
    "ttt": ("ttt_tinyllama_memory.ipynb",
            "TTT_BASE_LR = 30.0                    # v2 sanity: tăng tốc độ ghi (v1=10 vẫn quá yếu)"),
    "titans": ("titans_tinyllama_memory.ipynb",
               "TITANS_INNER_LR_CAP = 0.2              # v2 sanity: tăng tốc độ ghi (v1=0.1); nếu NaN hạ 0.1"),
}

OLD_LR = {
    "ttt": "TTT_BASE_LR = 30.0                    # v2 sanity: tăng tốc độ ghi (v1=10 vẫn quá yếu)                    # paper: 1.0 (Linear). Repo chia thêm cho head_dim và token_idx nên tốc độ ghi rất nhỏ;",
    "titans": "TITANS_INNER_LR_CAP = 0.2              # v2 sanity: tăng tốc độ ghi (v1=0.1); nếu NaN hạ 0.1             # tốc độ ghi tối đa. v2 dùng 0.01 -> ghi gần như không đổi trọng số. Nếu NaN: hạ 0.03",
}

REPS = [
    ("answer weight comment",
     "    # weights: 1 = token Wikipedia, 0 = token sự kiện (không đoán được, bỏ khỏi loss), 2 = token đáp án (loss riêng).",
     "    # weights: 1 = Wikipedia, 0 = sự kiện (bỏ qua), 2 = prompt câu hỏi (bỏ qua), 3 = token đáp án (loss riêng)."),
    ("answer weights only",
     "        weights[b, qe - len(answer_ids):qe] = 2.0",
     "        weights[b, qe - len(query_ids):qe - len(answer_ids)] = 2.0   # prompt: bỏ khỏi wiki loss\n"
     "        weights[b, qe - len(answer_ids):qe] = 3.0                   # v2: chỉ token đáp án tính answer loss"),
    ("answer mask",
     "                norm, ans = (w == 1).float(), (w > 1).float()",
     "                norm, ans = (w == 1).float(), (w >= 3).float()  # v2: prompt (2) bỏ qua, chỉ đáp án (3) tính loss"),
]

for kind, (fn, new_lr) in FILES.items():
    p = os.path.join(BASE, kind, fn)
    nb = json.load(open(p, encoding="utf-8"))
    all_src = "".join("".join(c["source"]) for c in nb["cells"])
    changes = []

    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        new = src
        old_lr = OLD_LR[kind]
        if old_lr in new:
            new = new.replace(old_lr, new_lr, 1)
            changes.append((i, "lr comment"))
        for label, old, rep in REPS:
            if old in new:
                assert new.count(old) == 1, (kind, i, label)
                new = new.replace(old, rep, 1)
                changes.append((i, label))
        if new != src:
            c["source"] = new.splitlines(keepends=True)

    final = "".join("".join(c["source"]) for c in nb["cells"])
    for label, _, desired in REPS:
        assert final.count(desired) == 1, (kind, label, final.count(desired))
    assert final.count(new_lr) == 1, (kind, "lr comment", final.count(new_lr))
    json.dump(nb, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"OK {kind}: changes={changes}")
