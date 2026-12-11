"""Bước 2: bài dung lượng với độ sâu bộ nhớ 1–4, cùng ngân sách tham số. Đối chiếu Hình 3/7 (ở mức cơ chế) và Hình 8.

Dùng lại nguyên các hàm của notebooks/src/capacity_fair.py (pairs, write_stream, run_ttt, run_titans, acc_of, LR_GRID), nạp
bằng runpy với CAP_NS=[] như scenarios_fair.py, nên giao thức giữ nguyên:
- Ghi N cặp khoá–giá trị Gaussian 64 chiều (chuẩn hoá RMS), hỏi bằng khoá, chọn giá trị gần nhất (cosine) trong N giá trị.
- Không có phép chiếu học được: chỉ so luật cập nhật và kiến trúc bộ nhớ. Titans không decay, không cắt norm (cài đặt chính
  của bài dung lượng).
- Tốc độ học (và momentum của Titans) dò trên seed 0, báo cáo trung bình seed 1–3.

Phần mới so với capacity_fair:
- Titans `MemoryMLP` độ sâu L = 1, 2, 3, 4. Với ngân sách P, độ rộng lớp ẩn h chọn sao cho 2·D·h + (L−2)·h² ≈ P.
  L = 1 là bộ nhớ tuyến tính, chỉ có khi P = D².
- TTT-MLP (2 lớp, ttt_core) với h = P / (2D) và TTT-Linear (khi P = D²) làm mốc. ttt_core chỉ có 2 lớp; không sửa file đó.
- Đo thêm thời gian ghi mỗi token của từng độ sâu (giống Hình 8, nhưng trên CPU và ở mức cơ chế).

Chạy:
  python -m roadmap.b2_capacity_depth.capacity_depth             # đầy đủ (khoảng 1–2 giờ CPU)
  python -m roadmap.b2_capacity_depth.capacity_depth --smoke
"""
from __future__ import annotations

import argparse
import math
import os
import runpy
import time

import torch

from roadmap.common.env import ROOT, default_out, dump_json

os.environ.update(CAP_NS="[]", CAP_EPOCHS="[]", CAP_OUT=os.devnull, CAP_ROOT=str(ROOT))
C = runpy.run_path(str(ROOT / "notebooks" / "src" / "capacity_fair.py"))  # chỉ lấy hàm, không chạy lưới cũ
D, write_stream, run_ttt, run_titans, acc_of = C["D"], C["write_stream"], C["run_ttt"], C["run_titans"], C["acc_of"]
LR_GRID = C["LR_GRID"]


def hidden_for_budget(P: int, depth: int) -> int:
    """Độ rộng lớp ẩn h sao cho số tham số MemoryMLP (D → h → … → h → D) gần P nhất."""
    if depth == 1:
        return D
    if depth == 2:
        return max(1, round(P / (2 * D)))
    a, b = depth - 2, 2 * D  # a·h² + b·h − P = 0
    return max(1, int((-b + math.sqrt(b * b + 4 * a * P)) / (2 * a)))


def mlp_params(depth: int, h: int) -> int:
    dims = [D] + [h] * (depth - 1) + [D]
    return sum(x * y for x, y in zip(dims[:-1], dims[1:]))


def build_models(budgets, depths, fixed_width=False, expansion=2.0):
    models = {}
    if fixed_width:
        h = max(1, int(round(D * expansion)))
        models[f"TTT-Linear P={D * D}"] = ("ttt", dict(kind="linear", hidden=None), D * D)
        models[f"TTT-MLP h={h}"] = ("ttt", dict(kind="mlp", hidden=h), 2 * D * h)
        for L in depths:
            p = mlp_params(L, h) if L > 1 else D * D
            models[f"Titans L={L} h={h if L > 1 else D}"] = (
                "titans", dict(depth=L, expansion=1.0 if L == 1 else expansion, hidden=D if L == 1 else h, real_P=p), p)
        return models
    for P in budgets:
        if P == D * D:
            models[f"TTT-Linear P={P}"] = ("ttt", dict(kind="linear", hidden=None), P)
        models[f"TTT-MLP P={P}"] = ("ttt", dict(kind="mlp", hidden=max(1, P // (2 * D))), P)
        for L in depths:
            if L == 1 and P != D * D:
                continue
            h = hidden_for_budget(P, L)
            models[f"Titans L={L} P={P}"] = ("titans", dict(depth=L, expansion=h / D, hidden=h,
                                                             real_P=mlp_params(L, h)), P)
    return models


def score(fam, cfg, hp, n, seed, epochs):
    lr, mom = hp
    K, V, w, k, v = write_stream(n, seed, epochs)
    if fam == "ttt":
        pred = run_ttt(cfg["kind"], cfg["hidden"], K, V, lr * w / D, k, seed)
    else:
        pred = run_titans(cfg["depth"], cfg["expansion"], K, V, lr * w, k, seed, mom=mom)
    a = acc_of(pred, v)
    return 0.0 if math.isnan(a) else a


def time_per_token(fam, cfg, n=256, reps=3):
    K, V, w, k, _ = write_stream(n, 0, 1)
    t0 = time.perf_counter()
    for _ in range(reps):
        if fam == "ttt":
            run_ttt(cfg["kind"], cfg["hidden"], K, V, 0.1 * w / D, k, 0)
        else:
            run_titans(cfg["depth"], cfg["expansion"], K, V, 0.1 * w, k, 0, mom=0.9)
    return (time.perf_counter() - t0) / (reps * n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[D * D, 8 * D * D])
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--ns", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    ap.add_argument("--epochs", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--tune_seed", type=int, default=0)
    ap.add_argument("--eval_seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--wide_lr", action="store_true", help="thêm lr 10 và 30 cho Titans (độ sâu 3–4 có thể cần)")
    ap.add_argument("--fixed_width", action="store_true", help="giữ cố định độ rộng lớp ẩn (đúng Hình 3/7 của paper, không ép ngân sách P)")
    ap.add_argument("--expansion", type=float, default=2.0, help="hệ số mở rộng lớp ẩn khi dùng --fixed_width")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.budgets, a.depths, a.ns, a.epochs, a.eval_seeds = [D * D], [1, 2, 3], [16], [1], [1]
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    grid = dict(LR_GRID)
    if a.wide_lr:
        grid["titans"] = grid["titans"] + [(lr, m) for lr in [10.0, 30.0] for m in [None, 0.9]]
    if a.smoke:
        grid = {"ttt": grid["ttt"][::4], "titans": grid["titans"][::6]}

    models = build_models(a.budgets, a.depths, fixed_width=a.fixed_width, expansion=a.expansion)
    for name, (fam, cfg, P) in models.items():
        print(f"{name:22s} {fam:6s} {cfg}")

    rows, t0 = [], time.time()
    for name, (fam, cfg, P) in models.items():
        for ep in a.epochs:
            for n in a.ns:
                tune = {hp: score(fam, cfg, hp, n, a.tune_seed, ep) for hp in grid[fam]}
                hp = max(tune, key=tune.get)
                accs = [score(fam, cfg, hp, n, s, ep) for s in a.eval_seeds]
                edge = hp[0] in (grid[fam][0][0], grid[fam][-1][0])
                rows.append(dict(model=name, family=fam, P=P, cfg=cfg, n=n, epochs=ep, lr=hp[0], momentum=hp[1],
                                 lr_at_grid_edge=edge, acc=sum(accs) / len(accs), per_seed=accs,
                                 tune={str(k): v for k, v in tune.items()}))
                print(f"{name:22s} E={ep} N={n:5d} lr={hp[0]:<6} η={hp[1]} acc={rows[-1]['acc']:.3f}"
                      f"{'  (lr ở biên lưới)' if edge else ''}  [{time.time() - t0:.0f}s]", flush=True)

    timing = {name: time_per_token(fam, cfg, n=64 if a.smoke else 256, reps=1 if a.smoke else 3)
              for name, (fam, cfg, P) in models.items()}
    for k, v in timing.items():
        print(f"  thời gian ghi mỗi token {k:22s} {v * 1e3:.3f} ms")

    out = a.out or default_out("b2_capacity_depth") / ("capacity_depth_smoke.json" if a.smoke else "capacity_depth.json")
    dump_json(dict(paper_ref="Hình 3/7 (mức cơ chế), Hình 8 (bản PDF NeurIPS)", D=D, block=C["BLOCK"],
                   fixed_width=a.fixed_width, expansion=a.expansion,
                   budgets=a.budgets, depths=a.depths, tune_seed=a.tune_seed, eval_seeds=a.eval_seeds,
                   models={k: dict(family=v[0], P=v[2], **v[1]) for k, v in models.items()},
                   lr_grid={k: [list(h) for h in v] for k, v in grid.items()},
                   results=rows, sec_per_token=timing), out)


if __name__ == "__main__":
    main()
