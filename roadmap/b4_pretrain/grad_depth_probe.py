"""Chẩn đoán vì sao Hình 3 ra "càng sâu càng tệ": đo grad norm và loss theo độ sâu bộ nhớ L_M và trần lr θ của bộ nhớ.

Cấu hình giống paper-fig3-depth (LMM d256 × 4 lớp, 8 head, cửa sổ 512, chuỗi 2048, 16384 token/bước, warmup 76 bước,
bộ nhớ fast, conv 'pre'), nhưng dữ liệu tự sinh để khỏi tải: token theo phân phối Zipf, nửa sau mỗi chuỗi lặp lại nửa đầu
(cần nhớ xa mới đoán được). Mỗi cấu hình train `--steps` bước và ghi: grad norm trước khi clip, số bước grad không hữu hạn,
loss trung bình theo cửa sổ.

Giả thuyết cần kiểm tra: với θ ≤ 0,1, grad lan ngược qua vòng cập nhật bộ nhớ bùng nổ, bộ nhớ càng sâu càng nặng; clip về
norm 1 thì hướng cập nhật bị nhiễu nên mô hình sâu học chậm. Với θ ≤ 0,01 thì không.

    python -m roadmap.b4_pretrain.grad_depth_probe --steps 200 --out grad_depth.json
    python -m roadmap.b4_pretrain.grad_depth_probe --smoke
"""
from __future__ import annotations

import argparse
import math
import time

import torch

from roadmap.b4_pretrain.pretrain import lm_loss
from roadmap.common.env import DEVICE, dump_json
from roadmap.common.models import LMCfg, MemCfg, build_model, variant_cfg

CONFIGS = [  # (θ cap, L_M, lr)
    (0.1, 1, 1e-3), (0.1, 2, 1e-3), (0.1, 3, 1e-3), (0.1, 4, 1e-3), (0.1, 4, 5e-4),
    (0.01, 1, 1e-3), (0.01, 2, 1e-3), (0.01, 3, 1e-3), (0.01, 4, 1e-3),
]


def make_batch(gen, probs, B, T):
    x = torch.multinomial(probs, B * T, replacement=True, generator=gen).view(B, T)
    x[:, T // 2:] = x[:, : T // 2]
    return x


def run(cap, depth, lr, a):
    torch.manual_seed(0)
    base = LMCfg(vocab=a.vocab, arch="lmm", d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads, window=a.window,
                 n_persist=32, n_longterm=32,
                 mem=MemCfg(heads=a.heads, depth=depth, expansion=4.0, chunk=16, batch=16, conv=True, conv_mode="pre",
                            impl="fast", inner_lr_cap=cap, state_grad_clip=a.grad_clip))
    model = build_model(variant_cfg(base, "lmm")).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    probs = 1.0 / torch.arange(1, a.vocab + 1).float() ** 1.1
    probs /= probs.sum()
    gen = torch.Generator().manual_seed(123)          # cùng chuỗi dữ liệu cho mọi cấu hình
    B = max(1, a.batch_tokens // a.seq_len)
    rec = dict(cap=cap, depth=depth, lr=lr, grad_clip=a.grad_clip, loss=[], gnorm=[], nonfinite=0, top=[])
    t0 = time.time()
    for s in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (s + 1) / a.warmup)
        x = make_batch(gen, probs, B, a.seq_len).to(DEVICE)
        opt.zero_grad(set_to_none=True)
        loss, _ = lm_loss(model, x)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        g = float(gn)
        if not math.isfinite(g) or not math.isfinite(loss.item()):
            rec["nonfinite"] += 1
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
        if g > 100 and len(rec["top"]) < 5:        # tham số nào có grad lớn nhất khi bùng nổ
            norms = sorted(((p.grad.norm().item(), n) for n, p in model.named_parameters() if p.grad is not None),
                           reverse=True)[:3]
            rec["top"].append(dict(step=s, gnorm=g, params=[n for _, n in norms]))
        rec["loss"].append(loss.item())
        rec["gnorm"].append(g)
        if s % 25 == 0 or s == a.steps - 1:
            print(f"  θ≤{cap} L_M={depth} lr={lr:g} bước {s:4d} loss={loss.item():.3f} gnorm={g:.2e} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    rec["minutes"] = (time.time() - t0) / 60
    after = [g for g in rec["gnorm"][a.warmup:] if math.isfinite(g)] or [float("nan")]
    w = max(1, a.steps // 8)
    rec["summary"] = dict(
        max_gnorm=max(after), median_gnorm=sorted(after)[len(after) // 2],
        frac_gnorm_gt10=sum(g > 10 for g in after) / len(after), nonfinite=rec["nonfinite"],
        loss_first=sum(rec["loss"][:w]) / w, loss_last=sum(rec["loss"][-w:]) / w)
    del model, opt
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=76, help="như fig3: 5% của 1525 bước")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--batch_tokens", type=int, default=16384)
    ap.add_argument("--grad_clip", type=float, default=0.0, help="clip grad trạng thái bộ nhớ ở mỗi chunk (0: tắt)")
    ap.add_argument("--out", default="grad_depth.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    configs = CONFIGS
    if a.smoke:
        a.steps, a.warmup, a.vocab, a.d_model, a.heads, a.window, a.seq_len, a.batch_tokens = 3, 2, 500, 32, 2, 16, 64, 128
        configs = [(0.1, 1, 1e-3), (0.01, 2, 1e-3)]
    out = []
    for cap, depth, lr in configs:
        out.append(run(cap, depth, lr, a))
        dump_json(dict(args=vars(a), runs=out), a.out)         # ghi dần, lỡ hết giờ vẫn còn số
    print("\nθ     L_M  lr      max_gnorm  median   %>10   NaN  loss_đầu  loss_cuối")
    for r in out:
        s = r["summary"]
        print(f"{r['cap']:<5} {r['depth']:<4} {r['lr']:<7g} {s['max_gnorm']:9.2e}  {s['median_gnorm']:6.2f}  "
              f"{100 * s['frac_gnorm_gt10']:4.0f}%  {s['nonfinite']:4d}  {s['loss_first']:8.3f}  {s['loss_last']:8.3f}")


if __name__ == "__main__":
    main()
