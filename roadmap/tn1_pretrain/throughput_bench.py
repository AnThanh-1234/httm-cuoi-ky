"""Đo throughput khi train. TN1 dùng ở bước probe của modal_app.py để chọn micro-batch nhanh nhất không OOM cho mỗi mô hình
và ước lượng thời gian train.

Cách làm: với mỗi mô hình và mỗi độ dài L, giữ cố định số token mỗi batch (B = tokens / L), chạy `--warmup` bước khởi động
rồi đo `--iters` bước forward + backward + AdamW. Ghi token/giây và bộ nhớ GPU đỉnh; lần nào hết bộ nhớ thì ghi "OOM".

So với paper chỉ so XU HƯỚNG: paper dùng kernel tối ưu (FlashAttention, kernel riêng cho bộ nhớ), còn ở đây titans-pytorch và
ttt_core là PyTorch thuần. Paper nói tốc độ gần như không đổi theo độ dài và giảm tuyến tính theo độ sâu bộ nhớ.

Chạy:
  python -m roadmap.tn1_pretrain.throughput_bench                      # cấu hình đầy đủ (GPU)
  python -m roadmap.tn1_pretrain.throughput_bench --smoke              # kiểm tra nhanh trên CPU
  python -m roadmap.tn1_pretrain.throughput_bench --d_model 512 --n_layers 4
"""
from __future__ import annotations

import argparse
import time

import torch

from roadmap.common.env import DEVICE, default_out, dump_json, sync
from roadmap.common.models import LMCfg, MemCfg, adamw_params, build_model, count_params, lm_loss, set_memory_saving, variant_cfg
from roadmap.common.titans_patch import CALLS

# Hình 10: các kiến trúc đầy đủ. Hình 8: chỉ bộ nhớ, độ sâu 1–4.
FIG10 = ["transformer", "swa", "lmm", "mal", "mag", "mac", "ttt_lmm", "ttt_mal", "tttmlp_lmm"]
FIG8 = ["lmm_d1", "lmm_d2", "lmm_d3", "lmm_d4"]


def bench_one(cfg: LMCfg, L: int, tokens: int, warmup: int, iters: int, amp=None, mem_saving: bool = False):
    torch.manual_seed(0)
    model = set_memory_saving(build_model(cfg).to(DEVICE).train(), mem_saving)
    opt = torch.optim.AdamW(adamw_params(model), lr=1e-4)
    B = max(1, tokens // L)
    # lm_loss bỏ token cuối ở đầu vào. Đo đúng L token như khi lấy cửa sổ train.
    ids = torch.randint(0, cfg.vocab, (B, L + 1), device=DEVICE)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def step():
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None and DEVICE == "cuda"):
            loss = lm_loss(model, ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    try:
        for _ in range(warmup):
            step()
        sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            loss = step()
        sync()
        dt = (time.perf_counter() - t0) / iters
        if not torch.isfinite(loss) or not torch.isfinite(torch.nn.utils.get_total_norm(
                [p.grad for p in model.parameters() if p.grad is not None])):
            raise FloatingPointError(f"{cfg.arch}: loss hoặc gradient không hữu hạn khi probe.")
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
        return dict(status="ok", tok_per_s=B * L / dt, sec_per_step=dt, batch=B, peak_gb=peak,
                    params=count_params(model))
    except torch.cuda.OutOfMemoryError:
        return dict(status="OOM", batch=B, params=count_params(model))
    finally:
        del model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--mem_batch", type=int, default=16, help="paper: 16; A2 dùng 32 vì giới hạn bộ nhớ T4")
    ap.add_argument("--lens", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--tokens", type=int, default=16384, help="số token mỗi batch, giữ cố định ở mọi độ dài")
    ap.add_argument("--models", nargs="+", default=FIG10 + FIG8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--mem_impl", choices=["lib", "fast"], default="lib")
    ap.add_argument("--amp", choices=["none", "bf16"], default="none")
    ap.add_argument("--vocab", type=int, default=1024, help="paper: 32000 (Llama 2)")
    ap.add_argument("--n_persist", type=int, default=0)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--mem_saving", action="store_true", help="checkpoint từng block + loss chia đoạn (như pretrain)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.d_model, a.n_layers, a.heads, a.window = 32, 1, 2, 16
        a.lens, a.tokens, a.warmup, a.iters = [64, 128], 256, 1, 1

    base = LMCfg(vocab=a.vocab, d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads, window=a.window,
                 n_persist=a.n_persist, n_longterm=16,
                 mem=MemCfg(heads=a.heads, chunk=16, batch=a.mem_batch, conv=a.mem_impl == "fast", impl=a.mem_impl))
    rows = []
    for name in a.models:
        cfg = variant_cfg(base, name)
        if cfg.arch == "mamba2" and DEVICE == "cuda":
            from roadmap.tests.gpu_check_mamba2 import check_mamba2_scan

            check_mamba2_scan(cfg.n_heads, 2 * cfg.d_model // cfg.n_heads)
        for L in a.lens:
            r = bench_one(cfg, L, a.tokens, a.warmup, a.iters, amp=torch.bfloat16 if a.amp == "bf16" else None,
                         mem_saving=a.mem_saving)
            r.update(model=name, L=L)
            rows.append(r)
            msg = f"{r['tok_per_s']:9.0f} tok/s" if r["status"] == "ok" else "OOM"
            mem = f"  {r['peak_gb']:.2f} GB" if r.get("peak_gb") is not None else ""
            print(f"{name:12s} L={L:6d} B={r['batch']:4d}  {msg}{mem}", flush=True)

    out = a.out or default_out("b1_throughput") / ("throughput_smoke.json" if a.smoke else f"throughput_d{a.d_model}.json")
    dump_json(dict(paper_ref="Hình 10, Hình 8 (bản PDF NeurIPS)", device=DEVICE,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   config=dict(vars(a)), base_cfg=base.to_dict(), clip_calls=dict(CALLS), results=rows), out)


if __name__ == "__main__":
    main()
