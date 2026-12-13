"""TN1 (Bảng 1): pretrain mô hình ngôn ngữ nhỏ, chạy trên Modal qua roadmap/modal_app.py; TN2 dùng lại phần dữ liệu và đánh giá.

Nhóm A (Bảng 1), khoảng 25M tham số với từ vựng 16K (d 384, 6 lớp):
  --model mal | mac | mag | ttt_mal | swa | transformer
  --model mamba2 | deltanet | gated_deltanet (GPU dùng fla-core và --amp bf16)
Nhóm B (Hình 3), chỉ có bộ nhớ, độ sâu 1–4 (paper so với Mamba; ở đây dùng TTT-Linear vì mamba-ssm khó cài trên Kaggle):
  --model lmm_d1 | lmm_d2 | lmm_d3 | lmm_d4 | ttt_lmm

Thiết lập thu nhỏ theo paper (Phụ lục E.1): chunk 16, cập nhật bộ nhớ mỗi 16 token, cửa sổ SWA 512 (paper 2048), segment MAC
256 (paper 512), persistent memory 32 (paper 128), ngữ cảnh train 2K (paper 4K), AdamW + cosine, weight decay 0,1.

Kaggle giới hạn 12 giờ mỗi phiên: --max_minutes dừng và lưu checkpoint; chạy lại với --resume để tiếp tục.

Chạy:
  python -m roadmap.tn1_pretrain.pretrain --data data/wiki_vi --model mal --tokens 200000000
  python -m roadmap.tn1_pretrain.pretrain --data data/wiki_vi --model mal --resume out/mal/ckpt.pt
  python -m roadmap.tn1_pretrain.pretrain --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.models import LMCfg, MemCfg, adamw_params, build_model, count_params, set_memory_saving, variant_cfg
from roadmap.common.models import lm_loss as model_lm_loss
from roadmap.common.titans_patch import CALLS
from roadmap.common.train_utils import MicroStepper, cosine_lambda


class Windows:
    """Lấy ngẫu nhiên các cửa sổ seq_len+1 token từ file .bin (memmap)."""

    def __init__(self, path, seq_len, seed=0):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.L = seq_len
        self.rng = np.random.default_rng(seed)
        assert len(self.data) > seq_len + 1, f"{path} quá ngắn"

    def batch(self, B):
        s = self.rng.integers(0, len(self.data) - self.L - 1, size=B)
        x = np.stack([self.data[i:i + self.L + 1] for i in s]).astype(np.int64)
        return torch.from_numpy(x)


def lm_loss(model, x):
    loss = model_lm_loss(model, x)        # chia đoạn logits khi bật --mem_saving
    return loss, dict(loss=loss.item())


@torch.no_grad()
def val_loss(model, val: Windows, n_batches, B, dtype=None):
    was_training = model.training
    model.eval()
    old_rng = val.rng
    val.rng = np.random.default_rng(12345)  # cùng các cửa sổ val ở mọi lần đánh giá và mọi mô hình
    tot = 0.0
    try:
        for _ in range(n_batches):
            x = val.batch(B).to(DEVICE)
            with torch.autocast(DEVICE, dtype=dtype, enabled=dtype is not None):
                tot += lm_loss(model, x)[0].item()
    finally:
        val.rng = old_rng
        model.train(was_training)
    return tot / n_batches


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--model", default="mal")
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--n_persist", type=int, default=32)
    ap.add_argument("--n_longterm", type=int, default=32)
    ap.add_argument("--mem_batch", type=int, default=16, help="paper: 16; tăng lên 32 nếu hết bộ nhớ GPU")
    ap.add_argument("--conv", action=argparse.BooleanOptionalAction, default=True, help="--no-conv để tắt")
    ap.add_argument("--conv_mode", choices=["pre", "qkv"], default="pre", help="vị trí Conv1D: pre (cũ) hoặc qkv (sau chiếu q,k,v như paper)")
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--mem_impl", choices=["lib", "fast"], default="lib", help="fast: bộ nhớ Titans song song theo chunk")
    ap.add_argument("--mem_depth", type=int, default=2, help="L_M của bộ nhớ (paper: 2)")
    ap.add_argument("--mem_token_read", action=argparse.BooleanOptionalAction, default=True,
                    help="bộ nhớ fast: token đọc bằng M_t cộng dồn trong chunk (paper mục 3.2; mặc định). "
                         "--no-mem_token_read: đọc bằng trọng số đầu chunk như titans-pytorch (kết quả trước 13/12)")
    ap.add_argument("--mem_grad_clip", type=float, default=0.0,
                    help="chặn norm grad của trạng thái bộ nhớ ở mỗi chunk (clip theo thời gian; 0: tắt); chống grad inf với bộ nhớ sâu")
    ap.add_argument("--mem_w_cap", type=float, default=0.0,
                    help="chặn norm trọng số bộ nhớ ở N lần lúc khởi tạo (0: tắt); chống forward ra NaN với bộ nhớ sâu")
    ap.add_argument("--inner_lr_cap", type=float, default=0.1,
                    help="trần lr θ của bộ nhớ; 0,1 làm grad qua vòng cập nhật bộ nhớ nổ ra NaN, 0,01 = mặc định titans-pytorch")
    ap.add_argument("--mem_saving", action="store_true",
                    help="checkpoint từng block + loss chia đoạn: micro-batch lớn hơn (bộ nhớ Titans nhanh hơn trên GPU lớn)")
    ap.add_argument("--micro_bsz", type=int, default=0, help="số chuỗi mỗi micro-batch (0: để MicroStepper tự dò)")
    ap.add_argument("--batch_tokens", type=int, default=65536, help="số token mỗi bước optimizer")
    ap.add_argument("--tokens", type=int, default=200_000_000, help="tổng số token train")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup_frac", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none",
                    help="T4 không có bf16; fp16 nhanh hơn nhưng cần kiểm tra ổn định với bộ nhớ Titans trước")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--max_minutes", type=float, default=690, help="dừng và lưu trước giới hạn 12 giờ của Kaggle")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not math.isfinite(a.inner_lr_cap) or a.inner_lr_cap <= 0:
        ap.error("--inner_lr_cap phải là số dương hữu hạn")
    if a.smoke:
        a.data = a.data or str(default_out("tn1_pretrain") / "data_smoke")
        a.d_model, a.n_layers, a.heads, a.window, a.n_persist, a.n_longterm = 32, 2, 2, 32, 4, 4
        a.seq_len, a.batch_tokens, a.tokens, a.eval_every, a.ckpt_every = 128, 512, 512 * 6, 3, 4
    return a


def main():
    a = get_args()
    meta = json.load(open(Path(a.data) / "meta.json"))
    base = LMCfg(vocab=meta["vocab"], arch="mal", d_model=a.d_model, n_layers=a.n_layers, n_heads=a.heads,
                 window=a.window, n_persist=a.n_persist, n_longterm=a.n_longterm,
                 mem=MemCfg(heads=a.heads, depth=a.mem_depth, expansion=4.0, chunk=16, batch=a.mem_batch, conv=a.conv,
                            conv_mode=a.conv_mode, impl=a.mem_impl, inner_lr_cap=a.inner_lr_cap, w_cap=a.mem_w_cap,
                            state_grad_clip=a.mem_grad_clip, token_read=a.mem_token_read))
    cfg = variant_cfg(base, a.model)
    torch.manual_seed(a.seed)
    model = set_memory_saving(build_model(cfg).to(DEVICE), a.mem_saving)
    steps = max(1, a.tokens // a.batch_tokens)
    B = max(1, a.batch_tokens // a.seq_len)
    opt = torch.optim.AdamW(adamw_params(model), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(int(a.warmup_frac * steps), steps, min_ratio=0.1))
    scaler = torch.amp.GradScaler("cuda") if a.amp == "fp16" and DEVICE == "cuda" else None
    stepper = MicroStepper(model, opt, sched, scaler=scaler, max_micro=256)
    if a.micro_bsz:
        stepper.n_micro = max(1, B // a.micro_bsz)
    out = Path(a.out) if a.out else default_out("tn1_pretrain") / f"run_{a.model}{'_smoke' if a.smoke else ''}"
    out.mkdir(parents=True, exist_ok=True)

    start, log = 0, dict(train=[], val=[], oom=[], sessions=[])
    if a.resume:
        ck = torch.load(a.resume, map_location=DEVICE, weights_only=False)
        saved_cap = ck.get("cfg", {}).get("mem", {}).get("inner_lr_cap", MemCfg.inner_lr_cap)
        if cfg.arch in ("mac_lm", "mal") and cfg.mem.kind == "titans" and saved_cap != cfg.mem.inner_lr_cap:
            raise ValueError(f"Checkpoint {a.model} dùng inner_lr_cap={saved_cap}, lần chạy này dùng "
                             f"{cfg.mem.inner_lr_cap}. Hãy dùng thư mục output mới để train từ đầu.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start, log = ck["step"], ck["log"]
        stepper.n_micro = ck.get("n_micro", 1)
        print(f"tiếp tục từ bước {start}/{steps}")
        if start >= steps:
            print("checkpoint đã train xong, không làm gì thêm")
            return

    train = Windows(Path(a.data) / "train.bin", a.seq_len, seed=a.seed + start)
    val = Windows(Path(a.data) / "val.bin", a.seq_len, seed=1)
    print(f"{a.model}: {count_params(model) / 1e6:.2f}M tham số, {steps} bước × {B}×{a.seq_len} token", flush=True)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(a.amp)

    def loss_fn(x):
        with torch.autocast(DEVICE, dtype=dtype, enabled=dtype is not None):
            return lm_loss(model, x)

    def save_best(step, v):
        """Chọn checkpoint theo val (không bao giờ theo test): lưu trọng số tốt nhất riêng ra ckpt_best.pt."""
        log["best_val"] = dict(step=step, loss=v, ppl=math.exp(min(20, v)))
        torch.save(dict(model=model.state_dict(), step=step, val_loss=v, log=log, cfg=cfg.to_dict(), args=vars(a),
                        done=False, selected_by="val_loss"), out / "ckpt_best.pt")

    def save(step, done):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict() if scaler else None, step=step, log=log, cfg=cfg.to_dict(),
                        args=vars(a), n_micro=stepper.n_micro, done=done), out / "ckpt.pt")
        dump_json(dict(paper_ref="Bảng 1/6, Hình 3, Hình 8 (bản PDF NeurIPS)", model=a.model, cfg=cfg.to_dict(),
                       args=vars(a), params=count_params(model), step=step, steps=steps, done=done,
                       clip_calls=dict(CALLS), log=log), out / "log.json")

    def eval_and_select(at):
        best_path = out / "ckpt_best.pt"
        if log["val"] and log["val"][-1]["step"] == at and best_path.is_file():
            return
        v = val_loss(model, val, 2 if a.smoke else 16, max(1, B // 4), dtype)
        if not math.isfinite(v):
            raise RuntimeError(f"Validation loss không hữu hạn ở bước {at}. Dừng train trước khi lưu checkpoint.")
        log["val"].append(dict(step=at, loss=v, ppl=math.exp(min(20, v))))
        print(f"  [val] bước {at}: loss={v:.3f} ppl={math.exp(min(20, v)):.2f}", flush=True)
        if not best_path.is_file() or v < log.get("best_val", {}).get("loss", float("inf")):
            save_best(at, v)
            print(f"  [val] tốt nhất tới giờ → lưu ckpt_best.pt (bước {at})", flush=True)

    t0, tok_seen, step = time.time(), 0, start
    session = dict(start_step=start)
    for step in range(start, steps):
        x = train.batch(B).to(DEVICE)
        info = stepper.step((x,), loss_fn, step)
        tok_seen += B * a.seq_len
        out_of_time = (time.time() - t0) / 60 > a.max_minutes
        if info is None:
            pass                                  # MicroStepper đã in lý do (và nạp lại trạng thái tốt nếu hỏng liên tiếp)
        elif step % 20 == 0:
            el = time.time() - t0
            log["train"].append(dict(step=step, loss=info["loss"], lr=sched.get_last_lr()[0], tok_per_s=tok_seen / el))
            print(f"  bước {step:6d}/{steps} loss={info['loss']:.3f} ppl={math.exp(min(20, info['loss'])):.1f} "
                  f"| {tok_seen / el:.0f} tok/s | {el / 60:.1f} phút", flush=True)
        # đo val ở mỗi eval_every, ở bước cuối, và cả khi dừng sớm vì hết giờ (để luôn có ckpt_best.pt)
        if (step + 1) % a.eval_every == 0 or step == steps - 1 or out_of_time:
            eval_and_select(step + 1)
        if (step + 1) % a.ckpt_every == 0:
            save(step + 1, False)
        if out_of_time:
            print(f"hết ngân sách {a.max_minutes} phút: lưu và dừng ở bước {step + 1}. Chạy lại với --resume.")
            break
    if not (out / "ckpt_best.pt").exists() and step >= start:   # vd. vòng lặp thoát do mọi batch không hữu hạn
        eval_and_select(step + 1)
    log["oom"] += stepper.oom_events
    log.setdefault("skipped_steps", []).extend(stepper.skipped)
    log.setdefault("rollbacks", []).extend(stepper.rollbacks)
    session.update(end_step=step + 1, minutes=(time.time() - t0) / 60)
    log["sessions"].append(session)
    save(step + 1, step + 1 >= steps)
    if not (out / "ckpt_best.pt").is_file():
        raise RuntimeError("Không có loss validation hữu hạn để chọn ckpt_best.pt.")


if __name__ == "__main__":
    main()
