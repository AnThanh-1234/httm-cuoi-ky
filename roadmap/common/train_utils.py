"""Tiện ích train dùng chung: bước train có micro-batch và thử lại khi hết bộ nhớ GPU, lịch học warmup + cosine.

Bài học từ lượt A2 đầu tiên (không hợp lệ): khi OOM, KHÔNG được giảm số token mỗi bước vĩnh viễn. Ở đây số token mỗi bước
luôn giữ nguyên; chỉ số micro-batch tăng lên (mỗi micro-batch nhỏ hơn) và bước đó được chạy lại từ đầu.
"""
from __future__ import annotations

import math

import torch


def cosine_lambda(warmup: int, total: int, min_ratio: float = 0.0):
    def f(s):
        w = min(1.0, (s + 1) / max(1, warmup))
        c = 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
        return w * (min_ratio + (1 - min_ratio) * c)
    return f


class MicroStepper:
    """Gọi `step(batch_tensors, loss_fn)`: chia batch thành `n_micro` phần, cộng dồn gradient, OOM thì tăng n_micro."""

    def __init__(self, model, opt, sched=None, clip=1.0, max_micro=64, scaler=None):
        self.model, self.opt, self.sched, self.clip = model, opt, sched, clip
        self.n_micro, self.max_micro, self.scaler = 1, max_micro, scaler
        self.oom_events = []
        self.skipped = []          # các bước bỏ qua: (step_idx, "loss" | "grad")
        self.consecutive_skips = 0
        self.last_skip_reason = None

    def step(self, tensors, loss_fn, step_idx=None):
        B = tensors[0].shape[0]
        while True:
            n = min(self.n_micro, B)
            try:
                self.opt.zero_grad(set_to_none=True)
                stats = []
                for chunk in zip(*[t.chunk(n) for t in tensors]):
                    loss, info = loss_fn(*chunk)
                    if not torch.isfinite(loss):
                        self.opt.zero_grad(set_to_none=True)
                        self.skipped.append((step_idx, "loss"))
                        self.consecutive_skips += 1
                        self.last_skip_reason = "loss"
                        return None
                    scaled = loss * chunk[0].shape[0] / B
                    (self.scaler.scale(scaled) if self.scaler else scaled).backward()
                    stats.append((info, chunk[0].shape[0]))
                if self.scaler:
                    self.scaler.unscale_(self.opt)
                gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
                if not self.scaler and not torch.isfinite(gnorm):
                    # grad inf/NaN: clip nhân inf·0 = NaN rồi ghi vào tham số làm hỏng mô hình. Bỏ bước này.
                    self.opt.zero_grad(set_to_none=True)
                    self.skipped.append((step_idx, "grad"))
                    self.consecutive_skips += 1
                    self.last_skip_reason = "grad"
                    return None
                if self.scaler:
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    self.opt.step()
                if self.sched:
                    self.sched.step()
                self.consecutive_skips = 0
                self.last_skip_reason = None
                keys = stats[0][0].keys()
                return {k: sum(s[k] * w for s, w in stats) / B for k in keys}
            except torch.cuda.OutOfMemoryError:
                self.opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if self.n_micro >= min(self.max_micro, B):
                    raise
                self.n_micro *= 2
                self.oom_events.append(dict(step=step_idx, n_micro=self.n_micro))
                print(f"  OOM ở bước {step_idx}: chạy lại bước này với {self.n_micro} micro-batch", flush=True)
