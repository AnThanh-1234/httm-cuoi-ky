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


def _cpu_clone(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_clone(v) for v in obj)
    return obj


class MicroStepper:
    """Gọi `step(batch_tensors, loss_fn)`: chia batch thành `n_micro` phần, cộng dồn gradient, OOM thì tăng n_micro.

    Chống phân kỳ (12/12): bước có loss hoặc grad không hữu hạn bị bỏ. Nếu `rollback_after` bước liên tiếp đều hỏng
    (thường do tham số đã trôi tới vùng làm bộ nhớ tràn số ngay ở forward — fig3c L_M = 4), nạp lại trạng thái tốt gần nhất
    (chụp mỗi `snap_every` bước tốt, giữ ở CPU) và giảm lr một nửa, tối đa `max_rollbacks` lần.
    """

    def __init__(self, model, opt, sched=None, clip=1.0, max_micro=64, scaler=None,
                 snap_every=50, rollback_after=5, max_rollbacks=6):
        self.model, self.opt, self.sched, self.clip = model, opt, sched, clip
        self.n_micro, self.max_micro, self.scaler = 1, max_micro, scaler
        self.oom_events = []
        self.skipped = []          # bước bỏ qua vì loss/grad không hữu hạn
        self.rollbacks = []        # các lần nạp lại trạng thái tốt
        self.snap_every, self.rollback_after, self.max_rollbacks = snap_every, rollback_after, max_rollbacks
        self._good, self._bad_streak, self._snap = 0, 0, None

    def _snapshot(self, step_idx):
        self._snap = dict(step=step_idx, model=_cpu_clone(self.model.state_dict()), opt=_cpu_clone(self.opt.state_dict()))

    def _bad(self, step_idx, why):
        self.opt.zero_grad(set_to_none=True)
        self.skipped.append(step_idx)
        self._bad_streak += 1
        if len(self.skipped) <= 20 or len(self.skipped) % 100 == 0:
            print(f"  bỏ bước {step_idx}: {why} (đã bỏ {len(self.skipped)} bước)", flush=True)
        if (self._bad_streak >= self.rollback_after and self._snap is not None
                and len(self.rollbacks) < self.max_rollbacks):
            self.model.load_state_dict(self._snap["model"])
            self.opt.load_state_dict(self._snap["opt"])
            for g in self.opt.param_groups:
                g["lr"] *= 0.5
            if self.sched is not None and hasattr(self.sched, "base_lrs"):
                self.sched.base_lrs = [b * 0.5 for b in self.sched.base_lrs]
            self.rollbacks.append(dict(step=step_idx, to_step=self._snap["step"]))
            self._bad_streak = 0
            print(f"  {self.rollback_after} bước hỏng liên tiếp ở bước {step_idx}: nạp lại trạng thái bước "
                  f"{self._snap['step']}, giảm lr một nửa (lần {len(self.rollbacks)})", flush=True)
        return None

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
                        return self._bad(step_idx, "loss không hữu hạn")
                    scaled = loss * chunk[0].shape[0] / B
                    (self.scaler.scale(scaled) if self.scaler else scaled).backward()
                    stats.append((info, chunk[0].shape[0]))
                if self.scaler:
                    self.scaler.unscale_(self.opt)
                gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
                if not self.scaler and not torch.isfinite(gnorm):
                    # grad inf/NaN: clip nhân inf·0 = NaN rồi ghi vào tham số, mô hình chết hẳn (MAC, 12/12). Bỏ bước này.
                    return self._bad(step_idx, "grad không hữu hạn")
                if self.scaler:
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    self.opt.step()
                if self.sched:
                    self.sched.step()
                self._good += 1
                self._bad_streak = 0
                if self._good == 1 or self._good % self.snap_every == 0:
                    self._snapshot(step_idx)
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
