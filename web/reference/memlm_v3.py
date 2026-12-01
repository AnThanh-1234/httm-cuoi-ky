"""Adapter v3 cho Qwen đóng băng: memory Titans/TTT với quên có trần và cổng kiểu MAG.

Khác với `memlm.MemAdapter` (v1/v2, không sửa file đó):
  1. `decay_cap`: hệ số quên α_t của Titans bị chặn trên, α_t = cap·sigmoid(·). Với α≈0,034/chunk (FactMix) fact chỉ còn
     ~1% sau 7 segment; cap=0,002 giữ ~77% trong cùng khoảng (0,998^128).
  2. Cổng vector phụ thuộc dữ liệu: h ← h + σ(W_g h + b) ⊙ out(r) (giống Memory-as-a-Gate của paper) thay cho một số vô hướng.
  3. `greedy()`: sinh tham lam để chấm exact match kiểu RULER (dùng chung cho notebook và web).

Checkpoint v3: {"mem","out","gate_proj","cfg"} với cfg["adapter"] == "v3". `load_any()` nạp được cả v1/v2/v3.
Notebook `qwen_sniah_v3` chèn nguyên file này (và memlm.py, ttt_core.py) để train và đánh giá bằng đúng mã của web.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional
import torch, torch.nn as nn

from memlm import AdapterCfg, MemAdapter, load_adapter as load_adapter_v1


@dataclass
class AdapterCfgV3(AdapterCfg):
    adapter: str = "v3"
    decay_cap: float = 1.0
    gate_init_bias: float = 0.0


class DecayCap(nn.Module):
    """Đặt sau `to_decay_factor` (trước sigmoid của thư viện): sigmoid(out) = cap·sigmoid(x). Không có tham số,
    nên state_dict của NeuralMemory giữ nguyên tên khóa."""

    def __init__(self, cap: float):
        super().__init__()
        self.cap = float(cap)

    def forward(self, x):
        return torch.logit((self.cap * torch.sigmoid(x)).clamp(1e-7, 1 - 1e-7))


class MemAdapterV3(MemAdapter):
    def __init__(self, lm, cfg: AdapterCfgV3):
        super().__init__(lm, cfg)
        d = lm.config.hidden_size
        if cfg.kind == "titans" and cfg.decay_cap < 1.0:
            self.mem.to_decay_factor.append(DecayCap(cfg.decay_cap))
        self.gate = None                       # thay cổng vô hướng bằng cổng vector
        self.gate_proj = nn.Linear(d, d)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, cfg.gate_init_bias)

    def _hook(self, module, args, output):
        if not self._enabled:
            return output
        h = output[0] if isinstance(output, tuple) else output
        hf = h.float()
        r, st, info = self._call(hf)
        self._state = st
        if self._trace and info is not None:
            snaps = info["snaps"]
            if self._w_ref is None:
                self._w_ref = snaps[:, 0].clone()
            dabs = (snaps - self._w_ref[:, None]).norm(dim=-1)
            self._calls.append(dict(surprise=info["surprise"].cpu(), theta=info["lr"].cpu(),
                                    dist=(dabs / self._w_ref.norm(dim=-1, keepdim=True)).mean(0).cpu(),
                                    dist_abs=dabs.mean(0).cpu()))
        h2 = h + (torch.sigmoid(self.gate_proj(hf)) * self.out(r)).to(h.dtype)
        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2

    def trainable_parameters(self):
        return list(self.mem.parameters()) + list(self.out.parameters()) + list(self.gate_proj.parameters())

    def blob(self) -> dict:
        return {"mem": self.mem.state_dict(), "out": self.out.state_dict(), "gate_proj": self.gate_proj.state_dict(),
                "cfg": {**self.cfg.__dict__}}


def is_v3(blob: dict) -> bool:
    return dict(blob.get("cfg", {})).get("adapter") == "v3"


def load_any(lm, ckpt_path, device="cpu"):
    """Nạp checkpoint v1/v2 (MemAdapter) hoặc v3 (MemAdapterV3). Trả về (adapter, cfg)."""
    blob = torch.load(ckpt_path, map_location=device)
    if not is_v3(blob):
        return load_adapter_v1(lm, ckpt_path, device)
    cfg = AdapterCfgV3.from_ckpt(blob)
    a = MemAdapterV3(lm, cfg).to(device)
    a.mem.load_state_dict(blob["mem"]); a.out.load_state_dict(blob["out"]); a.gate_proj.load_state_dict(blob["gate_proj"])
    return a, cfg


@torch.no_grad()
def greedy(engine, mode: str, prompt: str, state=None, context_ids=None, max_new_tokens: int = 12) -> str:
    """Sinh tham lam cho một mode của `memlm.Engine`. Mỗi bước chạy lại từ trạng thái phiên (truy vấn không sửa state)."""
    ids = torch.as_tensor(engine.encode(prompt.rstrip()), dtype=torch.long)
    out = []
    for _ in range(max_new_tokens):
        seq = torch.cat([ids, torch.as_tensor(out, dtype=torch.long)])
        if len(seq) > engine.seg_len:
            break
        if mode == "full":
            seq = torch.cat([torch.as_tensor(context_ids, dtype=torch.long)[-(engine.seg_len * 8):], seq])
            engine._set(None, enabled=False)
        elif mode == "window":
            engine._set(None, enabled=False)
        else:
            engine._set(mode, state, True, False)
        logits = engine.lm(input_ids=seq[None].to(engine.device), use_cache=False, logits_to_keep=1).logits[0, -1]
        for ad in engine.adapters.values():
            ad._enabled = False
        nxt = int(logits.argmax())
        out.append(nxt)
        text = engine.decode(out)
        if "\n" in text or (len(text.strip()) > 0 and text.rstrip() != text and len(out) > 1):
            break
    return engine.decode(out)


def exact_match(generated: str, gold: str) -> bool:
    """Đúng khi chuỗi chữ-số đầu tiên sinh ra trùng khớp hoàn toàn với đáp án (bỏ khoảng trắng, dấu câu)."""
    m = re.search(r"[0-9A-Za-z,\-]+", generated)
    return bool(m) and m.group(0).strip(",.-") == gold.strip()
