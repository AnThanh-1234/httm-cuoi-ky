"""Chạy ablation Bảng 4 (roadmap/tn2_ablation/ablation_lm.py, giữ nguyên dữ liệu, cấu hình, chọn checkpoint và đánh giá) với
thêm biến thể có hậu tố `_anchor` = cùng biến thể nhưng bộ nhớ quên về M_0 (roadmap/cai_tien/anchored_memory.py).

Ghi thêm vào JSON kết quả:
- `alpha`: α_t trung bình (cổng quên) theo biến thể × khối × khoảng vị trí token, đo lúc đánh giá cuối (sau khi nạp checkpoint
  tốt nhất) ở từng độ dài. Dùng để kiểm tra giả thuyết: bản gốc phải giữ α nhỏ để không xoá M_0, bản quên về M_0 dùng được α lớn.
- `improvement`: so PPL từng độ dài giữa lmm_anchor với lmm và lmm_nodecay (nếu có trong cùng lần chạy).

    python -m roadmap.cai_tien.run_ablation --variants lmm lmm_anchor lmm_nodecay [tham số khác của ablation_lm]
    python -m roadmap.cai_tien.run_ablation --smoke --variants lmm lmm_anchor
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from roadmap.tn2_ablation import ablation_lm as ab
from roadmap.cai_tien.anchored_memory import anchor_model
from roadmap.common.fast_memory import FastNeuralMemory

BUCKETS = [0, 128, 512, 1024, 2048, 4096, 8192, 1 << 30]
_variant_cfg, _build_model, _eval = ab.variant_cfg, ab.build_model, ab.eval_windows_nll
RECS: dict[str, list] = {}          # biến thể → danh sách bản ghi, mỗi lần gọi eval_windows_nll một bản ghi
CUR = [None]


def variant_cfg(base, name):
    anchor = name.endswith("_anchor")
    cfg = _variant_cfg(base, name[: -len("_anchor")] if anchor else name)
    cfg._anchor, cfg._name = anchor, name
    return cfg


def _hook(layer, mem):
    def f(module, inp, out):
        if module.training or not mem.decay or CUR[0] is None or not RECS.get(CUR[0]):
            return
        H = mem.h
        a = torch.sigmoid(out[..., 2 * H:].float()).mean(-1)            # (B, T): α trung bình các head
        rec = RECS[CUR[0]][-1]
        T = a.shape[1]
        for i in range(len(BUCKETS) - 1):
            lo, hi = BUCKETS[i], min(BUCKETS[i + 1], T)
            if lo >= T:
                break
            seg = a[:, lo:hi]
            key = f"{layer}|{BUCKETS[i]}-{BUCKETS[i + 1] if BUCKETS[i + 1] < 1 << 30 else 'inf'}"
            s, n = rec.setdefault("_sum", {}).get(key, (0.0, 0))
            rec["_sum"][key] = (s + float(seg.sum()), n + seg.numel())
    return f


def build_model(cfg):
    model = _build_model(cfg)
    if getattr(cfg, "_anchor", False):
        assert anchor_model(model) > 0, "biến thể _anchor cần mô hình có bộ nhớ FastNeuralMemory"
    mems = [m for m in model.modules() if isinstance(m, FastNeuralMemory)]
    for layer, m in enumerate(mems):
        m.to_gates.register_forward_hook(_hook(layer, m))
    CUR[0] = getattr(cfg, "_name", None)
    RECS.setdefault(CUR[0], [])
    print(f"  [cải tiến] {CUR[0]}: {len(mems)} bộ nhớ, "
          f"{'quên về M_0' if getattr(cfg, '_anchor', False) else 'bản gốc'}", flush=True)
    return model


def eval_windows_nll(model, xw, *args, **kw):
    if CUR[0] is not None:
        RECS[CUR[0]].append({"T": int(xw.shape[-1]) - 1})          # cửa sổ L+1 token → độ dài L
    return _eval(model, xw, *args, **kw)


def alpha_table(n_final):
    """Chỉ giữ n_final bản ghi cuối mỗi biến thể (đánh giá cuối ở từng độ dài; các bản ghi trước là đo val lúc train)."""
    out = {}
    for name, recs in RECS.items():
        for r in recs[-n_final:]:
            for key, (s, n) in r.get("_sum", {}).items():
                layer, rng = key.split("|")
                out.setdefault(name, {}).setdefault(f"L={r['T']}", {}).setdefault(f"khối {layer}", {})[rng] = s / max(n, 1)
    return out


def improvement(summary, lens):
    rows = {r["variant"]: r for r in summary}
    if "lmm_anchor" not in rows:
        return {}
    res = {}
    for L in lens:
        c = rows["lmm_anchor"]["by_len"].get(str(L))
        if not isinstance(c, dict):
            continue
        d = {"lmm_anchor": c["ppl_all"]}
        for ref in ("lmm", "lmm_nodecay"):
            rc = rows.get(ref, {}).get("by_len", {}).get(str(L))
            if isinstance(rc, dict):
                d[ref] = rc["ppl_all"]
                d[f"tốt hơn {ref}"] = c["ppl_all"] < rc["ppl_all"]
        res[str(L)] = d
    return res


def main():
    ab.variant_cfg, ab.build_model, ab.eval_windows_nll = variant_cfg, build_model, eval_windows_nll
    ab.main()
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else None
    if out is None or not out.is_file():
        return
    d = json.loads(out.read_text(encoding="utf-8"))
    lens = d["config"]["eval_lens"]
    d["improvement_note"] = ("lmm_anchor = LMM với bộ nhớ quên về M_0 (roadmap/cai_tien/anchored_memory.py); "
                             "mọi thứ khác giống hệt ablation_lm")
    d["alpha"] = alpha_table(len(lens))
    d["improvement"] = improvement(d["summary"], lens)
    out.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[cải tiến] so sánh PPL:", json.dumps(d["improvement"], ensure_ascii=False))
    for name, t in d["alpha"].items():
        for L, layers in t.items():
            print(f"[α] {name:14s} {L}: " + " · ".join(f"{k} " + "/".join(f"{v:.4f}" for v in b.values())
                                                     for k, b in layers.items()))


if __name__ == "__main__":
    main()
