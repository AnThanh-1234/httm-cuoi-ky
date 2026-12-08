"""Chẩn đoán vì sao adapter của Bước 7 ở mức đoán mò (xem BAN_GIAO.md mục 4). Chạy được trên CPU.

Ba phép thử:
  1. read    Bộ nhớ có mang thông tin không: với cùng mẫu, so logP đáp án (trung bình mỗi token) khi adapter đọc bộ nhớ ĐÃ ghi
             ngữ cảnh với khi bộ nhớ RỖNG (chỉ thấy câu hỏi). Đo thêm ‖gate·out(r)‖ / ‖h‖ tại lớp hook trên token câu hỏi.
             Chênh lệch ≈ 0 nghĩa là bộ nhớ không truyền được gì tới câu hỏi.
  2. grad    Gradient có tới tham số bộ nhớ không: một batch train, in norm gradient theo nhóm tham số (mem / out / gate_proj).
  3. overfit Adapter mới có học thuộc được 8 mẫu cố định, ngữ cảnh 1 segment (256 token), hay không. Không học thuộc được
             thì là lỗi kỹ thuật (hook, state, đồ thị gradient), không phải do thiếu dữ liệu hay thiếu bước train.

Chạy:
  python -m roadmap.b7_qwen_ruler.diagnose --ckpts titans=result/roadmap/b7/titans_s0_ruler.pt \\
      ttt_linear=result/roadmap/b7/ttt_linear_s0_ruler.pt
  python -m roadmap.b7_qwen_ruler.diagnose --smoke
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch

from roadmap.b7_qwen_ruler import qwen_ruler as q
from roadmap.common.env import DEVICE, default_out, dump_json

import memlm  # noqa: E402
from memlm_v3 import load_any  # noqa: E402


@torch.no_grad()
def test_read(lm, enc, dec, ad, name, items):
    eng = memlm.Engine(lm, enc, dec, {name: ad}, DEVICE)
    ratios = []

    def probe(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        hf = h.float()
        r, _, _ = ad._call(hf)
        delta = torch.sigmoid(ad.gate_proj(hf)) * ad.out(r)
        ratios.append((delta.norm(dim=-1) / hf.norm(dim=-1).clamp_min(1e-6)).mean().item())

    rows = []
    for it in items:
        st = eng.ingest(name, torch.tensor(it["ctx"], dtype=torch.long))
        cands = [" " + c for c in it["candidates"]]
        with_mem = {r["candidate"].strip(): r["logp_mean"] for r in eng.score(name, it["prompt"], cands, st, mean=True)}
        empty = {r["candidate"].strip(): r["logp_mean"] for r in eng.score(name, it["prompt"], cands, None, mean=True)}
        g = it["gold"]
        rows.append(dict(gold_with=with_mem[g], gold_empty=empty[g],
                         top1_with=float(max(with_mem, key=with_mem.get) == g),
                         top1_empty=float(max(empty, key=empty.get) == g),
                         max_abs_diff_any_cand=max(abs(with_mem[c] - empty[c]) for c in with_mem)))
    # tỉ lệ độ lớn phần adapter cộng vào so với h, trên token câu hỏi, khi đã có bộ nhớ
    it = items[0]
    st = eng.ingest(name, torch.tensor(it["ctx"], dtype=torch.long))
    layer = lm.model.layers[ad.cfg.layer if ad.cfg.layer is not None else lm.config.num_hidden_layers // 2]
    eng._set(name, st, True, False)
    ad._enabled = False  # tắt hook thật, chỉ đo bằng probe trên h gốc
    hd = layer.register_forward_hook(probe)
    try:
        lm(input_ids=torch.tensor([enc(it["prompt"])], device=DEVICE), use_cache=False)
    finally:
        hd.remove()
        eng._set(None, enabled=False)
    out = dict(
        n=len(rows),
        gold_logp_with_mem=float(np.mean([r["gold_with"] for r in rows])),
        gold_logp_empty_mem=float(np.mean([r["gold_empty"] for r in rows])),
        top1_with_mem=float(np.mean([r["top1_with"] for r in rows])),
        top1_empty_mem=float(np.mean([r["top1_empty"] for r in rows])),
        mean_max_abs_logp_diff=float(np.mean([r["max_abs_diff_any_cand"] for r in rows])),
        delta_over_h_norm_on_query=float(np.mean(ratios)) if ratios else None,
    )
    print(f"[read] {name}: {out}", flush=True)
    return out


def test_grad(lm, enc, pad_id, ad, name, gen, a):
    rng = np.random.default_rng(5)
    items = [gen.sample("s1", 2 * a.seg_len, rng, "train", 4) for _ in range(2)]
    for p in ad.parameters():
        p.grad = None
    ad.train()
    loss, ans = q.batch_loss(lm, ad, enc, pad_id, items, a)
    loss.backward()
    groups = {}
    for n, p in ad.named_parameters():
        if p.grad is None:
            continue
        key = n.split(".")[0] if not n.startswith("mem.") else "mem." + n.split(".")[1]
        groups.setdefault(key, []).append(p.grad.detach().float().norm().item() ** 2)
    out = dict(answer_loss=ans, grad_norm={k: float(np.sqrt(sum(v))) for k, v in sorted(groups.items())},
               n_params_without_grad=sum(p.requires_grad and p.grad is None for p in ad.parameters()))
    for p in ad.parameters():
        p.grad = None
    print(f"[grad] {name}: {out}", flush=True)
    return out


def test_overfit(lm, enc, pad_id, gen, a, kind):
    random.seed(0)
    rng = np.random.default_rng(0)
    items = [gen.sample("s1", a.seg_len, rng, "train", 4) for _ in range(8)]
    ad = q.new_adapter(lm, a, kind, 0)
    params = ad.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    hist, t0 = [], time.time()
    for step in range(1, a.overfit_steps + 1):
        batch = [items[i] for i in rng.choice(8, size=2, replace=False)]
        opt.zero_grad(set_to_none=True)
        loss, ans = q.batch_loss(lm, ad, enc, pad_id, batch, a)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(ans)
        if step % 10 == 0 or step == 1:
            print(f"[overfit] {kind} bước {step}/{a.overfit_steps} loss_đáp_án={ans:.3f} "
                  f"(trung bình 10 bước gần nhất {np.mean(hist[-10:]):.3f}) | {(time.time() - t0) / 60:.1f} phút", flush=True)
    # cùng 8 mẫu, so loss đáp án khi có bộ nhớ và khi bộ nhớ rỗng
    with torch.no_grad():
        with_mem = float(np.mean([q.batch_loss(lm, ad, enc, pad_id, [it], a)[1] for it in items]))
        a_empty = argparse.Namespace(**{**vars(a), "lm_weight": 0.0})
        empty = []
        for it in items:  # ngữ cảnh là toàn token đệm: bộ nhớ không chứa kim
            blank = dict(it, ctx=[pad_id] * len(it["ctx"]))
            empty.append(q.batch_loss(lm, ad, enc, pad_id, [blank], a_empty)[1])
    out = dict(first10=float(np.mean(hist[:10])), last10=float(np.mean(hist[-10:])),
               final_loss_with_context=with_mem, final_loss_blank_context=float(np.mean(empty)), history=hist)
    print(f"[overfit] {kind}: đầu {out['first10']:.3f} → cuối {out['last10']:.3f}; có ngữ cảnh {with_mem:.3f}, "
          f"ngữ cảnh trống {out['final_loss_blank_context']:.3f}", flush=True)
    return out


@torch.no_grad()
def test_rsens(lm, enc, dec, ad, name, items):
    """Đầu ra bộ nhớ r tại token câu hỏi có nhạy với thứ đã ghi không: ‖r(ngữ cảnh) − r(rỗng)‖ / ‖r(rỗng)‖, và phần thật sự
    cộng vào h: ‖Δ(gate·out(r))‖ / ‖h‖."""
    eng = memlm.Engine(lm, enc, dec, {name: ad}, DEVICE)
    layer = lm.model.layers[ad.cfg.layer if ad.cfg.layer is not None else lm.config.num_hidden_layers // 2]
    dr, dd = [], []
    for it in items:
        st = eng.ingest(name, torch.tensor(it["ctx"], dtype=torch.long))
        cap = {}

        def grab(module, args, output):
            cap["h"] = (output[0] if isinstance(output, tuple) else output).float()

        hd = layer.register_forward_hook(grab)
        eng._set(None, enabled=False)
        lm(input_ids=torch.tensor([enc(it["prompt"])], device=DEVICE), use_cache=False)
        hd.remove()
        h = cap["h"]
        outs = []
        for state in (st.state, None):
            ad._state = state
            r, _, _ = ad._call(h)
            outs.append((r, torch.sigmoid(ad.gate_proj(h)) * ad.out(r)))
        (r1, d1), (r0, d0) = outs
        dr.append(((r1 - r0).norm(dim=-1) / r0.norm(dim=-1).clamp_min(1e-6)).mean().item())
        dd.append(((d1 - d0).norm(dim=-1) / h.norm(dim=-1).clamp_min(1e-6)).mean().item())
    ad._state = None
    out = dict(rel_change_r=float(np.mean(dr)), rel_change_added_vs_h=float(np.mean(dd)))
    print(f"[rsens] {name}: {out}", flush=True)
    return out


def test_fresh(lm, enc, pad_id, gen, a, kind):
    """Train adapter mới, mỗi bước mẫu MỚI (s1, ngữ cảnh 1 segment): giá trị luôn ngẫu nhiên nên không học thuộc vào trọng
    số được. Mỗi --fresh_eval bước, so loss đáp án trên 16 mẫu giữ riêng khi có ngữ cảnh và khi ngữ cảnh là token đệm.
    loss(ngữ cảnh) < loss(trống) rõ rệt nghĩa là adapter đã đọc được kim từ bộ nhớ."""
    random.seed(1)
    rng = np.random.default_rng(1)
    held = [gen.sample("s1", a.seg_len, np.random.default_rng(999 + i), "test", 4) for i in range(16)]
    a0 = argparse.Namespace(**{**vars(a), "lm_weight": 0.0})
    ad = q.new_adapter(lm, a, kind, 0)
    params = ad.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    curve, t0 = [], time.time()

    def held_loss():
        with torch.no_grad():
            w = float(np.mean([q.batch_loss(lm, ad, enc, pad_id, [it], a0)[1] for it in held]))
            b = float(np.mean([q.batch_loss(lm, ad, enc, pad_id, [dict(it, ctx=[pad_id] * len(it["ctx"]))], a0)[1]
                               for it in held]))
        return w, b

    for step in range(1, a.fresh_steps + 1):
        items = [gen.sample("s1", a.seg_len, rng, "train", 4) for _ in range(2)]
        opt.zero_grad(set_to_none=True)
        loss, ans = q.batch_loss(lm, ad, enc, pad_id, items, a)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % a.fresh_eval == 0 or step == a.fresh_steps:
            w, b = held_loss()
            curve.append(dict(step=step, loss_with_context=w, loss_blank_context=b))
            print(f"[fresh] {kind} bước {step}/{a.fresh_steps}: loss có ngữ cảnh {w:.3f} | ngữ cảnh trống {b:.3f} "
                  f"| {(time.time() - t0) / 60:.1f} phút", flush=True)
    return dict(curve=curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--ckpts", nargs="*", default=[], help="tên=đường_dẫn checkpoint đã train (cho phép thử read, grad)")
    ap.add_argument("--n_read", type=int, default=12)
    ap.add_argument("--read_len", type=int, default=1024)
    ap.add_argument("--overfit_kinds", nargs="*", default=["titans", "ttt_linear"])
    ap.add_argument("--overfit_steps", type=int, default=150)
    ap.add_argument("--tests", nargs="+", default=["read", "grad", "overfit"],
                    choices=["read", "grad", "overfit", "rsens", "fresh"])
    ap.add_argument("--fresh_kinds", nargs="*", default=["titans", "ttt_linear"])
    ap.add_argument("--fresh_steps", type=int, default=300)
    ap.add_argument("--fresh_eval", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="số luồng CPU cho torch (0 = mặc định)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    # các tham số adapter/train mà qwen_ruler cần, giống cấu hình đã chạy trên Kaggle
    base = dict(seg_len=256, mem_chunk=16, mem_heads=4, mem_dim_head=64, mem_depth=2, inner_lr_cap=0.1, decay_cap=0.002,
                lr=1e-3, lm_weight=0.1, max_full=32768)
    for k, v in base.items():
        setattr(a, k, v)
    if a.smoke:
        a.mem_chunk, a.mem_heads, a.mem_dim_head = 8, 2, 16
        a.n_read, a.read_len, a.overfit_steps, a.fresh_steps, a.fresh_eval = 2, 512, 3, 2, 1

    lm, enc, dec, pad_id = q.load_backbone(a)
    gen = q.RulerGen(enc, q.load_essay_tokens(enc, "fallback"))
    res = dict(config=vars(a), **{t: {} for t in a.tests})
    rng = np.random.default_rng(123)
    read_items = [gen.sample("s1", a.read_len, rng, "test", 4) for _ in range(a.n_read)]
    adapters = []
    for spec in a.ckpts:
        name, path = spec.split("=", 1)
        ad, _ = load_any(lm, path, DEVICE)
        adapters.append((name, ad))
    if a.smoke and not adapters:  # smoke: adapter mới tạo, chưa train
        adapters = [(k, q.new_adapter(lm, a, k, 0)) for k in ("titans", "ttt_linear")]
    for name, ad in adapters:
        ad._enabled = False
        if "read" in a.tests:
            res["read"][name] = test_read(lm, enc, dec, ad, name, read_items)
        if "rsens" in a.tests:
            res["rsens"][name] = test_rsens(lm, enc, dec, ad, name, read_items)
        if "grad" in a.tests:
            res["grad"][name] = test_grad(lm, enc, pad_id, ad, name, gen, a)
        ad._enabled = False
    if "overfit" in a.tests:
        for kind in a.overfit_kinds:
            res["overfit"][kind] = test_overfit(lm, enc, pad_id, gen, a, kind)
    if "fresh" in a.tests:
        for kind in a.fresh_kinds:
            res["fresh"][kind] = test_fresh(lm, enc, pad_id, gen, a, kind)
    tag = "_".join(a.tests)
    out = a.out or default_out("b7_qwen_ruler") / (f"diagnose_{tag}_smoke.json" if a.smoke else f"diagnose_{tag}.json")
    dump_json(res, out)


if __name__ == "__main__":
    main()
