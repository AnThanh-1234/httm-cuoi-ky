"""Bước 7: Qwen2.5-0.5B gắn adapter bộ nhớ, đánh giá trên S-NIAH tiếng Anh kiểu RULER. Đối chiếu Bảng 2 (và Bảng 3) của
paper (bản PDF NeurIPS).

Câu hỏi: khi backbone là một LLM đã biết đọc và trả lời (Qwen 0.5B sinh đúng đáp án khi thấy cả ngữ cảnh, EM 0,88–1,00 ở
Bước B), thì bộ nhớ Titans (cắt norm cứng) có mang được kim qua nhiều segment tới câu hỏi hay không, và có hơn TTT không.

Khác Bước B (notebooks/src/qwen_sniah_v3.py):
  - Dữ liệu tiếng Anh theo mẫu câu RULER (ruler_en.py), độ dài đo bằng token 1K–8K (Bước B đo bằng số segment 0–7).
  - Titans dùng bản vá cắt norm cứng của roadmap/common/titans_patch.py (Bước B vẫn dùng softclamp lỗi, max_grad_norm 1,0).
  - `full` cho Qwen đọc TOÀN BỘ ngữ cảnh (tối đa --max_full token). Engine của web chỉ giữ seg_len·8 = 2.048 token cuối,
    nên ở 4K, 8K không dùng `full` của Engine.

Các mode khi đánh giá:
  window      Qwen chỉ thấy câu hỏi (cận dưới; đoán mò)
  full        Qwen thấy toàn bộ ngữ cảnh (cận trên; Qwen2.5-0.5B có ngữ cảnh 32K)
  <adapter>   ngữ cảnh được ghi vào bộ nhớ theo từng segment seg_len, rồi Qwen chỉ thấy câu hỏi + bộ nhớ
Chấm: em (sinh tham lam rồi so khớp, như RULER) và top1 (xếp hạng --n_cands ứng viên theo logP trung bình mỗi token).

Mã adapter dùng nguyên web/reference/memlm.py và memlm_v3.py (import, không sửa), nên checkpoint dùng được trên web.

Chạy:
  python -m roadmap.b7_qwen_ruler.qwen_ruler                                   # train titans + ttt_linear rồi đánh giá
  python -m roadmap.b7_qwen_ruler.qwen_ruler --kinds titans --steps 800        # nhanh hơn
  python -m roadmap.b7_qwen_ruler.qwen_ruler --skip_train --adapter_ckpts titans=out/titans_ruler.pt
  python -m roadmap.b7_qwen_ruler.qwen_ruler --smoke                           # Qwen2 ngẫu nhiên rất nhỏ, CPU
"""
from __future__ import annotations

import argparse
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from roadmap.common import titans_patch
from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.stats import boot_ci, paired_diff
from roadmap.b7_qwen_ruler.ruler_en import RulerGen, load_essay_tokens

import memlm  # noqa: E402  (web/reference, đường dẫn do env thêm vào)
from memlm_v3 import AdapterCfgV3, MemAdapterV3, exact_match, greedy, load_any  # noqa: E402

TITANS_KWARGS = dict(init_decay_bias=-2.0, init_momentum_bias=2.0, init_adaptive_step_bias=0.0, qk_rmsnorm=True,
                     max_grad_norm=1.0)  # max_grad_norm đi qua _grad_clip của titans_patch: cắt cứng, không softclamp


# ----------------------------------------------------------------------------------------------------------------------
# Backbone
# ----------------------------------------------------------------------------------------------------------------------
def load_backbone(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    if a.smoke:
        torch.manual_seed(1234)
        lm = Qwen2ForCausalLM(Qwen2Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192))

        def encode(t):
            return list(t.encode("utf-8"))

        def decode(ids):
            return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="replace")
        return lm.to(DEVICE).eval().requires_grad_(False), encode, decode, 0
    tok = AutoTokenizer.from_pretrained(a.model)
    # Mặc định float32 như Bước B. T4 không có bf16 thật (is_bf16_supported() có thể vẫn trả True nhờ giả lập, rất chậm).
    # --dtype float16 nhanh hơn trên T4 nhưng gradient đi ngược qua Qwen tới adapter không có loss scaling, dễ underflow:
    # chỉ dùng sau khi đã so EM của mode full giữa hai dtype.
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[a.dtype]
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(DEVICE).eval()
    lm.requires_grad_(False)  # chỉ train adapter; không đóng băng thì backward tính và giữ .grad cho cả 500M tham số Qwen

    def encode(t):
        return tok.encode(t, add_special_tokens=False)

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)
    return lm, encode, decode, (tok.pad_token_id if tok.pad_token_id is not None else 0)


def query_ids(encode, prompt, answer):
    p = encode(prompt.rstrip())
    full = encode(prompt.rstrip() + " " + answer.lstrip())
    assert full[:len(p)] == p and len(full) > len(p), "ranh giới token câu hỏi/đáp án"
    return full, len(p)


# ----------------------------------------------------------------------------------------------------------------------
# Huấn luyện adapter (cùng cách với Bước B: giữ đồ thị qua mọi segment, loss trên token đáp án + một ít loss LM)
# ----------------------------------------------------------------------------------------------------------------------
def make_cfg(a, kind):
    return AdapterCfgV3(kind=kind, model_name=a.model, seg_len=a.seg_len, mem_chunk=a.mem_chunk, mem_heads=a.mem_heads,
                        mem_dim_head=a.mem_dim_head, mem_depth=a.mem_depth, use_momentum=True,
                        titans_inner_lr_cap=a.inner_lr_cap, titans_kwargs=TITANS_KWARGS if kind == "titans" else {},
                        decay_cap=a.decay_cap, gate_init_bias=0.0)


def new_adapter(lm, a, kind, seed):
    torch.manual_seed(seed)
    ad = MemAdapterV3(lm, make_cfg(a, kind)).to(DEVICE)
    if kind == "titans":
        titans_patch.fix_memory_params(ad.mem)
    nn.init.normal_(ad.out.weight, std=0.02)
    return ad


def batch_loss(lm, ad, encode, pad_id, items, a):
    n_seg = len(items[0]["ctx"]) // a.seg_len
    ctx = torch.tensor([it["ctx"] for it in items], device=DEVICE)
    ad._state, ad._enabled, ad._trace = None, True, False
    lm_seg = random.randrange(n_seg)
    lm_loss = torch.zeros((), device=DEVICE)
    for s in range(n_seg):
        seg = ctx[:, s * a.seg_len:(s + 1) * a.seg_len]
        if s == lm_seg and a.lm_weight > 0:
            logits = lm(input_ids=seg, use_cache=False).logits
            lm_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), seg[:, 1:].reshape(-1))
            del logits
        else:
            lm(input_ids=seg, use_cache=False, logits_to_keep=1)
    seqs, starts = zip(*[query_ids(encode, it["prompt"], it["gold"]) for it in items])
    Lq = max(map(len, seqs))
    q = torch.full((len(items), Lq), pad_id, dtype=torch.long, device=DEVICE)
    m = torch.zeros((len(items), Lq), dtype=torch.bool, device=DEVICE)
    for i, (sq, st) in enumerate(zip(seqs, starts)):  # đệm phải: nhân quả nên không ảnh hưởng đáp án
        q[i, :len(sq)] = torch.tensor(sq, device=DEVICE)
        m[i, st:len(sq)] = True
    logits = lm(input_ids=q, use_cache=False).logits[:, :-1].float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), q[:, 1:].reshape(-1), reduction="none").view(len(items), -1)
    mm = m[:, 1:].float()
    ans = (nll * mm).sum() / mm.sum()
    ad._enabled, ad._state = False, None
    return ans + a.lm_weight * lm_loss, ans.item()


def train_len(step, a, rng):
    """Curriculum theo độ dài ngữ cảnh: 15% đầu tối đa 2 segment, tới 35% tối đa một nửa, sau đó tới train_max_len."""
    max_seg = a.train_max_len // a.seg_len
    f = step / max(1, a.steps)
    hi = 2 if f < 0.15 else (max(2, max_seg // 2) if f < 0.35 else max_seg)
    return a.seg_len * int(rng.integers(1, min(hi, max_seg) + 1))


def train_adapter(lm, eng_factory, gen, encode, pad_id, a, kind, seed, val_set):
    random.seed(seed)
    rng = np.random.default_rng(seed)
    ad = new_adapter(lm, a, kind, seed)
    params = ad.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    best, best_blob, log, t0 = (-1.0, -1.0), None, [], time.time()
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for _ in range(a.accum):
            L = train_len(step, a, rng)
            items = [gen.sample(str(rng.choice(a.train_tasks)), L, rng, "train", a.n_cands) for _ in range(a.batch)]
            loss, ans = batch_loss(lm, ad, encode, pad_id, items, a)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss không hữu hạn ở bước {step}")
            (loss / a.accum).backward()
            acc += ans / a.accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        minutes = (time.time() - t0) / 60
        if step % 10 == 0 or step == 1:
            print(f"[{kind} seed {seed}] bước {step}/{a.steps} loss_đáp_án={acc:.3f} L={L} | {minutes:.1f} phút", flush=True)
            log.append(dict(step=step, answer_loss=acc, minutes=minutes))
        stop = minutes > a.max_train_min
        if step % a.val_every == 0 or step == a.steps or stop:
            with torch.no_grad():
                eng = eng_factory({kind: ad})
                rs = [eval_item(eng, lm, encode, decode_fn[0], kind, it, a) for it in val_set]
            v = (float(np.mean([r["em"] for r in rs])), float(np.mean([r["top1"] for r in rs])))
            print(f"   validation: em {v[0]:.3f} | top1 {v[1]:.3f}", flush=True)
            log.append(dict(step=step, val_em=v[0], val_top1=v[1]))
            if v > best:
                best = v
                best_blob = dict(blob=ad.blob(), step=step)
            if stop:
                print("   dừng do hết ngân sách thời gian")
                break
    blob = best_blob["blob"]
    ad.mem.load_state_dict(blob["mem"])
    ad.out.load_state_dict(blob["out"])
    ad.gate_proj.load_state_dict(blob["gate_proj"])
    ad._enabled = False
    return ad, {**blob, "selected_step": best_blob["step"], "val": dict(em=best[0], top1=best[1])}, log


# ----------------------------------------------------------------------------------------------------------------------
# Đánh giá
# ----------------------------------------------------------------------------------------------------------------------
decode_fn = [None]


def _crop(cache, n):
    """Cắt KV cache về n token. Số âm (bỏ |k| token cuối) được cả transformers cũ lẫn mới hỗ trợ; số dương thì bản mới báo lỗi."""
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)


@torch.no_grad()
def full_eval(lm, encode, decode, it, a, n_new):
    """Qwen đọc toàn bộ ngữ cảnh (không bộ nhớ). Trả về (logP trung bình mỗi token của từng ứng viên, chuỗi sinh ra).

    Ngữ cảnh + câu hỏi chỉ chạy qua mô hình MỘT lần (prefill); các ứng viên và phép sinh tham lam dùng lại KV cache, sau mỗi
    lần dùng thì cắt cache về độ dài prefill.
    """
    ctx = it["ctx"][-a.max_full:]
    p = encode(it["prompt"].rstrip())
    out = lm(input_ids=torch.tensor([ctx + p], device=DEVICE), use_cache=True, logits_to_keep=1)
    past, n_pre = out.past_key_values, len(ctx) + len(p)
    first = F.log_softmax(out.logits[0, -1].float(), -1)  # dự đoán token đáp án đầu tiên

    scores = []
    for c in it["candidates"]:
        seq, st = query_ids(encode, it["prompt"], c)
        ans = seq[st:]
        lps = [first[ans[0]].item()]
        if len(ans) > 1:
            o = lm(input_ids=torch.tensor([ans[:-1]], device=DEVICE), past_key_values=past, use_cache=True)
            _crop(past, n_pre)
            lp = F.log_softmax(o.logits[0].float(), -1)
            lps += [lp[i, ans[i + 1]].item() for i in range(len(ans) - 1)]
        scores.append(float(np.mean(lps)))
    gen, nxt = [], int(first.argmax())
    for _ in range(n_new):
        gen.append(nxt)
        o = lm(input_ids=torch.tensor([[nxt]], device=DEVICE), past_key_values=past, use_cache=True)
        nxt = int(o.logits[0, -1].argmax())
    _crop(past, n_pre)
    return scores, decode(gen)


def eval_item(eng, lm, encode, decode, mode, it, a):
    n_new = len(query_ids(encode, it["prompt"], it["gold"])[0]) - len(encode(it["prompt"].rstrip())) + 3
    if mode == "full":
        eng._set(None, enabled=False)
        scores, gen = full_eval(lm, encode, decode, it, a, n_new)
        gi = it["candidates"].index(it["gold"])
        rank = 1 + sum(s > scores[gi] for s in scores)
        lp = scores[gi]
    else:
        st = eng.ingest(mode, torch.tensor(it["ctx"], dtype=torch.long)) if mode in eng.adapters else None
        rows = eng.score(mode, it["prompt"], [" " + c for c in it["candidates"]], st, context_ids=it["ctx"], mean=True)
        g = next(r for r in rows if r["candidate"].strip() == it["gold"])
        rank, lp = g["rank"], g["logp_mean"]
        gen = greedy(eng, mode, it["prompt"], st, it["ctx"], max_new_tokens=n_new)
    return dict(rank=int(rank), top1=float(rank == 1), logp_mean=float(lp), em=float(exact_match(gen, it["gold"])),
                gen=gen.strip()[:48])


def build_set(gen, tasks, lens, n, seed, split, n_cands):
    rng = np.random.default_rng(seed)
    out = []
    for t in tasks:
        for L in lens:
            for j in range(n):
                depth = (j + 0.5) / n  # độ sâu kim trải đều 0–1 như RULER
                out.append(dict(gen.sample(t, L, rng, split, n_cands, depth=depth), idx=len(out)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"],
                    help="dtype của Qwen; adapter luôn tính ở float32 (MemAdapterV3 ép h.float())")
    ap.add_argument("--kinds", nargs="+", default=["titans", "ttt_linear"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--essay_source", default="wikitext", choices=["wikitext", "file", "fallback"])
    ap.add_argument("--essay_file", default=None)
    # adapter (giống Bước B)
    ap.add_argument("--seg_len", type=int, default=256)
    ap.add_argument("--mem_chunk", type=int, default=16)
    ap.add_argument("--mem_heads", type=int, default=4)
    ap.add_argument("--mem_dim_head", type=int, default=64)
    ap.add_argument("--mem_depth", type=int, default=2)
    ap.add_argument("--inner_lr_cap", type=float, default=0.1)
    ap.add_argument("--decay_cap", type=float, default=0.002)
    # train
    ap.add_argument("--train_tasks", nargs="+", default=["s1", "s2", "s3", "mk1"])
    ap.add_argument("--train_max_len", type=int, default=2048, help="độ dài ngữ cảnh lớn nhất khi train (bội của seg_len)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lm_weight", type=float, default=0.1)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--n_val", type=int, default=8, help="số mẫu validation mỗi (tác vụ, độ dài)")
    ap.add_argument("--max_train_min", type=float, default=150)
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--adapter_ckpts", nargs="*", default=[], help="name=path, nạp bằng memlm_v3.load_any")
    # eval
    ap.add_argument("--tasks", nargs="+", default=["s1", "s2", "s3"])
    ap.add_argument("--lens", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--n_eval", type=int, default=50, help="số mẫu mỗi (tác vụ, độ dài)")
    ap.add_argument("--n_cands", type=int, default=4)
    ap.add_argument("--max_full", type=int, default=32768)
    ap.add_argument("--no_full", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.essay_source, a.mem_chunk, a.mem_heads, a.mem_dim_head = "fallback", 8, 2, 16
        a.train_max_len, a.steps, a.accum, a.warmup, a.val_every, a.n_val = 512, 3, 1, 1, 3, 1
        a.lens, a.n_eval, a.max_train_min = [512, 768], 2, 5

    lm, encode, decode, pad_id = load_backbone(a)
    decode_fn[0] = decode
    gen = RulerGen(encode, load_essay_tokens(encode, a.essay_source, a.essay_file))
    ex = gen.sample("s3", a.lens[0], np.random.default_rng(0), "test", a.n_cands)
    print("ví dụ s3:", ex["prompt"][-90:], "→", ex["gold"], "| ngữ cảnh", len(ex["ctx"]), "token")

    def eng_factory(adapters):
        return memlm.Engine(lm, encode, decode, adapters, DEVICE)

    out_dir = default_out("b7_qwen_ruler")
    adapters, train_info = {}, {}
    for spec in a.adapter_ckpts:
        name, path = spec.split("=", 1)
        ad, _ = load_any(lm, path, DEVICE)
        ad._enabled = False
        adapters[name] = ad
    if not a.skip_train:
        val_set = build_set(gen, a.tasks, [a.train_max_len], a.n_val, 777, "val", a.n_cands)
        for kind in a.kinds:
            for seed in a.seeds:
                ad, blob, log = train_adapter(lm, eng_factory, gen, encode, pad_id, a, kind, seed, val_set)
                name = f"{kind}_s{seed}"
                adapters[name] = ad
                train_info[name] = dict(selected_step=blob["selected_step"], val=blob["val"], log=log)
                if not a.smoke:
                    torch.save({**blob, "ruler": dict(tasks=a.train_tasks, train_max_len=a.train_max_len)},
                               out_dir / f"{name}_ruler.pt")
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()

    test_set = build_set(gen, a.tasks, a.lens, a.n_eval, 2024, "test", a.n_cands)
    modes = ["window"] + ([] if a.no_full else ["full"]) + list(adapters)
    eng = eng_factory(adapters)
    trials, t0 = [], time.time()
    with torch.no_grad():
        for i, it in enumerate(test_set):
            for mode in modes:
                r = eval_item(eng, lm, encode, decode, mode, it, a)
                trials.append(dict(idx=it["idx"], task=it["task"], L=it["L"], depth=it["depth"], mode=mode,
                                   gold=it["gold"], **r))
            if i % 20 == 0:
                print(f"test {i}/{len(test_set)} | {(time.time() - t0) / 60:.1f} phút", flush=True)

    def per(mode, metric, task=None, L=None):
        return {t["idx"]: t[metric] for t in trials if t["mode"] == mode and (task in (None, t["task"]))
                and (L in (None, t["L"]))}

    summary = {}
    for mode in modes:
        summary[mode] = {}
        for task in a.tasks + [None]:
            for L in a.lens:
                em, top1 = list(per(mode, "em", task, L).values()), list(per(mode, "top1", task, L).values())
                summary[mode][f"{task or 'all'}@{L}"] = dict(n=len(em), em=float(np.mean(em)), em_ci=boot_ci(em),
                                                              top1=float(np.mean(top1)), top1_ci=boot_ci(top1))
                print(f"{mode:14s} {task or 'all':4s} L={L:6d} em={np.mean(em):.3f} top1={np.mean(top1):.3f}")

    def paired(ma, mb, metric, L=None):
        A, B = per(ma, metric, L=L), per(mb, metric, L=L)
        ids = sorted(B)
        return paired_diff([A[i] for i in ids], [B[i] for i in ids])

    comparisons = {}
    for name in adapters:
        for L in a.lens + [None]:
            for metric in ("em", "top1"):
                comparisons[f"{name}-window/{metric}@{L or 'all'}"] = paired(name, "window", metric, L)
    tit = [n for n in adapters if n.startswith("titans")]
    ttt = [n for n in adapters if n.startswith("ttt")]
    for x in tit:
        for y in ttt:
            for L in a.lens + [None]:
                for metric in ("em", "top1"):
                    comparisons[f"{x}-{y}/{metric}@{L or 'all'}"] = paired(x, y, metric, L)

    out = a.out or out_dir / ("qwen_ruler_smoke.json" if a.smoke else "qwen_ruler.json")
    dump_json(dict(paper_ref="Bảng 2, Bảng 3 (bản PDF NeurIPS)", config=vars(a), titans_clip_calls=dict(titans_patch.CALLS),
                   backbone_unchanged=eng.backbone_unchanged(), train=train_info, summary=summary,
                   comparisons=comparisons, trials=trials), out)


if __name__ == "__main__":
    main()
