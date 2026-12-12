"""Bước 6: BABILong rút gọn (≤ 16K token). Đối chiếu Hình 9b (Phụ lục G.1) của paper (bản PDF).

Paper fine-tune Titans (MAC) nhỏ theo giao thức gốc của BABILong và so với Mamba, RMT, Llama 3.1 8B + RAG, và các mô hình lớn
chạy zero-shot. Ở đây: fine-tune các mô hình đã pretrain ở Bước 4 (mac, mal, ttt_mal, swa…) trên qa1–qa5, test 0k–16k.

Dữ liệu (đã xem trang HuggingFace ngày 05/12/2026; phần mô tả chữ trên trang mâu thuẫn với bộ xem dữ liệu, ở đây theo bộ xem):
  test:  `RMT-team/babilong`, cấu hình = độ dài ("0k", "1k", "2k", "4k", "8k", "16k", …), split = tác vụ ("qa1"…), 100 mẫu
         mỗi split. Ví dụ trên trang: load_dataset("RMT-team/babilong", "128k")["qa1"].
  train: `RMT-team/babilong-train-5k-samples`, cấu hình 0k, 2k, 4k, 8k, 16k, 32k (KHÔNG có 1k), split qa1–qa10, 5.000 mẫu
         mỗi split. Trang không có ví dụ load_dataset; cách gọi ở đây suy từ bộ xem, cần chạy thử một lần.
  mỗi mẫu có các trường "input" (văn bản dài chứa sự kiện), "question", "target" (đáp án một từ)
--synthetic: sinh mẫu giả kiểu qa1 (sự kiện "X đi tới Y" chèn giữa văn bản nhiễu), dùng để chạy thử khi không có mạng.

LƯU Ý: BABILong là tiếng Anh. Tokenizer của Bước 4 phải có tiếng Anh (prepare_data.py --mix_en_frac 0.2), nếu không
mỗi từ tiếng Anh bị cắt thành nhiều byte và kết quả không phản ánh đúng khả năng nhớ.

Chấm: exact match của các token đáp án (argmax khi cho trước tiền tố đúng, tương đương sinh tham lam).

Chạy:
  python -m roadmap.b6_babilong.babilong --data data/wiki_vi_en --ckpts out/run_mac/ckpt.pt out/run_ttt_mal/ckpt.pt
  python -m roadmap.b6_babilong.babilong --smoke
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from roadmap.b4_pretrain.eval_ppl_length import load_model
from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.tokenization import encode_pair
from roadmap.common.stats import boot_ci

NAMES = ["Mary", "John", "Sandra", "Daniel"]
PLACES = ["bathroom", "hallway", "garden", "office", "kitchen", "bedroom"]
FILLER = ("The history of the region is long and complex. Many travellers wrote about the hills and rivers. "
          "Markets opened early in the morning and closed late at night. ")


def synthetic_qa1(n, length_chars, rng):
    out = []
    for _ in range(n):
        facts = []
        for _ in range(int(rng.integers(2, 6))):
            facts.append((NAMES[int(rng.integers(0, 4))], PLACES[int(rng.integers(0, 6))]))
        who = facts[int(rng.integers(0, len(facts)))][0]
        where = [p for w, p in facts if w == who][-1]
        hay = (FILLER * (length_chars // len(FILLER) + 1))[:length_chars]
        cut = sorted(rng.integers(0, max(1, len(hay)), size=len(facts)))
        parts, last = [], 0
        for c, (w, p) in zip(cut, facts):
            parts += [hay[last:c], f" {w} went to the {p}. "]
            last = c
        parts.append(hay[last:])
        out.append(dict(input="".join(parts), question=f"Where is {who}?", target=where))
    return out


def load_split(a, length, task, train, rng, n=None):
    """train=True: bộ train chính thức (n_train + n_val mẫu; n_val mẫu cuối được tách làm val); train=False: bộ test."""
    n = n or ((a.n_train + a.n_val) if train else a.n_eval)
    if a.synthetic:
        chars = {"0k": 0, "1k": 3000, "2k": 6000, "4k": 12000, "8k": 24000, "16k": 48000}.get(length, 3000)
        return synthetic_qa1(n, chars, rng)
    from datasets import load_dataset
    name = a.train_dataset if train else a.test_dataset
    ds = load_dataset(name, length, split=task)
    idx = rng.permutation(len(ds))[:n]
    return [ds[int(i)] for i in idx]


TRUNC = {"train": [0, 0], "eval": [0, 0]}  # [số mẫu bị cắt, tổng số mẫu]


def encode(tok, ex, max_len, eos, kind="train"):
    """Cắt từ bên trái nếu quá dài: phần bị mất là đầu văn bản, có thể chứa sự kiện cần thiết. Tokenizer của Bước 4 chủ yếu
    tiếng Việt nên văn bản tiếng Anh nở ra nhiều token hơn; số mẫu bị cắt được đếm vào TRUNC và ghi trong output."""
    text = f"{ex['input']}\nQuestion: {ex['question']}\nAnswer:"
    prompt, ans = encode_pair(lambda s: tok.encode(s, add_special_tokens=False).ids, text, f" {ex['target']}")
    if (bos := tok.token_to_id("<s>")) is not None:
        prompt.insert(0, bos)
    if not ans or len(ans) + 1 >= max_len:
        raise ValueError("Đáp án BABILong rỗng hoặc không còn chỗ cho ngữ cảnh.")
    ans.append(eos)
    TRUNC[kind][1] += 1
    if len(prompt) > max_len - len(ans):
        TRUNC[kind][0] += 1
        prompt = prompt[-(max_len - len(ans)):]
    return np.array(prompt + ans, dtype=np.int64), len(prompt), len(ans)


AMP = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}
AMP_DTYPE = None   # đặt trong main() theo --amp


def answer_nll_and_em(model, seq, P, A):
    x = torch.from_numpy(seq)[None].to(DEVICE)
    with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=AMP_DTYPE is not None and DEVICE == "cuda"):
        logits = model(x[:, :-1])
    # chỉ log_softmax A vị trí của đáp án: với ngữ cảnh 17K và vocab 32K, log_softmax cả chuỗi tốn > 2 GB float32
    lp = F.log_softmax(logits[0, P - 1:P - 1 + A].float(), -1)
    tgt = x[0, P:P + A]
    nll = -lp.gather(-1, tgt[:, None]).mean()
    em = bool((lp[:-1].argmax(-1) == tgt[:-1]).all().item())  # không tính token <|eos|> cuối
    return nll, em


def finetune(a, model, tok, eos, rng):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    warm = max(1, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, s / a.steps)))))
    data, val = [], []
    for length in a.train_lengths:
        for task in a.tasks:
            enc = [encode(tok, ex, a.max_len, eos) for ex in load_split(a, length, task, True, rng)]
            data += enc[:len(enc) - a.n_val]
            val += enc[len(enc) - a.n_val:]       # tách từ bộ train: không trùng mẫu train, không đụng bộ test

    @torch.no_grad()
    def val_em():
        model.eval()
        em = float(np.mean([answer_nll_and_em(model, *v)[1] for v in val])) if val else 0.0
        model.train()
        return em

    scaler = torch.amp.GradScaler("cuda") if AMP_DTYPE == torch.float16 and DEVICE == "cuda" else None
    best = dict(em=-1.0, step=0, state=None)
    val_every = max(1, a.steps // a.n_val_checks)
    t0 = time.time()
    for step in range(a.steps):
        loss = 0.0
        for _ in range(a.accum):
            seq, P, A = data[int(rng.integers(0, len(data)))]
            nll, _ = answer_nll_and_em(model, seq, P, A)
            l = nll / a.accum
            (scaler.scale(l) if scaler else l).backward()
            loss += nll.item() / a.accum
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % max(1, a.steps // 10) == 0:
            print(f"  fine-tune bước {step}/{a.steps} loss_đáp_án={loss:.3f} | {(time.time() - t0) / 60:.1f} phút", flush=True)
        if (step + 1) % val_every == 0 or step == a.steps - 1:
            v = val_em()
            print(f"  [val] bước {step + 1}: em={v:.3f}", flush=True)
            if v > best["em"]:
                best = dict(em=v, step=step + 1,
                            state={k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()})
    model.load_state_dict(best["state"])          # checkpoint chọn theo val
    print(f"  chọn checkpoint bước {best['step']} (val em {best['em']:.3f}); báo cáo trên bộ test chính thức", flush=True)
    model.eval()
    return dict(selected_step=best["step"], val_em=best["em"], n_train=len(data), n_val=len(val))


@torch.no_grad()
def evaluate(a, model, tok, eos):
    res = {}
    for length in a.test_lengths:
        for task in a.tasks:
            rng = np.random.default_rng(31_000 + a.test_lengths.index(length) * 10 + a.tasks.index(task))
            ems = []
            try:
                for ex in load_split(a, length, task, False, rng):
                    seq, P, A = encode(tok, ex, a.eval_max_len, eos, "eval")
                    ems.append(int(answer_nll_and_em(model, seq, P, A)[1]))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                res[f"{task}@{length}"] = "OOM"
                print(f"    {task}@{length}: OOM", flush=True)
                continue
            res[f"{task}@{length}"] = ems
            print(f"    {task}@{length}: em={np.mean(ems):.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="thư mục dữ liệu Bước 4 (lấy tokenizer.json)")
    ap.add_argument("--ckpts", nargs="+", default=None)
    ap.add_argument("--tasks", nargs="+", default=["qa1", "qa2", "qa3", "qa4", "qa5"])
    ap.add_argument("--train_lengths", nargs="+", default=["0k", "2k", "4k"], help="bộ train không có 1k")
    ap.add_argument("--test_lengths", nargs="+", default=["0k", "1k", "2k", "4k", "8k", "16k"])
    ap.add_argument("--train_dataset", default="RMT-team/babilong-train-5k-samples")
    ap.add_argument("--test_dataset", default="RMT-team/babilong")
    ap.add_argument("--n_train", type=int, default=1000, help="số mẫu train mỗi (độ dài, tác vụ)")
    ap.add_argument("--n_val", type=int, default=50, help="số mẫu tách từ bộ train làm val, mỗi (độ dài, tác vụ)")
    ap.add_argument("--n_val_checks", type=int, default=5)
    ap.add_argument("--n_eval", type=int, default=100, help="bộ test chính thức có 100 mẫu mỗi (độ dài, tác vụ)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_len", type=int, default=4200, help="độ dài tối đa khi fine-tune")
    ap.add_argument("--eval_max_len", type=int, default=17000)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--amp", choices=list(AMP), default="none",
                    help="bf16 trên A100/H100; T4 không có bf16 phần cứng nên dùng fp16 (có GradScaler)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global AMP_DTYPE
    AMP_DTYPE = AMP[a.amp]
    if a.smoke:
        root = Path(default_out("b4_pretrain"))
        a.data = a.data or str(root / "data_smoke")
        a.ckpts = a.ckpts or [str(p) for p in sorted(root.glob("run_*_smoke/ckpt.pt"))][:2]
        a.synthetic, a.tasks, a.train_lengths, a.test_lengths = True, ["qa1"], ["0k", "1k"], ["0k", "1k"]
        a.n_train, a.n_eval, a.steps, a.accum, a.max_len, a.eval_max_len = 8, 3, 3, 2, 1200, 1200
        a.n_val = 2
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.data) / "tokenizer.json"))
    eos = tok.token_to_id("<|eos|>")
    if eos is None:                                # tokenizer Llama 2 (dữ liệu của paper)
        eos = tok.token_to_id("</s>")
    results = {}
    for path in a.ckpts:
        model, ck = load_model(path)
        name = ck["args"]["model"]
        print(f"== {name}")
        sel = finetune(a, model, tok, eos, np.random.default_rng(0))
        raw = evaluate(a, model, tok, eos)
        results[name] = {c: v if v == "OOM" else dict(em=float(np.mean(v)), ci=boot_ci(v), raw=v) for c, v in raw.items()}
        results[name]["selection"] = sel
        results[name]["truncated"] = {k: dict(n_truncated=n, n=t) for k, (n, t) in TRUNC.items()}
        print(f"  mẫu bị cắt bên trái: train {TRUNC['train'][0]}/{TRUNC['train'][1]}, "
              f"eval {TRUNC['eval'][0]}/{TRUNC['eval'][1]}", flush=True)
        for v in TRUNC.values():
            v[0] = v[1] = 0
        del model
    out = a.out or default_out("b6_babilong") / ("babilong_smoke.json" if a.smoke else "babilong.json")
    dump_json(dict(paper_ref="Hình 9b (bản PDF NeurIPS)", config=vars(a), results=results), out)


if __name__ == "__main__":
    main()
