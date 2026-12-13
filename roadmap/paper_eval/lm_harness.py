"""Bảng 1 (cột Wiki. ppl … BoolQ): chấm checkpoint của dự án bằng lm-evaluation-harness, đúng bộ tác vụ paper dùng (mục E.2,
theo Gated DeltaNet / Mamba2): wikitext, lambada_openai, piqa, hellaswag, winogrande, arc_easy, arc_challenge, social_iqa, boolq.

Chỉ số lấy giống các paper đó: Wiki. ppl = word_perplexity; LMB. ppl/acc; Hella., ARC-c dùng acc_norm; còn lại acc. Zero-shot.

Chạy:
  python -m roadmap.paper_eval.lm_harness --ckpt out/run_mal/ckpt.pt --tokenizer data/fineweb/tokenizer.json --out r.json
  python -m roadmap.paper_eval.lm_harness --smoke
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from roadmap.common.env import DEVICE, dump_json
from roadmap.common.tokenization import encode_pair

TASKS = ["wikitext", "lambada_openai", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "social_iqa", "boolq"]
# (tác vụ, chỉ số trong kết quả lm-eval, tên cột Bảng 1)
COLUMNS = [("wikitext", "word_perplexity,none", "Wiki. ppl"), ("lambada_openai", "perplexity,none", "LMB. ppl"),
           ("lambada_openai", "acc,none", "LMB. acc"), ("piqa", "acc,none", "PIQA"),
           ("hellaswag", "acc_norm,none", "Hella."), ("winogrande", "acc,none", "Wino."),
           ("arc_easy", "acc,none", "ARC-e"), ("arc_challenge", "acc_norm,none", "ARC-c"),
           ("social_iqa", "acc,none", "SIQA"), ("boolq", "acc,none", "BoolQ")]


def make_lm_class():
    from lm_eval.api.model import LM
    from lm_eval.utils import get_rolling_token_windows, make_disjoint_window

    class ProjectLM(LM):
        """Bọc mô hình ids → logits của roadmap cho lm-eval. Token hoá bằng tokenizer Llama 2 của dữ liệu pretrain."""

        def __init__(self, model, tok, max_len=4096, batch_tokens=65536, bos=1, eos=2, amp=torch.bfloat16):
            super().__init__()
            self.model, self.tok, self.max_len, self.batch_tokens = model, tok, max_len, batch_tokens
            self.bos, self.eos, self.amp = bos, eos, amp

        def enc(self, s):
            return self.tok.encode(s, add_special_tokens=False).ids

        @torch.no_grad()
        def _score(self, seqs):
            """seqs: list (ids, n_cont). Trả về list (tổng logprob phần cuối, greedy có khớp)."""
            order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))
            res = [None] * len(seqs)
            i = 0
            while i < len(order):
                L = len(seqs[order[i]][0])
                bs = max(1, self.batch_tokens // max(L, 1))
                idx = order[i:i + bs]
                i += bs
                x = torch.full((len(idx), L), self.eos, dtype=torch.long)
                for r, j in enumerate(idx):
                    ids = seqs[j][0]
                    x[r, :len(ids)] = torch.tensor(ids)
                x = x.to(DEVICE)
                if L < 2:                          # không có token nào để chấm (chuỗi chỉ có <s>)
                    for j in idx:
                        res[j] = (0.0, True)
                    continue
                with torch.autocast("cuda", dtype=self.amp, enabled=DEVICE == "cuda" and self.amp is not None):
                    logits = self.model(x[:, :-1])
                for r, j in enumerate(idx):
                    ids, nc = seqs[j]
                    n = len(ids)
                    nc = min(nc, n - 1)            # sau khi cắt trái, phần đáp án không thể dài hơn n - 1
                    if nc <= 0:
                        res[j] = (0.0, True)
                        continue
                    tgt = x[r, n - nc:n]
                    # chỉ log_softmax đúng các vị trí cần chấm: tránh tensor float32 (B, L, 32000) hàng GB
                    lp = F.log_softmax(logits[r, n - nc - 1:n - 1].float(), -1)
                    res[j] = (float(lp.gather(-1, tgt[:, None]).sum()), bool((lp.argmax(-1) == tgt).all()))
                del logits
            return res

        def loglikelihood(self, requests, disable_tqdm=False):
            seqs = []
            for req in requests:
                ctx, cont = req.args
                c_ids, cont_ids = encode_pair(self.enc, ctx, cont)
                ids = ([self.bos] + c_ids + cont_ids)[-(self.max_len + 1):]
                seqs.append((ids, len(cont_ids)))
            return self._score(seqs)

        def loglikelihood_rolling(self, requests, disable_tqdm=False):
            out = []
            for req in requests:
                ids = self.enc(req.args[0])
                wins = [make_disjoint_window(w) for w in
                        get_rolling_token_windows(token_list=ids, prefix_token=self.bos, max_seq_len=self.max_len,
                                                  context_len=1)]
                sc = self._score([(c + t, len(t)) for c, t in wins])
                out.append(sum(s for s, _ in sc))
            return out

        def generate_until(self, requests, disable_tqdm=False):
            raise NotImplementedError("Bảng 1 không có tác vụ sinh văn bản")

    return ProjectLM


def table1_row(results):
    row = {}
    for task, key, col in COLUMNS:
        v = results.get(task, {}).get(key)
        if v is not None:
            row[col] = v if "ppl" in col else 100 * v
    accs = [row[c] for _, _, c in COLUMNS if "ppl" not in c and c in row]
    if accs:
        row["Avg."] = sum(accs) / len(accs)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json của dữ liệu pretrain")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--limit", type=float, default=None, help="số mẫu mỗi tác vụ (chạy thử)")
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--batch_tokens", type=int, default=65536)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import lm_eval
    from tokenizers import Tokenizer
    from roadmap.tn1_pretrain.eval_ppl_length import load_model

    if a.smoke:
        from roadmap.tn1_pretrain.prepare_data import load_hf_tokenizer
        from roadmap.common.models import LMCfg, MemCfg, build_model
        tok, _ = load_hf_tokenizer("llama2")
        model = build_model(LMCfg(vocab=tok.get_vocab_size(), arch="mal", d_model=32, n_layers=1, n_heads=2, window=16,
                                  mem=MemCfg(heads=2, impl="fast", conv=True))).to(DEVICE).eval()
        a.tasks, a.limit, a.max_len, name = ["wikitext", "piqa", "arc_easy"], 4, 256, "smoke"
    else:
        model, ck = load_model(a.ckpt)
        tok = Tokenizer.from_file(a.tokenizer)
        name = ck["args"]["model"]
    lm = make_lm_class()(model, tok, max_len=a.max_len, batch_tokens=a.batch_tokens,
                         bos=tok.token_to_id("<s>") or 1, eos=tok.token_to_id("</s>") or 2)
    t0 = time.time()
    r = lm_eval.simple_evaluate(model=lm, tasks=a.tasks, num_fewshot=0, limit=a.limit, bootstrap_iters=1000,
                                log_samples=False)
    res = {t: {k: v for k, v in d.items() if isinstance(v, (int, float))} for t, d in r["results"].items()}
    row = table1_row(res)
    print(json.dumps(dict(model=name, **row), ensure_ascii=False, indent=1))
    out = Path(a.out) if a.out else Path(f"lm_harness_{name}.json")
    dump_json(dict(paper_ref="Bảng 1 (bản PDF NeurIPS), zero-shot lm-eval", model=name, ckpt=a.ckpt, limit=a.limit,
                   minutes=(time.time() - t0) / 60, table1=row, results=res), out)


if __name__ == "__main__":
    main()
