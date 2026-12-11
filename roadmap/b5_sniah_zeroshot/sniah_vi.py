"""Bước 5: S-NIAH zero-shot trên các mô hình đã pretrain ở Bước 4. Đối chiếu Bảng 2 (mục 4.3) của paper (bản PDF).

Giống paper: mô hình KHÔNG được train trên NIAH; chỉ đánh giá. Dữ liệu sinh theo cách của RULER, viết bằng tiếng Việt:
  pk  haystack là một câu lặp lại; kim "Mã bí mật là 48291." (passkey)
  n   haystack là văn bản Wikipedia (val.bin của Bước 4); kim "Con số đặc biệt dành cho <khoá> là 4829137."
  w   cùng haystack; kim "Từ khoá đặc biệt dành cho <khoá> là <từ>."
Câu hỏi đặt cuối chuỗi, dạng "Câu hỏi: … là gì?\nTrả lời: … là", mô hình phải nối tiếp bằng đáp án.

Hai cách chấm:
  em    exact match: mọi token đáp án đều là argmax khi cho trước tiền tố đúng (tương đương sinh tham lam rồi so khớp, như RULER)
  rank  xếp hạng --n_cands ứng viên (đáp án đúng + các giá trị ngẫu nhiên cùng dạng) theo tổng log-likelihood (rank) và theo
        log-likelihood trung bình mỗi token (rank_mean, không phạt ứng viên nhiều token, cùng cách với Bước 7); dự phòng khi mô
        hình nhỏ chưa biết trả lời theo dạng hỏi–đáp (exact match có thể bằng 0 ở mọi mô hình). Mức đoán mò là 1/n_cands.
Kim luôn nằm trước --min_gap token cuối (mặc định 1024, lớn hơn cửa sổ SWA 512), nên attention cục bộ không nhìn thấy kim.
Mọi mô hình dùng cùng các mẫu (seed cố định), nên so được theo cặp với --ref.

Chạy:
  python -m roadmap.b5_sniah_zeroshot.sniah_vi --data data/wiki_vi --ckpts out/run_mal/ckpt.pt out/run_ttt_mal/ckpt.pt --ref ttt_mal
  python -m roadmap.b5_sniah_zeroshot.sniah_vi --smoke
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from roadmap.b4_pretrain.eval_ppl_length import load_model
from roadmap.common.env import DEVICE, default_out, dump_json
from roadmap.common.stats import boot_ci, paired_diff
from roadmap.common.titans_patch import CALLS

KEYS = ["dòng sông", "ngọn núi", "chiếc thuyền", "khu vườn", "thành phố", "cánh đồng", "ngôi chùa", "con đường",
        "hòn đảo", "cây cầu", "bến cảng", "khu rừng", "ngôi làng", "dãy phố", "quả đồi", "hồ nước"]
WORDS = ["hoa sen", "trống đồng", "áo dài", "nón lá", "bánh chưng", "đèn lồng", "lụa tơ tằm", "gốm sứ", "tre ngà",
         "cà phê", "trà xanh", "hạt điều", "mắm tôm", "phở bò", "chả giò", "xôi gấc", "bánh xèo", "chè đậu", "gạo nếp",
         "muối biển", "sơn mài", "tranh đông hồ", "đàn bầu", "sáo trúc", "chiếu cói", "mây tre", "đá cẩm thạch",
         "ngọc trai", "san hô", "quế hồi"]
PK_HAY = "Cỏ xanh. Trời xanh. Mặt trời vàng. Ở đây. Ở kia. Đi tới rồi lại đi về. "


def make_value(task, rng):
    if task == "pk":
        return str(rng.integers(10_000, 100_000))
    if task == "n":
        return str(rng.integers(1_000_000, 10_000_000))
    return WORDS[int(rng.integers(0, len(WORDS)))]


def texts(task, key, value):
    if task == "pk":
        return f" Mã bí mật là {value}. ", "\nCâu hỏi: Mã bí mật là gì?\nTrả lời: Mã bí mật là", f" {value}"
    noun = "Con số đặc biệt" if task == "n" else "Từ khoá đặc biệt"
    return (f" {noun} dành cho {key} là {value}. ", f"\nCâu hỏi: {noun} dành cho {key} là gì?\nTrả lời: {noun} dành cho {key} là",
            f" {value}")


class Builder:
    def __init__(self, data_dir: Path, min_gap: int):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
        self.val = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
        self.pk = np.array(self.tok.encode(PK_HAY).ids, dtype=np.int64)
        self.min_gap = min_gap

    def enc(self, s):
        return np.array(self.tok.encode(s).ids, dtype=np.int64)

    def sample(self, task, L, rng, n_cands):
        key = KEYS[int(rng.integers(0, len(KEYS)))]
        value = make_value(task, rng)
        needle, query, answer = texts(task, key, value)
        nd, q, ans = self.enc(needle), self.enc(query), self.enc(answer)
        H = L - len(q) - len(ans)
        if task == "pk":
            hay = np.resize(self.pk, H)
        else:
            s = int(rng.integers(0, len(self.val) - H))
            hay = self.val[s:s + H].astype(np.int64)
        limit = H - len(nd) - self.min_gap
        assert limit > 0, f"L={L} quá ngắn so với min_gap={self.min_gap}"
        pos = int(rng.integers(0, limit))
        prefix = np.concatenate([hay[:pos], nd, hay[pos:H - len(nd)], q])
        cands = {value}
        while len(cands) < n_cands:
            cands.add(make_value(task, rng))
        others = sorted(cands - {value})
        cand_ids = [ans] + [self.enc(texts(task, key, c)[2]) for c in others]
        return prefix, cand_ids, pos / max(1, limit)


@torch.no_grad()
def score(model, prefix, cand_ids):
    """Trả về (em của đáp án đúng, rank theo tổng logP, rank theo logP trung bình mỗi token).

    Chấm từng ứng viên một (mỗi lần một chuỗi dài L), không gom n_cands chuỗi vào một batch: ở 16K, batch (10, 16K) dễ OOM
    trên T4. em giữ nguyên cách chấm theo paper/RULER. rank_mean không phạt ứng viên nhiều token hơn (tác vụ w).
    """
    P = len(prefix)
    sums, means, em = [], [], None
    for i, c in enumerate(cand_ids):
        x = torch.from_numpy(np.concatenate([prefix, c]))[None].to(DEVICE)
        lp = F.log_softmax(model(x[:, :-1]).float(), -1)[0, P - 1:P - 1 + len(c)]
        tgt = x[0, P:P + len(c)]
        ll = lp.gather(-1, tgt[:, None])
        sums.append(ll.sum().item())
        means.append(ll.mean().item())
        if i == 0:
            em = bool((lp.argmax(-1) == tgt).all().item())
    return em, int(np.argmax(sums) == 0), int(np.argmax(means) == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--ckpts", nargs="+", default=None)
    ap.add_argument("--tasks", nargs="+", default=["pk", "n", "w"])
    ap.add_argument("--lens", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    ap.add_argument("--n_eval", type=int, default=100)
    ap.add_argument("--n_cands", type=int, default=10)
    ap.add_argument("--min_gap", type=int, default=1024)
    ap.add_argument("--ref", default=None, help="mô hình để so theo cặp (ví dụ ttt_mal)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        root = Path(default_out("b4_pretrain"))
        a.data = a.data or str(root / "data_smoke")
        a.ckpts = a.ckpts or [str(p) for p in sorted(root.glob("run_*_smoke/ckpt.pt"))]
        a.lens, a.n_eval, a.n_cands, a.min_gap = [256, 512], 3, 4, 64
    b = Builder(Path(a.data), a.min_gap)
    res = {}
    for path in a.ckpts:
        model, ck = load_model(path)
        name = ck["args"]["model"]
        res[name] = {}
        for task in a.tasks:
            for L in a.lens:
                rng = np.random.default_rng(7_000 + 100 * a.tasks.index(task) + L)  # cùng mẫu cho mọi mô hình
                em, rk, rkm, dep = [], [], [], []
                try:
                    for _ in range(a.n_eval):
                        prefix, cands, d = b.sample(task, L, rng, a.n_cands)
                        e, r, rm = score(model, prefix, cands)
                        em.append(int(e))
                        rk.append(r)
                        rkm.append(rm)
                        dep.append(d)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    res[name][f"{task}@{L}"] = "OOM"
                    print(f"{name:12s} {task}@{L:6d}  OOM", flush=True)
                    continue
                res[name][f"{task}@{L}"] = dict(em=em, rank=rk, rank_mean=rkm, depth=dep)
                print(f"{name:12s} {task}@{L:6d}  em={np.mean(em):.3f}  rank={np.mean(rk):.3f}  rank_mean={np.mean(rkm):.3f} "
                      f"(đoán mò {1 / a.n_cands:.2f})", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {}
    for name, cells in res.items():
        summary[name] = {c: v if v == "OOM" else dict(
            em=float(np.mean(v["em"])), em_ci=boot_ci(v["em"]), rank=float(np.mean(v["rank"])), rank_ci=boot_ci(v["rank"]),
            rank_mean=float(np.mean(v["rank_mean"])), rank_mean_ci=boot_ci(v["rank_mean"])) for c, v in cells.items()}
        if a.ref and a.ref in res and name != a.ref:
            for c in cells:
                if cells[c] == "OOM" or res[a.ref].get(c) in (None, "OOM"):
                    continue
                for m in ("em", "rank", "rank_mean"):
                    summary[name][c][f"vs_ref_{m}"] = paired_diff(cells[c][m], res[a.ref][c][m])
    out = a.out or default_out("b5_sniah_zeroshot") / ("sniah_vi_smoke.json" if a.smoke else "sniah_vi.json")
    dump_json(dict(paper_ref="Bảng 2 (bản PDF NeurIPS)", config=vars(a), clip_calls=dict(CALLS), summary=summary, raw=res), out)


if __name__ == "__main__":
    main()
