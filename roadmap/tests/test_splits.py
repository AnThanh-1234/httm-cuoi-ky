"""Chia train / val / test: ổn định, không trùng, đúng tỉ lệ xấp xỉ."""
from roadmap.tn1_pretrain.prepare_data import which_split


def test_split_stable_disjoint_and_sized():
    docs = [f"tài liệu số {i} " * 5 for i in range(20_000)]
    sp = [which_split(d, 0.05, 0.05) for d in docs]
    assert sp == [which_split(d, 0.05, 0.05) for d in docs]           # ổn định giữa các lần chạy
    assert set(sp) == {"train", "val", "test"}                          # mỗi tài liệu thuộc đúng một tập
    frac = {k: sp.count(k) / len(sp) for k in ("val", "test")}
    assert all(0.04 < v < 0.06 for v in frac.values()), frac
    # tăng test_frac không làm tài liệu val đổi tập (val luôn là dải hash đầu tiên)
    assert all(which_split(d, 0.05, 0.10) == "val" for d, s in zip(docs, sp) if s == "val")
