"""Chạy thử mọi bước của lộ trình với cấu hình rất nhỏ trên CPU, để kiểm tra code chạy được từ đầu đến cuối.

Kết quả smoke KHÔNG có ý nghĩa khoa học (vài bước train). Thứ tự quan trọng: Bước 5 và 6 dùng checkpoint của Bước 4.

Chạy: python -m roadmap.smoke_all            (khoảng 5–10 phút trên CPU)
"""
from __future__ import annotations

import subprocess
import sys
import time

STEPS = [
    ("test phần dùng chung", [sys.executable, "-m", "pytest", "roadmap/tests", "-q", "-W", "ignore"]),
    ("B1 throughput", ["-m", "roadmap.b1_throughput.throughput_bench", "--smoke"]),
    ("B2 dung lượng theo độ sâu", ["-m", "roadmap.b2_capacity_depth.capacity_depth", "--smoke"]),
    ("B3 ablation", ["-m", "roadmap.b3_ablation.ablation", "--smoke"]),
    ("B3b MAD", ["-m", "roadmap.b3b_mad.run_mad", "--smoke"]),
    ("B4a chuẩn bị dữ liệu", ["-m", "roadmap.b4_pretrain.prepare_data", "--smoke"]),
    ("B4b pretrain mal", ["-m", "roadmap.b4_pretrain.pretrain", "--smoke", "--model", "mal"]),
    ("B4b pretrain mac", ["-m", "roadmap.b4_pretrain.pretrain", "--smoke", "--model", "mac"]),
    ("B4b pretrain ttt_mal", ["-m", "roadmap.b4_pretrain.pretrain", "--smoke", "--model", "ttt_mal"]),
    ("B4c perplexity theo độ dài", ["-m", "roadmap.b4_pretrain.eval_ppl_length", "--smoke"]),
    ("B5 S-NIAH zero-shot", ["-m", "roadmap.b5_sniah_zeroshot.sniah_vi", "--smoke", "--ref", "ttt_mal"]),
    ("B6 BABILong (dữ liệu giả)", ["-m", "roadmap.b6_babilong.babilong", "--smoke"]),
    ("B7 Qwen + adapter, RULER", ["-m", "roadmap.b7_qwen_ruler.qwen_ruler", "--smoke"]),
]


def main():
    results = []
    for name, cmd in STEPS:
        if cmd[0] != sys.executable:
            cmd = [sys.executable, "-X", "utf8", "-W", "ignore"] + cmd
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = p.returncode == 0
        results.append((name, ok, time.time() - t0))
        print(f"{'OK ' if ok else 'LỖI'} {name:30s} {time.time() - t0:6.1f}s", flush=True)
        if not ok:
            print((p.stdout + p.stderr)[-3000:])
    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} bước chạy được")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
