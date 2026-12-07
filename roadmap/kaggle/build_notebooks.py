"""Tạo notebook Kaggle cho các bước của lộ trình. Hiện có: Bước 7 (Qwen + adapter trên S-NIAH kiểu RULER).

Notebook tự chứa: mỗi file code cần dùng được ghi ra bằng một ô `%%writefile` (giữ nguyên cấu trúc thư mục của repo), rồi
chạy `python -m roadmap...` trong thư mục đó. Nhờ vậy notebook chạy đúng phiên bản code lúc build, không cần clone repo
hay tạo Kaggle Dataset. Sau khi sửa code, chạy lại script này rồi tải notebook mới lên.

Chạy: python roadmap/kaggle/build_notebooks.py
Kết quả: roadmap/kaggle/b7_qwen_ruler.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

B7_FILES = [
    "roadmap/__init__.py",
    "roadmap/common/__init__.py",
    "roadmap/common/env.py",
    "roadmap/common/titans_patch.py",
    "roadmap/common/stats.py",
    "roadmap/b7_qwen_ruler/__init__.py",
    "roadmap/b7_qwen_ruler/ruler_en.py",
    "roadmap/b7_qwen_ruler/qwen_ruler.py",
    "web/reference/ttt_core.py",
    "web/reference/memlm.py",
    "web/reference/memlm_v3.py",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile_cells(files, base="/kaggle/working/code"):
    dirs = sorted({str(Path(base, rel).parent).replace("\\", "/") for rel in files})
    cells = [code("import os\nfor d in " + json.dumps(dirs, indent=1) + ":\n    os.makedirs(d, exist_ok=True)")]
    for rel in files:
        body = (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
        if not body.strip():  # %%writefile báo lỗi khi thân ô rỗng
            body = "# (file rỗng)\n"
        cells.append(code(f"%%writefile {base}/{rel}\n{body}"))
    return cells


B7_INTRO = """
# Bước 7: Qwen2.5-0.5B + adapter bộ nhớ trên S-NIAH kiểu RULER

Đối chiếu **Bảng 2** (và Bảng 3) của paper Titans, bản PDF NeurIPS. Kế hoạch đầy đủ: `roadmap/road_map.md` trong repo.

- Backbone Qwen2.5-0.5B **đóng băng**. Chỉ train adapter bộ nhớ gắn ở lớp giữa: Titans (`NeuralMemory` của titans-pytorch 0.6.0, **cắt norm cứng** thay softclamp lỗi) hoặc TTT-Linear.
- Dữ liệu tiếng Anh theo mẫu câu RULER: s1 (haystack câu nhiễu, số), s2 (WikiText-103, số), s3 (WikiText-103, UUID). Train tới 2K token, test 1K–8K.
- So bốn mode trên cùng mẫu test:
  - `window`: Qwen chỉ thấy câu hỏi (cận dưới);
  - `full`: Qwen đọc toàn bộ ngữ cảnh (cận trên);
  - `titans_s0`, `ttt_linear_s0`: ngữ cảnh được ghi vào bộ nhớ theo segment 256 token, Qwen chỉ thấy câu hỏi.

**Cài đặt notebook:** Accelerator **GPU T4** (một GPU là đủ), **Internet bật** (tải Qwen và WikiText-103).

**Thời gian ước tính:**
- Train: Bước B train adapter TTT 1.500 bước hết 42 phút trên T4; Titans chậm hơn. Mỗi adapter bị chặn ở 150 phút.
- Đánh giá: 600 mẫu × 4 mode, khoảng 2–3 giờ.
- Tổng khoảng 5–8 giờ, trong giới hạn 12 giờ của một phiên Kaggle.

Đặt `QUICK = True` để chạy thử khoảng 20 phút trước, kiểm tra tốc độ và bộ nhớ GPU ở 4K.

Code bên dưới được ghi ra từ repo bằng `roadmap/kaggle/build_notebooks.py`. Đừng sửa trong notebook: sửa trong repo rồi build lại.
"""

B7_INSTALL = """
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "titans-pytorch==0.6.0"])
for mod in ("transformers", "datasets"):
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", mod])
import torch, transformers, titans_pytorch
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "KHÔNG CÓ GPU")
"""

B7_CONFIG = """
QUICK = False                     # True: chạy thử nhanh (vài chục bước, ít mẫu) để kiểm tra thời gian và bộ nhớ GPU

KINDS = ["titans", "ttt_linear"]  # loại adapter cần train
SEEDS = [0]
STEPS = 1500                      # bước tối ưu mỗi adapter (mỗi bước = batch 2 × accum 2 mẫu)
MAX_TRAIN_MIN = 150               # ngân sách thời gian train mỗi adapter (phút)
TRAIN_MAX_LEN = 2048              # độ dài ngữ cảnh lớn nhất khi train
LENS = [1024, 2048, 4096, 8192]   # độ dài test; thêm 16384 nếu còn thời gian
N_EVAL = 50                       # số mẫu test mỗi (tác vụ, độ dài)
EXTRA = []                        # tham số khác cho qwen_ruler.py, ví dụ ["--decay_cap", "0.005"]

if QUICK:
    STEPS, MAX_TRAIN_MIN, LENS, N_EVAL = 40, 8, [1024, 4096], 4
    EXTRA = EXTRA + ["--val_every", "20", "--n_val", "2"]

args = ["--kinds", *KINDS, "--seeds", *map(str, SEEDS), "--steps", str(STEPS), "--max_train_min", str(MAX_TRAIN_MIN),
        "--train_max_len", str(TRAIN_MAX_LEN), "--lens", *map(str, LENS), "--n_eval", str(N_EVAL), *EXTRA]
print(" ".join(args))
"""

B7_RUN = """
import os, subprocess, sys, time
t0 = time.time()
p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", "-m", "roadmap.b7_qwen_ruler.qwen_ruler", *args],
                     cwd="/kaggle/working/code", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                     env={**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"})
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print(f"\\nmã thoát {p.returncode} | {(time.time() - t0) / 60:.1f} phút")
assert p.returncode == 0, "qwen_ruler.py lỗi, xem log phía trên"
"""

B7_SUMMARY = """
import json
import numpy as np
import matplotlib.pyplot as plt

R = json.load(open("/kaggle/working/qwen_ruler.json", encoding="utf-8"))
print("cắt norm của Titans:", R["titans_clip_calls"], "| backbone không đổi:", R["backbone_unchanged"])
for name, info in R["train"].items():
    print(f"{name}: chọn bước {info['selected_step']}, validation {info['val']}")

modes = list(R["summary"])
lens = R["config"]["lens"]
tasks = R["config"]["tasks"] + ["all"]
for metric in ("em", "top1"):
    print(f"\\n== {metric} (CI 95% của ô 'all' trong ngoặc)")
    print(f"{'mode':15s}{'tác vụ':7s}" + "".join(f"{L:>18d}" for L in lens))
    for m in modes:
        for t in tasks:
            cells = [R["summary"][m][f"{t}@{L}"] for L in lens]
            row = "".join((f"{c[metric]:8.2f} [{c[metric + '_ci'][0]:.2f},{c[metric + '_ci'][1]:.2f}]" if t == "all"
                           else f"{c[metric]:18.2f}") for c in cells)
            print(f"{m:15s}{t:7s}{row}")

print("\\n== so theo cặp (chênh lệch, CI 95%, kết luận)")
for k, v in R["comparisons"].items():
    if k.endswith("@all") or "@" not in k:
        print(f"{k:45s} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] {v['verdict']}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ("em", "top1")):
    for m in modes:
        ys = [R["summary"][m][f"all@{L}"][metric] for L in lens]
        ax.plot(range(len(lens)), ys, marker="o", label=m)
    ax.set_xticks(range(len(lens)), [f"{L // 1024}K" for L in lens])
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"S-NIAH kiểu RULER, {metric} (gộp s1–s3)")
    ax.set_xlabel("độ dài ngữ cảnh")
    ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout()
plt.savefig("/kaggle/working/qwen_ruler.png", dpi=130)
plt.show()
"""

B7_END = """
## Kết quả trong `/kaggle/working`

- `qwen_ruler.json`: cấu hình, log train, bảng tổng hợp, so sánh theo cặp, toàn bộ từng mẫu test (`trials`).
- `qwen_ruler.png`: em và top-1 theo độ dài.
- `<kind>_s<seed>_ruler.pt`: checkpoint adapter, nạp được bằng `memlm_v3.load_any` (web) hoặc `--skip_train --adapter_ckpts`.

Khi báo cáo: adapter được **train** trên NIAH, còn paper chạy zero-shot, nên đây là phép thử khả năng mang kim qua nhiều segment của bộ nhớ, không phải tái hiện đúng giao thức Bảng 2.
"""


def build_b7():
    cells = [md(B7_INTRO), md("## 1. Cài thư viện"), code(B7_INSTALL),
             md("## 2. Ghi code từ repo ra `/kaggle/working/code`")]
    cells += writefile_cells(B7_FILES)
    cells += [md("## 3. Cấu hình"), code(B7_CONFIG),
              md("## 4. Train adapter và đánh giá\n\nLog in ra theo thời gian thực. Kết quả ghi vào `/kaggle/working`."),
              code(B7_RUN), md("## 5. Tổng hợp"), code(B7_SUMMARY), md(B7_END)]
    for i, c in enumerate(cells):
        c["id"] = f"c{i:02d}"
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "b7_qwen_ruler.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("đã tạo", out.relative_to(ROOT), f"({len(cells)} ô)")


if __name__ == "__main__":
    build_b7()
