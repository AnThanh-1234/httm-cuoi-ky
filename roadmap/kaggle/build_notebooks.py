"""Tạo notebook Kaggle cho các bước của lộ trình (Bước 1, 2 v2, 3 v2/v3, 3b v2, 4 lr 3e-4, 4c/5, 7 và bản đo thử).

Notebook tự chứa: mỗi file code cần dùng được ghi ra bằng một ô `%%writefile` (giữ nguyên cấu trúc thư mục của repo), rồi
chạy `python -m roadmap...` trong thư mục đó. Nhờ vậy notebook chạy đúng phiên bản code lúc build, không cần clone repo
hay tạo Kaggle Dataset. Sau khi sửa code, chạy lại script này rồi tải notebook mới lên.

Chạy: python roadmap/kaggle/build_notebooks.py
Kết quả: roadmap/kaggle/*.ipynb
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


COMMON_FILES = [
    "roadmap/__init__.py",
    "roadmap/common/__init__.py",
    "roadmap/common/env.py",
    "roadmap/common/titans_patch.py",
    "roadmap/common/stats.py",
    "roadmap/common/layers.py",
    "roadmap/common/fast_memory.py",
    "roadmap/common/memory.py",
    "roadmap/common/models.py",
    "roadmap/common/train_utils.py",
    "web/reference/ttt_core.py",
]

GENERIC_INSTALL = """
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "titans-pytorch==0.6.0"])
import torch, titans_pytorch
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "KHÔNG CÓ GPU")
"""

GENERIC_RUNNER = """
import os, subprocess, sys, time

def run(*args, check=True):
    \"\"\"Chạy `python -m <module> <args>` trong /kaggle/working/code, in log theo thời gian thực, dừng notebook nếu lỗi
    (check=False: chỉ báo lỗi rồi chạy tiếp các ô sau).\"\"\"
    t0 = time.time()
    print(">>>", " ".join(args), flush=True)
    p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", "-m", *args], cwd="/kaggle/working/code",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print(f"mã thoát {p.returncode} | {(time.time() - t0) / 60:.1f} phút\\n", flush=True)
    assert p.returncode == 0 or not check, "lỗi, xem log phía trên"
    return p.returncode
"""

GENERIC_CHECK = """
import glob, json, os
for f in sorted(glob.glob("/kaggle/working/**/*.json", recursive=True)):
    if "/code/" in f or not os.path.isfile(f):
        continue
    R = json.load(open(f, encoding="utf-8"))
    if not isinstance(R, dict) or not ({"clip_calls", "titans_clip_calls"} & set(R)):
        continue
    cc = R.get("clip_calls") or R.get("titans_clip_calls")
    print(f, "| clip_calls:", cc, "| hợp lệ:" , bool(cc) and cc.get("soft", 0) == 0 and cc.get("hard", 0) > 0)
"""


def build_generic(name, intro, files, runs, pre=None):
    """runs: danh sách (tiêu đề, [module, *args]). Bản --smoke nên đứng đầu để bắt lỗi trước khi tốn giờ GPU.
    pre: (tiêu đề, code) chạy trước các lệnh, ví dụ tìm thư mục dataset Kaggle."""
    cells = [md(intro), md("## 1. Cài thư viện"), code(GENERIC_INSTALL),
             md("## 2. Ghi code từ repo ra `/kaggle/working/code`")]
    cells += writefile_cells(COMMON_FILES + files)
    cells += [md("## 3. Chạy"), code(GENERIC_RUNNER)]
    if pre:
        cells += [md(f"### {pre[0]}"), code(pre[1])]
    for title, argv, *opt in runs:
        if isinstance(argv, str):  # ô code viết sẵn
            cells += [md(f"### {title}"), code(argv)]
            continue
        soft = ", check=False" if opt and opt[0] == "soft" else ""
        cells += [md(f"### {title}"),
                  code("run(" + ", ".join(json.dumps(x, ensure_ascii=False) for x in argv) + soft + ")")]
    cells += [md("## 4. Kiểm tra bản vá cắt norm cứng trong mọi file kết quả"), code(GENERIC_CHECK)]
    for i, c in enumerate(cells):
        c["id"] = f"c{i:02d}"
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / f"{name}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("đã tạo", out.relative_to(ROOT), f"({len(cells)} ô)")


B1_INTRO = """
# Bước 1: throughput khi train (Hình 10, Hình 8 của paper Titans, bản PDF NeurIPS)

Đo token/giây và bộ nhớ GPU đỉnh khi train (forward + backward + AdamW), số token mỗi batch cố định ở mọi độ dài 1K–16K.
- Hình 10: transformer, swa, lmm, mal, mag, mac, ttt_lmm, ttt_mal, tttmlp_lmm.
- Hình 8: chỉ bộ nhớ (lmm) với độ sâu 1–4.

Chỉ so **xu hướng** với paper: paper dùng kernel tối ưu, còn ở đây là PyTorch thuần. Hai cấu hình: d_model 128 (2 lớp) và
d_model 384 (6 lớp, gần cỡ mô hình của Bước 4). Lần nào hết bộ nhớ GPU thì ghi "OOM", không dừng.

**Cài đặt notebook:** GPU T4, bật Internet (cài titans-pytorch). Ước tính khoảng 1 giờ.
"""

def build_b1():
    build_generic("b1_throughput", B1_INTRO, ["roadmap/b1_throughput/throughput_bench.py"], [
        ("Chạy thử cấu hình nhỏ (bắt lỗi trước)", ["roadmap.b1_throughput.throughput_bench", "--smoke"]),
        ("d_model 128, 2 lớp", ["roadmap.b1_throughput.throughput_bench"]),
        ("d_model 384, 6 lớp", ["roadmap.b1_throughput.throughput_bench", "--d_model", "384", "--n_layers", "6",
                                "--heads", "6"]),
    ])


PROBE_INTRO = """
# Đo thử trước Bước 3 và Bước 4

Bước 1 cho thấy bộ nhớ Titans (titans-pytorch) hết bộ nhớ GPU ở cấu hình d384, 6 lớp trên T4. Notebook này trả lời hai câu:

1. **Bước 4:** với d384, 6 lớp, window 512, chuỗi 2048 token, mỗi micro-step chứa được bao nhiêu token cho `mal`, `lmm`,
   `mac`? Nếu không chứa nổi 1 chuỗi thì cấu hình nhỏ hơn nào chạy được (`mem_batch` 64, d_model 256)? Đo cả token/giây để
   tính số token train được trong một phiên 12 giờ.
2. **Bước 3:** mỗi biến thể ablation (d128) train được bao nhiêu bước mỗi phút, khi `MicroStepper` phải chia batch vì OOM?

Mọi lần OOM được ghi lại, không làm dừng notebook. **Cài đặt:** GPU T4, bật Internet. Ước tính khoảng 1 giờ.
"""


def build_probe():
    b4 = ["--d_model", "384", "--n_layers", "6", "--heads", "6", "--window", "512", "--lens", "2048",
          "--warmup", "2", "--iters", "5"]
    models = ["--models", "mal", "lmm", "mac", "ttt_mal", "swa"]
    build_generic("probe_b3_b4", PROBE_INTRO, ["roadmap/b1_throughput/throughput_bench.py", "roadmap/common/sniah_synth.py",
                                               "roadmap/b3_ablation/ablation.py"], [
        ("Chạy thử cấu hình nhỏ (bắt lỗi trước)", ["roadmap.b1_throughput.throughput_bench", "--smoke"]),
        ("Bước 4, d384: 1 chuỗi (2.048 token) mỗi micro-step, mem_batch 16",
         ["roadmap.b1_throughput.throughput_bench", *b4, *models, "--tokens", "2048",
          "--out", "/kaggle/working/probe_b4_d384_t2048_mb16.json"]),
        ("Bước 4, d384: 4 chuỗi (8.192 token), mem_batch 16",
         ["roadmap.b1_throughput.throughput_bench", *b4, *models, "--tokens", "8192",
          "--out", "/kaggle/working/probe_b4_d384_t8192_mb16.json"]),
        ("Bước 4, d384: 1 chuỗi, mem_batch 64 (lệch paper)",
         ["roadmap.b1_throughput.throughput_bench", *b4, *models, "--tokens", "2048", "--mem_batch", "64",
          "--out", "/kaggle/working/probe_b4_d384_t2048_mb64.json"]),
        ("Bước 4, d256 (4 head): 1 và 4 chuỗi, mem_batch 16",
         ["roadmap.b1_throughput.throughput_bench", "--d_model", "256", "--n_layers", "6", "--heads", "4", "--window", "512",
          "--lens", "2048", "--warmup", "2", "--iters", "5", *models, "--tokens", "2048",
          "--out", "/kaggle/working/probe_b4_d256_t2048_mb16.json"]),
        ("Bước 4, d256 (4 head): 4 chuỗi",
         ["roadmap.b1_throughput.throughput_bench", "--d_model", "256", "--n_layers", "6", "--heads", "4", "--window", "512",
          "--lens", "2048", "--warmup", "2", "--iters", "5", *models, "--tokens", "8192",
          "--out", "/kaggle/working/probe_b4_d256_t8192_mb16.json"]),
        ("Bước 3: 80 bước mỗi biến thể đại diện (đo thời gian, không lấy kết quả)",
         ["roadmap.b3_ablation.ablation", "--variants", "lmm", "mac", "mag", "mal", "ttt_lmm", "swa", "--seeds", "0",
          "--steps", "80", "--warmup", "10", "--max_minutes", "8", "--n_eval", "10", "--eval_lens", "1024", "4096",
          "--part", "probe", "--out", "/kaggle/working/probe_b3.json"]),
    ])

B4_DATASET = "titans-b4-wiki-vi-en"
B4_FIND_DATA = """
import glob, os
# Kaggle gắn dataset ở /kaggle/input/<slug> hoặc /kaggle/input/datasets/<user>/<slug>; tìm theo tokenizer.json
hits = [p for p in glob.glob("/kaggle/input/**/tokenizer.json", recursive=True) if "%s" in p]
assert hits, "không thấy dataset %s, kiểm tra mục Input của notebook"
src = os.path.dirname(hits[0])
if not os.path.exists("/tmp/data"):
    os.symlink(src, "/tmp/data")
print("dữ liệu:", src, sorted(os.listdir(src)))
""" % (B4_DATASET, B4_DATASET)

B4_INTRO = """
# Bước 4: pretrain mô hình ngôn ngữ nhỏ, mô hình `{model}` (Bảng 1/6, Hình 3 của paper Titans, bản PDF NeurIPS)

Dữ liệu: Wikipedia tiếng Việt trộn 20% FineWeb-Edu tiếng Anh, tokenizer BPE 16K (dataset Kaggle riêng tư `{ds}`).

Cấu hình người dùng đã chọn: d_model 384, 6 lớp, window 512, chuỗi 2.048, **`--mem_batch 64`** (lệch paper: paper dùng 16, vì
16 hết bộ nhớ T4), **15M token** cho mọi mô hình (để so công bằng, giới hạn bởi tốc độ mac khoảng 389 token/giây),
`--batch_tokens 16384`, `--max_minutes 690`. Hết giờ mà chưa xong thì checkpoint vẫn được lưu; chạy lại với `--resume`.

**Cài đặt notebook:** GPU T4, bật Internet, thêm dataset `{ds}` vào Input. Ước tính {hours}.
"""

B4_LR = ["--lr", "3e-4", "--warmup_frac", "0.1"]
B4_LR_NOTE = """
**Chạy lại với lr thấp hơn (08/12):** lần đầu mal phân kỳ ở `--lr 1e-3`, warmup 2% (val ppl 1.920, các baseline khoảng 100).
Lần này mọi mô hình dùng **`--lr 3e-4 --warmup_frac 0.1`** (lệch cấu hình gốc, cùng giá trị cho mọi mô hình được so).
"""
B4_FIND_CKPT = """
import glob, os
# checkpoint của kernel chạy thử, gắn qua kernel_sources: /kaggle/input/<slug>/run_mal/ckpt.pt (đường dẫn có thể khác)
hits = sorted(glob.glob("/kaggle/input/**/run_mal/ckpt.pt", recursive=True))
assert hits, "không thấy checkpoint chạy thử, kiểm tra mục Input"
os.makedirs("/kaggle/working/run_mal", exist_ok=True)
if not os.path.exists("/tmp/ckpt.pt"):
    os.symlink(hits[0], "/tmp/ckpt.pt")
print("checkpoint:", hits[0])
"""


def build_b4_lr():
    """Chạy lại Bước 4 với lr 3e-4: mal thử 70 phút; swa, transformer đủ 15M; mal tiếp tục từ checkpoint thử."""
    files = ["roadmap/b4_pretrain/prepare_data.py", "roadmap/b4_pretrain/pretrain.py", "roadmap/b4_pretrain/eval_ppl_length.py"]
    common = ["--data", "/tmp/data", "--mem_batch", "64", "--tokens", "15000000", "--batch_tokens", "16384", *B4_LR]
    smoke = [("Tạo dữ liệu giả cho bản chạy thử", ["roadmap.b4_pretrain.prepare_data", "--smoke"])]
    intro = lambda m, h: B4_INTRO.format(model=m, ds=B4_DATASET, hours=h) + B4_LR_NOTE
    build_generic("b4_lr_mal_probe", intro("mal", "khoảng 1,2 giờ") + "\nBản **chạy thử 70 phút** (khoảng 100 bước), val mỗi 50 bước.\n",
                  files, smoke + [
                      ("Chạy thử nhỏ", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", "mal"]),
                      ("mal, lr 3e-4, dừng sau 70 phút", ["roadmap.b4_pretrain.pretrain", *common, "--model", "mal",
                                                         "--eval_every", "50", "--max_minutes", "70",
                                                         "--out", "/kaggle/working/run_mal"]),
                  ], pre=("Tìm dữ liệu", B4_FIND_DATA))
    for m in ("swa", "transformer"):
        build_generic(f"b4_lr_{m}", intro(m, "dưới 1 giờ"), files, smoke + [
            ("Chạy thử nhỏ", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", m]),
            (f"{m}, lr 3e-4, 15M token", ["roadmap.b4_pretrain.pretrain", *common, "--model", m,
                                          "--max_minutes", "690", "--out", f"/kaggle/working/run_{m}"]),
        ], pre=("Tìm dữ liệu", B4_FIND_DATA))
    build_generic("b4_lr_mal_resume", intro("mal", "khoảng 9–10 giờ") +
                  "\nBản **tiếp tục** từ checkpoint của kernel chạy thử (thêm kernel đó vào Input).\n", files, smoke + [
        ("Chạy thử nhỏ", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", "mal"]),
        ("mal, lr 3e-4, tiếp tục tới 15M token", ["roadmap.b4_pretrain.pretrain", *common, "--model", "mal",
                                                  "--max_minutes", "690", "--resume", "/tmp/ckpt.pt",
                                                  "--out", "/kaggle/working/run_mal"]),
    ], pre=("Tìm dữ liệu và checkpoint", B4_FIND_DATA + B4_FIND_CKPT))


B4C_B5_INTRO = """
# Bước 4c + Bước 5: Đánh giá PPL theo độ dài (512–16K) và S-NIAH zero-shot tiếng Việt (2K–16K)

Đánh giá 3 checkpoint Bước 4 (`lr=3e-4`, 15M token, `d384`, 6 lớp, `mem_batch=64`): `swa`, `transformer`, `mal`.

- **Bước 4c (`eval_ppl_length.py`):** đo `ppl_all` và `ppl_tail` (25% token cuối) tại `L = 512, 1024, 2048, 4096, 8192, 16384` (32 cửa sổ mỗi độ dài, `--eval_tokens 2048` để tránh OOM trên T4). Đối chiếu Hình 3/7 và Bảng 1/6 của paper Titans (NeurIPS 2025).
- **Bước 5 (`sniah_vi.py`):** S-NIAH zero-shot tiếng Việt (`pk`, `n`, `w`) tại `L = 2048, 4096, 8192, 16384` (khớp 4 cột của Bảng 2 trong paper), `n_eval=20`, `n_cands=4` (đoán mò 25%), `min_gap=1024` (> cửa sổ SWA 512), so theo cặp với `--ref swa`.

**Cài đặt notebook:** GPU T4, bật Internet, thêm dataset `titans-b4-wiki-vi-en` và 3 kernel checkpoint (`b4-lr3e-4-swa`, `b4-lr-transformer`, `b4-lr-mal-resume`) vào Input. Ước tính khoảng 1,5–2,5 giờ.
"""

B4C_FIND_CKPTS = """
import glob, os
os.makedirs("/tmp/ckpts", exist_ok=True)
for m in ("swa", "transformer", "mal"):
    hits = [p for p in sorted(glob.glob(f"/kaggle/input/**/run_{m}/ckpt.pt", recursive=True))
            if "smoke" not in p]
    assert hits, f"không thấy checkpoint run_{m}/ckpt.pt trong /kaggle/input"
    dst = f"/tmp/ckpts/{m}.pt"
    if not os.path.exists(dst):
        os.symlink(hits[0], dst)
    print(f"ckpt {m}:", hits[0])
"""


def build_b4c_b5():
    """Đánh giá Bước 4c (PPL theo độ dài) + Bước 5 (S-NIAH zero-shot tiếng Việt) trên 3 checkpoint b4_lr."""
    files = [
        "roadmap/b4_pretrain/prepare_data.py",
        "roadmap/b4_pretrain/pretrain.py",
        "roadmap/b4_pretrain/eval_ppl_length.py",
        "roadmap/b5_sniah_zeroshot/sniah_vi.py",
    ]
    ckpts = ["/tmp/ckpts/swa.pt", "/tmp/ckpts/transformer.pt", "/tmp/ckpts/mal.pt"]
    runs = [
        ("Tạo dữ liệu giả cho bản chạy thử", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
        ("Tạo checkpoint giả cho bản chạy thử", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", "mal"]),
        ("Chạy thử Bước 4c (bắt lỗi trước)", ["roadmap.b4_pretrain.eval_ppl_length", "--smoke"]),
        ("Chạy thử Bước 5 (bắt lỗi trước)", ["roadmap.b5_sniah_zeroshot.sniah_vi", "--smoke"]),
        ("Bước 4c: Perplexity theo độ dài 512–16K",
         ["roadmap.b4_pretrain.eval_ppl_length", "--data", "/tmp/data", "--split", "val", "--ckpts", *ckpts,
          "--lens", "512", "1024", "2048", "4096", "8192", "16384",
          "--n_windows", "32", "--eval_tokens", "2048", "--out", "/kaggle/working/ppl_length.json"]),
        ("Bước 5: S-NIAH zero-shot tiếng Việt 2K–16K",
         ["roadmap.b5_sniah_zeroshot.sniah_vi", "--data", "/tmp/data", "--ckpts", *ckpts,
          "--lens", "2048", "4096", "8192", "16384",
          "--n_eval", "20", "--n_cands", "4", "--min_gap", "1024", "--ref", "swa",
          "--out", "/kaggle/working/sniah_vi.json"]),
    ]
    build_generic("b4c_b5_eval", B4C_B5_INTRO, files, runs,
                  pre=("Tìm dữ liệu và 3 checkpoint b4_lr", B4_FIND_DATA + B4C_FIND_CKPTS))


B2_V2_INTRO = """
# Bước 2 v2: Độ sâu bộ nhớ L_M = 1..4 — Đúng giao thức Hình 3, Hình 7 & Hình 8 của paper Titans

Khắc phục lệch giao thức của Bước 2 v1 (v1 cố định tổng tham số P nên bóp hẹp lớp ẩn khi tăng độ sâu):
1. **2A — Dung lượng KV cố định độ rộng (`--fixed_width`, `expansion=2.0`, `--wide_lr`):** giữ nguyên độ rộng lớp ẩn khi tăng L_M = 1..4 như paper.
2. **2B — Language Modeling Nhóm B (đúng Hình 3/7/8):** pretrain 5 mô hình `lmm_d1`, `lmm_d2`, `lmm_d3`, `lmm_d4` và `ttt_lmm` trên `titans-b4-wiki-vi-en` (`d128`, 2 lớp, `mem_batch=16`, `conv_mode=qkv`, `lr=5e-4`, 3M token) rồi đo PPL theo độ dài 256→4K (`eval_ppl_length.py`) và throughput theo độ sâu.

**Cài đặt:** GPU T4, bật Internet, thêm dataset `titans-b4-wiki-vi-en`. Ước tính ~50–65 phút.
"""


def build_b2_v2():
    files = [
        "notebooks/src/capacity_fair.py",
        "roadmap/b2_capacity_depth/capacity_depth.py",
        "roadmap/b4_pretrain/prepare_data.py",
        "roadmap/b4_pretrain/pretrain.py",
        "roadmap/b4_pretrain/eval_ppl_length.py",
    ]
    lm_common = [
        "--data", "/tmp/data", "--d_model", "128", "--n_layers", "2", "--heads", "4",
        "--window", "64", "--n_persist", "16", "--mem_batch", "16", "--conv_mode", "qkv",
        "--seq_len", "1024", "--batch_tokens", "8192", "--tokens", "3000000",
        "--lr", "5e-4", "--warmup_frac", "0.1", "--eval_every", "120", "--max_minutes", "60",
    ]
    models_lm = ["ttt_lmm", "lmm_d1", "lmm_d2", "lmm_d3", "lmm_d4"]
    runs = [
        ("Chạy thử 2A (KV cố định độ rộng)", ["roadmap.b2_capacity_depth.capacity_depth", "--smoke", "--fixed_width"]),
        ("Tạo dữ liệu giả cho 2B smoke", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
        ("Chạy thử 2B (LM lmm_d2 với conv qkv)", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", "lmm_d2", "--conv_mode", "qkv"]),
        ("Bước 2A: Dung lượng KV cố định độ rộng (L=1..4, expansion=2, E=1 & 4)",
         ["roadmap.b2_capacity_depth.capacity_depth", "--fixed_width", "--expansion", "2.0", "--wide_lr",
          "--ns", "64", "128", "256", "512", "1024", "--epochs", "1", "4",
          "--out", "/kaggle/working/capacity_depth_fixed_width.json"]),
    ]
    for m in models_lm:
        runs.append((f"Bước 2B: Pretrain LM {m} (d128, 2 lớp, mem_batch=16, 3M token)",
                     ["roadmap.b4_pretrain.pretrain", *lm_common, "--model", m, "--out", f"/kaggle/working/run_{m}"]))
    runs.append(("Bước 2B: Đo PPL theo độ dài 256→4K cho lmm_d1..d4 & ttt_lmm (Hình 3/7)",
                 ["roadmap.b4_pretrain.eval_ppl_length", "--data", "/tmp/data", "--split", "val",
                  "--ckpts", *[f"/kaggle/working/run_{m}/ckpt.pt" for m in models_lm],
                  "--lens", "256", "512", "1024", "2048", "4096", "--n_windows", "32", "--eval_tokens", "2048",
                  "--out", "/kaggle/working/lm_depth_ppl.json"]))
    build_generic("b2_depth_v2", B2_V2_INTRO, files, runs, pre=("Tìm dữ liệu", B4_FIND_DATA))


B3_LM_V2_INTRO = """
# Bước 3 v2: Ablation Bảng 4 trên Language Modeling (PPL ↓ & OOD 2K, 2 seed, mem_batch=16, Conv sau q/k/v)

Khắc phục 3 điểm lệch của Bước 3 v1 (S-NIAH tổng hợp):
1. Đánh giá trực tiếp **Language Modeling PPL ↓** (khớp Cột 1 Bảng 4 paper), nơi `weight decay`, `momentum`, `deep MLP`, `persistent` và `+Attn` đều có tác dụng thực.
2. Đặt `Conv1D` **sau phép chiếu q, k, v** (`--conv_mode qkv`, đúng mục 3.3 paper) và bật Conv cho cả **`MAC`** (loại bỏ confounder).
3. Giữ đúng **`mem_batch=16`** như paper, chạy đủ **2 seed (0, 1)**, so cặp NLL từng cửa sổ validation (CI 95%).

**Cài đặt:** GPU T4, bật Internet, thêm dataset `titans-b4-wiki-vi-en`. Ước tính ~2 giờ.
"""


def build_b3_lm_v2():
    files = [
        "roadmap/b4_pretrain/prepare_data.py",
        "roadmap/b4_pretrain/pretrain.py",
        "roadmap/b4_pretrain/eval_ppl_length.py",
        "roadmap/b3_ablation/ablation_lm.py",
    ]
    runs = [
        ("Tạo dữ liệu giả cho smoke", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
        ("Chạy thử Bước 3 v2 (kiểm tra qkv conv + MAC + mọi biến thể)",
         ["roadmap.b3_ablation.ablation_lm", "--smoke"]),
        ("Bước 3 v2: Ablation 12 biến thể trên LM (d128, 2 lớp, mem_batch=16, 2 seed, 3M tok)",
         ["roadmap.b3_ablation.ablation_lm", "--data", "/tmp/data",
          "--seeds", "0", "1", "--d_model", "128", "--n_layers", "2", "--heads", "4",
          "--window", "64", "--n_persist", "16", "--n_longterm", "16", "--mem_batch", "16",
          "--conv_mode", "qkv", "--seq_len", "1024", "--batch_tokens", "8192", "--tokens", "3000000",
          "--lr", "5e-4", "--warmup_frac", "0.1", "--eval_split", "val", "--eval_lens", "1024", "2048", "--n_windows", "48",
          "--out", "/kaggle/working/ablation_lm_v2.json"]),
    ]
    build_generic("b3_ablation_lm_v2", B3_LM_V2_INTRO, files, runs, pre=("Tìm dữ liệu", B4_FIND_DATA))


B3_LM_V3_INTRO = """
# Bước 3 v3 (Phần {part}): Ablation Bảng 4 trên Language Modeling (15M tok, window=256, MAC chuẩn LM, đánh giá 1K/4K/8K)

Nâng cấp từ Bước 3 v2 để đưa 12 biến thể vào vùng hội tụ ngôn ngữ chín muồi (PPL ~150–300 thay vì ~900 ở 366 bước) và xử lý 4 lệch còn lại so với Bảng 4 của paper:
1. **Thay `MACLM` (titans-pytorch bị sập PPL 1.472) bằng `mac_lm`** cài trực tiếp trong khung `LM` (cùng `emb`, `RMSNorm`, `RoPE`, `SwiGLU`, `head` và `conv qkv` với `LMM/MAL/MAG`), thực hiện đúng Hình 2 paper + kiểm tra tính nhân quả chặt trong smoke test.
2. **Tăng ngân sách lên 15M token (~1.831 bước × 8.192 tok, `lr=8e-4`, `warmup=10%`)** và mở rộng cửa sổ SWA/MAC lên **`window=256`** (25% chiều dài train `1024`, gấp 4 lần v2).
3. **Đánh giá dài 1K → 4K → 8K** (64 → 256 → 512 lần cập nhật bộ nhớ) để đo đúng vai trò của **Weight Decay** (quên chủ đề cũ khi vượt ngữ cảnh train) và **Momentum** / **Deep MLP ($L_M=2$)**.
4. Biến thể phần {part}: `{variants}`.

**Cài đặt:** GPU T4, bật Internet, thêm dataset `titans-b4-wiki-vi-en`. Ước tính {hours}.
"""


def build_b3_lm_v3():
    files = [
        "roadmap/b4_pretrain/prepare_data.py",
        "roadmap/b4_pretrain/pretrain.py",
        "roadmap/b4_pretrain/eval_ppl_length.py",
        "roadmap/b3_ablation/ablation_lm.py",
    ]
    common = [
        "--data", "/tmp/data", "--seeds", "0",
        "--d_model", "128", "--n_layers", "2", "--heads", "4",
        "--window", "256", "--n_persist", "16", "--n_longterm", "16", "--mem_batch", "16",
        "--conv_mode", "qkv", "--seq_len", "1024", "--batch_tokens", "8192", "--tokens", "15000000",
        "--lr", "8e-4", "--warmup_frac", "0.1",
        "--eval_split", "val", "--eval_lens", "1024", "4096", "8192", "--n_windows", "32", "--eval_tokens", "4096",
    ]
    parts = {
        "p1": (["lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay", "lmm_nopersist"], "khoảng 5,5–6,5 giờ"),
        "p2": (["mac_lm", "mag", "mal", "ttt_lmm", "swa", "transformer"], "khoảng 4–5 giờ"),
    }
    for part, (variants, hours) in parts.items():
        runs = [
            ("Tạo dữ liệu giả cho smoke", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
            (f"Chạy thử Bước 3 v3 ({part} + kiểm tra nhân quả chặt)",
             ["roadmap.b3_ablation.ablation_lm", "--smoke", "--variants", *variants]),
            (f"Bước 3 v3 ({part}): {len(variants)} biến thể × 15M token (window=256, eval 1K/4K/8K)",
             ["roadmap.b3_ablation.ablation_lm", *common, "--variants", *variants,
              "--out", f"/kaggle/working/ablation_lm_v3_{part}.json"]),
        ]
        build_generic(
            f"b3_ablation_lm_v3_{part}",
            B3_LM_V3_INTRO.format(part=part.upper(), variants=", ".join(variants), hours=hours),
            files, runs, pre=("Tìm dữ liệu", B4_FIND_DATA),
        )


B3B_V2_INTRO = """
# Bước 3b v2: Benchmark MAD (Bảng 10) — Sửa độ mịn chunk, Conv q/k/v, độ hội tụ & bổ sung Titans MAL

Khắc phục 4 điểm bất hợp lý ở Bước 3b v1:
1. Sửa lỗi `chunk=16` làm mù nửa sau chuỗi ngắn `compression` (T=32) của Titans: dùng `--short_chunk 4` cho chuỗi ≤64 và `--chunk 8` cho T=128–192 (đồng bộ cho cả Titans lẫn TTT).
2. Đặt `Conv1D` sau chiếu q/k/v (`--conv_mode qkv`) và đánh giá cả **`mal`** (Titans hybrid) lẫn **`lmm`** (chỉ bộ nhớ) so với `ttt_lmm`, `transformer`, `swa` (`window=16`).
3. Hạ `wd=0.01`, `lr=6e-4`, `batch=32`, 2.200 bước để cả Transformer (ICR/Noisy Recall) lẫn Titans cùng hội tụ mượt.
4. Tăng `memorization` lên 2.048 cặp khoá–giá trị (tránh trần 100% ở mọi mô hình, sát vùng ~81–84% của Bảng 10).

**Cài đặt:** GPU T4, bật Internet. Ước tính ~2–2,5 giờ (2 seed).
"""


def build_b3b_v2():
    files = ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py"]
    runs = [
        ("Chạy thử Bước 3b v2 (bắt lỗi trước)",
         ["roadmap.b3b_mad.run_mad", "--smoke", "--suite", "v2", "--conv_mode", "qkv", "--chunk", "8", "--short_chunk", "4"]),
        ("Bước 3b v2: MAD đầy đủ (5 mô hình × 6 tác vụ × 2 seed)",
         ["roadmap.b3b_mad.run_mad", "--suite", "v2",
          "--models", "mal", "lmm", "ttt_lmm", "transformer", "swa",
          "--seeds", "0", "1", "--d_model", "128", "--n_layers", "2", "--heads", "4",
          "--window", "16", "--n_persist", "16", "--chunk", "8", "--short_chunk", "4",
          "--conv_mode", "qkv", "--steps", "2200", "--batch", "32", "--lr", "6e-4", "--wd", "0.01",
          "--n_eval", "1024", "--out", "/kaggle/working/mad_v2.json"]),
    ]
    build_generic("b3b_mad_v2", B3B_V2_INTRO, files, runs)


# ---------------------------------------------------------------------------------------------------------------------
# Tái hiện paper (dữ liệu của paper, bộ nhớ Titans nhanh). Phần nặng (Bảng 1, 2, Hình 8, 10 ở cỡ 170M) chạy trên Modal H100:
# xem roadmap/modal_app.py và roadmap/PAPER_REPRO.md. Các notebook dưới đây là phần nhẹ, chạy được trên GPU T4 của Kaggle.
# ---------------------------------------------------------------------------------------------------------------------
PAPER_FAST = ["--mem_impl", "fast"]


def prep_run(source, tokens, extra=()):
    return (f"Tải và token hoá {source} bằng tokenizer Llama 2 32K ({tokens // 10**6}M token)",
            ["roadmap.b4_pretrain.prepare_data", "--source", source, "--hf_tokenizer", "llama2",
             "--max_tokens", str(tokens), "--val_frac", "0.005", "--test_frac", "0.005", "--long_min", "8192",
             "--out", "/tmp/data", *extra])


PAPER_T4_INTRO = """
# Tái hiện Bảng 4 (ablation), phần {part}: dữ liệu FineWeb-Edu + tokenizer Llama 2 như paper

Khác các bản v1–v3 (Wikipedia tiếng Việt, BPE 16K): bản này dùng **đúng dữ liệu của paper** (FineWeb-Edu sample-10BT,
tokenizer Llama 2 32K) và **bộ nhớ Titans song song theo chunk** (`--mem_impl fast`, roadmap/common/fast_memory.py).
Bảng 4 có 3 cột (PPL ngôn ngữ, suy luận, BABILong); ở cỡ mô hình T4 chỉ cột PPL có ý nghĩa nên chỉ đo cột này, ở 1K/2K/4K.
Dữ liệu chia train / val / test theo hash: train để học, val để chọn checkpoint (đo 10 lần trong lúc train), PPL báo cáo trên test.

Biến thể: {variants}. Cỡ: d_model 256, 4 lớp, 8 head, chuỗi train 1024, 30M token, persistent 32, window 256.

**Cài đặt:** GPU T4, bật Internet. Ước tính {hours}.
"""


def build_paper_t4(only=None):
    files = ["roadmap/b4_pretrain/prepare_data.py", "roadmap/b4_pretrain/pretrain.py",
             "roadmap/b4_pretrain/eval_ppl_length.py", "roadmap/b3_ablation/ablation_lm.py"]
    common = ["--data", "/tmp/data", "--seeds", "0", "--d_model", "256", "--n_layers", "4", "--heads", "8",
              "--window", "256", "--n_persist", "32", "--n_longterm", "32", "--conv_mode", "qkv", "--seq_len", "1024",
              "--batch_tokens", "16384", "--tokens", "30000000", "--lr", "1e-3", "--warmup_frac", "0.05",
              "--eval_lens", "1024", "2048", "4096", "--n_windows", "32", "--eval_tokens", "8192", *PAPER_FAST]
    parts = {"p1": (["lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay"], "khoảng 6–8 giờ"),
             "p2": (["lmm_nopersist", "mac_lm", "mag", "mal"], "khoảng 6–8 giờ"),
             # 12/12: chạy lại riêng MAC sau khi viết lại đúng phương trình 21–25 (ghi y_t vào bộ nhớ, đọc bằng trạng thái
             # segment trước); cùng dữ liệu và cấu hình với p2 để so trực tiếp với LMM/MAG/MAL đã có.
             "mac": (["mac_lm"], "khoảng 1,5–2 giờ"),
             # 12/12: bản sao p1 với θ ≤ 0,01 (p1 gốc đang chạy với 0,1), để cả Bảng 4 cùng một thiết lập.
             "p1c": (["lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay"], "khoảng 6–8 giờ"),
             # 12/12 tối: p1c/p2 thêm clip grad trạng thái bộ nhớ theo chunk (paper_grad_depth: grad qua vòng cập nhật
             # bộ nhớ nổ 1e10–1e19 khi L_M ≥ 2, kể cả θ 0,01), để LMM sâu được so công bằng với bản Linear.
             "p1k": (["lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay"], "khoảng 6–8 giờ"),
             "p2k": (["lmm_nopersist", "mac_lm", "mag", "mal"], "khoảng 6–8 giờ"),
             # 13/12: thêm đọc bộ nhớ theo token trong chunk (paper mục 3.2); bản cũ đọc bằng trọng số đầu chunk nên token cùng
             # chunk không thấy nhau qua bộ nhớ (LMM kẹt 52,8% ở Selective Copy).
             "p1t": (["lmm", "lmm_linear", "lmm_noconv", "lmm_nomom", "lmm_nodecay"], "khoảng 6–8 giờ"),
             "p2t": (["lmm_nopersist", "mac_lm", "mag", "mal"], "khoảng 6–8 giờ")}
    # 12/12: MAC bản viết lại ra NaN với θ ≤ 0,1 (grad qua vòng cập nhật bộ nhớ nổ). Chạy lại MAC và p2 với θ ≤ 0,01
    # (mặc định titans-pytorch) để Bảng 4 so cùng một thiết lập; p1 đang chạy với 0,1 nên giữ nguyên.
    extra = {"p2": ["--inner_lr_cap", "0.01"], "mac": ["--inner_lr_cap", "0.01"], "p1c": ["--inner_lr_cap", "0.01"],
             "p1k": ["--inner_lr_cap", "0.01", "--mem_grad_clip", "1.0"],
             "p2k": ["--inner_lr_cap", "0.01", "--mem_grad_clip", "1.0"],
             "p1t": ["--inner_lr_cap", "0.01", "--mem_grad_clip", "1.0", "--mem_token_read"],
             "p2t": ["--inner_lr_cap", "0.01", "--mem_grad_clip", "1.0", "--mem_token_read"]}
    for part, (variants, hours) in parts.items():
        if only and part not in only:
            continue
        runs = [("Tạo dữ liệu giả cho smoke", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
                ("Chạy thử (bắt lỗi trước)", ["roadmap.b3_ablation.ablation_lm", "--smoke", *PAPER_FAST,
                                              *extra.get(part, []), "--variants", *variants]),
                prep_run("fineweb_edu", 40_000_000),
                (f"Ablation {part}", ["roadmap.b3_ablation.ablation_lm", *common, *extra.get(part, []), "--variants", *variants,
                                      "--out", f"/kaggle/working/paper_table4_{part}.json"])]
        build_generic(f"paper_table4_{part}", PAPER_T4_INTRO.format(part=part.upper(), variants=", ".join(variants),
                                                                    hours=hours), files, runs)


PAPER_FIG3_INTRO = """
# Tái hiện Hình 3 / Hình 7 (độ sâu bộ nhớ L_M = 1..4): dữ liệu The Pile (bản pile-uncopyrighted) + tokenizer Llama 2

Paper train LMM với L_M = 1, 2, 3, 4 trên một phần The Pile rồi vẽ perplexity theo độ dài chuỗi. The Pile gốc đã bị gỡ
(vi phạm bản quyền Books3…), nên dùng `monology/pile-uncopyrighted` = The Pile bỏ các phần có bản quyền; đây là bản gần
nhất còn phát hành công khai. Mamba (đối chứng trong hình) không có ở đây vì kernel mamba-ssm không hỗ trợ T4.

Cỡ: d_model 256, 4 lớp, 8 head, chuỗi train 2048, 25M token mỗi mô hình, bộ nhớ song song theo chunk. Chia train / val /
test theo hash; checkpoint chọn theo val (`ckpt_best.pt`); PPL ở 1K/2K/4K/8K báo cáo trên các tài liệu dài của tập test.
lr 1e-3 cho L_M = 1, 2 và 5e-4 cho L_M = 3, 4 (lần chạy đầu, L_M = 4 với lr 1e-3 phân kỳ ra NaN).

**Cài đặt:** GPU T4, bật Internet. Ước tính khoảng 9–10 giờ.
"""


def build_paper_fig3(cap=None, name="paper_fig3_depth", grad_clip=None, token_read=False):
    """cap: trần lr θ của bộ nhớ. Bản cap=0.01 (paper_fig3_depth_c, 12/12) dùng lr 1e-3 cho mọi độ sâu: lr 5e-4 cho L_M 3–4
    chỉ là cách né NaN do θ ≤ 0,1 gây ra."""
    cap_args = ["--inner_lr_cap", str(cap)] if cap else []
    if grad_clip:
        cap_args += ["--mem_grad_clip", str(grad_clip)]
    if token_read:
        cap_args += ["--mem_token_read"]
    files = ["roadmap/b4_pretrain/prepare_data.py", "roadmap/b4_pretrain/pretrain.py",
             "roadmap/b4_pretrain/eval_ppl_length.py"]
    runs = [("Tạo dữ liệu giả cho smoke", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
            ("Chạy thử (bắt lỗi trước)", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", "lmm", *PAPER_FAST,
                                          *cap_args]),
            prep_run("pile_unc", 110_000_000)]
    # Lần 1 (lr 1e-3, mỗi mô hình tối đa 150 phút): L_M = 4 phân kỳ ra NaN, L_M = 3 bị cắt ở bước 1411/1525.
    # Lần 2: L_M = 3, 4 dùng lr 5e-4; bỏ giới hạn phút để mọi độ sâu train đủ 25M token (tổng ước tính ~9,5 giờ).
    for dep in (1, 2, 3, 4):
        lr = "1e-3" if dep <= 2 or cap else "5e-4"
        runs.append((f"LMM L_M = {dep} (lr {lr})",
                     ["roadmap.b4_pretrain.pretrain", "--data", "/tmp/data", "--model", "lmm",
                      "--mem_depth", str(dep), "--d_model", "256", "--n_layers", "4", "--heads", "8",
                      "--n_persist", "32", "--seq_len", "2048", "--batch_tokens", "16384",
                      "--tokens", "25000000", "--lr", lr, "--warmup_frac", "0.05",
                      "--eval_every", "500", "--ckpt_every", "500",
                      *PAPER_FAST, *cap_args, "--out", f"/kaggle/working/run_lmm_d{dep}"], "soft"))
    runs.append(("PPL theo độ dài (Hình 3), bỏ qua độ sâu không có ckpt_best.pt", """
import os
ckpts = [f"/kaggle/working/run_lmm_d{d}/ckpt_best.pt" for d in (1, 2, 3, 4)]
missing = [c for c in ckpts if not os.path.isfile(c)]
print("thiếu checkpoint:", missing or "không")
run("roadmap.b4_pretrain.eval_ppl_length", "--data", "/tmp/data", "--ckpts", *[c for c in ckpts if c not in missing],
    "--split", "test", "--lens", "1024", "2048", "4096", "8192", "--n_windows", "32",
    "--out", "/kaggle/working/paper_fig3_ppl.json")
"""))
    intro = PAPER_FIG3_INTRO
    if cap:
        intro += (f"\n**Bản θ ≤ {cap}:** trần lr của bộ nhớ {cap} (mặc định titans-pytorch) thay cho 0,1 — với 0,1 grad lan ngược qua "
                  "vòng cập nhật bộ nhớ nổ ra NaN. Mọi độ sâu dùng lr 1e-3.\n")
    if grad_clip:
        intro += (f"\n**Clip grad trạng thái bộ nhớ ở mỗi chunk = {grad_clip}:** chẩn đoán paper-grad-depth cho thấy grad lan ngược "
                  "qua vòng cập nhật bộ nhớ nổ 1e10–1e19 khi L_M ≥ 2; có clip thì hết bước NaN và loss các độ sâu ngang nhau.\n")
    if token_read:
        intro += ("\n**Đọc bộ nhớ theo token (`--mem_token_read`):** token t đọc bằng M_t đã cộng dồn cập nhật của các token trước "
                  "nó trong chunk (paper mục 3.2), thay vì trọng số đầu chunk (token cùng chunk không thấy nhau qua bộ nhớ).\n")
    build_generic(name, intro, files, runs)


PAPER_T10_INTRO = """
# Tái hiện Bảng 10 (MAD), mô hình `{model}`: dữ liệu sinh bằng code chính thức mad-lab

Dữ liệu và giao thức lấy từ `github.com/athms/mad-lab` (commit 0f49a45): tập train cố định 12.800 mẫu (memorization 256),
test 1.280 mẫu, batch 128, quét lr × weight decay và lấy kết quả tốt nhất. Để vừa giới hạn GPU Kaggle: 50 epoch (mad-lab: 200),
lr {{5e-4, 1e-3}} (mad-lab thêm 1e-4), chỉ mức "baseline" của từng tác vụ (paper lấy trung bình mọi mức khó).

**Cài đặt:** GPU T4, bật Internet. Ước tính {hours}.
"""

MADLAB_CLONE = """
import os, subprocess
if not os.path.isdir("/kaggle/working/mad-lab"):
    subprocess.check_call(["git", "clone", "https://github.com/athms/mad-lab", "/kaggle/working/mad-lab"])
    subprocess.check_call(["git", "-C", "/kaggle/working/mad-lab", "checkout", "0f49a452b84ca0d13f8eb9c1ffa649032376fb1b"])
os.environ["MADLAB_DIR"] = "/kaggle/working/mad-lab"
"""


def build_paper_t10():
    files = ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py", "roadmap/b3b_mad/madlab_suite.py",
             "roadmap/b3b_mad/run_madlab.py"]
    for m, hours in [("lmm", "6–8 giờ"), ("mal", "6–8 giờ"), ("ttt_lmm", "6–8 giờ"), ("transformer", "2–3 giờ"),
                     ("swa", "2–3 giờ")]:
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.run_madlab", "--smoke"]),
                (f"MAD, {m}", ["roadmap.b3b_mad.run_madlab", "--models", m, "--epochs", "50", "--lrs", "5e-4", "1e-3",
                               "--wds", "0.0", "0.1", "--out", f"/kaggle/working/paper_table10_{m}.json"])]
        build_generic(f"paper_table10_{m}", PAPER_T10_INTRO.format(model=m, hours=hours), files, runs,
                      pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


PAPER_FIG9_INTRO = """
# Tái hiện Hình 9b (BABILong, fine-tune): fine-tune Titans (MAC) đã pretrain trên Modal

Paper fine-tune Titans (MAC) trên bộ train của BABILong rồi đo trên bộ test chính thức (`RMT-team/babilong`). Ở đây dùng
checkpoint `mac_lm` 170M pretrain trên FineWeb-Edu ở bước Modal (Bảng 1), nên cần tải thư mục `runs/` từ volume Modal lên một
Kaggle dataset riêng tên `titans-paper-ckpts` (gồm `mac_lm/ckpt_best.pt`, `mal/ckpt_best.pt` và `tokenizer.json`).

Chia dữ liệu: fine-tune trên bộ train chính thức (`babilong-train-5k-samples`, 2.000 mẫu mỗi độ dài × tác vụ), tách thêm 50 mẫu
mỗi ô từ bộ train làm val để chọn checkpoint; chỉ báo cáo trên bộ test chính thức (`RMT-team/babilong`, 100 mẫu mỗi ô).

**Cài đặt:** GPU T4, bật Internet, thêm dataset `titans-paper-ckpts`. Ước tính khoảng 8–10 giờ.
"""

FIND_PAPER_CKPTS = """
import glob, os
hits = sorted(glob.glob("/kaggle/input/**/mac_lm/ckpt_best.pt", recursive=True))
assert hits, "không thấy mac_lm/ckpt_best.pt, kiểm tra dataset titans-paper-ckpts trong mục Input"
root = os.path.dirname(os.path.dirname(hits[0]))
tok = glob.glob(os.path.join(root, "**/tokenizer.json"), recursive=True)
assert tok, "dataset thiếu tokenizer.json"
os.makedirs("/tmp/data", exist_ok=True)
if not os.path.exists("/tmp/data/tokenizer.json"):
    os.symlink(tok[0], "/tmp/data/tokenizer.json")
print("checkpoint:", root)
"""


def build_paper_fig9():
    files = ["roadmap/b4_pretrain/prepare_data.py", "roadmap/b4_pretrain/pretrain.py",
             "roadmap/b4_pretrain/eval_ppl_length.py", "roadmap/b6_babilong/babilong.py",
             "roadmap/common/tokenization.py"]
    runs = [("Tạo dữ liệu giả cho smoke", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
            ("Checkpoint MAC nhỏ cho smoke", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", "mac_lm", *PAPER_FAST]),
            ("Checkpoint MAL nhỏ cho smoke", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", "mal", *PAPER_FAST]),
            ("Chạy thử (dữ liệu giả)", ["roadmap.b6_babilong.babilong", "--smoke", "--amp", "fp16"]),
            ("Fine-tune MAC và MAL trên BABILong qa1–qa5, đo 0K–16K",
             ["roadmap.b6_babilong.babilong", "--data", "/tmp/data", "--ckpts", "/tmp/ckpts/mac_lm/ckpt_best.pt",
              "/tmp/ckpts/mal/ckpt_best.pt", "--n_train", "2000", "--n_val", "50", "--steps", "3000",
              "--max_len", "4200", "--eval_max_len", "17000", "--amp", "fp16",
              "--out", "/kaggle/working/paper_fig9_babilong.json"])]
    pre = FIND_PAPER_CKPTS + '\nos.makedirs("/tmp/ckpts", exist_ok=True)\nfor m in ("mac_lm", "mal"):\n' \
        '    if not os.path.exists(f"/tmp/ckpts/{m}"):\n        os.symlink(os.path.join(root, m), f"/tmp/ckpts/{m}")\n'
    build_generic("paper_fig9_babilong", PAPER_FIG9_INTRO, files, runs, pre=("Tìm checkpoint Modal", pre))


PAPER_MEM_PROBE_INTRO = """
# Chẩn đoán bài memorization của MAD (Bảng 10): vì sao LMM chỉ đạt 9,7% (paper 83,5%)

Dữ liệu tự sinh cùng định dạng mad-lab (`roadmap/b3b_mad/memorization_probe.py`). So sánh: train lâu hơn (200 epoch như mad-lab),
conv nhân quả trước bộ nhớ khởi tạo đồng nhất (mặc định của repo) với khởi tạo mặc định của PyTorch (`conv_rand`), và bộ nhớ
không học lúc chạy (`no_ttl`). Trên CPU: LMM 50 epoch 3,9%, `no_ttl` 4,1%, lr 3e-3 10,5%, `conv_rand` 100%.

**Cài đặt:** GPU T4, bật Internet. Ước tính dưới 30 phút.
"""


PAPER_GRAD_DEPTH_INTRO = """
# Chẩn đoán Hình 3: vì sao bộ nhớ càng sâu càng tệ

paper-fig3-depth (θ ≤ 0,1) ra ppl 80 / 94 / 273 / 285 cho L_M = 1..4, ngược paper. Notebook này train 200 bước mỗi cấu hình
(cùng kiến trúc với fig3, dữ liệu tự sinh) và đo grad norm trước clip, số bước grad không hữu hạn, loss:
θ ≤ 0,1 với L_M 1–4 cùng lr 1e-3 (và L_M 4 với lr 5e-4 như lần chạy thật), θ ≤ 0,01 với L_M 1–4.

**Cài đặt:** GPU T4. Không cần Internet cho dữ liệu. Ước tính khoảng 1–1,5 giờ.
"""


def build_paper_grad_depth():
    files = ["roadmap/b4_pretrain/prepare_data.py", "roadmap/b4_pretrain/pretrain.py",
             "roadmap/b4_pretrain/eval_ppl_length.py", "roadmap/b4_pretrain/grad_depth_probe.py"]
    runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b4_pretrain.grad_depth_probe", "--smoke", "--out",
                                          "/kaggle/working/grad_depth_smoke.json"]),
            ("Grad norm theo độ sâu L_M và trần lr θ", ["roadmap.b4_pretrain.grad_depth_probe", "--steps", "200",
                                                        "--out", "/kaggle/working/paper_grad_depth.json"])]
    build_generic("paper_grad_depth", PAPER_GRAD_DEPTH_INTRO, files, runs)
    runs_clip = [runs[0], ("Grad norm theo L_M với clip grad trạng thái bộ nhớ = 1", [
        "roadmap.b4_pretrain.grad_depth_probe", "--steps", "200", "--grad_clip", "1.0",
        "--out", "/kaggle/working/paper_grad_depth_clip.json"])]
    build_generic("paper_grad_depth_clip", PAPER_GRAD_DEPTH_INTRO + "\n**Bản có clip grad theo chunk (`--mem_grad_clip 1.0`).**\n",
                  files, runs_clip)


PAPER_T10_200_INTRO = """
# Bảng 10 (MAD) chạy lại 200 epoch như mad-lab, mô hình `{model}`, tác vụ: {tasks}

Lần 50 epoch cho LMM chỉ 9,7% ở Memorization; chẩn đoán (paper_mem_probe) cho thấy 200 epoch (đúng mad-lab) → 100%. Bản này
chạy 200 epoch, lr 1e-3 (lr thắng ở mọi tác vụ của lần 50 epoch), quét wd 0 / 0,1; chọn epoch và wd theo val, báo cáo test.
Chia nhiều kernel theo tác vụ để vừa giới hạn 12 giờ của Kaggle.

**Cài đặt:** GPU T4, bật Internet. Ước tính {hours}.
"""

T10_200_PARTS = {  # tên job: (mô hình, tác vụ, giờ)
    "paper_table10_lmm200a": ("lmm", ["compression", "in_context_recall", "memorization"], "khoảng 5–6 giờ"),
    "paper_table10_lmm200b": ("lmm", ["noisy_recall", "fuzzy_recall"], "khoảng 6 giờ"),
    "paper_table10_lmm200c": ("lmm", ["selective_copy"], "khoảng 4–5 giờ"),
    "paper_table10_ttt_lmm200": ("ttt_lmm", ["compression", "in_context_recall", "noisy_recall", "fuzzy_recall",
                                             "selective_copy", "memorization"], "khoảng 6 giờ"),
}


def build_paper_t10_200():
    files = ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py", "roadmap/b3b_mad/madlab_suite.py",
             "roadmap/b3b_mad/run_madlab.py"]
    for name, (m, tasks, hours) in T10_200_PARTS.items():
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.run_madlab", "--smoke"]),
                (f"MAD 200 epoch, {m}", ["roadmap.b3b_mad.run_madlab", "--models", m, "--tasks", *tasks, "--epochs", "200",
                                         "--lrs", "1e-3", "--wds", "0.0", "0.1", "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_T10_200_INTRO.format(model=m, tasks=", ".join(tasks), hours=hours), files, runs,
                      pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


PAPER_SELCOPY_TR_INTRO = """
# Bảng 10 — Selective Copy với bộ nhớ đọc theo từng token trong chunk (`--mem_token_read`)

LMM (đọc bằng trọng số đầu chunk, như titans-pytorch) kẹt ở 52,8% cả với 50 lẫn 200 epoch: 16 vị trí trả lời có input giống hệt
nhau (blank) và nằm trong cùng một chunk 16 token nên nhận cùng một đầu ra; chỉ vài vị trí đầu được conv phân biệt (trần ≈ 56%).
Paper (mục 3.2) cho mỗi token đọc bằng M_t đã cộng dồn cập nhật của các token trước nó trong chunk; bản này cài đúng như vậy
(khớp phép cập nhật tuần tự từng token, xem roadmap/tests/test_token_read.py). So với LMM 52,8%, TTT-LMM 99,8%, MAL 100%.

**Cài đặt:** GPU T4, bật Internet. 100 epoch, lr 1e-3, wd 0 / 0,1. Ước tính khoảng 2 giờ.
"""


def build_paper_selcopy_tr():
    files = ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py", "roadmap/b3b_mad/madlab_suite.py",
             "roadmap/b3b_mad/run_madlab.py"]
    runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.run_madlab", "--smoke", "--mem_token_read"]),
            ("Selective Copy, LMM đọc theo token", ["roadmap.b3b_mad.run_madlab", "--models", "lmm", "--tasks", "selective_copy",
                                                   "--epochs", "100", "--lrs", "1e-3", "--wds", "0.0", "0.1",
                                                   "--mem_token_read", "--out", "/kaggle/working/paper_selcopy_tr.json"])]
    build_generic("paper_selcopy_tr", PAPER_SELCOPY_TR_INTRO, files, runs,
                  pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


PAPER_T10_TR_INTRO = """
# Bảng 10 (MAD) với bộ nhớ đọc theo token trong chunk — mô hình `{model}`, tác vụ: {tasks}

Từ 13/12 bộ nhớ mặc định đọc bằng M_t đã cộng dồn cập nhật của các token trước nó trong chunk (paper mục 3.2). Bản cũ đọc bằng
trọng số đầu chunk nên token cùng chunk không thấy nhau qua bộ nhớ (LMM kẹt 52,8% ở Selective Copy). {epochs} epoch, lr 1e-3,
wd 0 / 0,1; chọn epoch và wd theo val, báo cáo test.

**Cài đặt:** GPU T4, bật Internet. Ước tính {hours}.
"""

T10_TR_PARTS = {  # tên job: (mô hình, tác vụ, epoch, giờ)
    "paper_table10_lmm_tr_a": ("lmm", ["compression", "in_context_recall", "memorization"], 200, "khoảng 5–6 giờ"),
    "paper_table10_lmm_tr_b": ("lmm", ["noisy_recall", "fuzzy_recall"], 200, "khoảng 6 giờ"),
    "paper_table10_lmm_tr_c": ("lmm", ["selective_copy"], 200, "khoảng 4 giờ"),
    "paper_table10_mal_tr": ("mal", ["compression", "in_context_recall", "noisy_recall", "fuzzy_recall", "selective_copy",
                                     "memorization"], 50, "khoảng 6–8 giờ"),
}


PAPER_FUZZY_LR_INTRO = """
# Bảng 10 — Fuzzy ICR, LMM đọc theo token: quét thêm lr {lr} (giao thức mad-lab: lr 1e-4 / 5e-4 / 1e-3)

Lần chạy lr 1e-3 (200 epoch): wd 0 → 59,6%, wd 0,1 → 83,8% (val), đều đạt đỉnh ở epoch 40 rồi tụt — LMM nhạy với
regularization và có thể cần lr nhỏ hơn. Bản này chạy lr {lr} × wd 0 / 0,1, 200 epoch; STATUS.md chọn cấu hình theo val trên
toàn bộ lưới lr × wd.

**Cài đặt:** GPU T4, bật Internet. Ước tính khoảng 3 giờ.
"""


def build_paper_fuzzy_lr():
    files = ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py", "roadmap/b3b_mad/madlab_suite.py",
             "roadmap/b3b_mad/run_madlab.py"]
    for tag, lr in (("1e4", "1e-4"), ("5e4", "5e-4")):
        name = f"paper_table10_fuzzy_lr{tag}"
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.run_madlab", "--smoke", "--mem_token_read"]),
                (f"Fuzzy ICR, LMM đọc theo token, lr {lr}", ["roadmap.b3b_mad.run_madlab", "--models", "lmm", "--tasks",
                                                             "fuzzy_recall", "--epochs", "200", "--lrs", lr, "--wds", "0.0",
                                                             "0.1", "--mem_token_read", "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_FUZZY_LR_INTRO.format(lr=lr), files, runs,
                      pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


def build_paper_t10_tr():
    files = ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py", "roadmap/b3b_mad/madlab_suite.py",
             "roadmap/b3b_mad/run_madlab.py"]
    for name, (m, tasks, ep, hours) in T10_TR_PARTS.items():
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.run_madlab", "--smoke", "--mem_token_read"]),
                (f"MAD {ep} epoch, {m}, đọc theo token", ["roadmap.b3b_mad.run_madlab", "--models", m, "--tasks", *tasks,
                                                          "--epochs", str(ep), "--lrs", "1e-3", "--wds", "0.0", "0.1",
                                                          "--mem_token_read", "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_T10_TR_INTRO.format(model=m, tasks=", ".join(tasks), epochs=ep, hours=hours), files, runs,
                      pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


PAPER_T4_SCALE_INTRO = """
# Bảng 4 — kiểm chứng quy mô: LMM, Linear, −Decay với 90M token (gấp 3 lần) và đánh giá tới 8K

Ở 30M token (θ ≤ 0,01), Linear và −Decay tốt hơn LMM đầy đủ — ngược paper. Giả thuyết: bộ nhớ sâu và decay cần nhiều dữ liệu
và chuỗi dài mới có lợi. Bản này train 3 biến thể với 90M token, cùng cấu hình còn lại, đo PPL ở 1K/2K/4K/8K (test).
Có chốt chống phân kỳ (bỏ bước hỏng, hỏng liên tiếp thì nạp lại trạng thái tốt và giảm lr) và clip grad của trạng thái bộ nhớ
ở mỗi chunk (`--mem_grad_clip 1.0`): chẩn đoán paper-grad-depth cho thấy grad lan ngược qua vòng cập nhật bộ nhớ nổ tới 1e10–1e19
khi L_M ≥ 2 (L_M = 1 thì không).

**Cài đặt:** GPU T4, bật Internet. Ước tính khoảng 7–8 giờ.
"""


def build_paper_t4_scale(name="paper_table4_scale", token_read=False):
    files = ["roadmap/b4_pretrain/prepare_data.py", "roadmap/b4_pretrain/pretrain.py",
             "roadmap/b4_pretrain/eval_ppl_length.py", "roadmap/b3_ablation/ablation_lm.py"]
    variants = ["lmm", "lmm_linear", "lmm_nodecay"]
    args = ["--data", "/tmp/data", "--seeds", "0", "--d_model", "256", "--n_layers", "4", "--heads", "8",
            "--window", "256", "--n_persist", "32", "--n_longterm", "32", "--conv_mode", "qkv", "--seq_len", "1024",
            "--batch_tokens", "16384", "--tokens", "90000000", "--lr", "1e-3", "--warmup_frac", "0.05",
            "--eval_lens", "1024", "2048", "4096", "8192", "--n_windows", "32", "--eval_tokens", "8192",
            *PAPER_FAST, "--inner_lr_cap", "0.01", "--mem_grad_clip", "1.0"]
    tr = ["--mem_token_read" if token_read else "--no-mem_token_read"]
    args += tr
    runs = [("Tạo dữ liệu giả cho smoke", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
            ("Chạy thử (bắt lỗi trước)", ["roadmap.b3_ablation.ablation_lm", "--smoke", *PAPER_FAST,
                                          "--inner_lr_cap", "0.01", "--mem_grad_clip", "1.0", *tr, "--variants", *variants]),
            prep_run("fineweb_edu", 110_000_000),
            ("Ablation 90M token", ["roadmap.b3_ablation.ablation_lm", *args, "--variants", *variants,
                                    "--out", f"/kaggle/working/{name}.json"])]
    intro = PAPER_T4_SCALE_INTRO + ("\n**Bộ nhớ đọc theo token trong chunk (`--mem_token_read`, paper mục 3.2).**\n" if token_read else "")
    build_generic(name, intro, files, runs)


def build_paper_mem_probe():
    files = ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py", "roadmap/b3b_mad/madlab_suite.py",
             "roadmap/b3b_mad/run_madlab.py", "roadmap/b3b_mad/memorization_probe.py"]
    runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.memorization_probe", "--runs", "lmm:1:1e-3",
                                          "lmm:1:1e-3:conv_rand", "--out", "/kaggle/working/probe_smoke.json"]),
            ("Memorization: 200 epoch, conv đồng nhất / ngẫu nhiên, LMM / TTT-LMM / MAL / Transformer",
             ["roadmap.b3b_mad.memorization_probe", "--runs",
              "lmm:50:1e-3", "lmm:200:1e-3", "lmm:200:1e-3:no_ttl", "lmm:50:1e-3:conv_rand", "lmm:200:1e-3:conv_rand",
              "ttt_lmm:200:1e-3", "ttt_lmm:50:1e-3:conv_rand", "mal:200:1e-3", "mal:50:1e-3:conv_rand",
              "transformer:50:1e-3", "--out", "/kaggle/working/paper_mem_probe.json"])]
    build_generic("paper_mem_probe", PAPER_MEM_PROBE_INTRO, files, runs)


PAPER_CAPACITY_INTRO = """
# Ép dung lượng bộ nhớ — biến thể: {variants}

Kiểm chứng mục 3.1 của paper: bộ nhớ sâu (LMM, MLP 2 lớp) lưu được nhiều liên kết hơn bộ nhớ tuyến tính. Ở Bảng 4 (PPL, ~20M
tham số) Linear lại tốt hơn LMM; bài này đo trực tiếp dung lượng nhớ thay vì PPL.

**Giả thuyết ghi trước khi chạy** (báo cáo mọi kết quả, kể cả khi ngược):
- H1 — truy hồi N cặp key-value (kiểu MQAR), N = 16, 32, 64, 128, 256: d_h = 128/4 = 32 nên bộ nhớ tuyến tính chỉ lưu sạch
  khoảng 32 cặp mỗi head; khi N vượt xa 32, Linear phải sụp nhanh hơn LMM.
- H2 — ghi đè (32 key, 256 lần ghi, hỏi giá trị mới nhất): −Decay không quên được liên kết cũ nên kém LMM.
- H3 — MAC / MAL / MAG ≥ LMM (thêm attention cửa sổ 32 token, ngắn hơn chuỗi nên vẫn phải dựa vào bộ nhớ).

Dữ liệu sinh mới ở mỗi bước (không học thuộc được), 5000 bước × batch 32, lr 1e-3, wd 0,1; val/test cố định 1024 mẫu, chọn
checkpoint theo val, báo test. Cùng định nghĩa biến thể với Bảng 4 (variant_cfg), d_model 128 × 2 khối, θ ≤ 0,1, clip grad
trạng thái bộ nhớ 1,0, đọc bộ nhớ theo token. Đoán mò = 1/64 ≈ 1,6%.

**Cài đặt:** GPU T4, bật Internet. Ước tính {hours}.
"""

CAPACITY_PARTS = {
    "paper_capacity_a": (["lmm", "lmm_linear"], "khoảng 4–6 giờ"),
    "paper_capacity_b": (["lmm_nodecay", "lmm_nomom"], "khoảng 4–6 giờ"),
}
# 13/12 10:15: key, key_2, key_4 chỉ còn ~5 giờ quota → tách thành job 1 biến thể, ngân sách 4,2 giờ
CAPACITY_SINGLE = {f"paper_capacity_{v.split('_')[0] if v == 'mac_lm' else v.replace('lmm_', '')}": v
                   for v in ("mac_lm", "mal", "mag", "lmm_noconv", "lmm_nopersist", "transformer")}


def build_paper_capacity():
    files = ["roadmap/b3b_mad/capacity_recall.py"]
    for name, (variants, hours) in CAPACITY_PARTS.items():
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.capacity_recall", "--smoke", "--variants", *variants]),
                ("Ép dung lượng bộ nhớ", ["roadmap.b3b_mad.capacity_recall", "--variants", *variants, "--budget_h", "10",
                                          "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_CAPACITY_INTRO.format(variants=", ".join(variants), hours=hours), files, runs)
    for name, v in CAPACITY_SINGLE.items():
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.capacity_recall", "--smoke", "--variants", v]),
                ("Ép dung lượng bộ nhớ", ["roadmap.b3b_mad.capacity_recall", "--variants", v, "--budget_h", "4.2",
                                          "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_CAPACITY_INTRO.format(variants=v, hours="khoảng 2–4 giờ (chốt 4,2 giờ)"), files, runs)


PAPER_CAPACITY40K_INTRO = """
# Ép dung lượng bộ nhớ, 40.000 bước — {variant} (chỉ kiểm H1: LMM so với Linear)

Bản 5.000 bước chưa học xong: Transformer (full attention) chỉ đạt 20% ở N = 16 và 3% ở N = 256, val còn đang tăng.
Bản này train 40.000 bước (gấp 8) trên 2 mức N = 32 (đúng bằng d_h) và N = 128 (gấp 4 lần d_h).

**Giả thuyết H1 (ghi trước khi chạy):** bộ nhớ tuyến tính (L_M = 1) là ma trận d_h × d_h mỗi head (d_h = 32) nên chỉ lưu
sạch khoảng 32 cặp; ở N = 128 Linear phải kém LMM (MLP 2 lớp) rõ hơn ở N = 32. Transformer là mốc trên (thấy cả chuỗi).
Báo cáo mọi kết quả, kể cả khi ngược.

Dữ liệu sinh mới mỗi bước, batch 32, lr 1e-3, wd 0,1; val/test cố định 1024 mẫu, chọn checkpoint theo val (20 lần đo).
d_model 128 × 2 khối, θ ≤ 0,1, clip grad trạng thái bộ nhớ 1,0, đọc bộ nhớ theo token. Đoán mò = 1/64 ≈ 1,6%.

**Cài đặt:** GPU T4, bật Internet. Ước tính {hours}.
"""

CAPACITY40K = {"paper_capacity40k_lmm": ("lmm", "khoảng 4–5 giờ"),
               "paper_capacity40k_linear": ("lmm_linear", "khoảng 3–5 giờ"),
               "paper_capacity40k_transformer": ("transformer", "khoảng 30–60 phút")}


def build_paper_capacity40k():
    files = ["roadmap/b3b_mad/capacity_recall.py"]
    for name, (v, hours) in CAPACITY40K.items():
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.b3b_mad.capacity_recall", "--smoke", "--variants", v]),
                ("Ép dung lượng bộ nhớ, 40k bước", ["roadmap.b3b_mad.capacity_recall", "--variants", v, "--levels", "cap32",
                                                    "cap128", "--steps", "40000", "--n_val_checks", "20", "--budget_h", "9",
                                                    "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_CAPACITY40K_INTRO.format(variant=v, hours=hours), files, runs)


if __name__ == "__main__":
    build_paper_mem_probe()
    build_b7()
    build_b1()
    build_probe()
    build_b4_lr()
    build_b4c_b5()
    build_b2_v2()
    build_b3_lm_v2()
    build_b3_lm_v3()
    build_b3b_v2()
    build_paper_t4()
    build_paper_fig3()
    build_paper_t10()
    build_paper_fig9()
