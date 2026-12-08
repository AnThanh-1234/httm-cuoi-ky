"""Tạo notebook Kaggle cho các bước của lộ trình: Bước 7 (Qwen + adapter, RULER), Bước 1 (throughput), Bước 3b (MAD).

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


COMMON_FILES = [
    "roadmap/__init__.py",
    "roadmap/common/__init__.py",
    "roadmap/common/env.py",
    "roadmap/common/titans_patch.py",
    "roadmap/common/stats.py",
    "roadmap/common/layers.py",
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

def run(*args):
    \"\"\"Chạy `python -m <module> <args>` trong /kaggle/working/code, in log theo thời gian thực, dừng notebook nếu lỗi.\"\"\"
    t0 = time.time()
    print(">>>", " ".join(args), flush=True)
    p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", "-m", *args], cwd="/kaggle/working/code",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print(f"mã thoát {p.returncode} | {(time.time() - t0) / 60:.1f} phút\\n", flush=True)
    assert p.returncode == 0, "lỗi, xem log phía trên"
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
    for title, argv in runs:
        cells += [md(f"### {title}"), code("run(" + ", ".join(json.dumps(x, ensure_ascii=False) for x in argv) + ")")]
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

B3B_INTRO = """
# Bước 3b: MAD (Bảng 10 của paper Titans, bản PDF NeurIPS)

Các tác vụ tổng hợp kiểu MAD: compression, in_context_recall, noisy_recall, fuzzy_recall, selective_copy, memorization.
Mô hình: lmm (Titans), ttt_lmm, transformer, swa; 3 seed; 3.000 bước mỗi lần train.

**Bộ sinh dữ liệu tự cài** theo mô tả của MAD, chưa đối chiếu code mad-lab, nên chỉ so **thứ hạng** giữa các mô hình,
không so số tuyệt đối với Bảng 10.

**Cài đặt notebook:** GPU T4, bật Internet. Ước tính khoảng 2–3 giờ.
"""


def build_b1():
    build_generic("b1_throughput", B1_INTRO, ["roadmap/b1_throughput/throughput_bench.py"], [
        ("Chạy thử cấu hình nhỏ (bắt lỗi trước)", ["roadmap.b1_throughput.throughput_bench", "--smoke"]),
        ("d_model 128, 2 lớp", ["roadmap.b1_throughput.throughput_bench"]),
        ("d_model 384, 6 lớp", ["roadmap.b1_throughput.throughput_bench", "--d_model", "384", "--n_layers", "6",
                                "--heads", "6"]),
    ])


def build_b3b():
    build_generic("b3b_mad", B3B_INTRO, ["roadmap/b3b_mad/mad_tasks.py", "roadmap/b3b_mad/run_mad.py"], [
        ("Chạy thử cấu hình nhỏ (bắt lỗi trước)", ["roadmap.b3b_mad.run_mad", "--smoke"]),
        ("MAD đầy đủ", ["roadmap.b3b_mad.run_mad"]),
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

B3_INTRO = """
# Bước 3: ablation (Bảng 4 của paper Titans, bản PDF NeurIPS), phần {part}

Biến thể trong notebook này: {variants}.

Cấu hình người dùng đã chọn (lệch paper để vừa T4): d_model 128, 2 lớp, `--mem_batch 32` (paper 16),
`--tokens_per_step 8192`, 1.500 bước, 1 seed (seed 0). Mỗi biến thể chạy một lệnh riêng và ghi một file JSON riêng
(`ablation_{part}_<biến thể>.json`), nên phiên Kaggle có chết giữa chừng thì các biến thể xong trước vẫn còn kết quả.
Ô đánh giá nào hết bộ nhớ GPU kể cả khi chạy từng chuỗi thì ghi "OOM"; lúc gộp (`--merge`) các ô đó bị bỏ qua.

**Cài đặt notebook:** GPU T4, bật Internet. Ước tính {hours}.
"""

B3_PARTS = {
    "k1": (["lmm", "lmm_linear", "ttt_lmm"], "khoảng 4–5 giờ"),
    "k2": (["lmm_noconv", "lmm_nomom", "ttt_mal"], "khoảng 4–5 giờ"),
    "k3": (["lmm_nodecay", "lmm_nopersist", "swa"], "khoảng 4–5 giờ"),
    "k4": (["mac", "mal"], "khoảng 5–7 giờ"),
    "k5": (["mag"], "khoảng 3–4 giờ"),
}
B3_FLAGS = ["--mem_batch", "32", "--tokens_per_step", "8192", "--steps", "1500", "--seeds", "0", "--max_minutes", "200"]


def build_b3():
    files = ["roadmap/common/sniah_synth.py", "roadmap/b3_ablation/ablation.py"]
    for part, (variants, hours) in B3_PARTS.items():
        runs = [("Chạy thử cấu hình nhỏ (bắt lỗi trước)",
                 ["roadmap.b3_ablation.ablation", "--smoke", "--variants", variants[0], "--part", f"{part}_smoke"])]
        for v in variants:
            runs.append((f"{v}: 1.500 bước, seed 0",
                         ["roadmap.b3_ablation.ablation", "--variants", v, *B3_FLAGS, "--part", f"{part}_{v}"]))
        build_generic(f"b3_ablation_{part}", B3_INTRO.format(part=part, variants=", ".join(variants), hours=hours),
                      files, runs)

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

B4_MODELS = {"mal": "khoảng 10–11 giờ", "ttt_mal": "khoảng 2–3 giờ", "swa": "dưới 1 giờ", "mac": "khoảng 11 giờ",
             "mag": "khoảng 10–11 giờ", "transformer": "dưới 1 giờ"}


def build_b4(models=("mal", "ttt_mal", "swa")):
    files = ["roadmap/b4_pretrain/prepare_data.py", "roadmap/b4_pretrain/pretrain.py", "roadmap/b4_pretrain/eval_ppl_length.py"]
    for m in models:
        build_generic(f"b4_pretrain_{m}", B4_INTRO.format(model=m, ds=B4_DATASET, hours=B4_MODELS.get(m, "?")), files, [
            ("Tạo dữ liệu giả cho bản chạy thử", ["roadmap.b4_pretrain.prepare_data", "--smoke"]),
            ("Chạy thử cấu hình nhỏ (bắt lỗi trước)", ["roadmap.b4_pretrain.pretrain", "--smoke", "--model", m]),
            (f"Pretrain {m}, 15M token", ["roadmap.b4_pretrain.pretrain", "--data", "/tmp/data", "--model", m,
                                          "--mem_batch", "64", "--tokens", "15000000", "--batch_tokens", "16384",
                                          "--max_minutes", "690", "--out", f"/kaggle/working/run_{m}"]),
        ], pre=("Tìm dữ liệu", B4_FIND_DATA))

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


if __name__ == "__main__":
    build_b7()
    build_b1()
    build_b3b()
    build_probe()
    build_b3()
    build_b4(("mal", "ttt_mal", "swa", "transformer"))
    build_b4_lr()
