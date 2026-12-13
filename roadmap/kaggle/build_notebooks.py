"""Tạo notebook Kaggle cho 2 thí nghiệm chạy trên Kaggle T4: TN1 (Bảng 10, MAD) và TN3 (Bảng 4, ablation).
TN5 (Bảng 1) chạy trên Modal: roadmap/modal_app.py.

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


# ---------------- TN3: Bảng 4, ablation trên LM ----------------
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
        "roadmap/tn3_pretrain/prepare_data.py",
        "roadmap/tn3_pretrain/pretrain.py",
        "roadmap/tn3_pretrain/eval_ppl_length.py",
        "roadmap/tn2_ablation/ablation_lm.py",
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
            ("Tạo dữ liệu giả cho smoke", ["roadmap.tn3_pretrain.prepare_data", "--smoke"]),
            (f"Chạy thử Bước 3 v3 ({part} + kiểm tra nhân quả chặt)",
             ["roadmap.tn2_ablation.ablation_lm", "--smoke", "--variants", *variants]),
            (f"Bước 3 v3 ({part}): {len(variants)} biến thể × 15M token (window=256, eval 1K/4K/8K)",
             ["roadmap.tn2_ablation.ablation_lm", *common, "--variants", *variants,
              "--out", f"/kaggle/working/ablation_lm_v3_{part}.json"]),
        ]
        build_generic(
            f"b3_ablation_lm_v3_{part}",
            B3_LM_V3_INTRO.format(part=part.upper(), variants=", ".join(variants), hours=hours),
            files, runs, pre=("Tìm dữ liệu", B4_FIND_DATA),
        )



# ---------------- TN1: Bảng 10, MAD (dữ liệu mad-lab chính thức) ----------------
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
    files = ["roadmap/tn1_mad/mad_tasks.py", "roadmap/tn1_mad/run_mad.py", "roadmap/tn1_mad/madlab_suite.py",
             "roadmap/tn1_mad/run_madlab.py"]
    for m, hours in [("transformer", "2–3 giờ"), ("swa", "2–3 giờ")]:
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.tn1_mad.run_madlab", "--smoke"]),
                (f"MAD, {m}", ["roadmap.tn1_mad.run_madlab", "--models", m, "--epochs", "50", "--lrs", "5e-4", "1e-3",
                               "--wds", "0.0", "0.1", "--out", f"/kaggle/working/paper_table10_{m}.json"])]
        build_generic(f"paper_table10_{m}", PAPER_T10_INTRO.format(model=m, hours=hours), files, runs,
                      pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


PAPER_T10_200_INTRO = """
# Bảng 10 (MAD) chạy lại 200 epoch như mad-lab, mô hình `{model}`, tác vụ: {tasks}

Lần 50 epoch cho LMM chỉ 9,7% ở Memorization; chẩn đoán (paper_mem_probe) cho thấy 200 epoch (đúng mad-lab) → 100%. Bản này
chạy 200 epoch, lr 1e-3 (lr thắng ở mọi tác vụ của lần 50 epoch), quét wd 0 / 0,1; chọn epoch và wd theo val, báo cáo test.
Chia nhiều kernel theo tác vụ để vừa giới hạn 12 giờ của Kaggle.

**Cài đặt:** GPU T4, bật Internet. Ước tính {hours}.
"""

T10_200_PARTS = {  # tên job: (mô hình, tác vụ, giờ)
    "paper_table10_ttt_lmm200": ("ttt_lmm", ["compression", "in_context_recall", "noisy_recall", "fuzzy_recall",
                                             "selective_copy", "memorization"], "khoảng 6 giờ"),
}


def build_paper_t10_200():
    files = ["roadmap/tn1_mad/mad_tasks.py", "roadmap/tn1_mad/run_mad.py", "roadmap/tn1_mad/madlab_suite.py",
             "roadmap/tn1_mad/run_madlab.py"]
    for name, (m, tasks, hours) in T10_200_PARTS.items():
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.tn1_mad.run_madlab", "--smoke"]),
                (f"MAD 200 epoch, {m}", ["roadmap.tn1_mad.run_madlab", "--models", m, "--tasks", *tasks, "--epochs", "200",
                                         "--lrs", "1e-3", "--wds", "0.0", "0.1", "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_T10_200_INTRO.format(model=m, tasks=", ".join(tasks), hours=hours), files, runs,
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
    files = ["roadmap/tn1_mad/mad_tasks.py", "roadmap/tn1_mad/run_mad.py", "roadmap/tn1_mad/madlab_suite.py",
             "roadmap/tn1_mad/run_madlab.py"]
    for tag, lr in (("1e4", "1e-4"), ("5e4", "5e-4")):
        name = f"paper_table10_fuzzy_lr{tag}"
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.tn1_mad.run_madlab", "--smoke", "--mem_token_read"]),
                (f"Fuzzy ICR, LMM đọc theo token, lr {lr}", ["roadmap.tn1_mad.run_madlab", "--models", "lmm", "--tasks",
                                                             "fuzzy_recall", "--epochs", "200", "--lrs", lr, "--wds", "0.0",
                                                             "0.1", "--mem_token_read", "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_FUZZY_LR_INTRO.format(lr=lr), files, runs,
                      pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


def build_paper_t10_tr():
    files = ["roadmap/tn1_mad/mad_tasks.py", "roadmap/tn1_mad/run_mad.py", "roadmap/tn1_mad/madlab_suite.py",
             "roadmap/tn1_mad/run_madlab.py"]
    for name, (m, tasks, ep, hours) in T10_TR_PARTS.items():
        runs = [("Chạy thử (bắt lỗi trước)", ["roadmap.tn1_mad.run_madlab", "--smoke", "--mem_token_read"]),
                (f"MAD {ep} epoch, {m}, đọc theo token", ["roadmap.tn1_mad.run_madlab", "--models", m, "--tasks", *tasks,
                                                          "--epochs", str(ep), "--lrs", "1e-3", "--wds", "0.0", "0.1",
                                                          "--mem_token_read", "--out", f"/kaggle/working/{name}.json"])]
        build_generic(name, PAPER_T10_TR_INTRO.format(model=m, tasks=", ".join(tasks), epochs=ep, hours=hours), files, runs,
                      pre=("Tải mad-lab (code chính thức của benchmark)", MADLAB_CLONE))


if __name__ == "__main__":
    build_b3_lm_v3()        # TN3
    build_paper_t10()       # TN1: Transformer, SWA (50 epoch)
    build_paper_t10_200()   # TN1: TTT-LMM 200 epoch
    build_paper_t10_tr()    # TN1: LMM (200 epoch), MAL (50 epoch) đọc theo token
    build_paper_fuzzy_lr()  # TN1: Fuzzy ICR của LMM, quét thêm lr 1e-4 / 5e-4
