"""Tái hiện Bảng 1, Bảng 2, Hình 8, Hình 10 của paper Titans trên Modal (GPU H100, hoặc A100 qua TITANS_GPU), trong ngân sách nhỏ (mặc định 30 USD).

Khớp paper (mục 4.1, Phụ lục E.1, Bảng 5 dòng 170M):
- Dữ liệu FineWeb-Edu (sample-10BT), tokenizer Llama 2 32K, độ dài train 4K.
- Cỡ 170M: 12 khối, d_model 768, 16 head. Persistent memory 128 token, chunk 16, SWA window 2048, segment MAC 512.
- AdamW, weight decay 0,1, cosine, warmup. bf16.
- Đánh giá: lm-evaluation-harness (Wiki, LMB, PIQA, Hella, Wino, ARC-e/c, SIQA, BoolQ), RULER S-NIAH 2K–16K zero-shot.
Chia dữ liệu: FineWeb-Edu tách theo hash thành train / val / test (0,2% / 0,2%). Train để học; val để chọn checkpoint
(pretrain.py lưu ckpt_best.pt theo val loss); mọi con số báo cáo lấy trên test: PPL FineWeb trên test.bin, các tác vụ lm-eval
trên split đánh giá chuẩn của từng bộ (test nếu có nhãn công khai, nếu không thì validation, giống các paper được trích),
RULER sinh mẫu test mới.
Lệch paper (do ngân sách, ghi vào kết quả):
- Số token: paper 15B; ở đây tự tính từ tốc độ đo được để tổng chi phí ≤ --budget_usd (cỡ 10^8 token).
- Batch 64K token thay vì 0,5M (để có đủ số bước khi ít token); lr đỉnh 1e-3 = 3e-3 (Bảng 5) × √(64K/512K).
- Bộ nhớ Titans: FastNeuralMemory (roadmap/common/fast_memory.py), dạng song song theo chunk của mục 3.2, vì Google không
  công bố code chính thức và titans-pytorch quá chậm/tốn VRAM ở cỡ này.

Chạy (cần `pip install modal` và `modal setup` một lần):
  modal run roadmap/modal_app.py --stage prep                         # CPU, tải + token hoá FineWeb-Edu (~1 USD)
  modal run roadmap/modal_app.py --stage probe                        # vài phút GPU: đo tok/s từng mô hình
  (đổi GPU: đặt TITANS_GPU=A100-80GB cho MỌI lệnh, và chạy lại probe vì tốc độ đo được phụ thuộc GPU)
  modal run --detach roadmap/modal_app.py --stage train --budget-usd 20
  modal run --detach roadmap/modal_app.py --stage eval
  modal run roadmap/modal_app.py --stage throughput
  modal volume get titans-paper results result/paper_repro            # tải kết quả về máy
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = "titans-paper"
VOL = "/vol"
DATA = f"{VOL}/data/fineweb_llama2"
RUNS = f"{VOL}/runs"
RES = f"{VOL}/results"
# Chọn GPU bằng biến môi trường TITANS_GPU (H100 | A100-80GB | A100-40GB), vd. `TITANS_GPU=A100-80GB modal run ...`.
# Giá USD/giờ là ước tính, kiểm tra lại trên modal.com/pricing trước khi chạy.
GPU_USD_PER_H = {"H100": 3.95, "A100-80GB": 2.50, "A100-40GB": 2.10}
GPU = os.environ.get("TITANS_GPU", "H100")
assert GPU in GPU_USD_PER_H, f"TITANS_GPU phải là một trong {list(GPU_USD_PER_H)}"
USD_PER_H = GPU_USD_PER_H[GPU]
TRAIN_TIMEOUT_MIN = 8 * 60
MAX_TRAIN_MIN = TRAIN_TIMEOUT_MIN - 30   # chừa 30 phút cho khởi động, val cuối, lưu checkpoint trước khi Modal cắt

PAPER_170M = ["--d_model", "768", "--n_layers", "12", "--heads", "16", "--seq_len", "4096", "--n_longterm", "256"]
WINDOW = {"mac_lm": 512}   # MAC: segment 512; SWA của MAL/MAG: 2048 (paper E.1)
PERSIST = {"transformer": 0, "swa": 0}  # Transformer++ không có persistent memory; Titans: 128
DEFAULT_MODELS = ["transformer", "lmm", "mac_lm", "mag", "mal"]

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
# datasets < 4: datasets 4 bỏ hẳn dataset script, mà vài tác vụ lm-eval của Bảng 1 (piqa, siqa…) vẫn tải bằng script
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "numpy<2.3", "titans-pytorch==0.6.0", "datasets>=3.0,<4.0", "tokenizers>=0.20",
                 "lm_eval==0.4.13", "huggingface_hub", "einops")
    .env({"TITANS_GPU": GPU, "PYTHONIOENCODING": "utf-8", "HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "true"})
    .add_local_dir(ROOT / "roadmap", "/root/roadmap",
                   ignore=["**/out/**", "**/__pycache__/**", "kaggle/*.ipynb", "report_charts/**"])
    .add_local_dir(ROOT / "web" / "reference", "/root/web/reference", ignore=["**/*.pt", "notebooks/**"])
)


def sh(args, **kw):
    print("$", " ".join(args), flush=True)
    return subprocess.run([sys.executable, "-m", *args], cwd="/root", check=True, **kw)


def model_args(m):
    return ["--model", m, "--window", str(WINDOW.get(m, 2048)), "--n_persist", str(PERSIST.get(m, 128))]


@app.function(image=image, volumes={VOL: vol}, cpu=8, memory=16384, timeout=4 * 3600)
def prep(max_tokens: int = 1_500_000_000):
    """Token hoá sẵn 1,5B token để khi có thêm ngân sách chỉ cần tăng --tokens, không phải chuẩn bị lại dữ liệu."""
    if Path(DATA, "meta.json").exists():
        print("dữ liệu đã có:", Path(DATA, "meta.json").read_text())
        return
    sh(["roadmap.b4_pretrain.prepare_data", "--source", "fineweb_edu", "--hf_tokenizer", "llama2",
        "--max_tokens", str(max_tokens), "--val_frac", "0.002", "--test_frac", "0.002", "--long_min", "16384",
        "--out", DATA])
    vol.commit()


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=3600)
def probe(models: list[str], micro_bsz: int = 8):
    """Đo tok/s train (fwd+bwd+AdamW, bf16) ở cấu hình 170M, chuỗi 4K, micro-batch như lúc train."""
    out = {}
    for m in models:
        f = f"/tmp/probe_{m}.json"
        sh(["roadmap.b1_throughput.throughput_bench", "--models", m, *PAPER_170M[:6], "--window", str(WINDOW.get(m, 2048)),
            "--n_persist", str(PERSIST.get(m, 128)), "--lens", "4096", "--tokens", str(micro_bsz * 4096),
            "--warmup", "2", "--iters", "4", "--mem_impl", "fast", "--amp", "bf16", "--vocab", "32000", "--out", f])
        r = json.load(open(f))["results"][0]
        out[m] = dict(tok_per_s=r.get("tok_per_s", 0.0), status=r["status"], peak_gb=r.get("peak_gb"), params=r.get("params"))
        print(m, out[m], flush=True)
    Path(RES).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f"{RES}/probe_{GPU}.json", "w"), indent=1)
    vol.commit()
    return out


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=TRAIN_TIMEOUT_MIN * 60)
def train(model: str, tokens: int, max_minutes: float, lr: float = 1e-3, micro_bsz: int = 8):
    out = Path(RUNS) / model
    out.mkdir(parents=True, exist_ok=True)
    resume = ["--resume", str(out / "ckpt.pt")] if (out / "ckpt.pt").exists() else []
    sh(["roadmap.b4_pretrain.pretrain", "--data", DATA, *model_args(model), *PAPER_170M, "--mem_impl", "fast",
        "--amp", "bf16", "--tokens", str(tokens), "--batch_tokens", "65536", "--micro_bsz", str(micro_bsz),
        "--lr", str(lr), "--warmup_frac", "0.05", "--wd", "0.1", "--eval_every", "200", "--ckpt_every", "200",
        "--max_minutes", str(min(max_minutes, MAX_TRAIN_MIN)), "--out", str(out), *resume])
    vol.commit()
    return json.load(open(out / "log.json"))["step"]


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=3 * 3600)
def evaluate(model: str, ruler_n: int = 100):
    ck = f"{RUNS}/{model}/ckpt_best.pt"           # checkpoint chọn theo val, không theo test
    Path(RES).mkdir(parents=True, exist_ok=True)
    sh(["roadmap.b4_pretrain.eval_ppl_length", "--data", DATA, "--ckpts", ck, "--split", "test",
        "--lens", "1024", "2048", "4096", "8192", "16384", "--n_windows", "32", "--eval_tokens", "65536",
        "--amp", "bf16", "--out", f"{RES}/test_ppl_{model}.json"])
    sh(["roadmap.paper_eval.lm_harness", "--ckpt", ck, "--tokenizer", f"{DATA}/tokenizer.json",
        "--out", f"{RES}/table1_{model}.json"])
    vol.commit()
    sh(["roadmap.paper_eval.ruler_sniah", "--ckpts", ck, "--tokenizer", f"{DATA}/tokenizer.json", "--n", str(ruler_n),
        "--batch_tokens", "65536", "--out", f"{RES}/table2_{model}.json"])
    vol.commit()


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=3600)
def throughput():
    """Hình 8 (bộ nhớ L_M = 1..4) và Hình 10 (các mô hình) theo độ dài chuỗi, cố định 32K token mỗi batch."""
    Path(RES).mkdir(parents=True, exist_ok=True)
    common = [*PAPER_170M[:6], "--lens", "2048", "4096", "8192", "16384", "--tokens", "32768", "--warmup", "2",
              "--iters", "4", "--mem_impl", "fast", "--amp", "bf16", "--vocab", "32000"]
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "lmm_d1", "lmm_d2", "lmm_d3", "lmm_d4", "--window", "2048",
        *common, "--out", f"{RES}/fig8_throughput.json"])
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "transformer", "swa", "lmm", "mag", "mal", "ttt_lmm",
        "--window", "2048", *common, "--out", f"{RES}/fig10_throughput.json"])
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "mac_lm", "--window", "512", *common,
        "--out", f"{RES}/fig10_throughput_mac.json"])
    vol.commit()


def read_probe():
    try:
        data = b"".join(vol.read_file(f"results/probe_{GPU}.json"))
    except FileNotFoundError as error:
        raise RuntimeError(f"Chạy --stage probe với TITANS_GPU={GPU} trước khi train.") from error
    return json.loads(data)


@app.local_entrypoint()
def main(stage: str = "probe", models: str = ",".join(DEFAULT_MODELS), budget_usd: float = 20.0,
         tokens: int = 0, lr: float = 1e-3, ruler_n: int = 100):
    ms = [m for m in models.split(",") if m]
    if stage == "prep":
        prep.remote()
    elif stage == "probe":
        print(json.dumps(probe.remote(ms + ["ttt_lmm"]), indent=1))
    elif stage == "train":
        pr = read_probe()
        rates = {m: pr[m]["tok_per_s"] for m in ms}
        assert all(r > 0 for r in rates.values()), f"có mô hình OOM/chưa đo: {rates}"
        gpu_min = budget_usd / USD_PER_H * 60 * 0.9                   # chừa 10% cho khởi động, val, checkpoint
        T = tokens or int(gpu_min * 60 / sum(1 / r for r in rates.values()))
        T = T // 65536 * 65536
        plan = {m: dict(tokens=T, minutes=T / rates[m] / 60) for m in ms}
        for m in ms:
            want = plan[m]["minutes"] * 1.15 + 5
            plan[m]["max_minutes"] = min(want, MAX_TRAIN_MIN)
            if want > MAX_TRAIN_MIN:
                print(f"CẢNH BÁO {m}: cần ~{want:.0f} phút > {MAX_TRAIN_MIN} phút một lần gọi; sẽ dừng sớm và lưu "
                      f"ckpt.pt + ckpt_best.pt. Chạy lại đúng lệnh này (cùng --tokens {T}) để train tiếp từ checkpoint.")
        print(f"ngân sách {budget_usd} USD ≈ {gpu_min:.0f} phút {GPU} → mỗi mô hình {T / 1e6:.0f}M token")
        print(json.dumps(plan, indent=1))
        calls = [train.spawn(m, T, plan[m]["max_minutes"], lr) for m in ms]   # chạy song song, mỗi mô hình 1 GPU
        for m, c in zip(ms, calls):
            print(m, "xong ở bước", c.get(), flush=True)
    elif stage == "eval":
        for m, c in [(m, evaluate.spawn(m, ruler_n)) for m in ms]:
            c.get()
            print(m, "đánh giá xong", flush=True)
    elif stage == "throughput":
        throughput.remote()
    else:
        raise SystemExit(f"stage không hợp lệ: {stage}")
