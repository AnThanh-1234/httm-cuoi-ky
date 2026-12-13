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
- Batch 0,5M token và lr đỉnh 3e-3 như paper (E.1, Bảng 5); ít token nên số bước tối ưu ít hơn paper nhiều.
- Bộ nhớ Titans: FastNeuralMemory (roadmap/common/fast_memory.py), dạng song song theo chunk của mục 3.2, vì Google không
  công bố code chính thức và titans-pytorch quá chậm/tốn VRAM ở cỡ này.

Chạy (cần `pip install modal` và token: `modal setup`, hoặc đặt MODAL_TOKEN_ID / MODAL_TOKEN_SECRET):
  Với `--detach`, đợi in Function Call ID rồi có thể đóng terminal. Theo dõi bằng lệnh `modal app logs` được in kèm.
  modal run --detach roadmap/modal_app.py --stage all --budget-usd 20  # CHẠY HẾT trên Modal, đóng terminal vẫn chạy:
      prep ‖ probe ‖ throughput → chia token theo ngân sách → train 5 mô hình song song (tự resume) → đánh giá từng mô hình
      theo dõi: modal volume get titans-paper results/pipeline_status.json - ; log từng bước ở /logs trên volume
Hoặc từng bước:
  modal run roadmap/modal_app.py --stage prep                         # CPU, tải + token hoá FineWeb-Edu (~1 USD)
  modal run roadmap/modal_app.py --stage probe                        # vài phút GPU: đo tok/s từng mô hình
  (đổi GPU: đặt TITANS_GPU=A100-80GB cho MỌI lệnh, và chạy lại probe vì tốc độ đo được phụ thuộc GPU)
  modal run --detach roadmap/modal_app.py --stage train --budget-usd 20
  modal run --detach roadmap/modal_app.py --stage train --steps 100   # hoặc đặt số bước trực tiếp, không cần ngân sách
  modal run --detach roadmap/modal_app.py --stage eval
  modal run roadmap/modal_app.py --stage throughput
  modal volume get titans-paper results result/paper_repro            # tải kết quả về máy

Cấu hình nhỏ (33–40M tham số, 458 bước ~30M token mỗi mô hình):
  modal run --detach roadmap/modal_app.py --stage probe --preset small
  modal run --detach roadmap/modal_app.py --stage train --preset small --steps 458
  Train tự chuẩn bị tập FineWeb-Edu 30M token. Dùng --preset small khi chạy eval hoặc throughput.

Cấu hình tiny (9,38–10,30M tham số, tập train 100M token):
  modal run --detach roadmap/modal_app.py --stage probe --preset tiny
  modal run --detach roadmap/modal_app.py --stage train --preset tiny --tokens 100000000
Đối chứng bổ sung (chỉ chạy khi chọn tên, không thêm vào danh sách train mặc định):
  modal run --detach roadmap/modal_app.py --stage probe --preset tiny --models mamba2,deltanet,gated_deltanet
  modal run --detach roadmap/modal_app.py --stage train --preset tiny --steps 3050 --models mamba2
  modal run --detach roadmap/modal_app.py --stage table1 --preset tiny --models mamba2
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import modal

ROOT = Path(__file__).resolve().parent.parent
APP = "titans-paper"
VOL = "/vol"
DATA = f"{VOL}/data/fineweb_llama2"
RUNS = f"{VOL}/runs"
RES = f"{VOL}/results"
LOGS = f"{VOL}/logs"
# Chọn GPU bằng biến môi trường TITANS_GPU (H100 | A100-80GB | A100-40GB), vd. `TITANS_GPU=A100-80GB modal run ...`.
# Giá USD/giờ là ước tính, kiểm tra lại trên modal.com/pricing trước khi chạy.
GPU_USD_PER_H = {"H100": 3.95, "A100-80GB": 2.50, "A100-40GB": 2.10}
GPU = os.environ.get("TITANS_GPU", "H100")
assert GPU in GPU_USD_PER_H, f"TITANS_GPU phải là một trong {list(GPU_USD_PER_H)}"
USD_PER_H = GPU_USD_PER_H[GPU]
TRAIN_TIMEOUT_MIN = 8 * 60
MAX_TRAIN_MIN = TRAIN_TIMEOUT_MIN - 30   # chừa 30 phút cho khởi động, val cuối, lưu checkpoint trước khi Modal cắt

BATCH_TOKENS = 524_288        # paper E.1: batch 0,5M token (= 128 chuỗi 4K)
PAPER_LR = 3e-3               # paper Bảng 5: lr đỉnh của cỡ 170M
DEFAULT_PRESET = "paper"
WINDOW = {"mac_lm": 512}   # MAC: segment 512; SWA của MAL/MAG: 2048 (paper E.1)
PERSIST = dict.fromkeys(("transformer", "swa", "mamba2", "deltanet", "gated_deltanet"), 0)
DEFAULT_MODELS = ["transformer", "lmm", "mac_lm", "mag", "mal"]


@dataclass(frozen=True)
class TrainingPreset:
    d_model: int
    n_layers: int
    heads: int
    batch_tokens: int
    probe_micro_batches: tuple[int, ...]
    lr: float
    warmup_frac: float
    seq_len: int = 4096
    default_steps: int = 0
    train_data_tokens: int = 0

    def arch_args(self) -> list[str]:
        return ["--d_model", str(self.d_model), "--n_layers", str(self.n_layers), "--heads", str(self.heads)]


PRESETS = {
    "paper": TrainingPreset(768, 12, 16, BATCH_TOKENS, (64, 32, 16), PAPER_LR, 0.05),
    "small": TrainingPreset(384, 5, 8, 65_536, (16, 8, 4), 3e-4, 0.1,
                            default_steps=458, train_data_tokens=30_000_000),
    "tiny": TrainingPreset(128, 6, 4, 65_536, (16, 8, 4), 3e-4, 0.1,
                           default_steps=1525, train_data_tokens=100_000_000),
}

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
# datasets < 4: datasets 4 bỏ hẳn dataset script, mà vài tác vụ lm-eval của Bảng 1 (piqa, siqa…) vẫn tải bằng script
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.9,<2.10", "numpy<2.3", "titans-pytorch==0.6.0", "datasets>=3.0,<4.0", "tokenizers>=0.20",
                 "lm_eval==0.4.13", "huggingface_hub", "einops")
    .pip_install("fla-core==0.6.1")
    .env({"TITANS_GPU": GPU, "PYTHONIOENCODING": "utf-8", "HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "true"})
    .add_local_dir(ROOT / "roadmap", "/root/roadmap",
                   ignore=["**/out/**", "**/__pycache__/**", "kaggle/*.ipynb", "report_charts/**"])
    .add_local_dir(ROOT / "web" / "reference", "/root/web/reference", ignore=["**/*.pt", "notebooks/**"])
)


def sh(args, log=None):
    """Chạy `python -m args`; in ra stdout của Modal và (nếu có) ghi kèm vào file log trên volume."""
    print("$", " ".join(args), flush=True)
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
    f = open(log, "a", encoding="utf-8") if log else None
    if f:
        f.write(f"\n$ {' '.join(args)}\n")
    p = subprocess.Popen([sys.executable, "-m", *args], cwd="/root", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
        if f:
            f.write(line)
            f.flush()
    rc = p.wait()
    if f:
        f.close()
    if rc:
        raise subprocess.CalledProcessError(rc, args)


def model_args(m):
    return ["--model", m, "--window", str(WINDOW.get(m, 2048)), "--n_persist", str(PERSIST.get(m, 128))]


def preset_dir(base: str, preset: str) -> Path:
    return Path(base) if preset == DEFAULT_PRESET else Path(base, preset)


def training_dir(base: str, preset: str) -> Path:
    path = preset_dir(base, preset)
    count = PRESETS[preset].train_data_tokens
    return path / f"fineweb_{count // 1_000_000}m" if count else path


def model_training_run(preset: str, model: str) -> tuple[str, list[str]]:
    if preset == "tiny" and model == "mal":
        # Tách checkpoint của lần chạy cap=0.01 khỏi lần chạy cap=0.1.
        return "mal_cap001", ["--inner_lr_cap", "0.01"]
    if model == "mac_lm":
        return model, ["--inner_lr_cap", "0.01"]
    return model, []


PREP_TOKENS = 800_000_000   # đủ cho ngân sách train tới ~60 USD trên H100 mà không lặp dữ liệu; tăng nếu có thêm tiền


def prepare_fineweb(out: Path, max_tokens: int, log: str):
    sh(["roadmap.b4_pretrain.prepare_data", "--source", "fineweb_edu", "--hf_tokenizer", "llama2",
        "--max_tokens", str(max_tokens), "--val_frac", "0.002", "--test_frac", "0.002", "--long_min", "16384",
        "--out", str(out)], log=log)


def prepare_subset_data(preset: str):
    """Tạo một tập train uint16 theo preset và giữ các tập val/test tách riêng."""
    count = PRESETS[preset].train_data_tokens
    out = preset_dir(DATA, preset)
    meta = out / "meta.json"
    train_bytes = 2 * count
    files = ("tokenizer.json", "val.bin", "test.bin", "long_val.bin", "long_test.bin", "long_val.json", "long_test.json")
    if all((out / name).is_file() for name in (*files, "train.bin", "meta.json")):
        info = json.loads(meta.read_text(encoding="utf-8"))
        if info.get("train_tokens") == count and (out / "train.bin").stat().st_size == train_bytes:
            return info

    log = str(preset_dir(LOGS, preset) / "prep.log")
    with TemporaryDirectory() as tmp:
        source = Path(DATA)
        if (not all((source / name).is_file() for name in (*files, "train.bin", "meta.json"))
                or (source / "train.bin").stat().st_size < train_bytes):
            source = Path(tmp) / "source"
            prepare_fineweb(source, count, log)

        info = json.loads((source / "meta.json").read_text(encoding="utf-8"))
        info["source_train_tokens"] = info["train_tokens"]
        info["train_tokens"] = count
        info["train_subset"] = "first_tokens"
        info.pop("docs", None)  # số tài liệu gốc không phải của tập train đã cắt

        out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as staging:
            staged = Path(staging)
            with (source / "train.bin").open("rb") as src, (staged / "train.bin").open("wb") as dst:
                remaining = train_bytes
                while remaining:
                    chunk = src.read(min(remaining, 8 * 1024 * 1024))
                    if not chunk:
                        raise RuntimeError(f"{source / 'train.bin'} không đủ {count:,} token.")
                    dst.write(chunk)
                    remaining -= len(chunk)
            for name in files:
                shutil.copyfile(source / name, staged / name)
            (staged / "meta.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            for name in ("train.bin", *files, "meta.json"):
                (staged / name).replace(out / name)
        print(f"Tập {preset}: {count:,} token train ở {out}", flush=True)
    return info


@app.function(image=image, volumes={VOL: vol}, cpu=16, memory=32768, timeout=6 * 3600)
def prep(max_tokens: int = PREP_TOKENS, preset: str = DEFAULT_PRESET):
    """Tải FineWeb-Edu (sample-10BT) + token hoá bằng tokenizer Llama 2, chia train/val/test, ghi thẳng lên volume."""
    vol.reload()
    if PRESETS[preset].train_data_tokens:
        info = prepare_subset_data(preset)
        vol.commit()
        return info

    meta = Path(DATA, "meta.json")
    if meta.exists():
        have = json.loads(meta.read_text()).get("train_tokens", 0)
        if have >= 0.95 * max_tokens * (1 - 0.004):
            print("dữ liệu đã có trên volume:", meta.read_text())
            return json.loads(meta.read_text())
        print(f"dữ liệu trên volume chỉ có {have} token < {max_tokens}: chuẩn bị lại")
    prepare_fineweb(Path(DATA), max_tokens, f"{LOGS}/prep.log")
    vol.commit()
    return json.loads(meta.read_text())


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=2 * 3600)
def probe(models: list[str], micro_list: tuple | None = None, preset: str = DEFAULT_PRESET):
    """Kiểm tra bộ nhớ compile khớp eager trên GPU, rồi đo tok/s train (fwd+bwd+AdamW, bf16) theo preset,
    với từng micro-batch trong micro_list (chế độ tiết kiệm bộ nhớ như lúc train); giữ micro-batch nhanh nhất không OOM.
    Phần đệ quy theo chunk của bộ nhớ tốn thời gian gần như cố định mỗi bước nên micro-batch càng lớn càng nhiều tok/s."""
    cfg = PRESETS[preset]
    micro_list = cfg.probe_micro_batches if micro_list is None else micro_list
    res = preset_dir(RES, preset)
    log = str(preset_dir(LOGS, preset) / "probe.log")
    vol.reload()
    if any(m.startswith(("lmm", "mal", "mag", "mac_lm")) for m in models):
        sh(["roadmap.tests.gpu_check_fast_memory"], log=log)
    out = {}
    for m in models:
        best = dict(tok_per_s=0.0, status="OOM", micro_bsz=None)
        for mb in micro_list:
            f = str(Path(gettempdir()) / f"probe_{preset}_{m}_{mb}.json")
            try:
                sh(["roadmap.b1_throughput.throughput_bench", "--models", m, *cfg.arch_args(),
                    "--window", str(WINDOW.get(m, 2048)), "--n_persist", str(PERSIST.get(m, 128)),
                    "--lens", str(cfg.seq_len), "--tokens", str(mb * cfg.seq_len), "--warmup", "2", "--iters", "4",
                    "--mem_impl", "fast", "--amp", "bf16", "--vocab", "32000", "--mem_saving", "--out", f], log=log)
                r = json.loads(Path(f).read_text(encoding="utf-8"))["results"][0]
            except Exception as e:                                  # một cấu hình lỗi không làm hỏng cả lần đo
                r = dict(status=f"lỗi {type(e).__name__}: {e}")
                if not best["tok_per_s"]:
                    best["status"] = r["status"]
            print(m, mb, r, flush=True)
            if r.get("tok_per_s", 0.0) > best["tok_per_s"]:
                best = dict(tok_per_s=r["tok_per_s"], status=r["status"], peak_gb=r.get("peak_gb"), params=r.get("params"),
                            micro_bsz=mb)
        out[m] = best
        print(m, "→", best, flush=True)
    # Probe một nhóm nhỏ vẫn giữ các model đã đo trên cùng GPU và preset.
    previous = read_probe(preset)
    res.mkdir(parents=True, exist_ok=True)
    path = res / f"probe_{GPU}.json"
    path.write_text(json.dumps({**previous, **out}, indent=1), encoding="utf-8")
    vol.commit()
    if not any(r["tok_per_s"] > 0 for r in out.values()):
        raise RuntimeError(f"Không đo được model nào. Xem {log} để kiểm tra lỗi. Kết quả: {out}")
    return out


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=TRAIN_TIMEOUT_MIN * 60)
def train(model: str, tokens: int, max_minutes: float, lr: float | None = None, micro_bsz: int = 16,
          preset: str = DEFAULT_PRESET):
    """Một lần gọi train tối đa MAX_TRAIN_MIN phút; nếu chưa xong thì gọi lại sẽ tự resume từ ckpt.pt trên volume."""
    cfg = PRESETS[preset]
    lr = cfg.lr if lr is None else lr
    vol.reload()
    data = str(preset_dir(DATA, preset))
    run_name, memory_args = model_training_run(preset, model)
    out = training_dir(RUNS, preset) / run_name
    out.mkdir(parents=True, exist_ok=True)
    resume = ["--resume", str(out / "ckpt.pt")] if (out / "ckpt.pt").exists() else []
    try:
        sh(["roadmap.b4_pretrain.pretrain", "--data", data, *model_args(model), *cfg.arch_args(),
            "--seq_len", str(cfg.seq_len), "--n_longterm", "256", "--mem_impl", "fast", *memory_args,
            "--no-mem_token_read",   # TN5 (res/) chạy trước khi có token_read: giữ cách đọc trọng số đầu chunk để tái lập
            "--amp", "bf16", "--tokens", str(tokens), "--batch_tokens", str(cfg.batch_tokens), "--micro_bsz", str(micro_bsz),
            "--mem_saving", "--lr", str(lr), "--warmup_frac", str(cfg.warmup_frac), "--wd", "0.1", "--eval_every", "25",
            "--ckpt_every", "25",
            "--max_minutes", str(min(max_minutes, MAX_TRAIN_MIN)), "--out", str(out), *resume],
           log=str(training_dir(LOGS, preset) / f"train_{run_name}.log"))
    finally:
        vol.commit()
    lg = json.load(open(out / "log.json"))
    return dict(step=lg["step"], steps=lg["steps"], done=lg["done"], best_val=lg["log"].get("best_val"),
                skipped_steps=len(lg["log"].get("skipped_steps", [])))


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=3 * 3600, env={"TORCHDYNAMO_DISABLE": "1"})
def evaluate(model: str, ruler_n: int = 100, preset: str = DEFAULT_PRESET, table1_only: bool = False):
    vol.reload()
    data = str(preset_dir(DATA, preset))
    run_name, _ = model_training_run(preset, model)
    ck = str(training_dir(RUNS, preset) / run_name / "ckpt_best.pt")
    res = training_dir(RES, preset)
    res.mkdir(parents=True, exist_ok=True)
    log = str(training_dir(LOGS, preset) / f"eval_{run_name}.log")
    if not table1_only:
        sh(["roadmap.b4_pretrain.eval_ppl_length", "--data", data, "--ckpts", ck, "--split", "test",
            "--lens", "1024", "2048", "4096", "8192", "16384", "--n_windows", "32", "--eval_tokens", "65536",
            "--amp", "bf16", "--out", str(res / f"test_ppl_{model}.json")], log=log)
        vol.commit()
    sh(["roadmap.paper_eval.lm_harness", "--ckpt", ck, "--tokenizer", f"{data}/tokenizer.json",
        "--out", str(res / f"table1_{model}.json")], log=log)
    vol.commit()
    if table1_only:
        return
    sh(["roadmap.paper_eval.ruler_sniah", "--ckpts", ck, "--tokenizer", f"{data}/tokenizer.json", "--n", str(ruler_n),
        "--batch_tokens", "65536", "--cache", f"{VOL}/cache/ruler", "--out", str(res / f"table2_{model}.json")], log=log)
    vol.commit()


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=3600)
def throughput(preset: str = DEFAULT_PRESET, models: list[str] | None = None):
    """Hình 8 (bộ nhớ L_M = 1..4) và Hình 10 (các mô hình) theo độ dài chuỗi, cố định 32K token mỗi batch."""
    res = preset_dir(RES, preset)
    res.mkdir(parents=True, exist_ok=True)
    common = [*PRESETS[preset].arch_args(), "--lens", "2048", "4096", "8192", "16384", "--tokens", "32768", "--warmup", "2",
              "--iters", "4", "--mem_impl", "fast", "--amp", "bf16", "--vocab", "32000"]
    log = str(preset_dir(LOGS, preset) / "throughput.log")
    if models:
        for m in models:
            sh(["roadmap.b1_throughput.throughput_bench", "--models", m, "--window", str(WINDOW.get(m, 2048)),
                "--n_persist", str(PERSIST.get(m, 128)), *common, "--out", str(res / f"throughput_{m}.json")], log=log)
            vol.commit()
        return
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "lmm_d1", "lmm_d2", "lmm_d3", "lmm_d4", "--window", "2048",
        *common, "--out", str(res / "fig8_throughput.json")], log=log)
    vol.commit()
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "transformer", "swa", "lmm", "mag", "mal", "ttt_lmm",
        "--window", "2048", *common, "--out", str(res / "fig10_throughput.json")], log=log)
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "mac_lm", "--window", "512", *common,
        "--out", str(res / "fig10_throughput_mac.json")], log=log)
    vol.commit()


def plan_tokens(rates: dict, budget_usd: float, tokens: int = 0, batch_tokens: int = BATCH_TOKENS):
    """Chọn cùng số token cho mọi mô hình, theo mục tiêu cố định hoặc ngân sách GPU."""
    if tokens:
        T = tokens
    else:
        gpu_min = budget_usd / USD_PER_H * 60 * 0.9  # chừa 10% cho khởi động, val, checkpoint
        T = int(gpu_min * 60 / sum(1 / r for r in rates.values()))
    T = max(batch_tokens, T // batch_tokens * batch_tokens)
    plan = {m: dict(tokens=T, minutes=T / r / 60) for m, r in rates.items()}
    for m in plan:
        plan[m]["max_minutes"] = plan[m]["minutes"] * 1.15 + 5
    if tokens:
        gpu_min = sum(p["minutes"] for p in plan.values())
    return T, gpu_min, plan


@app.function(image=image, volumes={VOL: vol}, cpu=1, memory=2048, timeout=24 * 3600)
def pipeline(models: list[str], budget_usd: float = 20.0, tokens: int = 0, lr: float | None = None,
             ruler_n: int = 100, prep_tokens: int = PREP_TOKENS, preset: str = DEFAULT_PRESET):
    """Điều phối toàn bộ trên Modal (chạy được với `modal run --detach`, tắt máy local vẫn chạy tiếp):
    prep ‖ probe ‖ throughput → lập kế hoạch token → train song song (tự resume nếu chạm giới hạn giờ) → mô hình
    nào train xong thì đánh giá ngay (PPL test, Bảng 1, Bảng 2). Trạng thái ghi vào thư mục kết quả của preset."""
    from concurrent.futures import ThreadPoolExecutor

    import threading

    batch_tokens = PRESETS[preset].batch_tokens
    res = training_dir(RES, preset)
    lock = threading.Lock()
    status = dict(gpu=GPU, preset=preset, models=models, budget_usd=None if tokens else budget_usd,
                  started=time.strftime("%Y-%m-%d %H:%M:%S"), stages={})

    def note(key, value):
        with lock:                                            # nhiều luồng (mỗi mô hình một luồng) cùng ghi trạng thái
            status["stages"][key] = value
            print(f"[pipeline] {key}: {value}", flush=True)
            res.mkdir(parents=True, exist_ok=True)
            (res / "pipeline_status.json").write_text(
                json.dumps(status, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
            )
            vol.commit()

    c_prep = prep.spawn(prep_tokens, preset=preset)
    c_probe = probe.spawn(models, preset=preset)
    c_thr = throughput.spawn(preset, models=None if models == DEFAULT_MODELS else models)
    pr = c_probe.get()
    note("probe", pr)
    rates = {m: pr[m]["tok_per_s"] for m in models}
    bad = [m for m, r in rates.items() if not r > 0]
    if bad:
        note("lỗi", f"mô hình OOM/không đo được: {bad}; bỏ khỏi train")
        rates = {m: r for m, r in rates.items() if r > 0}
    T, gpu_min, plan = plan_tokens(rates, budget_usd, tokens, batch_tokens)
    note("plan", dict(steps_per_model=T // batch_tokens, tokens_per_model=T, gpu_minutes=round(gpu_min), per_model=plan,
                      est_usd=round(sum(p["minutes"] for p in plan.values()) / 60 * USD_PER_H, 2)))
    note("prep", c_prep.get())

    def run_model(m):
        left = plan[m]["max_minutes"]
        for rnd in range(1, 6):                               # tối đa 5 lần gọi × MAX_TRAIN_MIN phút
            r = train.remote(m, T, min(left, MAX_TRAIN_MIN), lr, pr[m].get("micro_bsz") or 16, preset)
            note(f"train_{m}", dict(round=rnd, **r))
            if r["done"]:
                break
            left = max(30.0, left - MAX_TRAIN_MIN)
        else:
            note(f"eval_{m}", "Chờ train đủ số bước")
            return
        try:
            evaluate.remote(m, ruler_n, preset)
            note(f"eval_{m}", "xong")
        except Exception as e:                                # lỗi đánh giá một mô hình không làm dừng mô hình khác
            note(f"eval_{m}", f"LỖI {type(e).__name__}: {e}")

    with ThreadPoolExecutor(len(rates)) as ex:
        list(ex.map(run_model, list(rates)))
    try:
        c_thr.get()
        note("throughput", "xong")
    except Exception as e:
        note("throughput", f"LỖI {type(e).__name__}: {e}")
    note("kết thúc", time.strftime("%Y-%m-%d %H:%M:%S"))


def read_probe(preset: str = DEFAULT_PRESET):
    vol.reload()
    path = preset_dir(RES, preset) / f"probe_{GPU}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@app.function(image=image, volumes={VOL: vol}, cpu=1, memory=2048, timeout=(TRAIN_TIMEOUT_MIN + 60) * 60)
def run_model_stage(stage: str, models: list[str], budget_usd: float, tokens: int, lr: float | None,
                    ruler_n: int, preset: str = DEFAULT_PRESET):
    """Gửi và chờ các job theo mô hình từ một hàm điều phối trên Modal."""
    if stage == "train":
        batch_tokens = PRESETS[preset].batch_tokens
        pr = read_probe(preset)
        rates = {m: pr.get(m, {}).get("tok_per_s") or 0 for m in models}
        bad = [m for m, rate in rates.items() if not math.isfinite(rate) or rate <= 0]
        if bad:
            raise RuntimeError(f"Thiếu kết quả probe hợp lệ trên {GPU}. Chạy lại trong cùng workspace: "
                               f"modal run --detach roadmap/modal_app.py --stage probe --preset {preset} "
                               f"--models {','.join(bad)}")
        if PRESETS[preset].train_data_tokens:
            prep.remote(preset=preset)
        T, gpu_min, plan = plan_tokens(rates, budget_usd, tokens, batch_tokens)
        steps = T // batch_tokens
        for m in models:
            want = plan[m]["max_minutes"]
            plan[m]["max_minutes"] = min(want, MAX_TRAIN_MIN)
            if want > MAX_TRAIN_MIN:
                print(f"CẢNH BÁO {m}: cần ~{want:.0f} phút > {MAX_TRAIN_MIN} phút một lần gọi; sẽ dừng sớm và lưu "
                      f"ckpt.pt + ckpt_best.pt. Chạy lại với cùng mục tiêu {steps} bước để tiếp tục.")
        if tokens:
            print(f"Mục tiêu mỗi mô hình: {steps} bước ({T:,} token). "
                  f"Ước tính tổng thời gian train: {gpu_min:.0f} phút {GPU}.", flush=True)
        else:
            print(f"ngân sách {budget_usd} USD ≈ {gpu_min:.0f} phút {GPU} → mỗi mô hình "
                  f"{steps} bước ({T:,} token)", flush=True)
        print(json.dumps(plan, indent=1))
        calls = [train.spawn(m, T, plan[m]["max_minutes"], lr, pr[m].get("micro_bsz") or 16, preset) for m in models]
        for m, c in zip(models, calls):
            print(m, "xong ở bước", c.get(), flush=True)
        return

    calls = [evaluate.spawn(m, ruler_n, preset, table1_only=stage == "table1") for m in models]
    for m, c in zip(models, calls):
        c.get()
        print(m, "đánh giá xong", flush=True)


@app.local_entrypoint()
def main(stage: str = "all", models: str = "", budget_usd: float | None = None,
         tokens: int = 0, lr: float | None = None, ruler_n: int = 100, steps: int | None = None,
         preset: str = DEFAULT_PRESET):
    from click import get_current_context

    if preset not in PRESETS:
        raise SystemExit(f"--preset phải là một trong: {', '.join(PRESETS)}.")
    cfg = PRESETS[preset]
    if steps is not None:
        if steps < 1:
            raise SystemExit("--steps phải là số nguyên dương.")
        if stage not in ("train", "all"):
            raise SystemExit("--steps chỉ dùng với --stage train hoặc all.")
        if tokens:
            raise SystemExit("Chỉ truyền một trong hai cờ --steps và --tokens.")
        tokens = steps * cfg.batch_tokens
    elif stage in ("train", "all") and not tokens and budget_usd is None:
        tokens = cfg.default_steps * cfg.batch_tokens
    budget_usd = 20.0 if budget_usd is None else budget_usd

    ms = list(dict.fromkeys(m.strip() for m in models.split(",") if m.strip())) if models else DEFAULT_MODELS.copy()
    if not ms or any(not m.isidentifier() for m in ms):
        raise SystemExit("--models cần danh sách tên model cách nhau bằng dấu phẩy.")
    kwargs = {"preset": preset}
    if stage == "all":
        job, args = pipeline, (ms, budget_usd, tokens, lr, ruler_n)
    elif stage == "prep":
        job, args = prep, ()
    elif stage in ("probe", "bench"):
        if stage == "probe" and not models:
            ms.append("ttt_lmm")
        job, args = probe, (ms,)
    elif stage in ("train", "eval", "table1"):
        job, args = run_model_stage, (stage, ms, budget_usd, tokens, lr, ruler_n)
    elif stage == "throughput":
        job, args = throughput, ()
        if models:
            kwargs["models"] = ms
    else:
        raise SystemExit(f"stage không hợp lệ: {stage}")

    # Cờ --detach thuộc lệnh cha `modal run`, còn --stage thuộc entrypoint này.
    context = get_current_context(silent=True)
    if context is not None and context.parent is not None and context.parent.params.get("detach", False):
        call = job.spawn(*args, **kwargs)
        print(f"Submitted stage {stage}. Function Call ID: {call.object_id}", flush=True)
        print(f"Follow logs: modal app logs -f {app.app_id}", flush=True)
        return

    result = job.remote(*args, **kwargs)
    if stage in ("probe", "bench"):
        print(json.dumps(result, indent=1))
