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
PAPER_170M = ["--d_model", "768", "--n_layers", "12", "--heads", "16", "--seq_len", "4096", "--n_longterm", "256"]
WINDOW = {"mac_lm": 512}   # MAC: segment 512; SWA của MAL/MAG: 2048 (paper E.1)
PERSIST = {"transformer": 0, "swa": 0}  # Transformer++ không có persistent memory; Titans: 128
DEFAULT_MODELS = ["transformer", "lmm", "mac_lm", "mag", "mal"]

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
# datasets < 4: datasets 4 bỏ hẳn dataset script, mà vài tác vụ lm-eval của Bảng 1 (piqa, siqa…) vẫn tải bằng script
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.9,<2.10", "numpy<2.3", "titans-pytorch==0.6.0", "datasets>=3.0,<4.0", "tokenizers>=0.20",
                 "lm_eval==0.4.13", "huggingface_hub", "einops")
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


PREP_TOKENS = 800_000_000   # đủ cho ngân sách train tới ~60 USD trên H100 mà không lặp dữ liệu; tăng nếu có thêm tiền


@app.function(image=image, volumes={VOL: vol}, cpu=16, memory=32768, timeout=6 * 3600)
def prep(max_tokens: int = PREP_TOKENS):
    """Tải FineWeb-Edu (sample-10BT) + token hoá bằng tokenizer Llama 2, chia train/val/test, ghi thẳng lên volume."""
    vol.reload()
    meta = Path(DATA, "meta.json")
    if meta.exists():
        have = json.loads(meta.read_text()).get("train_tokens", 0)
        if have >= 0.95 * max_tokens * (1 - 0.004):
            print("dữ liệu đã có trên volume:", meta.read_text())
            return json.loads(meta.read_text())
        print(f"dữ liệu trên volume chỉ có {have} token < {max_tokens}: chuẩn bị lại")
    sh(["roadmap.b4_pretrain.prepare_data", "--source", "fineweb_edu", "--hf_tokenizer", "llama2",
        "--max_tokens", str(max_tokens), "--val_frac", "0.002", "--test_frac", "0.002", "--long_min", "16384",
        "--out", DATA], log=f"{LOGS}/prep.log")
    vol.commit()
    return json.loads(meta.read_text())


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=2 * 3600)
def probe(models: list[str], micro_list: tuple = (64, 32, 16)):
    """Kiểm tra bộ nhớ compile khớp eager trên GPU, rồi đo tok/s train (fwd+bwd+AdamW, bf16) ở cấu hình 170M, chuỗi 4K,
    với từng micro-batch trong micro_list (chế độ tiết kiệm bộ nhớ như lúc train); giữ micro-batch nhanh nhất không OOM.
    Phần đệ quy theo chunk của bộ nhớ tốn thời gian gần như cố định mỗi bước nên micro-batch càng lớn càng nhiều tok/s."""
    vol.reload()
    sh(["roadmap.tests.gpu_check_fast_memory"], log=f"{LOGS}/probe.log")
    out = {}
    for m in models:
        best = dict(tok_per_s=0.0, status="OOM", micro_bsz=None)
        for mb in micro_list:
            f = f"/tmp/probe_{m}_{mb}.json"
            try:
                sh(["roadmap.b1_throughput.throughput_bench", "--models", m, *PAPER_170M[:6],
                    "--window", str(WINDOW.get(m, 2048)), "--n_persist", str(PERSIST.get(m, 128)), "--lens", "4096",
                    "--tokens", str(mb * 4096), "--warmup", "2", "--iters", "4", "--mem_impl", "fast", "--amp", "bf16",
                    "--vocab", "32000", "--mem_saving", "--out", f], log=f"{LOGS}/probe.log")
                r = json.load(open(f))["results"][0]
            except Exception as e:                                  # một cấu hình lỗi không làm hỏng cả lần đo
                r = dict(status=f"lỗi {type(e).__name__}")
            print(m, mb, r, flush=True)
            if r.get("tok_per_s", 0.0) > best["tok_per_s"]:
                best = dict(tok_per_s=r["tok_per_s"], status=r["status"], peak_gb=r.get("peak_gb"), params=r.get("params"),
                            micro_bsz=mb)
        out[m] = best
        print(m, "→", best, flush=True)
    Path(RES).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(f"{RES}/probe_{GPU}.json", "w"), indent=1)
    vol.commit()
    return out


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=TRAIN_TIMEOUT_MIN * 60)
def train(model: str, tokens: int, max_minutes: float, lr: float = PAPER_LR, micro_bsz: int = 16):
    """Một lần gọi train tối đa MAX_TRAIN_MIN phút; nếu chưa xong thì gọi lại sẽ tự resume từ ckpt.pt trên volume."""
    vol.reload()
    out = Path(RUNS) / model
    out.mkdir(parents=True, exist_ok=True)
    resume = ["--resume", str(out / "ckpt.pt")] if (out / "ckpt.pt").exists() else []
    try:
        sh(["roadmap.b4_pretrain.pretrain", "--data", DATA, *model_args(model), *PAPER_170M, "--mem_impl", "fast",
            "--amp", "bf16", "--tokens", str(tokens), "--batch_tokens", str(BATCH_TOKENS), "--micro_bsz", str(micro_bsz),
            "--mem_saving", "--lr", str(lr), "--warmup_frac", "0.05", "--wd", "0.1", "--eval_every", "25",
            "--ckpt_every", "25",
            "--max_minutes", str(min(max_minutes, MAX_TRAIN_MIN)), "--out", str(out), *resume],
           log=f"{LOGS}/train_{model}.log")
    finally:
        vol.commit()
    lg = json.load(open(out / "log.json"))
    return dict(step=lg["step"], steps=lg["steps"], done=lg["done"], best_val=lg["log"].get("best_val"))


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=3 * 3600)
def evaluate(model: str, ruler_n: int = 100):
    vol.reload()
    ck = f"{RUNS}/{model}/ckpt_best.pt"           # checkpoint chọn theo val, không theo test
    Path(RES).mkdir(parents=True, exist_ok=True)
    log = f"{LOGS}/eval_{model}.log"
    sh(["roadmap.b4_pretrain.eval_ppl_length", "--data", DATA, "--ckpts", ck, "--split", "test",
        "--lens", "1024", "2048", "4096", "8192", "16384", "--n_windows", "32", "--eval_tokens", "65536",
        "--amp", "bf16", "--out", f"{RES}/test_ppl_{model}.json"], log=log)
    vol.commit()
    sh(["roadmap.paper_eval.lm_harness", "--ckpt", ck, "--tokenizer", f"{DATA}/tokenizer.json",
        "--out", f"{RES}/table1_{model}.json"], log=log)
    vol.commit()
    sh(["roadmap.paper_eval.ruler_sniah", "--ckpts", ck, "--tokenizer", f"{DATA}/tokenizer.json", "--n", str(ruler_n),
        "--batch_tokens", "65536", "--cache", f"{VOL}/cache/ruler", "--out", f"{RES}/table2_{model}.json"], log=log)
    vol.commit()


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, timeout=3600)
def throughput():
    """Hình 8 (bộ nhớ L_M = 1..4) và Hình 10 (các mô hình) theo độ dài chuỗi, cố định 32K token mỗi batch."""
    Path(RES).mkdir(parents=True, exist_ok=True)
    common = [*PAPER_170M[:6], "--lens", "2048", "4096", "8192", "16384", "--tokens", "32768", "--warmup", "2",
              "--iters", "4", "--mem_impl", "fast", "--amp", "bf16", "--vocab", "32000"]
    log = f"{LOGS}/throughput.log"
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "lmm_d1", "lmm_d2", "lmm_d3", "lmm_d4", "--window", "2048",
        *common, "--out", f"{RES}/fig8_throughput.json"], log=log)
    vol.commit()
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "transformer", "swa", "lmm", "mag", "mal", "ttt_lmm",
        "--window", "2048", *common, "--out", f"{RES}/fig10_throughput.json"], log=log)
    sh(["roadmap.b1_throughput.throughput_bench", "--models", "mac_lm", "--window", "512", *common,
        "--out", f"{RES}/fig10_throughput_mac.json"], log=log)
    vol.commit()


def plan_tokens(rates: dict, budget_usd: float, tokens: int = 0):
    """Chia ngân sách GPU: mọi mô hình train CÙNG số token T (so sánh công bằng như paper), T = phút GPU / Σ(1/tốc độ)."""
    gpu_min = budget_usd / USD_PER_H * 60 * 0.9                   # chừa 10% cho khởi động, val, checkpoint
    T = tokens or int(gpu_min * 60 / sum(1 / r for r in rates.values()))
    T = max(BATCH_TOKENS, T // BATCH_TOKENS * BATCH_TOKENS)
    plan = {m: dict(tokens=T, minutes=T / r / 60) for m, r in rates.items()}
    for m in plan:
        plan[m]["max_minutes"] = plan[m]["minutes"] * 1.15 + 5
    return T, gpu_min, plan


@app.function(image=image, volumes={VOL: vol}, cpu=1, memory=2048, timeout=24 * 3600)
def pipeline(models: list[str], budget_usd: float = 20.0, tokens: int = 0, lr: float = PAPER_LR, ruler_n: int = 100,
             prep_tokens: int = PREP_TOKENS):
    """Điều phối toàn bộ trên Modal (chạy được với `modal run --detach`, tắt máy local vẫn chạy tiếp):
    prep ‖ probe ‖ throughput → chia token theo ngân sách → train song song (tự resume nếu chạm giới hạn giờ) → mô hình
    nào train xong thì đánh giá ngay (PPL test, Bảng 1, Bảng 2). Trạng thái ghi ở /vol/results/pipeline_status.json."""
    from concurrent.futures import ThreadPoolExecutor

    import threading

    lock = threading.Lock()
    status = dict(gpu=GPU, models=models, budget_usd=budget_usd, started=time.strftime("%Y-%m-%d %H:%M:%S"), stages={})

    def note(key, value):
        with lock:                                            # nhiều luồng (mỗi mô hình một luồng) cùng ghi trạng thái
            status["stages"][key] = value
            print(f"[pipeline] {key}: {value}", flush=True)
            Path(RES).mkdir(parents=True, exist_ok=True)
            json.dump(status, open(f"{RES}/pipeline_status.json", "w"), indent=1, ensure_ascii=False, default=str)
            vol.commit()

    c_prep = prep.spawn(prep_tokens)
    c_probe = probe.spawn(models + (["ttt_lmm"] if "ttt_lmm" not in models else []))
    c_thr = throughput.spawn()
    pr = c_probe.get()
    note("probe", pr)
    rates = {m: pr[m]["tok_per_s"] for m in models}
    bad = [m for m, r in rates.items() if not r > 0]
    if bad:
        note("lỗi", f"mô hình OOM/không đo được: {bad}; bỏ khỏi train")
        rates = {m: r for m, r in rates.items() if r > 0}
    T, gpu_min, plan = plan_tokens(rates, budget_usd, tokens)
    note("plan", dict(tokens_per_model=T, gpu_minutes=round(gpu_min), per_model=plan,
                      est_usd=round(sum(p["minutes"] for p in plan.values()) / 60 * USD_PER_H, 2)))
    note("prep", c_prep.get())

    def run_model(m):
        left = plan[m]["max_minutes"]
        for rnd in range(1, 6):                               # tối đa 5 lần gọi × MAX_TRAIN_MIN phút
            r = train.remote(m, T, min(left, MAX_TRAIN_MIN), lr, pr[m].get("micro_bsz") or 16)
            note(f"train_{m}", dict(round=rnd, **r))
            if r["done"]:
                break
            left = max(30.0, left - MAX_TRAIN_MIN)
        try:
            evaluate.remote(m, ruler_n)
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


def read_probe():
    vol.reload()
    try:
        data = Path(RES, f"probe_{GPU}.json").read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise RuntimeError(f"Chạy --stage probe với TITANS_GPU={GPU} trước khi train.") from error
    return json.loads(data)


@app.function(image=image, volumes={VOL: vol}, cpu=1, memory=2048, timeout=(TRAIN_TIMEOUT_MIN + 60) * 60)
def run_model_stage(stage: str, models: list[str], budget_usd: float, tokens: int, lr: float, ruler_n: int):
    """Gửi và chờ các job theo mô hình từ một hàm điều phối trên Modal."""
    if stage == "train":
        pr = read_probe()
        rates = {m: pr[m]["tok_per_s"] for m in models}
        assert all(r > 0 for r in rates.values()), f"có mô hình OOM/chưa đo: {rates}"
        T, gpu_min, plan = plan_tokens(rates, budget_usd, tokens)
        for m in models:
            want = plan[m]["max_minutes"]
            plan[m]["max_minutes"] = min(want, MAX_TRAIN_MIN)
            if want > MAX_TRAIN_MIN:
                print(f"CẢNH BÁO {m}: cần ~{want:.0f} phút > {MAX_TRAIN_MIN} phút một lần gọi; sẽ dừng sớm và lưu "
                      f"ckpt.pt + ckpt_best.pt. Chạy lại đúng lệnh này (cùng --tokens {T}) để train tiếp từ checkpoint.")
        print(f"ngân sách {budget_usd} USD ≈ {gpu_min:.0f} phút {GPU} → mỗi mô hình {T / 1e6:.0f}M token")
        print(json.dumps(plan, indent=1))
        calls = [train.spawn(m, T, plan[m]["max_minutes"], lr, pr[m].get("micro_bsz") or 16) for m in models]
        for m, c in zip(models, calls):
            print(m, "xong ở bước", c.get(), flush=True)
        return

    calls = [evaluate.spawn(m, ruler_n) for m in models]
    for m, c in zip(models, calls):
        c.get()
        print(m, "đánh giá xong", flush=True)


@app.local_entrypoint()
def main(stage: str = "all", models: str = ",".join(DEFAULT_MODELS), budget_usd: float = 20.0,
         tokens: int = 0, lr: float = PAPER_LR, ruler_n: int = 100):
    from click import get_current_context

    ms = [m.strip() for m in models.split(",") if m.strip()]
    if stage == "all":
        job, args = pipeline, (ms, budget_usd, tokens, lr, ruler_n)
    elif stage == "prep":
        job, args = prep, ()
    elif stage in ("probe", "bench"):
        if stage == "probe" and "ttt_lmm" not in ms:
            ms.append("ttt_lmm")
        job, args = probe, (ms,)
    elif stage in ("train", "eval"):
        job, args = run_model_stage, (stage, ms, budget_usd, tokens, lr, ruler_n)
    elif stage == "throughput":
        job, args = throughput, ()
    else:
        raise SystemExit(f"stage không hợp lệ: {stage}")

    # Cờ --detach thuộc lệnh cha `modal run`, còn --stage thuộc entrypoint này.
    context = get_current_context(silent=True)
    if context is not None and context.parent is not None and context.parent.params.get("detach", False):
        call = job.spawn(*args)
        print(f"Submitted stage {stage}. Function Call ID: {call.object_id}", flush=True)
        print(f"Follow logs: modal app logs -f {app.app_id}", flush=True)
        return

    result = job.remote(*args)
    if stage in ("probe", "bench"):
        print(json.dumps(result, indent=1))
