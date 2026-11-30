# %% [markdown]
# # Bước A2 · Các trường hợp mà Titans *nên* thắng
#
# Bước A cho thấy TTT-Linear giữ needle tốt hơn Titans. Tuy nhiên thí nghiệm đó chỉ có 1 needle trong haystack dễ đoán
# (xích Markov), nên bộ nhớ tuyến tính dư dung lượng và không cần quên (Titans tự học α≈0). Notebook này dựng ba điều kiện
# mà paper dùng để giải thích lợi thế của Titans:
#
# | Phép thử | Dựng thế nào | Cơ chế được thử | Nếu paper đúng |
# |---|---|---|---|
# | **1. Quét dung lượng (MQAR)** | 8 → 512 cặp khóa–giá trị trong chuỗi 8K, hỏi 8 khóa | Memory sâu chứa nhiều hơn memory tuyến tính | Khi số cặp tăng, `linear`/`ttt_linear` sụp trước `titans` |
# | **2. Haystack văn bản thật** | 1 needle trong Wikipedia tiếng Việt thật (1.023 từ thường gặp nhất), 1K–16K | Quên giải phóng dung lượng khi haystack liên tục gây "ngạc nhiên" | Giống S-NIAH-N của paper: TTT tụt theo độ dài, Titans giữ được |
# | **3. Ghi đè (giá trị mới nhất)** | 4 khóa, mỗi khóa được gán lại U lần; hỏi giá trị **mới nhất** | Quên/ghi đè có chọn lọc | `no_decay`/TTT trả giá trị cũ (stale), Titans trả giá trị mới |
#
# So với Bước A: `dim_head = 64` cho mọi biến thể, train 2.000 bước × 16.384 token với curriculum tới 4K.
# Mini-batch của bộ nhớ: TTT cập nhật mỗi 16 token (MEM_CHUNK). Titans tính θ, momentum, α theo chunk 16 token nhưng chỉ
# cập nhật trọng số mỗi MEM_BATCH token. MEM_BATCH được dò theo GPU, ưu tiên 16. Trên T4, 16 bị OOM ở 4K nên các lượt
# A2 thực tế dùng 32 (ghi trong `config.mem_batch` của output). Biến thể được chia ra nhiều kernel (p1–p5). Mẫu test sinh
# theo seed cố định từ cùng dữ liệu, nên kết quả các kernel ghép lại vẫn so sánh theo cặp được.

# %%
import os, subprocess, sys
ON_KAGGLE = os.path.exists("/kaggle")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # giảm phân mảnh bộ nhớ GPU
if ON_KAGGLE:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "titans-pytorch==0.6.0"])

# %%
import math, json, time, random, glob, gc
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEBUG = os.environ.get("A2_DEBUG", "0") == "1"
OUT = os.environ.get("OUT_DIR", "/kaggle/working" if ON_KAGGLE else "./out_a2")
DATA_PATH = os.environ.get("DATA_PATH", "")
os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

VARIANTS = ["titans", "no_decay", "swa_only"]       # kernel 1; kernel 2 dùng ["ttt_linear", "linear", "no_momentum"]
PART = "p1"

D_MODEL, HEADS, SWA_WINDOW = 128, 2, 64             # dim_head = 64
MEM_CHUNK, MEM_BATCH = 16, 16                       # MEM_BATCH được dò lại theo bộ nhớ GPU (xem phần 3)
MEM_BATCH_CANDIDATES = [16, 32, 64]                 # ưu tiên giá trị nhỏ nhất vừa bộ nhớ ở độ dài train lớn nhất
MASK_WEIGHT = 0.5                                   # titans_mask: trọng số loss phụ dạy cổng ghi (chỉ lúc train)
SIM_OOM_TOKENS = 0                                  # chỉ để kiểm thử trên CPU: >0 thì giả lập OOM khi một lượt vượt số token này
INNER_LR_CAP, INIT_DECAY_BIAS = 0.1, -5.0
TRAIN_STEPS, LR, WARMUP = 2000, 1e-3, 100
TOKENS_PER_STEP = 16384
TRAIN_LENS = [512, 1024, 2048, 4096]
LM_WEIGHT = 0.05
MAX_MIN_PER_RUN = 270
SEEDS = [0]
N_EVAL = 100
EVAL_TOKENS = 32768
NWORD = 1024
VLEN_KV, VLEN_NIAH = 3, 7
N_QUERY = 8
EVAL_CELLS = ([("mqar", 8192, n) for n in (8, 32, 128, 512)] +
              [("niah", L, 1) for L in (1024, 2048, 4096, 8192, 16384)] +
              [("overwrite", L, u) for L in (2048, 8192) for u in (1, 4, 16)])

if DEBUG:
    D_MODEL, HEADS, SWA_WINDOW = 32, 2, 16
    TRAIN_STEPS, WARMUP, TOKENS_PER_STEP, TRAIN_LENS = 30, 5, 2048, [256, 512]
    SEEDS, N_EVAL, EVAL_TOKENS, MAX_MIN_PER_RUN, NWORD = [0], 4, 4096, 5, 128
    EVAL_CELLS = [("mqar", 1024, 8), ("mqar", 1024, 32), ("niah", 512, 1), ("niah", 1024, 1), ("overwrite", 1024, 4)]
    MEM_BATCH_CANDIDATES = [16, 32]

for _k in list(globals()):
    if _k.isupper() and os.environ.get("A2_" + _k) and _k != "DEBUG":
        globals()[_k] = json.loads(os.environ["A2_" + _k]); print("ghi đè", _k, "=", globals()[_k])
print("device:", device, "| part:", PART, "| variants:", VARIANTS)

# %% [markdown]
# ## 1. Dữ liệu: Wikipedia tiếng Việt thật làm haystack
#
# `data_vi.pt` chứa token Qwen của Wikipedia tiếng Việt. Notebook giữ lại 1.023 token thường gặp nhất, ánh xạ phần còn lại
# về một token UNK. Văn bản vẫn có phân bố Zipf và độ bất định cao, khác hẳn xích Markov của Bước A. 90% đầu dùng để
# train, 10% cuối làm haystack cho test.

# %%
PAD, KEYM, VALM, QUERY, END = range(5)
KEY0, NKEY = 16, 64
WORD0 = KEY0 + NKEY
DIG0 = WORD0 + NWORD
VOCAB = ((DIG0 + 10 + 63) // 64) * 64

def load_stream():
    if DEBUG and not DATA_PATH:
        r = np.random.default_rng(3)
        return r.zipf(1.3, size=300_000) % NWORD + WORD0
    found = [DATA_PATH] if DATA_PATH and os.path.exists(DATA_PATH) else sorted(glob.glob("/kaggle/input/**/data_vi.pt", recursive=True))
    if not found:
        raise FileNotFoundError("Cần data_vi.pt trong input")
    flat = torch.load(found[0]).reshape(-1).numpy().astype(np.int64)
    vals, counts = np.unique(flat, return_counts=True)
    top = vals[np.argsort(-counts, kind="stable")[:NWORD - 1]]
    lut = np.full(int(flat.max()) + 1, NWORD - 1, dtype=np.int64)
    lut[top] = np.arange(NWORD - 1)
    out = lut[flat]
    print(f"văn bản thật: {len(out):,} token | phủ bởi {NWORD-1} từ: {(out < NWORD - 1).mean():.1%}")
    return out + WORD0

STREAM = load_stream()
SPLIT = int(len(STREAM) * 0.9)
POOLS = {"train": STREAM[:SPLIT], "test": STREAM[SPLIT:]}

def hay(n, rng, pool):
    src = POOLS[pool]
    s = int(rng.integers(0, len(src) - n))
    return src[s:s + n].copy()

def rand_val(rng, vlen):
    return rng.integers(DIG0, DIG0 + 10, size=vlen)

def distinct_keys(rng, k):
    idx = rng.choice(NKEY * NKEY, size=k, replace=False)
    return [(KEY0 + i // NKEY, KEY0 + i % NKEY) for i in idx]

def record(key, val):
    return np.array([KEYM, *key, VALM, *val, END])

def weave(h, recs, rng, end_limit):
    """Chèn các record theo đúng thứ tự vào haystack h, trong đoạn [0, end_limit). Giữ tổng độ dài = len(h)."""
    tot = sum(len(r) for r in recs)
    base = h[:len(h) - tot]
    room = end_limit - tot
    assert room > len(recs), "chuỗi quá ngắn cho số record"
    cuts = np.sort(rng.choice(room, size=len(recs), replace=False))
    out, prev = [], 0
    for c, r in zip(cuts, recs):
        out.append(base[prev:c]); out.append(r); prev = c
    out.append(base[prev:])
    return np.concatenate(out)

def make_sample(task, L, p, rng, pool):
    """Trả về ids[L], mask[L] (vị trí token đáp án), meta (giá trị cũ của khóa được hỏi, cho phép thử ghi đè)."""
    if task == "niah":
        key = distinct_keys(rng, 1)[0]; val = rand_val(rng, VLEN_NIAH)
        qs = [(key, val, [])]
        recs = [record(key, val)]
    elif task == "mqar":
        keys = distinct_keys(rng, p); vals = [rand_val(rng, VLEN_KV) for _ in keys]
        recs = [record(k, v) for k, v in zip(keys, vals)]
        pick = rng.choice(p, size=min(N_QUERY, p), replace=False)
        qs = [(keys[i], vals[i], []) for i in pick]
    else:   # overwrite: 4 khóa, U vòng cập nhật, thứ tự thời gian được giữ
        keys = distinct_keys(rng, 4); hist = {k: [] for k in keys}; recs = []
        for _ in range(p):
            for i in rng.permutation(4):
                k = keys[i]
                v = rand_val(rng, VLEN_KV)
                while any(np.array_equal(v, o) for o in hist[k]):
                    v = rand_val(rng, VLEN_KV)
                hist[k].append(v); recs.append(record(k, v))
        pick = rng.choice(4, size=2, replace=False)
        qs = [(keys[i], hist[keys[i]][-1], hist[keys[i]][:-1]) for i in pick]
    qblocks = [np.array([QUERY, KEYM, *k, VALM, *v, END]) for k, v, _ in qs]
    qlen = sum(len(b) for b in qblocks)
    H = L - qlen
    h = weave(hay(H, rng, pool), recs, rng, H - 2 * SWA_WINDOW)
    ids = np.concatenate([h, *qblocks])
    mask = np.zeros(L, dtype=bool); spans = []; pos = H
    for (k, v, old), b in zip(qs, qblocks):
        a0 = pos + 5; mask[a0:a0 + len(v)] = True; spans.append((a0, len(v), old)); pos += len(b)
    return ids, mask, spans

def make_batch(task, L, ps, rng, pool):
    out = [make_sample(task, L, p, rng, pool) for p in ps]
    return torch.tensor(np.stack([o[0] for o in out])), torch.tensor(np.stack([o[1] for o in out])), [o[2] for o in out]

_i, _m, _s = make_batch("overwrite", 1024 if DEBUG else 2048, [4], np.random.default_rng(0), "test")
print("ví dụ overwrite, 30 token cuối:", _i[0, -30:].tolist(), "| giá trị cũ của khóa hỏi đầu:", [o.tolist() for o in _s[0][0][2]])

# %% [markdown]
# ## 2. Mô hình (dùng chung với Bước A)

# %%
from titans_pytorch import NeuralMemory

# @@INLINE ttt_core.py

# @@INLINE sniah_model.py

for v in VARIANTS:
    m = Net(v)
    state = 0
    if v == "ttt_linear": state = HEADS * (D_MODEL // HEADS) ** 2
    elif v != "swa_only":
        state = sum(p.numel() for p in m.mem.memory_model_parameters)
    print(f"{v:12s} tham số: {sum(p.numel() for p in m.parameters())/1e6:.3f}M | trạng thái memory: {state:,}")

# %% [markdown]
# ## 3. Huấn luyện trên hỗn hợp 3 phép thử

# %%
def lens_allowed(step):
    k = 1 + int(len(TRAIN_LENS) * min(1.0, 1.5 * step / max(1, TRAIN_STEPS)))
    return TRAIN_LENS[:min(k, len(TRAIN_LENS))]

def train_param(task, L, rng):
    budget = (L - N_QUERY * (VLEN_KV + 6) - 2 * SWA_WINDOW) // 2      # tối đa ~1/2 haystack là record
    if task == "mqar":
        opts = [n for n in (4, 8, 16, 32, 64, 128, 256, 512) if n * (VLEN_KV + 5) <= budget]
        return int(rng.choice(opts))
    if task == "overwrite":
        opts = [u for u in (1, 2, 4, 8, 16) if 4 * u * (VLEN_KV + 5) <= budget]
        return int(rng.choice(opts))
    return 1

def loss_fn(logits, ids, mask):
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    tgt = ids[:, 1:]
    nll = -lp.gather(-1, tgt[..., None])[..., 0]
    m = mask[:, 1:].float()
    ans = (nll * m).sum() / m.sum().clamp_min(1)
    return ans + LM_WEIGHT * nll.mean(), ans.item()

def _sim_oom(ids):
    if SIM_OOM_TOKENS and ids.numel() > SIM_OOM_TOKENS:
        raise torch.cuda.OutOfMemoryError("giả lập")

def write_mask_loss(model, ids):
    """titans_mask: BCE cân bằng giữa θ_t/cap và nhãn 'token thuộc record' (khóa, giá trị, ký hiệu). Haystack nhãn 0."""
    lr = model.write_lr; model.write_lr = None
    if lr is None:
        return 0.0
    T = ids.shape[1]
    p = (lr[..., :T] / INNER_LR_CAP).clamp(1e-4, 1 - 1e-4)
    rec = ((ids < WORD0) | (ids >= DIG0)).float()[:, None, :].expand_as(p)
    bce = -(rec * p.log() + (1 - rec) * (1 - p).log())
    return 0.5 * ((bce * rec).sum() / rec.sum().clamp_min(1) + (bce * (1 - rec)).sum() / (1 - rec).sum().clamp_min(1))

def micro_pass(model, ids, mask, scale):
    _sim_oom(ids)
    loss, ans = loss_fn(model(ids), ids, mask)
    if model.base == "titans_mask":
        loss = loss + MASK_WEIGHT * write_mask_loss(model, ids)
    (loss * scale).backward()
    return ans

PROBE = {}
def _fits(L, mem_batch):
    """Thử forward+backward của memory nặng nhất (Titans, MLP 2 lớp) với 1 chuỗi dài L. Trên CPU luôn đúng (trừ khi giả lập)."""
    global MEM_BATCH
    MEM_BATCH = mem_batch
    if device != "cuda":
        return not (SIM_OOM_TOKENS and L > SIM_OOM_TOKENS)
    ok = True
    try:
        m = Net("titans").to(device)
        ids, mask, _ = make_batch("niah", L, [1], np.random.default_rng(0), "train")
        micro_pass(m, ids.to(device), mask.to(device), 1.0)
    except torch.cuda.OutOfMemoryError:
        ok = False
    m = None; gc.collect(); torch.cuda.empty_cache()
    return ok

def choose_memory_setting():
    """Chọn MEM_BATCH nhỏ nhất vừa GPU ở độ dài train lớn nhất. Nếu không giá trị nào vừa, hạ độ dài train cho MỌI biến thể."""
    global MEM_BATCH, TRAIN_LENS
    top = max(TRAIN_LENS)
    for mb in MEM_BATCH_CANDIDATES:
        PROBE[f"mem_batch={mb},L={top}"] = _fits(top, mb)
        print("  dò bộ nhớ", f"mem_batch={mb}, L={top}:", "vừa" if PROBE[f"mem_batch={mb},L={top}"] else "OOM")
        if PROBE[f"mem_batch={mb},L={top}"]:
            MEM_BATCH = mb
            return
    MEM_BATCH = MEM_BATCH_CANDIDATES[-1]
    kept = [l for l in TRAIN_LENS if _fits(l, MEM_BATCH)]
    for l in TRAIN_LENS:
        PROBE[f"mem_batch={MEM_BATCH},L={l}"] = l in kept
    TRAIN_LENS = kept or TRAIN_LENS[:1]
    MEM_BATCH = MEM_BATCH_CANDIDATES[-1]
    print("  hạ độ dài train còn", TRAIN_LENS)

choose_memory_setting()
print("MEM_BATCH =", MEM_BATCH, "| TRAIN_LENS =", TRAIN_LENS)

def train_one(variant, seed):
    """Mọi biến thể dùng cùng batch hiệu dụng (TOKENS_PER_STEP). Khi OOM chỉ chia batch thành micro-batch nhỏ hơn rồi thử lại
    CÙNG bước. Nếu một chuỗi đơn lẻ vẫn OOM thì độ dài đó bị loại khỏi lượt train này và được ghi vào kết quả."""
    torch.manual_seed(seed); rng = np.random.default_rng(1000 + seed)
    model = Net(variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, s / TRAIN_STEPS))))
    log, t0, step = [], time.time(), 0
    micro_tokens, ooms, skipped, bad_lens = TOKENS_PER_STEP, 0, 0, set()
    for step in range(TRAIN_STEPS):
        task = ["mqar", "niah", "overwrite"][step % 3]
        allowed = [l for l in lens_allowed(step) if l not in bad_lens] or [min(TRAIN_LENS)]
        L = int(rng.choice(allowed))
        B = max(1, TOKENS_PER_STEP // L)
        ids, mask, _ = make_batch(task, L, [train_param(task, L, rng) for _ in range(B)], rng, "train")
        ans = None
        while True:
            micro = max(1, min(B, micro_tokens // L))
            opt.zero_grad(set_to_none=True)
            oom, ans = False, 0.0
            try:
                for s0 in range(0, B, micro):
                    e0 = min(B, s0 + micro)
                    ans += micro_pass(model, ids[s0:e0].to(device), mask[s0:e0].to(device), (e0 - s0) / B) * (e0 - s0) / B
            except torch.cuda.OutOfMemoryError:
                oom = True
            if not oom:
                break
            ooms += 1                                   # dọn bộ nhớ NGOÀI khối except để traceback không giữ đồ thị
            opt.zero_grad(set_to_none=True); gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
            if micro > 1:
                micro_tokens = max(L, (micro // 2) * L)
            else:
                bad_lens.add(L); ans = None
                print(f"  một chuỗi L={L} vẫn OOM → loại độ dài này khỏi lượt train")
                break
        if ans is None:
            skipped += 1; continue
        if not math.isfinite(ans):
            print("  loss không hữu hạn, bỏ batch"); skipped += 1; continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == TRAIN_STEPS - 1:
            el = (time.time() - t0) / 60
            log.append(dict(step=step, task=task, L=L, answer_loss=ans, minutes=el))
            print(f"  [{variant} s{seed}] bước {step:5d} {task:9s} L={L:5d} loss_đáp_án={ans:.3f} | micro≤{micro_tokens} token | OOM {ooms} | {el:.1f} phút")
        if (time.time() - t0) / 60 > MAX_MIN_PER_RUN:
            print(f"  dừng do hết ngân sách {MAX_MIN_PER_RUN} phút ở bước {step}"); break
    model.eval()
    return model, dict(steps_done=step + 1, effective_steps=step + 1 - skipped, skipped_steps=skipped, oom_events=ooms,
                       dropped_lens=sorted(bad_lens), final_micro_tokens=micro_tokens, minutes=(time.time() - t0) / 60, log=log)

# %% [markdown]
# ## 4. Đánh giá
#
# Mỗi câu hỏi được tính đúng khi mọi token của giá trị đều đúng theo argmax (exact match). Với phép thử ghi đè, notebook
# ghi thêm trường hợp **stale**: mô hình trả nguyên văn một giá trị *cũ* của khóa được hỏi.

# %%
def cell_key(c):
    return f"{c[0]}|{c[1]}|{c[2]}"

@torch.no_grad()
def eval_cell(model, cell):
    task, L, p = cell
    rng = np.random.default_rng(50_000 + EVAL_CELLS.index(cell) * 97)
    ok, stale = [], []
    bs = max(1, EVAL_TOKENS // L)
    for s in range(0, N_EVAL, bs):
        b = min(bs, N_EVAL - s)
        ids, mask, spans = make_batch(task, L, [p] * b, rng, "test")
        pred = model(ids.to(device)).argmax(-1).cpu()
        for i in range(b):
            for a0, n, old in spans[i]:
                guess = pred[i, a0 - 1:a0 - 1 + n].numpy()
                ok.append(int(np.array_equal(guess, ids[i, a0:a0 + n].numpy())))
                stale.append(int(any(np.array_equal(guess, o) for o in old)))
    return ok, stale

# %% [markdown]
# ## 5. Chạy các biến thể của kernel này

# %%
RAW, STALE, TRAIN_INFO = {}, {}, {}
KEEP = {}
t_all = time.time()
for variant in VARIANTS:
    RAW[variant], STALE[variant], TRAIN_INFO[variant] = {}, {}, {}
    for seed in SEEDS:
        print(f"=== {variant} · seed {seed} ===")
        model, info = train_one(variant, seed)
        TRAIN_INFO[variant][str(seed)] = info
        RAW[variant][str(seed)], STALE[variant][str(seed)] = {}, {}
        for cell in EVAL_CELLS:
            ok, st = eval_cell(model, cell)
            RAW[variant][str(seed)][cell_key(cell)] = ok
            STALE[variant][str(seed)][cell_key(cell)] = st
            print(f"  {cell_key(cell):22s} acc={np.mean(ok):.3f}" + (f" stale={np.mean(st):.3f}" if cell[0] == "overwrite" else ""))
        if seed == SEEDS[0] and variant in ("titans", "ttt_linear", "titans_lowbias", "titans_surprise", "titans_mask", "titans_hc", "titans_mask_hc"):
            KEEP[variant] = model
        else:
            del model
        if device == "cuda": torch.cuda.empty_cache()
        print(f"  tổng: {(time.time()-t_all)/60:.1f} phút")

# %% [markdown]
# ## 6. Chẩn đoán cơ chế trên văn bản thật
#
# Với mô hình `titans` và `ttt_linear` (nếu có trong kernel này), đo tốc độ ghi θ, surprise và hệ số quên α trên token
# record so với token haystack, trong phép thử 2 (văn bản thật) và phép thử 3 (ghi đè).

# %%
@torch.no_grad()
def trace(model, task, L, p, seed):
    rng = np.random.default_rng(seed)
    ids, mask, _ = make_batch(task, L, [p], rng, "test")
    model.trace = {}
    store, hk = [], None
    if model.variant != "ttt_linear":
        hk = model.mem.to_decay_factor.register_forward_hook(lambda m, i, o: store.append(o.sigmoid().detach().float().cpu()))
    model(ids.to(device))
    if hk: hk.remove()
    t = model.trace; model.trace = None
    a = ids[0].numpy()
    kind = np.where((a < WORD0) | (a >= DIG0), 1, 0)
    kind[-(int(mask[0].sum()) + 6 * (2 if task == "overwrite" else 1)):] = 2
    decay = None
    if store:
        dd = torch.cat([d.reshape(HEADS, -1) for d in store], 1).mean(0).numpy()
        decay = np.repeat(dd, MEM_CHUNK)[:len(a)]
    return dict(kind=kind.tolist(), surprise=np.asarray(t["surprise"]).tolist(), lr=np.asarray(t["lr"]).tolist(),
                decay=None if decay is None else decay.tolist(), L=L, task=task)

def gating(model, task, L, p, n=24):
    acc = {k: {"record": [], "haystack": []} for k in ("surprise", "lr", "decay")}
    for i in range(n):
        tr = trace(model, task, L, p, 900 + i); k = np.array(tr["kind"])
        for key in acc:
            if tr[key] is None: continue
            v = np.array(tr[key])[:len(k)]; kk = k[:len(v)]
            acc[key]["record"].append(v[kk == 1].mean()); acc[key]["haystack"].append(v[kk == 0].mean())
    return {key: {s: float(np.mean(x)) for s, x in d.items()} for key, d in acc.items() if d["record"]}

TL = 512 if DEBUG else 4096
GATING, TRACES = {}, {}
for v, m in KEEP.items():
    GATING[f"{v}_niah"] = gating(m, "niah", TL, 1)
    GATING[f"{v}_overwrite"] = gating(m, "overwrite", TL, 4)
    TRACES[f"{v}_overwrite"] = trace(m, "overwrite", 1024 if not DEBUG else 512, 4, 7)
    print(v, json.dumps(GATING[f"{v}_niah"]), json.dumps(GATING[f"{v}_overwrite"]))

# %% [markdown]
# ## 7. Lưu phần kết quả của kernel này
#
# Dùng `notebooks/merge_a2.py` để ghép `sniah_a2_p1.json` và `sniah_a2_p2.json` thành bảng so sánh theo cặp.

# %%
part = dict(part=PART, variants=VARIANTS, debug=DEBUG, extra=dict(mask_weight=MASK_WEIGHT, clip_calls=dict(CLIP_CALLS)),
            config=dict(d_model=D_MODEL, heads=HEADS, swa_window=SWA_WINDOW, mem_chunk=MEM_CHUNK, mem_batch=MEM_BATCH,
                        inner_lr_cap=INNER_LR_CAP, init_decay_bias=INIT_DECAY_BIAS, train_steps=TRAIN_STEPS,
                        tokens_per_step=TOKENS_PER_STEP, train_lens=TRAIN_LENS, seeds=SEEDS, n_eval=N_EVAL, nword=NWORD,
                        n_query=N_QUERY, vlen_kv=VLEN_KV, vlen_niah=VLEN_NIAH, eval_cells=[list(c) for c in EVAL_CELLS]),
            probe=PROBE, raw=RAW, stale=STALE, gating=GATING, traces=TRACES,
            train={v: {s: {k: x for k, x in d.items() if k != "log"} for s, d in TRAIN_INFO[v].items()} for v in VARIANTS},
            train_logs={v: {s: d["log"] for s, d in TRAIN_INFO[v].items()} for v in VARIANTS},
            minutes_total=(time.time() - t_all) / 60)
with open(os.path.join(OUT, f"sniah_a2_{PART}.json"), "w", encoding="utf-8") as f:
    json.dump(part, f, ensure_ascii=False)
for v in VARIANTS:
    print(v, {cell_key(c): round(float(np.mean(sum((RAW[v][s][cell_key(c)] for s in RAW[v]), []))), 3) for c in EVAL_CELLS})
print("Đã lưu:", sorted(os.listdir(OUT)), f"| {(time.time()-t_all)/60:.1f} phút")
