# %% [markdown]
# # Bước A · Kiểm chứng cơ chế Neural Memory của Titans trên S-NIAH (không dùng Qwen)
#
# Notebook này kiểm tra **cơ chế** mà paper *Titans: Learning to Memorize at Test Time* dựa vào. Bộ nhớ học lúc test bằng
# gradient của `‖M(k)−v‖²`, có momentum (surprise quá khứ) và weight decay (quên có kiểm soát). Câu hỏi là cơ chế này có
# giữ được một "needle" qua haystack dài hay không.
#
# Thiết kế bám theo §4.3 (bảng 2, S-NIAH của RULER) và §4.5 (bảng 4, ablation) của paper, ở quy mô nhỏ:
#
# | Paper | Notebook này |
# |---|---|
# | S-NIAH-PK / N / W, độ dài 2K–16K | `pk` (passkey trong nhiễu lặp), `n` (số 7 chữ số trong "văn bản"), `w` (chuỗi kiểu UUID), thêm `mk` (4 needle cạnh tranh) · 1K–16K |
# | Neural memory (LMM) so với TTT, Mamba2, DeltaNet | `titans` so với `ttt_linear`, và một mô hình đối chứng `swa_only` không có bộ nhớ dài hạn |
# | Ablation: memory tuyến tính, bỏ momentum, bỏ weight decay | `linear`, `no_momentum`, `no_decay` |
# | Mô hình 170M–1.3B, train 15B+ token | Mô hình ~0,5M tham số, train tổng hợp vài chục triệu token |
#
# Mọi biến thể dùng chung kiến trúc `SWA → Memory → SWA` (sliding-window attention, cửa sổ 64 token). Needle luôn cách câu
# hỏi hơn 2 cửa sổ, nên **chỉ bộ nhớ dài hạn mới mang được needle tới câu hỏi**. `swa_only` cho mức nền bằng 0.
#
# Kết quả chứng minh cơ chế, **không** tái hiện con số tuyệt đối của paper.

# %%
import os, subprocess, sys
ON_KAGGLE = os.path.exists("/kaggle")
if ON_KAGGLE:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "titans-pytorch==0.6.0"])

# %%
import math, json, time, random, csv
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEBUG = os.environ.get("SNIAH_DEBUG", "0") == "1"
OUT = os.environ.get("OUT_DIR", "/kaggle/working" if ON_KAGGLE else "./out_sniah")
os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Mô hình (giống nhau cho mọi biến thể) ----
D_MODEL, HEADS, SWA_WINDOW = 128, 4, 64
MEM_CHUNK = 16          # chunk của paper: decay/momentum/lr tính theo chunk 16 token
MEM_BATCH = 64          # mini-batch GD: gradient (surprise) tính theo trọng số đầu mỗi 64 token
INNER_LR_CAP = 0.1      # trần learning rate bên trong (θ_t = cap·sigmoid(·))
INIT_DECAY_BIAS = -5.0  # α_t ban đầu ≈ 0,0067; được học theo dữ liệu

# ---- Train ----
TRAIN_STEPS, LR, WARMUP = 3000, 1e-3, 150
TOKENS_PER_STEP = 16384
TRAIN_LENS = [256, 512, 1024, 2048, 4096]   # curriculum: mở dần độ dài (paper train ở 4K)
LM_WEIGHT = 0.05                              # loss LM phụ trên toàn chuỗi
MAX_MIN_PER_RUN = 35

# ---- Đánh giá ----
EVAL_LENS = [1024, 2048, 4096, 8192, 16384]
N_EVAL = 200
EVAL_TOKENS = 32768     # số token mỗi batch đánh giá
TASKS = ["pk", "n", "w", "mk"]
VARIANTS = ["titans", "linear", "no_momentum", "no_decay", "ttt_linear", "swa_only"]
SEEDS = [0, 1]

if DEBUG:
    D_MODEL, HEADS, SWA_WINDOW, MEM_BATCH = 32, 2, 16, 32
    TRAIN_STEPS, WARMUP, TOKENS_PER_STEP = 40, 5, 2048
    TRAIN_LENS, EVAL_LENS, N_EVAL, EVAL_TOKENS = [128, 256], [256, 512], 8, 4096
    SEEDS, MAX_MIN_PER_RUN = [0], 5

# Ghi đè bất kỳ hằng số nào bằng biến môi trường SNIAH_<TÊN>=<json>, ví dụ SNIAH_VARIANTS='["titans"]'
for _k in list(globals()):
    if _k.isupper() and os.environ.get("SNIAH_" + _k) and _k != "DEBUG":
        globals()[_k] = json.loads(os.environ["SNIAH_" + _k]); print("ghi đè", _k, "=", globals()[_k])

print("device:", device, "| DEBUG:", DEBUG, "| out:", OUT)

# %% [markdown]
# ## 1. Dữ liệu S-NIAH tổng hợp
#
# Từ vựng gồm các token đặc biệt, 64 token khóa, 256 "từ" cho văn bản, 16 token nhiễu, 10 chữ số và 16 ký tự hex.
#
# - Needle: `NEEDLE KEY k1 k2 VAL v1 … vm END`. Câu hỏi ở cuối chuỗi: `QUERY KEY k1 k2 VAL`, sau đó mô hình phải sinh `v1 … vm`.
# - `pk`: haystack là một câu nhiễu lặp lại (như "The grass is green…" của RULER), giá trị là 5 chữ số.
# - `n`: haystack là văn bản sinh từ xích Markov trên 256 từ, giá trị là 7 chữ số (như "magic number" của RULER).
# - `w`: cùng haystack văn bản, giá trị là 8 ký tự hex (giống UUID).
# - `mk`: như `n` nhưng có 4 needle khác khóa. Câu hỏi chọn một khóa, 3 needle còn lại là distractor cạnh tranh.
#
# Độ sâu của needle được lấy đều trong haystack, trừ `2·SWA_WINDOW` token cuối. Như vậy attention cục bộ không thể nhìn thấy needle.

# %%
PAD, NEEDLE, KEYM, VALM, QUERY, END = range(6)
KEY0, NKEY = 16, 64
WORD0, NWORD = KEY0 + NKEY, 256
NOISE0, NNOISE = WORD0 + NWORD, 16
DIG0, HEX0 = NOISE0 + NNOISE, NOISE0 + NNOISE + 10
VOCAB = 384
VALUE_SPEC = {"pk": (DIG0, 10, 5), "n": (DIG0, 10, 7), "w": (HEX0, 16, 8), "mk": (DIG0, 10, 7)}
N_NEEDLES = {"pk": 1, "n": 1, "w": 1, "mk": 4}
NOISE_SENT = np.arange(NOISE0, NOISE0 + NNOISE)

def _build_essay(n_tokens, seed=7):
    """Văn bản giả: xích Markov bậc 1, mỗi từ có 8 từ kế tiếp với xác suất kiểu Zipf (cố định theo seed)."""
    r = np.random.default_rng(seed)
    succ = r.integers(0, NWORD, size=(NWORD, 8))
    p = 1.0 / np.arange(1, 9); p /= p.sum()
    choice = r.choice(8, size=n_tokens, p=p)
    out = np.empty(n_tokens, dtype=np.int64); w = 0
    for i in range(n_tokens):
        w = succ[w, choice[i]]; out[i] = w
    return out + WORD0

ESSAY = _build_essay(400_000 if DEBUG else 4_000_000)

def make_sample(task, L, rng):
    """Trả về (ids[L], answer_mask[L]) với answer_mask đánh dấu vị trí cần dự đoán token giá trị (dịch 1 như LM)."""
    v0, nv, vlen = VALUE_SPEC[task]
    k = N_NEEDLES[task]
    keys = set()
    while len(keys) < k:
        keys.add(tuple(rng.integers(KEY0, KEY0 + NKEY, size=2)))
    keys = list(keys)
    vals = [rng.integers(v0, v0 + nv, size=vlen) for _ in range(k)]
    tgt = int(rng.integers(0, k))
    query = np.array([QUERY, KEYM, *keys[tgt], VALM])
    answer = vals[tgt]
    tail = len(query) + vlen + 1
    H = L - tail
    if task == "pk":
        hay = np.resize(NOISE_SENT, H)
    else:
        s = int(rng.integers(0, len(ESSAY) - H))
        hay = ESSAY[s:s + H].copy()
    needles = [np.array([NEEDLE, KEYM, *keys[i], VALM, *vals[i], END]) for i in range(k)]
    nl = len(needles[0])
    limit = H - 2 * SWA_WINDOW - nl
    assert limit > k * nl, f"L={L} quá ngắn"
    # chọn vị trí không chồng nhau
    while True:
        pos = np.sort(rng.integers(0, limit, size=k))
        if k == 1 or np.all(np.diff(pos) > nl):
            break
    order = rng.permutation(k)
    for p, i in zip(pos, order):
        hay[p:p + nl] = needles[i]
    ids = np.concatenate([hay, query, answer, [END]])
    mask = np.zeros(L, dtype=bool)
    a0 = H + len(query)
    mask[a0:a0 + vlen] = True          # vị trí token đáp án (mục tiêu)
    depth = float(pos[list(order).index(tgt)] / max(1, limit))
    return ids, mask, depth

def make_batch(tasks, L, rng):
    out = [make_sample(t, L, rng) for t in tasks]
    ids = torch.tensor(np.stack([o[0] for o in out]))
    mask = torch.tensor(np.stack([o[1] for o in out]))
    return ids, mask, [o[2] for o in out]

_ids, _m, _ = make_batch(["mk"], 512, np.random.default_rng(0))
print("ví dụ mk (60 token cuối):", _ids[0, -60:].tolist())

# %% [markdown]
# ## 2. Mô hình: `SWA → Memory → SWA`
#
# - **SWA**: attention nhân quả trong cửa sổ 64 token, tính theo khối (O(L·W)) để đánh giá được ở 16K.
# - **Memory**: `NeuralMemory` của `titans-pytorch` (MLP 2 lớp, momentum, weight decay theo dữ liệu, mini-batch GD).
#   Các ablation chỉ đổi đúng một thành phần:
#   `linear` (memory 1 lớp tuyến tính), `no_momentum`, `no_decay` (α_t ≈ 0), `ttt_linear` (TTT-Linear, Sun et al.).
# - `swa_only`: bỏ hẳn tầng memory, là đối chứng.

# %%
from titans_pytorch import NeuralMemory

# @@INLINE ttt_core.py

class DecayCap(nn.Module):
    """Giới hạn trên của hệ số quên: sigmoid(out) ≤ cap. cap=0 → bỏ weight decay (ablation 'w/o weight decay')."""
    def __init__(self, cap):
        super().__init__(); self.cap = float(cap)
    def forward(self, x):
        return torch.logit((self.cap * torch.sigmoid(x)).clamp(1e-7, 1 - 1e-7))

def rope(x, base=10000.0):
    T, d = x.shape[-2], x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = torch.arange(T, device=x.device).float()[:, None] * inv[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class SWA(nn.Module):
    def __init__(self, d, h, w):
        super().__init__(); self.h, self.w = h, w
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.o = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, D = x.shape; W, H = self.w, self.h
        q, k, v = self.qkv(x).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        pad = (-T) % W
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        n = (T + pad) // W
        q, k, v = (t.reshape(B, H, n, W, -1) for t in (q, k, v))
        shift = lambda t: torch.cat([torch.zeros_like(t[:, :, :1]), t[:, :, :-1]], 2)
        kk, vv = torch.cat([shift(k), k], 3), torch.cat([shift(v), v], 3)
        i = torch.arange(W, device=x.device)[:, None]; j = torch.arange(2 * W, device=x.device)[None]
        rel = (j - W) - i
        m = (rel <= 0) & (rel > -W)
        mask = m.expand(n, W, 2 * W).clone(); mask[0] &= (j >= W)
        y = F.scaled_dot_product_attention(q, kk, vv, attn_mask=mask[None, None])
        return self.o(y.reshape(B, H, n * W, -1)[:, :, :T].transpose(1, 2).reshape(B, T, D))

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__(); self.a = nn.Linear(d, 4 * d); self.b = nn.Linear(4 * d, d)
    def forward(self, x): return self.b(F.gelu(self.a(x)))

def build_memory(variant, d, h):
    if variant == "ttt_linear":
        return TTTMem(d, h, d // h, MEM_CHUNK, "linear")
    mem = NeuralMemory(dim=d, chunk_size=MEM_CHUNK, batch_size=MEM_BATCH, heads=h, dim_head=d // h,
                       momentum=(variant != "no_momentum"), default_step_transform_max_lr=INNER_LR_CAP,
                       default_model_kwargs=dict(depth=1 if variant == "linear" else 2, expansion_factor=4.0),
                       qk_rmsnorm=True, max_grad_norm=1.0, init_decay_bias=INIT_DECAY_BIAS)
    for i, p in enumerate(mem.memory_model_parameters):   # tham số tạo bằng repeat (stride 0) → clone để Adam ghi được
        mem.memory_model_parameters[i] = nn.Parameter(p.detach().clone().contiguous())
    if variant == "no_decay":
        mem.to_decay_factor.append(DecayCap(0.0))
    return mem

class Net(nn.Module):
    def __init__(self, variant):
        super().__init__()
        d = D_MODEL; self.variant = variant
        self.emb = nn.Embedding(VOCAB, d)
        self.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(7)])
        self.swa1, self.mlp1 = SWA(d, HEADS, SWA_WINDOW), MLP(d)
        self.mem = None if variant == "swa_only" else build_memory(variant, d, HEADS)
        self.mlp2 = MLP(d)
        self.swa3, self.mlp3 = SWA(d, HEADS, SWA_WINDOW), MLP(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.trace = None

    def mem_read(self, x):
        if self.variant == "ttt_linear":
            r, _, info = self.mem(x, want_trace=self.trace is not None)
            if self.trace is not None:
                self.trace.update(surprise=info["surprise"].cpu().numpy(), lr=info["lr"].cpu().numpy())
            return r
        if self.trace is not None:
            r, _, sur = self.mem(x, return_surprises=True)
            self.trace.update(surprise=sur[0].float().mean((0, 1)).cpu().numpy(),
                              lr=sur[1].float().mean((0, 1)).cpu().numpy())
            return r
        r, _ = self.mem(x)
        return r

    def forward(self, ids):
        x = self.emb(ids)
        x = x + self.swa1(self.n[0](x)); x = x + self.mlp1(self.n[1](x))
        if self.mem is not None:
            x = x + self.mem_read(self.n[2](x))
        x = x + self.mlp2(self.n[3](x))
        x = x + self.swa3(self.n[4](x)); x = x + self.mlp3(self.n[5](x))
        return self.head(self.n[6](x))

for v in VARIANTS:
    print(f"{v:12s} tham số: {sum(p.numel() for p in Net(v).parameters())/1e6:.3f}M")

# %% [markdown]
# ## 3. Huấn luyện
#
# Batch trộn 4 tác vụ. Loss chính là cross-entropy trên các token đáp án, cộng 5% loss LM trên toàn chuỗi. Độ dài chuỗi
# mở dần theo curriculum tới 4K (độ dài train của paper). Đánh giá ở 8K và 16K kiểm tra khả năng **ngoại suy độ dài**.

# %%
def lens_allowed(step):
    k = 1 + int(len(TRAIN_LENS) * min(1.0, 1.5 * step / max(1, TRAIN_STEPS)))
    return TRAIN_LENS[:min(k, len(TRAIN_LENS))]

def loss_fn(logits, ids, mask):
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    tgt = ids[:, 1:]
    nll = -lp.gather(-1, tgt[..., None])[..., 0]
    m = mask[:, 1:].float()
    ans = (nll * m).sum() / m.sum().clamp_min(1)
    lm = nll.mean()
    acc = ((lp.argmax(-1) == tgt).float() * m).sum() / m.sum().clamp_min(1)
    return ans + LM_WEIGHT * lm, ans.item(), acc.item()

def train_one(variant, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(1000 + seed); random.seed(seed)
    model = Net(variant).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, s / TRAIN_STEPS))))
    log, t0 = [], time.time()
    for step in range(TRAIN_STEPS):
        L = int(rng.choice(lens_allowed(step)))
        B = max(1, TOKENS_PER_STEP // L)
        ids, mask, _ = make_batch(list(rng.choice(TASKS, size=B)), L, rng)
        ids, mask = ids.to(device), mask.to(device)
        loss, ans, acc = loss_fn(model(ids), ids, mask)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            print("  loss không hữu hạn, bỏ batch"); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0 or step == TRAIN_STEPS - 1:
            el = (time.time() - t0) / 60
            log.append(dict(step=step, L=L, answer_loss=ans, answer_tok_acc=acc, minutes=el))
            print(f"  [{variant} s{seed}] bước {step:5d} L={L:5d} loss_đáp_án={ans:.3f} acc_token={acc:.3f} | {el:.1f} phút")
        if (time.time() - t0) / 60 > MAX_MIN_PER_RUN:
            print(f"  dừng sớm do hết ngân sách {MAX_MIN_PER_RUN} phút ở bước {step}"); break
    model.eval()
    return model, dict(steps_done=step + 1, minutes=(time.time() - t0) / 60, log=log)

# %% [markdown]
# ## 4. Đánh giá: exact match theo độ dài
#
# Một mẫu chỉ được tính đúng khi **mọi** token của giá trị đều được dự đoán đúng bằng argmax (tương đương sinh tham lam rồi
# so khớp chính xác như RULER). Mọi biến thể dùng **cùng** các mẫu test (seed cố định), nên có thể so sánh theo cặp.

# %%
@torch.no_grad()
def eval_cell(model, task, L):
    rng = np.random.default_rng(10_000 + TASKS.index(task) * 100 + EVAL_LENS.index(L))
    res, depths = [], []
    bs = max(1, EVAL_TOKENS // L)
    for s in range(0, N_EVAL, bs):
        b = min(bs, N_EVAL - s)
        ids, mask, dep = make_batch([task] * b, L, rng)
        ids, mask = ids.to(device), mask.to(device)
        pred = model(ids)[:, :-1].argmax(-1)
        ok = ((pred == ids[:, 1:]) | ~mask[:, 1:]).all(-1)
        res += ok.int().tolist(); depths += dep
    return res, depths

def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0: return [0.0, 0.0]
    r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), size=(n, len(x)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]

# %% [markdown]
# ## 5. Chạy toàn bộ: 6 biến thể × seed

# %%
RAW = {}        # RAW[variant][seed][task][L] = list 0/1
DEPTH = {}
TRAIN_INFO = {}
t_all = time.time()
for variant in VARIANTS:
    RAW[variant], TRAIN_INFO[variant] = {}, {}
    for seed in SEEDS:
        print(f"=== {variant} · seed {seed} ===")
        model, info = train_one(variant, seed)
        TRAIN_INFO[variant][seed] = info
        RAW[variant][seed] = {}
        for task in TASKS:
            RAW[variant][seed][task] = {}
            for L in EVAL_LENS:
                r, dep = eval_cell(model, task, L)
                RAW[variant][seed][task][L] = r
                DEPTH[(task, L)] = dep
            print(f"  {task}: " + "  ".join(f"{L//1024 if L>=1024 else L}{'K' if L>=1024 else ''}={np.mean(RAW[variant][seed][task][L]):.2f}" for L in EVAL_LENS))
        if variant == "titans" and seed == SEEDS[0]:
            torch.save({"state": model.state_dict(), "variant": variant, "seed": seed}, os.path.join(OUT, "mech_titans_seed0.pt"))
            TRACE_MODEL = model
        elif variant == "ttt_linear" and seed == SEEDS[0]:
            TRACE_TTT = model
        else:
            del model
        if device == "cuda": torch.cuda.empty_cache()
        print(f"  tổng thời gian: {(time.time()-t_all)/60:.1f} phút")

# %% [markdown]
# ## 6. Tổng hợp: bảng kiểu bảng 2 (S-NIAH) và bảng 4 (ablation) của paper

# %%
rows = []
for variant in VARIANTS:
    for task in TASKS:
        for L in EVAL_LENS:
            pooled = sum((RAW[variant][s][task][L] for s in SEEDS), [])
            per_seed = [float(np.mean(RAW[variant][s][task][L])) for s in SEEDS]
            rows.append(dict(variant=variant, task=task, length=L, n=len(pooled), acc=float(np.mean(pooled)),
                             ci95=boot_ci(pooled, seed=L), per_seed=per_seed))

# Chênh lệch theo cặp: titans − biến thể khác (cùng mẫu test, trung bình qua seed)
paired = []
for other in VARIANTS:
    if other == "titans": continue
    for task in TASKS:
        for L in EVAL_LENS:
            a = np.mean([RAW["titans"][s][task][L] for s in SEEDS], 0)
            b = np.mean([RAW[other][s][task][L] for s in SEEDS], 0)
            d = a - b
            paired.append(dict(other=other, task=task, length=L, diff=float(d.mean()), ci95=boot_ci(d, seed=7 + L)))

ablation = []
for variant in VARIANTS:
    vals = [r["acc"] for r in rows if r["variant"] == variant]
    long_vals = [r["acc"] for r in rows if r["variant"] == variant and r["length"] > max(TRAIN_LENS)]
    ablation.append(dict(variant=variant, mean_acc=float(np.mean(vals)),
                         mean_acc_beyond_train=float(np.mean(long_vals)) if long_vals else None))

print("\nBảng S-NIAH (exact match, trung bình qua seed):")
hdr = "variant      task " + " ".join(f"{L:>7d}" for L in EVAL_LENS)
print(hdr)
for variant in VARIANTS:
    for task in TASKS:
        print(f"{variant:12s} {task:4s} " + " ".join(f"{next(r['acc'] for r in rows if r['variant']==variant and r['task']==task and r['length']==L):7.3f}" for L in EVAL_LENS))
print("\nAblation (trung bình mọi tác vụ, độ dài):")
for a in ablation:
    print(f"  {a['variant']:12s} {a['mean_acc']:.3f}   (dài hơn độ dài train: {a['mean_acc_beyond_train']})")

# %% [markdown]
# ## 7. Bằng chứng cơ chế: bộ nhớ có "ghi mạnh hơn" ở needle không?
#
# Paper lập luận rằng token **gây ngạc nhiên** (gradient lớn) được ghi vào bộ nhớ mạnh hơn, còn weight decay xóa dần thông
# tin cũ. Phần này đo trên mô hình `titans` đã train:
#
# - `surprise` = loss liên kết `‖M(k_t)−v_t‖²` theo token,
# - `θ_t` = learning rate bên trong do dữ liệu quyết định,
# - `α_t` = hệ số quên theo chunk.
#
# Sau đó so sánh trung bình các đại lượng này trên token needle với token haystack.

# %%
def capture_decay(mem):
    store = []
    h = mem.to_decay_factor.register_forward_hook(lambda m, i, o: store.append(o.sigmoid().detach().float().cpu()))
    return store, h

@torch.no_grad()
def trace_sample(model, task, L, seed=0):
    rng = np.random.default_rng(seed)
    ids, mask, _ = make_batch([task], L, rng)
    model.trace = {}
    dec, h = (capture_decay(model.mem) if model.variant != "ttt_linear" else ([], None))
    model(ids.to(device))
    if h: h.remove()
    t = model.trace; model.trace = None
    arr = ids[0].numpy()
    kind = np.where(np.isin(arr, [NEEDLE, KEYM, VALM, END]) | ((arr >= KEY0) & (arr < KEY0 + NKEY)) |
                    ((arr >= DIG0) & (arr < HEX0 + 16)), 1, 0)
    kind[-(int(mask[0].sum()) + 6):] = 2                # câu hỏi + đáp án
    decay = None
    if dec:
        dd = torch.cat([d.reshape(HEADS, -1) for d in dec], 1).mean(0).numpy()   # (n_chunk,)
        decay = np.repeat(dd, MEM_CHUNK)[:L]
    return dict(task=task, L=L, kind=kind.tolist(), surprise=np.asarray(t["surprise"]).tolist(),
                lr=np.asarray(t["lr"]).tolist(), decay=None if decay is None else decay.tolist())

def gating_stats(model, task, L, n=32):
    s_need, s_hay = {"surprise": [], "lr": [], "decay": []}, {"surprise": [], "lr": [], "decay": []}
    for i in range(n):
        tr = trace_sample(model, task, L, seed=500 + i)
        k = np.array(tr["kind"])
        for key in s_need:
            if tr[key] is None: continue
            v = np.array(tr[key])[:len(k)]
            s_need[key].append(v[k[:len(v)] == 1].mean()); s_hay[key].append(v[k[:len(v)] == 0].mean())
    return {key: dict(needle=float(np.mean(s_need[key])), haystack=float(np.mean(s_hay[key])))
            for key in s_need if s_need[key]}

TRACE_L = 2048 if not DEBUG else 256
traces = {f"titans_{t}": trace_sample(TRACE_MODEL, t, TRACE_L) for t in ["pk", "n"]}
traces.update({f"ttt_linear_{t}": trace_sample(TRACE_TTT, t, TRACE_L) for t in ["pk", "n"]})
gating = {f"titans_{t}": gating_stats(TRACE_MODEL, t, TRACE_L) for t in TASKS}
gating.update({f"ttt_linear_{t}": gating_stats(TRACE_TTT, t, TRACE_L) for t in TASKS})
for k, v in gating.items():
    print(k, {kk: f"needle {vv['needle']:.4g} | haystack {vv['haystack']:.4g}" for kk, vv in v.items()})

# Giữ lại bao nhiêu sau N token haystack nếu α giữ ở mức trung bình trên haystack?
retention = {}
for t in TASKS:
    a = gating[f"titans_{t}"].get("decay", {}).get("haystack")
    if a is not None:
        retention[t] = {str(L): float((1 - a) ** (L / MEM_CHUNK)) for L in EVAL_LENS}
print("ước lượng phần còn giữ (1−α_haystack)^(L/16):", json.dumps(retention, indent=1))

# %% [markdown]
# ## 8. Lưu kết quả và vẽ biểu đồ

# %%
summary = dict(
    source="Bước A · Titans neural memory trên S-NIAH tổng hợp (không Qwen)",
    config=dict(d_model=D_MODEL, heads=HEADS, swa_window=SWA_WINDOW, mem_chunk=MEM_CHUNK, mem_batch=MEM_BATCH,
                inner_lr_cap=INNER_LR_CAP, init_decay_bias=INIT_DECAY_BIAS, train_steps=TRAIN_STEPS,
                tokens_per_step=TOKENS_PER_STEP, train_lens=TRAIN_LENS, eval_lens=EVAL_LENS, n_eval=N_EVAL,
                tasks=TASKS, variants=VARIANTS, seeds=SEEDS, debug=DEBUG),
    results=rows, paired_vs_titans=paired, ablation=ablation, gating=gating, retention_estimate=retention,
    train={v: {str(s): {k: x for k, x in TRAIN_INFO[v][s].items() if k != "log"} for s in SEEDS} for v in VARIANTS},
    train_logs={v: {str(s): TRAIN_INFO[v][s]["log"] for s in SEEDS} for v in VARIANTS},
    minutes_total=(time.time() - t_all) / 60,
)
with open(os.path.join(OUT, "sniah_results.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
with open(os.path.join(OUT, "mech_trace.json"), "w", encoding="utf-8") as f:
    json.dump(dict(traces=traces, gating=gating, mem_chunk=MEM_CHUNK), f)
with open(os.path.join(OUT, "sniah_results.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["variant", "task", "length", "n", "acc", "ci_low", "ci_high"] + [f"seed{s}" for s in SEEDS])
    for r in rows: w.writerow([r["variant"], r["task"], r["length"], r["n"], r["acc"], *r["ci95"], *r["per_seed"]])
with open(os.path.join(OUT, "sniah_paired_vs_titans.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["other", "task", "length", "titans_minus_other", "ci_low", "ci_high"])
    for r in paired: w.writerow([r["other"], r["task"], r["length"], r["diff"], *r["ci95"]])

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(TASKS), figsize=(4.2 * len(TASKS), 3.4), sharey=True)
    for ax, task in zip(axes, TASKS):
        for variant in VARIANTS:
            ys = [next(r["acc"] for r in rows if r["variant"] == variant and r["task"] == task and r["length"] == L) for L in EVAL_LENS]
            ax.plot(EVAL_LENS, ys, marker="o", label=variant, lw=2.4 if variant == "titans" else 1.2)
        ax.set_xscale("log", base=2); ax.set_title(f"S-NIAH-{task.upper()}"); ax.set_xlabel("độ dài (token)"); ax.grid(alpha=.3)
    axes[0].set_ylabel("exact match"); axes[-1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "sniah_curves.png"), dpi=130); plt.close()
    tr = traces["titans_n"]; k = np.array(tr["kind"])
    fig, axs = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for ax, key in zip(axs, ["surprise", "lr", "decay"]):
        if tr[key] is None: continue
        ax.plot(tr[key], lw=.7); ax.set_ylabel(key)
        for x in np.where(k == 1)[0]: ax.axvline(x, color="red", alpha=.15)
    axs[-1].set_xlabel("token (đỏ = needle)"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "mech_trace.png"), dpi=130); plt.close()
except Exception as e:
    print("không vẽ được biểu đồ:", e)

print("Đã lưu:", sorted(os.listdir(OUT)))
print(f"Tổng thời gian: {(time.time()-t_all)/60:.1f} phút")
