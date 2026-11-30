# %% [markdown]
# # Bước B · Memory adapter v3 trên Qwen2.5-0.5B đóng băng: S-NIAH tiếng Việt theo khoảng cách
#
# Notebook này sửa ba nguyên nhân khiến FactMix chưa truy xuất xa được, rồi đánh giá theo dạng S-NIAH của paper
# (bảng 2, RULER), có bản nhiều needle cạnh tranh.
#
# | Vấn đề ở FactMix | Bằng chứng | Sửa trong v3 |
# |---|---|---|
# | Bộ nhớ quên trước khi hỏi | α ≈ 0,034/chunk ⇒ còn ~1% sau 7 segment | `DECAY_CAP`: α ≤ 0,002 ⇒ còn ~77% |
# | Ghi quá yếu | trần lr bên trong 0,01, lợi ích loss 0,005 nat | `INNER_LR_CAP = 0,1` |
# | Train chỉ cặp liền kề | TBPTT = 2, khoảng cách xa chỉ có khi test | Lan truyền ngược qua **toàn bộ** 1–8 segment, khoảng cách 0–7 theo curriculum |
# | Train/test lệch dạng câu hỏi | Lúc train câu hỏi ở cuối segment có văn bản, web hỏi trong segment riêng | Câu hỏi luôn là một lượt forward riêng, giống `Engine.score` của web |
# | Cổng đọc vô hướng | `h + g·out(r)` | Cổng vector theo dữ liệu `h + σ(W_g h)⊙out(r)` (kiểu MAG) |
#
# Đánh giá: 4 tác vụ × khoảng cách {0,1,2,4,7} segment, khóa (tên) **chưa thấy khi train**, 2 seed train. Chỉ số gồm top-1
# trong 4 ứng viên (với `mk`, 3 ứng viên sai là giá trị của các needle distractor), exact match khi sinh tham lam (như
# RULER) và logP đáp án. Các mẫu test được sinh bằng seed cố định, nên notebook Titans và TTT so sánh được theo cặp.
#
# Để train TTT-Linear với cùng công thức, đổi `MEMORY_KIND`.

# %%
import subprocess, sys, os
ON_KAGGLE = os.path.exists("/kaggle")
if ON_KAGGLE:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "titans-pytorch==0.6.0", "transformers", "accelerate"])

# %%
import time, math, json, re, random, glob, csv
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEBUG = os.environ.get("V3_DEBUG", "0") == "1"
MEMORY_KIND = "titans"          # "titans" | "ttt_linear"
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
SEG_LEN = 256
DISTANCES = [0, 1, 2, 4, 7]     # số segment haystack nằm giữa needle và câu hỏi
TRAIN_DIST_MAX = 7

MEM_CHUNK, MEM_HEADS, MEM_DIM_HEAD, MEM_DEPTH = 16, 4, 64, 2
INNER_LR_CAP = 0.1
DECAY_CAP = 0.002
TITANS_KWARGS = dict(init_decay_bias=-2.0, init_momentum_bias=2.0, init_adaptive_step_bias=0.0,
                     qk_rmsnorm=True, max_grad_norm=1.0)
GATE_INIT_BIAS = 0.0

BATCH, ACCUM, LR, WARMUP = 2, 2, 1e-3, 100
MAX_STEPS = 1500                # bước tối ưu (mỗi bước = BATCH×ACCUM mẫu)
LM_WEIGHT = 0.1                 # loss LM trên 1 segment ngữ cảnh ngẫu nhiên (giữ năng lực ngôn ngữ)
VAL_EVERY, N_VAL = 250, 48
TRAIN_SEEDS = [0, 1]
MAX_TRAIN_MIN_PER_SEED = 150
N_TEST_PER_CELL = 100           # mỗi (tác vụ, khoảng cách)
TASKS = ["pk", "n", "w", "mk"]
EVAL_V1 = True                  # đánh giá thêm checkpoint Titans v1 nếu có trong input
OUT = os.environ.get("OUT_DIR", "/kaggle/working" if ON_KAGGLE else "./out_v3")
DATA_PATH = os.environ.get("DATA_PATH", "/kaggle/input/titans-vi-memory-demo-run/data_vi.pt")
os.makedirs(OUT, exist_ok=True)

if DEBUG:
    SEG_LEN, DISTANCES, TRAIN_DIST_MAX = 256, [0, 1, 2], 2   # mã hóa byte ở DEBUG nên cần segment dài
    MEM_CHUNK, MEM_HEADS, MEM_DIM_HEAD = 8, 2, 16
    MAX_STEPS, WARMUP, VAL_EVERY, N_VAL = 6, 2, 3, 4
    TRAIN_SEEDS, N_TEST_PER_CELL, MAX_TRAIN_MIN_PER_SEED = [0], 3, 3

for _k in list(globals()):
    if _k.isupper() and os.environ.get("V3_" + _k) and _k != "DEBUG":
        globals()[_k] = json.loads(os.environ["V3_" + _k]); print("ghi đè", _k, "=", globals()[_k])

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| DEBUG:", DEBUG, "| memory:", MEMORY_KIND)

# %% [markdown]
# ## 1. Mã adapter dùng chung với web
#
# Ba file dưới đây được chèn nguyên văn từ `web/reference/`, nên notebook train và đánh giá bằng đúng mã mà web dùng để
# phục vụ checkpoint.

# %%
# @@INLINE ttt_core.py

# %%
# @@INLINE memlm.py

# %%
# @@INLINE memlm_v3.py

# %% [markdown]
# ## 2. Backbone

# %%
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

if DEBUG:
    torch.manual_seed(1234)
    lm = Qwen2ForCausalLM(Qwen2Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096))
    def encode(t): return [b % 500 for b in t.encode("utf-8")]
    def decode(ids): return "".join(chr(32 + (int(i) % 90)) for i in ids)
    PAD_ID = 0
else:
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    try:
        lm = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
    except TypeError:
        lm = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    def encode(t): return tok(t, add_special_tokens=False)["input_ids"]
    def decode(ids): return tok.decode(ids)
    PAD_ID = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
lm = lm.to(device).eval()
for p in lm.parameters():
    p.requires_grad_(False)

# %% [markdown]
# ## 3. Dữ liệu S-NIAH tiếng Việt
#
# - Haystack `pk`: một đoạn nhiễu lặp lại (như RULER-PK). Haystack `n`, `w`, `mk`: văn bản Wikipedia tiếng Việt (`data_vi.pt`).
#   Các tài liệu cuối được giữ riêng làm haystack cho validation/test.
# - Needle được chèn ở vị trí ngẫu nhiên trong segment đầu, câu hỏi nằm sau đúng `d` segment haystack.
# - Khóa là tên trạm bịa, ghép từ các âm tiết. Train, validation và test dùng **tập âm tiết rời nhau**, nên mô hình không
#   thể học thuộc khóa.

# %%
SYL = {
    "train": ["ka", "lo", "mi", "ru", "te", "va", "zo", "bi", "ne", "sa", "du", "fe", "go", "hu", "ji", "po"],
    "val":   ["tra", "vel", "mon", "dak", "sil", "orn"],
    "test":  ["qua", "xen", "pho", "gri", "tho", "bre", "clu", "dra", "sno", "vy", "kre", "plo"],
}
TEMPLATES = {   # (needle, câu hỏi)
    "pk": ("Mật mã của trạm {key} là {value}. Hãy ghi nhớ mật mã này.", "Mật mã của trạm {key} là"),
    "n":  ("Con số đặc biệt của trạm {key} là: {value}.", "Con số đặc biệt của trạm {key} là:"),
    "w":  ("Mã định danh của trạm {key} là: {value}.", "Mã định danh của trạm {key} là:"),
    "mk": ("Con số đặc biệt của trạm {key} là: {value}.", "Con số đặc biệt của trạm {key} là:"),
}
NOISE = "Cỏ xanh. Trời xanh. Mặt trời vàng. Ta đi rồi lại về. "
N_NEEDLES = {"pk": 1, "n": 1, "w": 1, "mk": 4}

def make_key(rng, split):
    s = SYL[split]
    return (s[rng.integers(len(s))] + s[rng.integers(len(s))] + s[rng.integers(len(s))]).capitalize()

def make_value(rng, task):
    if task == "pk": return "".join(str(rng.integers(10)) for _ in range(5))
    if task == "w":  return "".join("0123456789abcdef"[rng.integers(16)] for _ in range(8))
    return "".join(str(rng.integers(10)) for _ in range(7))

if DEBUG:
    data = torch.randint(0, 500, (64, SEG_LEN * 9))
else:
    found = [DATA_PATH] if os.path.exists(DATA_PATH) else sorted(glob.glob("/kaggle/input/**/data_vi.pt", recursive=True))
    if not found:
        raise FileNotFoundError("Cần data_vi.pt (output của notebook titans-vi-memory-demo-run)")
    data = torch.load(found[0])
N_HOLD = max(4, len(data) // 20)
HAY = {"train": data[:-N_HOLD].reshape(-1), "eval": data[-N_HOLD:].reshape(-1)}
NOISE_IDS = encode(NOISE)
print("haystack train/eval token:", len(HAY["train"]), len(HAY["eval"]))

def haystack(task, n, rng, pool):
    if task == "pk":
        reps = n // len(NOISE_IDS) + 2
        off = int(rng.integers(len(NOISE_IDS)))
        return (NOISE_IDS * reps)[off:off + n]
    src = HAY[pool]
    s = int(rng.integers(0, len(src) - n))
    return src[s:s + n].tolist()

def make_item(task, d, rng, split):
    """Một mẫu: ngữ cảnh (d+1) segment, câu hỏi, đáp án, 4 ứng viên."""
    pool = "train" if split == "train" else "eval"
    k = N_NEEDLES[task]
    keys = []
    while len(keys) < k:
        x = make_key(rng, split)
        if x not in keys: keys.append(x)
    vals = []
    while len(vals) < k:
        v = make_value(rng, task)
        if v not in vals: vals.append(v)
    needle_t, query_t = TEMPLATES[task]
    needles = [encode(" " + needle_t.format(key=keys[i], value=vals[i]) + " ") for i in range(k)]
    seg0 = haystack(task, SEG_LEN, rng, pool)
    # đặt các needle không chồng nhau trong segment đầu
    total = sum(len(x) for x in needles)
    assert total < SEG_LEN, "needle quá dài so với SEG_LEN"
    cuts = sorted(rng.choice(SEG_LEN - total, size=k, replace=False).tolist()) if k > 1 else [int(rng.integers(0, SEG_LEN - total))]
    body, prev, order = [], 0, rng.permutation(k).tolist()
    for c, i in zip(cuts, order):
        body += seg0[prev:c] + needles[i]; prev = c
    body += seg0[prev:]
    seg0 = body[:SEG_LEN]
    ctx = seg0 + haystack(task, d * SEG_LEN, rng, pool)
    tgt = int(rng.integers(k))
    prompt, gold = query_t.format(key=keys[tgt]), vals[tgt]
    distract = [v for j, v in enumerate(vals) if j != tgt]
    while len(distract) < 3:
        v = make_value(rng, task)
        if v != gold and v not in distract: distract.append(v)
    cands = [gold] + distract[:3]
    rng.shuffle(cands)
    return dict(task=task, d=d, ctx=ctx, prompt=prompt, gold=gold, candidates=cands, key=keys[tgt])

def query_ids(prompt, answer):
    p = encode(prompt.rstrip()); full = encode(prompt.rstrip() + " " + answer.lstrip())
    assert full[:len(p)] == p and len(full) > len(p), "ranh giới token câu hỏi/đáp án"
    return full, len(p)

_ex = make_item("mk", 1, np.random.default_rng(0), "test")
print("ví dụ mk:", _ex["prompt"], "→", _ex["gold"], "| ứng viên:", _ex["candidates"], "| ngữ cảnh:", len(_ex["ctx"]), "token")

# %% [markdown]
# ## 4. Huấn luyện adapter v3
#
# Mỗi mẫu được xử lý như sau: ghi `d+1` segment ngữ cảnh vào bộ nhớ, giữ nguyên đồ thị gradient (không cắt giữa các
# segment), rồi chạy câu hỏi trong một lượt forward riêng và tính loss trên token đáp án. Gradient từ đáp án đi ngược về
# đúng chỗ needle được ghi, dù needle ở xa 7 segment.

# %%
CFG = AdapterCfgV3(kind=MEMORY_KIND, model_name=MODEL_NAME, seg_len=SEG_LEN, mem_chunk=MEM_CHUNK, mem_heads=MEM_HEADS,
                   mem_dim_head=MEM_DIM_HEAD, mem_depth=MEM_DEPTH, use_momentum=True, titans_inner_lr_cap=INNER_LR_CAP,
                   titans_kwargs=TITANS_KWARGS if MEMORY_KIND == "titans" else {}, decay_cap=DECAY_CAP,
                   gate_init_bias=GATE_INIT_BIAS)

def new_adapter(seed):
    torch.manual_seed(seed)
    a = MemAdapterV3(lm, CFG).to(device)
    if MEMORY_KIND == "titans":
        for i, p in enumerate(a.mem.memory_model_parameters):
            a.mem.memory_model_parameters[i] = nn.Parameter(p.detach().clone().contiguous())
    nn.init.normal_(a.out.weight, std=0.02)
    return a

def dist_curriculum(step, rng):
    f = step / max(1, MAX_STEPS)
    hi = 1 if f < 0.15 else (3 if f < 0.35 else TRAIN_DIST_MAX)
    return int(rng.integers(0, min(hi, TRAIN_DIST_MAX) + 1))

def train_batch_loss(a, items):
    d = items[0]["d"]
    ctx = torch.tensor([it["ctx"] for it in items], device=device)
    a._state, a._enabled, a._trace = None, True, False
    lm_seg = random.randrange(d + 1)
    lm_loss = torch.zeros((), device=device)
    for s in range(d + 1):
        seg = ctx[:, s * SEG_LEN:(s + 1) * SEG_LEN]
        if s == lm_seg and LM_WEIGHT > 0:
            logits = lm(input_ids=seg, use_cache=False).logits
            lm_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), seg[:, 1:].reshape(-1))
            del logits
        else:
            lm(input_ids=seg, use_cache=False, logits_to_keep=1)
    seqs, starts = zip(*[query_ids(it["prompt"], it["gold"]) for it in items])
    Lq = max(map(len, seqs))
    q = torch.full((len(items), Lq), PAD_ID, dtype=torch.long, device=device)
    m = torch.zeros((len(items), Lq), dtype=torch.bool, device=device)
    for i, (sq, st) in enumerate(zip(seqs, starts)):        # đệm phải: nhân quả nên không ảnh hưởng đáp án
        q[i, :len(sq)] = torch.tensor(sq, device=device); m[i, st:len(sq)] = True
    logits = lm(input_ids=q, use_cache=False).logits[:, :-1].float()
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), q[:, 1:].reshape(-1), reduction="none").view(len(items), -1)
    mm = m[:, 1:].float()
    ans = (nll * mm).sum() / mm.sum()
    a._enabled, a._state = False, None
    return ans + LM_WEIGHT * lm_loss, ans.item()

# %% [markdown]
# ## 5. Đánh giá bằng `Engine` của web
#
# `Engine.ingest` nạp ngữ cảnh theo segment, `Engine.score` xếp hạng ứng viên, còn `greedy` sinh đáp án để chấm exact
# match. `window` là Qwen chỉ thấy câu hỏi, `full` là Qwen thấy toàn bộ ngữ cảnh (cận trên).

# %%
def make_engine(adapters):
    return Engine(lm, encode, decode, adapters, device)

def eval_item(eng, mode, it, cache=None):
    ctx = torch.tensor(it["ctx"], dtype=torch.long)
    st = eng.ingest(mode, ctx) if mode in eng.adapters else None
    rows = eng.score(mode, it["prompt"], [" " + c for c in it["candidates"]], st, context_ids=it["ctx"], mean=True)
    gold_row = next(r for r in rows if r["candidate"].strip() == it["gold"])
    n_tok = len(query_ids(it["prompt"], it["gold"])[0]) - len(encode(it["prompt"].rstrip())) + 3
    gen = greedy(eng, mode, it["prompt"], st, it["ctx"], max_new_tokens=n_tok)
    return dict(rank=gold_row["rank"], top1=float(gold_row["rank"] == 1), logp_mean=gold_row["logp_mean"],
                em=float(exact_match(gen, it["gold"])), gen=gen.strip()[:40])

def build_set(split, n_per_cell, seed, distances=None, tasks=None):
    rng = np.random.default_rng(seed)
    return [dict(make_item(t, d, rng, split), idx=i)
            for i, (t, d) in enumerate((t, d) for t in (tasks or TASKS) for d in (distances or DISTANCES) for _ in range(n_per_cell))]

VAL_SET = build_set("val", max(1, N_VAL // (len(TASKS) * 3)), 777, distances=[d for d in DISTANCES if d >= 2] or DISTANCES)
TEST_SET = build_set("test", N_TEST_PER_CELL, 2024)
print("validation:", len(VAL_SET), "| test:", len(TEST_SET))

@torch.no_grad()
def validate(a):
    eng = make_engine({MEMORY_KIND: a})
    rs = [eval_item(eng, MEMORY_KIND, it) for it in VAL_SET]
    return float(np.mean([r["top1"] for r in rs])), float(np.mean([r["em"] for r in rs])), float(np.mean([r["logp_mean"] for r in rs]))

# %% [markdown]
# ## 6. Train theo từng seed, chọn checkpoint theo validation ở khoảng cách ≥ 2

# %%
def train_seed(seed):
    random.seed(seed); rng = np.random.default_rng(seed)
    a = new_adapter(seed)
    params = a.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * min(1, s / MAX_STEPS))))
    best, best_state, log, t0 = (-1, -1, -1e9), None, [], time.time()
    for step in range(1, MAX_STEPS + 1):
        opt.zero_grad(set_to_none=True)
        ans_acc = 0.0
        for _ in range(ACCUM):
            d = dist_curriculum(step, rng)
            items = [make_item(str(rng.choice(TASKS)), d, rng, "train") for _ in range(BATCH)]
            loss, ans = train_batch_loss(a, items)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss không hữu hạn ở bước {step}")
            (loss / ACCUM).backward(); ans_acc += ans / ACCUM
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % 10 == 0 or step == 1:
            el = (time.time() - t0) / 60
            print(f"[seed {seed}] bước {step}/{MAX_STEPS} | loss đáp án {ans_acc:.3f} | d={d} | {el:.1f} phút")
            log.append(dict(step=step, answer_loss=ans_acc, minutes=el))
        if step % VAL_EVERY == 0 or step == MAX_STEPS or (time.time() - t0) / 60 > MAX_TRAIN_MIN_PER_SEED:
            v = validate(a)
            print(f"   validation (d≥2): top1 {v[0]:.3f} | exact {v[1]:.3f} | logP {v[2]:.3f}")
            log.append(dict(step=step, val_top1=v[0], val_em=v[1], val_logp=v[2]))
            if (v[1], v[0], v[2]) > best:
                best = (v[1], v[0], v[2])
                best_state = dict(blob=a.blob(), step=step, val=dict(top1=v[0], em=v[1], logp=v[2]))
            if (time.time() - t0) / 60 > MAX_TRAIN_MIN_PER_SEED:
                print("   dừng do hết ngân sách thời gian"); break
    a.mem.load_state_dict(best_state["blob"]["mem"]); a.out.load_state_dict(best_state["blob"]["out"])
    a.gate_proj.load_state_dict(best_state["blob"]["gate_proj"])
    blob = {**best_state["blob"], "step": best_state["step"], "val": best_state["val"], "train_seed": seed,
            "sniah": dict(templates=TEMPLATES, syllables=SYL, distances=DISTANCES, tasks=TASKS)}
    torch.save(blob, os.path.join(OUT, f"{MEMORY_KIND}_v3_seed{seed}.pt"))
    return a, dict(selected_step=best_state["step"], val=best_state["val"], log=log, minutes=(time.time() - t0) / 60)

ADAPTERS, TRAIN_INFO = {}, {}
for seed in TRAIN_SEEDS:
    a, info = train_seed(seed)
    a._enabled = False
    ADAPTERS[f"{MEMORY_KIND}_v3_s{seed}"] = a
    TRAIN_INFO[seed] = info
    if device == "cuda": torch.cuda.empty_cache()

# Checkpoint chính cho web: seed tốt nhất theo validation
best_seed = max(TRAIN_SEEDS, key=lambda s: (TRAIN_INFO[s]["val"]["em"], TRAIN_INFO[s]["val"]["top1"]))
import shutil
shutil.copy(os.path.join(OUT, f"{MEMORY_KIND}_v3_seed{best_seed}.pt"), os.path.join(OUT, f"{MEMORY_KIND}_v3.pt"))
print("checkpoint web:", f"{MEMORY_KIND}_v3.pt", "← seed", best_seed)

# %% [markdown]
# ## 7. Đánh giá trên tập test giữ riêng

# %%
V1 = None
if EVAL_V1 and MEMORY_KIND == "titans" and not DEBUG:
    c = sorted(glob.glob("/kaggle/input/**/titans_vi_memory.pt", recursive=True))
    if c:
        V1 = load_adapter(lm, c[0], device)[0]; V1._enabled = False
        print("đánh giá thêm Titans v1:", c[0])
modes = ["window", "full"] + list(ADAPTERS) + (["titans_v1"] if V1 is not None else [])
eng = make_engine({**ADAPTERS, **({"titans_v1": V1} if V1 is not None else {})})
TRIALS, t0 = [], time.time()
with torch.no_grad():
    for i, it in enumerate(TEST_SET):
        for mode in modes:
            r = eval_item(eng, mode, it)
            TRIALS.append(dict(idx=it["idx"], task=it["task"], d=it["d"], mode=mode, gold=it["gold"], **r))
        if i % 50 == 0:
            print(f"test {i}/{len(TEST_SET)} | {(time.time()-t0)/60:.1f} phút")
print("checksum backbone không đổi:", eng.backbone_unchanged())

# %% [markdown]
# ## 8. Tổng hợp, khoảng tin cậy, và cổng truy xuất (SPEC §8)
#
# Cổng truy xuất đạt khi top-1 của adapter cao hơn `window` có ý nghĩa thống kê ở khoảng cách ≥ 2 segment. Cụ thể, CI
# bootstrap 95% của chênh lệch theo cặp không chứa 0, gộp tác vụ và seed.

# %%
def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0: return [0.0, 0.0]
    r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]

def sel(mode, task=None, d=None):
    return [t for t in TRIALS if t["mode"] == mode and (task is None or t["task"] == task) and (d is None or t["d"] == d)]

def per_idx(mode, metric, task=None, dmin=None, d=None):
    return {t["idx"]: t[metric] for t in TRIALS if t["mode"] == mode and (task is None or t["task"] == task)
            and (d is None or t["d"] == d) and (dmin is None or t["d"] >= dmin)}

seed_modes = list(ADAPTERS)
summary_rows = []
for task in TASKS + [None]:
    for d in DISTANCES:
        for mode in modes + ["v3_mean"]:
            if mode == "v3_mean":   # trung bình qua seed cho từng mẫu
                ids = per_idx(seed_modes[0], "top1", task, d=d).keys()
                vals = {m: [np.mean([per_idx(s, m, task, d=d)[i] for s in seed_modes]) for i in ids] for m in ("top1", "em", "logp_mean")}
            else:
                ts = sel(mode, task, d)
                vals = {m: [t[m] for t in ts] for m in ("top1", "em", "logp_mean")}
            summary_rows.append(dict(task=task or "all", d=d, mode=mode, n=len(vals["top1"]),
                                     top1=float(np.mean(vals["top1"])), top1_ci95=boot(vals["top1"], seed=d),
                                     em=float(np.mean(vals["em"])), em_ci95=boot(vals["em"], seed=d + 50),
                                     logp_mean=float(np.mean(vals["logp_mean"]))))

def paired(a_modes, b_mode, metric, task=None, dmin=None, d=None):
    A = [per_idx(m, metric, task, dmin, d) for m in a_modes]
    B = per_idx(b_mode, metric, task, dmin, d)
    diffs = [np.mean([x[i] for x in A]) - B[i] for i in B]
    return dict(diff=float(np.mean(diffs)) if diffs else 0.0, ci95=boot(diffs, seed=11), n=len(diffs))

comparisons = {}
for metric in ("top1", "em"):
    for d in DISTANCES:
        comparisons[f"v3_minus_window_{metric}_d{d}"] = paired(seed_modes, "window", metric, d=d)
        if V1 is not None:
            comparisons[f"v3_minus_v1_{metric}_d{d}"] = paired(seed_modes, "titans_v1", metric, d=d)
gate = paired(seed_modes, "window", "top1", dmin=2)
gate_em = paired(seed_modes, "window", "em", dmin=2)
GATE_PASSED = gate["ci95"][0] > 0
print(f"\nCổng truy xuất (top-1 v3 − window, d≥2): {gate['diff']:+.3f} CI {gate['ci95']} → {'ĐẠT' if GATE_PASSED else 'CHƯA ĐẠT'}")
print(f"Exact match v3 − window (d≥2): {gate_em['diff']:+.3f} CI {gate_em['ci95']}")
print("\nTop-1 / exact match theo khoảng cách (gộp tác vụ):")
for mode in modes + ["v3_mean"]:
    print(f"  {mode:18s} " + " ".join(f"d{r['d']}: {r['top1']:.2f}/{r['em']:.2f}" for r in summary_rows if r["task"] == "all" and r["mode"] == mode))

# %% [markdown]
# ## 9. Chẩn đoán: bộ nhớ giữ needle bao lâu?
#
# Với Titans, ghi lại α_t (quên) và θ_t (tốc độ ghi) trên needle so với haystack trong một mẫu `n` ở khoảng cách 7.
# Sau đó ước lượng phần thông tin còn lại sau d segment theo α trung bình trên haystack.

# %%
diag = {}
if MEMORY_KIND == "titans":
    a = ADAPTERS[f"{MEMORY_KIND}_v3_s{best_seed}"]
    store = []
    hk = a.mem.to_decay_factor.register_forward_hook(lambda m, i, o: store.append(o.sigmoid().detach().float().cpu()))
    it = make_item("n", max(DISTANCES), np.random.default_rng(99), "test")
    eng1 = make_engine({"m": a})
    st = eng1.ingest("m", torch.tensor(it["ctx"]), trace=True)
    hk.remove()
    alpha = torch.cat([x.reshape(MEM_HEADS, -1) for x in store], 1).mean(0).numpy()
    diag = dict(alpha_mean=float(alpha.mean()), alpha_max=float(alpha.max()),
                retention_by_d={str(d): float((1 - alpha.mean()) ** ((d + 1) * SEG_LEN / MEM_CHUNK)) for d in DISTANCES},
                trace=[x for x in st.trace if "surprise_tokens" not in x][:2000])
    print("α trung bình:", diag["alpha_mean"], "| ước lượng giữ lại:", diag["retention_by_d"])

# %% [markdown]
# ## 10. Lưu kết quả cho web

# %%
case = next(it for it in TEST_SET if it["task"] == "n" and it["d"] == max(DISTANCES))
case_rows = [t for t in TRIALS if t["idx"] == case["idx"]]
report = dict(
    source=f"Bước B · adapter v3 ({MEMORY_KIND}) trên Qwen đóng băng, S-NIAH tiếng Việt",
    backbone=MODEL_NAME, memory_kind=MEMORY_KIND, debug=DEBUG,
    setup=dict(seg_len=SEG_LEN, distances=DISTANCES, mem_chunk=MEM_CHUNK, heads=MEM_HEADS, inner_lr_cap=INNER_LR_CAP,
               decay_cap=DECAY_CAP, titans_kwargs=TITANS_KWARGS, batch=BATCH * ACCUM, max_steps=MAX_STEPS,
               lm_weight=LM_WEIGHT, train_seeds=TRAIN_SEEDS, n_test_per_cell=N_TEST_PER_CELL, tasks=TASKS,
               templates=TEMPLATES, syllables=SYL, best_seed=best_seed),
    train={str(s): {k: v for k, v in TRAIN_INFO[s].items() if k != "log"} for s in TRAIN_SEEDS},
    train_logs={str(s): TRAIN_INFO[s]["log"] for s in TRAIN_SEEDS},
    modes=modes, summary=summary_rows, comparisons=comparisons,
    retrieval_gate=dict(metric="top1 v3 − window, d≥2, gộp tác vụ & seed", passed=bool(GATE_PASSED), **gate),
    exact_match_gate=gate_em, diagnostics=diag,
    example_case=dict(task=case["task"], d=case["d"], prompt=case["prompt"], gold=case["gold"],
                      candidates=case["candidates"], key=case["key"], results=case_rows),
)
with open(os.path.join(OUT, f"eval_{MEMORY_KIND}_v3.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=1)
with open(os.path.join(OUT, f"sniah_qwen_{MEMORY_KIND}_trials.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(TRIALS[0])); w.writeheader(); w.writerows(TRIALS)
with open(os.path.join(OUT, f"sniah_qwen_{MEMORY_KIND}_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["task", "d", "mode", "n", "top1", "top1_lo", "top1_hi", "em", "em_lo", "em_hi", "logp_mean"])
    for r in summary_rows:
        w.writerow([r["task"], r["d"], r["mode"], r["n"], r["top1"], *r["top1_ci95"], r["em"], *r["em_ci95"], r["logp_mean"]])
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric in zip(axes, ("top1", "em")):
        for mode in ["window", "full", "v3_mean"] + (["titans_v1"] if V1 is not None else []):
            ys = [next(r[metric] for r in summary_rows if r["task"] == "all" and r["mode"] == mode and r["d"] == d) for d in DISTANCES]
            ax.plot(DISTANCES, ys, marker="o", label=mode)
        ax.set_xlabel("khoảng cách (segment)"); ax.set_title(metric); ax.grid(alpha=.3)
    axes[-1].legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT, f"sniah_qwen_{MEMORY_KIND}.png"), dpi=130)
except Exception as e:
    print("không vẽ được:", e)
print("Đã lưu:", sorted(os.listdir(OUT)))
