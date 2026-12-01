# %% [markdown]
# # Bài dung lượng công bằng: Titans vs TTT cùng ngân sách bộ nhớ
#
# Ghi N cặp (k_i, v_i) ngẫu nhiên vào bộ nhớ, rồi hỏi bằng k_i và chọn v gần nhất (cosine) trong N giá trị. Mức đoán mò là 1/N.
# Không có phép chiếu học được, không có huấn luyện vòng ngoài: chỉ so luật cập nhật và kiến trúc bộ nhớ.
#
# - Ngân sách P = số tham số trạng thái bộ nhớ trên 1 head. Khoá và giá trị có d = 64 chiều.
#   P = d² (4.096): TTT-Linear, Titans tuyến tính (depth 1), TTT-MLP ẩn 32, Titans MLP expansion 0,5.
#   P = 8d² (32.768): TTT-MLP ẩn 256 (mặc định của ttt_core), Titans MLP expansion 4 (cấu hình A2).
# - Cả hai cập nhật theo lô 16 token, gradient tại trọng số đầu lô. Hàm bộ nhớ đều có dạng f(k) = k + LN(g(k)).
# - TTT: dùng nguyên ttt_linear_block / ttt_mlp_block của web/reference/ttt_core.py (dual form).
# - Titans: NeuralMemory của titans-pytorch 0.6.0, không decay, không cắt norm (như paper và như TTT); momentum được dò.
#   Hai dòng tham chiếu ở lr tốt nhất: cắt norm cứng 1,0 và softclamp của thư viện (cấu hình A2, xem result/mlp-kv-probe).
# - Learning rate dò trên seed 0, kết quả báo cáo là trung bình seed 1–3.

# %%
from __future__ import annotations
import json, math, os, sys, time, itertools
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(os.environ.get("CAP_ROOT", Path.cwd()))
sys.path.insert(0, str(ROOT / "web" / "reference"))
from ttt_core import ttt_linear_block, ttt_mlp_block, ln_fwd  # noqa: E402
import titans_pytorch.neural_memory as tnm  # noqa: E402
from titans_pytorch import NeuralMemory  # noqa: E402

torch.set_num_threads(max(1, os.cpu_count() or 1))
D = 64
BLOCK = 16
NS = json.loads(os.environ.get("CAP_NS", "[16, 32, 64, 128, 256, 512, 1024, 2048]"))
EPOCHS = json.loads(os.environ.get("CAP_EPOCHS", "[1, 4]"))
TUNE_SEED, EVAL_SEEDS = 0, json.loads(os.environ.get("CAP_EVAL_SEEDS", "[1, 2, 3]"))
OUT = os.environ.get("CAP_OUT", "capacity_fair.json")


def pairs(n, seed, offset=0):
    g = torch.Generator().manual_seed(10_000 * seed + offset)
    k = torch.randn(n, D, generator=g); v = torch.randn(n, D, generator=g)
    rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))           # rms 1 / chiều, như sau RMSNorm
    return rms(k), rms(v)


def acc_of(pred, v):
    sim = F.normalize(pred, dim=-1) @ F.normalize(v, dim=-1).T
    return float((sim.argmax(-1) == torch.arange(len(v))).float().mean())

# %% [markdown]
# ## TTT (dual form của ttt_core)

# %%
def run_ttt(kind, hidden, k_all, v_all, eta_tok, q, seed, decay=0.0):
    """decay > 0: đối chứng 'TTT có weight decay' (không có trong paper TTT): W ← (1 − decay)·W sau mỗi lô 16 token,
    cùng nhịp với hệ số quên α theo chunk của Titans."""
    torch.manual_seed(seed)
    f = D
    if kind == "linear":
        st = {"W1": torch.randn(1, 1, f, f) * 0.02, "b1": torch.zeros(1, 1, 1, f)}
        block = ttt_linear_block
    else:
        st = {"W1": torch.randn(1, 1, f, hidden) * 0.02, "b1": torch.zeros(1, 1, 1, hidden),
              "W2": torch.randn(1, 1, hidden, f) * 0.02, "b2": torch.zeros(1, 1, 1, f)}
        block = ttt_mlp_block
    ln_w, ln_b = torch.ones(1, 1, f), torch.zeros(1, 1, f)
    K, V, E = k_all[None, None], v_all[None, None], eta_tok[None, None]
    for s in range(0, K.shape[2], BLOCK):
        sl = slice(s, s + BLOCK)          # block(state, q, k, v, eta, ...): lúc ghi q = k
        _, st, _ = block(st, K[:, :, sl], K[:, :, sl], V[:, :, sl], E[:, :, sl], ln_w, ln_b)
        if decay:
            st = {n: (1 - decay) * w for n, w in st.items()}
    Q = q[None, None]
    if kind == "linear":
        z = Q @ st["W1"] + st["b1"]
    else:
        z = F.gelu(Q @ st["W1"] + st["b1"]) @ st["W2"] + st["b2"]
    return (Q + ln_fwd(z, ln_w, ln_b))[0, 0]

# %% [markdown]
# ## Titans (NeuralMemory của titans-pytorch)

# %%
_SOFT = tnm.softclamp_grad_norm


def soft_safe(t, c):                      # softclamp gốc; gradient đúng bằng 0 (đệm, θ = 0) giữ là 0 thay vì NaN
    z = t.flatten(1).norm(dim=-1) == 0
    return torch.where(z.view(-1, *[1] * (t.dim() - 1)), torch.zeros_like(t), _SOFT(t, c))


def hard_clip(t, c):
    if t.numel() == 0:
        return t
    n = t.flatten(1).norm(dim=-1).clamp_min(1e-12)
    return t * (c / n).clamp(max=1.0).view(-1, *[1] * (t.dim() - 1))


THETA = {}


def fixed_theta(adaptive_step):           # θ theo token đặt sẵn; thư viện gọi lần lượt theo từng lô ghi
    i, m = THETA["i"], adaptive_step.shape[1]
    THETA["i"] = i + m
    return THETA["t"][:, i:i + m]


def lin1(m):
    return next(x for x in m.modules() if isinstance(x, nn.Linear))


def run_titans(depth, expansion, k_all, v_all, theta_tok, q, seed, clip=None, mom=0.9, decay_bias=-30.0):
    tnm.softclamp_grad_norm = hard_clip if clip == "hard" else soft_safe
    torch.manual_seed(seed)
    nm = NeuralMemory(dim=2 * D, chunk_size=BLOCK, batch_size=BLOCK, heads=2, dim_head=D, momentum=mom is not None,
                      qk_rmsnorm=True, max_grad_norm=None if clip is None else 1.0, init_decay_bias=decay_bias,
                      init_momentum_bias=math.log(mom / (1 - mom)) if mom else None,
                      adaptive_step_transform=fixed_theta,
                      default_model_kwargs=dict(depth=depth, expansion_factor=expansion))
    eye, z = torch.eye(D), torch.zeros(D, D)
    kq, vv = torch.cat([eye, z], 1), torch.cat([z, eye], 1)
    with torch.no_grad():                 # 2 head giống hệt nhau: k = q = [I 0]x, v = [0 I]x, đầu ra = head 0
        lin1(nm.to_keys).weight.copy_(torch.cat([kq, kq], 0))
        lin1(nm.to_values).weight.copy_(torch.cat([vv, vv], 0))
        lin1(nm.to_queries).weight.copy_(torch.cat([kq, kq], 0))
        nm.combine_heads.weight.copy_(torch.block_diag(eye, z))
        lin1(nm.retrieve_gate).weight.zero_()
    T = len(k_all)
    pad = (-T) % (2 * BLOCK)
    x = torch.cat([torch.cat([k_all, v_all], -1), torch.zeros(pad, 2 * D), torch.cat([q, torch.zeros_like(q)], -1)], 0)[None]
    th = torch.zeros(x.shape[1]); th[:T] = theta_tok
    THETA["t"] = th[None].repeat(2, 1); THETA["i"] = 0
    with torch.no_grad():
        r, _ = nm(x)
    return r[0, -len(q):, :D]

# %% [markdown]
# ## Chạy

# %%
MODELS = {   # tên: (họ, cấu hình, ngân sách P)
    "TTT-Linear": ("ttt", dict(kind="linear", hidden=None), D * D),
    "TTT-MLP h32": ("ttt", dict(kind="mlp", hidden=32), 2 * D * 32),
    "Titans tuyến tính": ("titans", dict(depth=1, expansion=1.0), D * D),
    "Titans MLP e0,5": ("titans", dict(depth=2, expansion=0.5), 2 * D * 32),
    "TTT-MLP h256": ("ttt", dict(kind="mlp", hidden=256), 2 * D * 256),
    "Titans MLP e4 (A2)": ("titans", dict(depth=2, expansion=4.0), 2 * D * 256),
}
LR_GRID = {"ttt": [(lr, None) for lr in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]],          # η_base, chia cho d như TTTMem
           "titans": [(lr, m) for lr in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]   # θ theo token (A2 dùng cap 0,1)
                      for m in [None, 0.9]]}                                           # momentum là một phần thiết kế: cho dò


def write_stream(n, seed, epochs, hay=0, hay_ratio=1.0):
    k, v = pairs(n, seed)
    if hay:
        hk, hv = pairs(hay, seed, offset=1)
        g = torch.Generator().manual_seed(seed)
        pos = torch.randperm(n + hay, generator=g)[:n].sort().values
        rec = torch.zeros(n + hay, dtype=torch.bool); rec[pos] = True
        K = torch.empty(n + hay, D); V = torch.empty(n + hay, D)
        K[rec], V[rec], K[~rec], V[~rec] = k, v, hk, hv
        w = torch.where(rec, 1.0, hay_ratio)
    else:
        K, V, w = k, v, torch.ones(n)
    return K.repeat(epochs, 1), V.repeat(epochs, 1), w.repeat(epochs), k, v


def score(name, hp, n, seed, epochs, hay=0, hay_ratio=1.0, **kw):
    fam, cfg, _ = MODELS[name]
    lr, mom = hp
    K, V, w, k, v = write_stream(n, seed, epochs, hay, hay_ratio)
    if fam == "ttt":
        pred = run_ttt(cfg["kind"], cfg["hidden"], K, V, lr * w / D, k, seed)
    else:
        pred = run_titans(cfg["depth"], cfg["expansion"], K, V, lr * w, k, seed, mom=mom, **kw)
    a = acc_of(pred, v)
    return 0.0 if math.isnan(a) else a


RES = []
t0 = time.time()
for name, ep, n in itertools.product(MODELS, EPOCHS, NS):
    fam = MODELS[name][0]
    tune = {hp: score(name, hp, n, TUNE_SEED, ep) for hp in LR_GRID[fam]}
    lr = max(tune, key=tune.get)
    accs = [score(name, lr, n, s, ep) for s in EVAL_SEEDS]
    row = dict(model=name, family=fam, P=MODELS[name][2], n=n, epochs=ep, lr=lr[0], momentum=lr[1], tune={str(h): a for h, a in tune.items()}, acc=sum(accs) / len(accs), per_seed=accs)
    if fam == "titans":
        for c in ("hard", "soft"):
            a = [score(name, lr, n, s, ep, clip=c) for s in EVAL_SEEDS]
            row["acc_" + c] = sum(a) / len(a)
    RES.append(row)
    print(f"{name:<20} P={row['P']:6d} E={ep} N={n:5d} lr={lr[0]:<5} η={lr[1]} acc={row['acc']:.3f}"
          + (f"  (cắt cứng {row['acc_hard']:.3f} · softclamp {row['acc_soft']:.3f})" if fam == "titans" else "") + f"  [{time.time() - t0:.0f}s]")

# %% [markdown]
# ## Có haystack: N record xen giữa 4.096 token rác, rác được ghi với lr nhỏ hơn 300 lần (mức titans_mask học được)

# %%
HAY = []
for name, n in itertools.product(MODELS, [64, 256]):
    lr = next(((r["lr"], r["momentum"]) for r in RES if r["model"] == name and r["n"] == n and r["epochs"] == 1), None)
    if lr is None:
        continue
    for ratio in [1.0, 1 / 300]:
        accs = [score(name, lr, n, s, 1, hay=4096, hay_ratio=ratio) for s in EVAL_SEEDS]
        HAY.append(dict(model=name, n=n, hay=4096, hay_ratio=ratio, lr=lr[0], momentum=lr[1], acc=sum(accs) / len(accs)))
        print(f"  haystack {name:<20} N={n:4d} lr_rác/lr_record={ratio:.4f}: acc={HAY[-1]['acc']:.3f}")

json.dump(dict(D=D, block=BLOCK, eval_seeds=EVAL_SEEDS, tune_seed=TUNE_SEED, models={k: dict(family=v[0], P=v[2], **v[1]) for k, v in MODELS.items()},
               lr_grid={k: [list(h) for h in v] for k, v in LR_GRID.items()}, results=RES, haystack=HAY), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("đã ghi", OUT, f"({time.time() - t0:.0f}s)")
