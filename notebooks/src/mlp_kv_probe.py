# %% [markdown]
# # Kiểm tra riêng bộ nhớ MLP của Titans với cặp khoá–giá trị sạch
#
# Câu hỏi: khi **chỉ** ghi các cặp (k_i, v_i) sạch, không haystack, không transformer, không huấn luyện vòng ngoài,
# luật cập nhật bằng gradient của Titans có gắn được k_i → v_i không? Đọc M(k_i) rồi chọn v gần nhất (cosine) trong N giá trị.
#
# - **L1 · luật cập nhật cài tay**: M là tuyến tính (W) hoặc MLP 2 lớp (×4, GELU), có/không bọc ResidualNorm như thư viện.
#   Ghi theo lô B token (gradient tại trọng số đầu lô), momentum η, decay α, cắt norm gradient tuỳ chọn, lặp E lượt.
# - **L2 · `NeuralMemory` thật của titans-pytorch** với cấu hình A2 (chunk 16, batch 32, cap 0,1, qk_rmsnorm, max_grad_norm 1),
#   phép chiếu đặt cố định để k, v đúng bằng cặp cho trước; tốc độ ghi θ cố định qua bias của `to_adaptive_step`.

# %%
from __future__ import annotations
import json, math, os, time, itertools
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call, vmap, grad

import sys
sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(max(1, os.cpu_count() or 1))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
D = int(os.environ.get("KV_D", 64))
NS = json.loads(os.environ.get("KV_NS", "[8, 32, 128, 512]"))
TRIALS = int(os.environ.get("KV_TRIALS", 3))
OUT = os.environ.get("KV_OUT", "mlp_kv_probe.json")
print("device", DEV, "D", D, "N", NS)


def pairs(n, d, seed):
    g = torch.Generator().manual_seed(seed)
    k = F.normalize(torch.randn(n, d, generator=g), dim=-1)
    v = F.normalize(torch.randn(n, d, generator=g), dim=-1)
    return k.to(DEV), v.to(DEV)


def acc_of(pred, v):
    sim = F.normalize(pred, dim=-1) @ F.normalize(v, dim=-1).T
    return float((sim.argmax(-1) == torch.arange(len(v), device=v.device)).float().mean())

# %% [markdown]
# ## L1 · luật cập nhật Titans cài tay

# %%
class Mem(nn.Module):
    def __init__(self, d, depth, resnorm):
        super().__init__()
        self.depth, self.resnorm = depth, resnorm
        if depth == 1:
            self.w = nn.ParameterList([nn.Parameter(nn.init.xavier_uniform_(torch.empty(d, d)))])
        else:
            self.w = nn.ParameterList([nn.Parameter(nn.init.xavier_uniform_(torch.empty(d, 4 * d))),
                                       nn.Parameter(nn.init.xavier_uniform_(torch.empty(4 * d, d)))])
        self.ln = nn.LayerNorm(d, elementwise_affine=False)

    def forward(self, x):
        h = x
        for i, w in enumerate(self.w):
            h = h @ w
            if i < len(self.w) - 1:
                h = F.gelu(h)
        return self.ln(h) + x if self.resnorm else h


def run_l1(k, v, depth=2, resnorm=False, lr=0.1, B=1, mom=0.0, decay=0.0, clip=None, epochs=1, seed=0):
    torch.manual_seed(seed)
    m = Mem(k.shape[1], depth, resnorm).to(DEV)
    params = {n: p.detach().clone() for n, p in m.named_parameters()}
    S = {n: torch.zeros_like(p) for n, p in params.items()}

    def loss(p, x, y):
        return (functional_call(m, p, (x[None],))[0] - y).pow(2).mean()
    g_tok = vmap(grad(loss), in_dims=(None, 0, 0))
    for _ in range(epochs):
        for s in range(0, len(k), B):
            gs = g_tok(params, k[s:s + B], v[s:s + B])           # gradient từng token tại trọng số đầu lô
            if clip is not None:                                   # cắt norm theo token như max_grad_norm của thư viện
                nrm = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in gs.values()))
                f = (clip / (nrm + 1e-6)).clamp(max=1.0)
                gs = {n: g * f.view(-1, *[1] * (g.dim() - 1)) for n, g in gs.items()}
            for n in params:
                S[n] = mom * S[n] - lr * gs[n].sum(0)
                params[n] = (1 - decay) * params[n] + S[n]
    with torch.no_grad():
        pred = functional_call(m, params, (k,))
        return acc_of(pred, v), float((pred - v).pow(2).mean())


L1 = []
t0 = time.time()
GRID = dict(arch=[(1, False), (2, False), (2, True)], lr=[0.01, 0.1, 1.0, 10.0], B=[32], epochs=[1, 8], clip=[None, 1.0])
for n in NS:
    for (depth, rn), lr, B, ep, clip in itertools.product(GRID["arch"], GRID["lr"], GRID["B"], GRID["epochs"], GRID["clip"]):
        accs, mses = [], []
        for t in range(TRIALS):
            k, v = pairs(n, D, 1000 + t)
            a, e = run_l1(k, v, depth, rn, lr, B, 0.0, 0.0, clip, ep, seed=t)
            accs.append(a); mses.append(e)
        L1.append(dict(n=n, depth=depth, resnorm=rn, lr=lr, B=B, epochs=ep, clip=clip,
                       acc=sum(accs) / TRIALS, mse=sum(mses) / TRIALS))
    print(f"L1 N={n} xong ({time.time() - t0:.0f}s)")

def best(rows, **f):
    rs = [r for r in rows if all(r[a] == b for a, b in f.items())]
    return max(rs, key=lambda r: r["acc"]) if rs else None

print("\nL1 · độ chính xác tốt nhất trên lưới (lr, clip) cho từng kiến trúc, B, số lượt")
for n in NS:
    for depth, rn in GRID["arch"]:
        for B, ep in itertools.product(GRID["B"], GRID["epochs"]):
            b = best(L1, n=n, depth=depth, resnorm=rn, B=B, epochs=ep)
            print(f"  N={n:4d} {'linear' if depth == 1 else 'mlp' + ('+resnorm' if rn else '')}:{'':<12} B={B:2d} E={ep} "
                  f"acc={b['acc']:.2f} (lr={b['lr']}, clip={b['clip']})")

# %% [markdown]
# ## L1b · momentum và decay ở cấu hình gần A2 (B=32, cắt norm 1, lr = cap 0,1)

# %%
L1b = []
for n in NS:
    for (depth, rn), mom, dec in itertools.product(GRID["arch"], [0.0, 0.9], [0.0, 0.01]):
        accs = []
        for t in range(TRIALS):
            k, v = pairs(n, D, 1000 + t)
            accs.append(run_l1(k, v, depth, rn, 0.1, 32, mom, dec, 1.0, 1, seed=t)[0])
        L1b.append(dict(n=n, depth=depth, resnorm=rn, mom=mom, decay=dec, acc=sum(accs) / TRIALS))
        print(f"  N={n:4d} depth={depth} resnorm={rn} η={mom} α={dec}: acc={L1b[-1]['acc']:.2f}")

# %% [markdown]
# ## L2 · `NeuralMemory` thật của titans-pytorch (cấu hình A2), không huấn luyện
#
# Token ghi x_i = [k_i ; v_i] (2D chiều). Đặt to_keys = to_queries = [I 0], to_values = [0 I], 2 head giống hệt nhau, dim_head = D, đọc head 0.
# Ghi N token (lặp E lượt), rồi hỏi bằng x = [k_i ; 0] với store_mask = False (không ghi khi hỏi).

# %%
L2, L3 = [], []
try:
    from titans_pytorch import NeuralMemory

    def lin1(m):
        return next(x for x in m.modules() if isinstance(x, nn.Linear))

    def logit(p):
        return math.log(p / (1 - p))

    def build_nm(depth, theta, cap=0.1, mom=0.9, decay_bias=-5.0, max_grad_norm=1.0, chunk=16, batch=32):
        nm = NeuralMemory(dim=2 * D, chunk_size=chunk, batch_size=batch, heads=2, dim_head=D, momentum=mom is not None,
                          default_step_transform_max_lr=cap, qk_rmsnorm=True, max_grad_norm=max_grad_norm,
                          init_adaptive_step_bias=logit(theta / cap), init_decay_bias=decay_bias,
                          init_momentum_bias=logit(mom) if mom else None,
                          default_model_kwargs=dict(depth=depth, expansion_factor=4.0)).to(DEV)
        eye = torch.eye(D, device=DEV); z = torch.zeros(D, D, device=DEV)
        kq = torch.cat([eye, z], 1); vv = torch.cat([z, eye], 1)
        with torch.no_grad():                                # 2 head giống hệt nhau: k = q = [I 0]x, v = [0 I]x; đầu ra = head 0
            lin1(nm.to_keys).weight.copy_(torch.cat([kq, kq], 0))
            lin1(nm.to_values).weight.copy_(torch.cat([vv, vv], 0))
            lin1(nm.to_queries).weight.copy_(torch.cat([kq, kq], 0))
            nm.combine_heads.weight.copy_(torch.block_diag(eye, z))
            if getattr(nm, "retrieve_gate", None) is not None:   # cổng đọc theo head: đặt mở hoàn toàn
                lin = next(m for m in nm.retrieve_gate.modules() if isinstance(m, nn.Linear)); lin.weight.zero_()
        return nm

    import titans_pytorch.neural_memory as tnm
    _SOFT = tnm.softclamp_grad_norm

    def SOFT(t, max_value):                             # softclamp của thư viện, chỉ thêm: gradient đúng bằng 0 giữ là 0 (thay vì NaN)
        z = t.flatten(1).norm(dim=-1) == 0
        out = _SOFT(t, max_value)
        return torch.where(z.view(-1, *[1] * (t.dim() - 1)), torch.zeros_like(out), out)

    def hard_clip(t, max_value):                        # cắt norm chuẩn: g·min(1, c/‖g‖), gradient 0 vẫn là 0
        if t.numel() == 0:
            return t
        f = t.flatten(1).norm(dim=-1).clamp(min=1e-12)
        f = (max_value / f).clamp(max=1.0).view(-1, *[1] * (t.dim() - 1))
        return t * f

    def run_l2(n, depth, theta, mom, decay_bias, clip, t, epochs=1):
        tnm.softclamp_grad_norm = hard_clip if clip == "hard" else SOFT
        torch.manual_seed(t)
        nm = build_nm(depth, theta, mom=mom, decay_bias=decay_bias, max_grad_norm=None if clip is None else 1.0)
        k, v = pairs(n, D, 1000 + t)
        w = torch.cat([k, v], -1)
        tot = n * epochs
        pad = (-tot) % 64                                    # phần hỏi bắt đầu ở biên lô 32 và chunk 16
        x = torch.cat([w] * epochs + [torch.zeros(pad, 2 * D, device=DEV), torch.cat([k, torch.zeros_like(k)], -1)], 0)[None]
        mask = torch.zeros(1, x.shape[1], dtype=torch.bool, device=DEV); mask[:, :tot] = True   # đệm và câu hỏi: không ghi
        with torch.no_grad():
            r, _ = nm(x, store_mask=mask)
        return acc_of(r[0, -n:, :D], v)

    print("\nL2 · module thật (cấu hình A2: chunk 16, batch 32, cap 0,1, qk_rmsnorm)")
    CONF = [("A2: softclamp thư viện, η=0,9, α bias −5", 0.9, -5.0, "soft"),
            ("cắt norm cứng 1,0", 0.9, -5.0, "hard"),
            ("không cắt norm", 0.9, -5.0, None),
            ("không cắt, không momentum", None, -5.0, None),
            ("không cắt, không decay", 0.9, -30.0, None)]
    for depth, theta, n, (cname, mom, db, clip), ep in itertools.product([1, 2], [0.01, 0.05, 0.099], NS, CONF, [1, 4]):
        accs = [run_l2(n, depth, theta, mom, db, clip, t, ep) for t in range(TRIALS)]
        L2.append(dict(depth=depth, theta=theta, n=n, conf=cname, epochs=ep, acc=sum(accs) / TRIALS))
        print(f"  depth={depth} θ={theta:<5} N={n:4d} E={ep} {cname:<42}: acc={L2[-1]['acc']:.2f}")

    # L3 · record sạch xen giữa haystack. θ theo token đặt chính xác: record θ_r, haystack θ_h
    # (θ_h = 0,0003 là mức titans_mask học được trên A2; θ_h = θ_r là không chọn lọc).
    THETA = {}

    def fixed_theta(adaptive_step):                     # bỏ qua đầu vào, trả θ đã đặt sẵn; thư viện gọi lần lượt theo từng lô ghi
        i, m = THETA["i"], adaptive_step.shape[1]
        THETA["i"] = i + m
        return THETA["t"][:, i:i + m]

    def run_l3(n, hay, depth, th_r, th_h, clip, t, decay_bias=-5.0):
        tnm.softclamp_grad_norm = hard_clip if clip == "hard" else SOFT
        torch.manual_seed(t)
        nm = build_nm(depth, 0.05, mom=0.9, decay_bias=decay_bias, max_grad_norm=None if clip is None else 1.0)
        nm.adaptive_step_transform = fixed_theta
        k, v = pairs(n, D, 1000 + t)
        hk, hv = pairs(hay, D, 5000 + t)
        g = torch.Generator().manual_seed(t)
        pos = torch.randperm(n + hay, generator=g)[:n].sort().values.to(DEV)   # vị trí record trong luồng ghi
        is_rec = torch.zeros(n + hay, dtype=torch.bool, device=DEV); is_rec[pos] = True
        w = torch.empty(n + hay, 2 * D, device=DEV)
        w[is_rec] = torch.cat([k, v], -1); w[~is_rec] = torch.cat([hk, hv], -1)
        tot = n + hay
        pad = (-tot) % 64
        x = torch.cat([w, torch.zeros(pad, 2 * D, device=DEV), torch.cat([k, torch.zeros_like(k)], -1)], 0)[None]
        th = torch.zeros(x.shape[1], device=DEV); th[:tot] = th_h; th[:tot][is_rec] = th_r
        THETA["t"] = th[None].repeat(2, 1); THETA["i"] = 0                   # 2 head
        with torch.no_grad():
            r, _ = nm(x)                                                     # θ = 0 ở phần đệm và câu hỏi: không ghi
        return acc_of(r[0, -n:, :D], v)

    L3 = []
    print("\nL3 · N record (θ_r = 0,099) xen giữa H token haystack")
    for depth, hay, th_h, (cname, clip, db) in itertools.product(
            [1, 2], [0, 256, 1024, 4096], [0.099, 0.003, 0.0003],
            [("softclamp thư viện (A2)", "soft", -5.0), ("cắt norm cứng", "hard", -5.0), ("không cắt", None, -5.0),
             ("cắt cứng, không decay", "hard", -30.0)]):
        if hay == 0 and th_h != 0.099:
            continue
        n = 32
        accs = [run_l3(n, hay, depth, 0.099, th_h, clip, t, db) for t in range(TRIALS)]
        L3.append(dict(depth=depth, n=n, hay=hay, theta_hay=th_h, conf=cname, acc=sum(accs) / TRIALS))
        print(f"  depth={depth} N={n} H={hay:5d} θ_h={th_h:<7} {cname:<24}: acc={L3[-1]['acc']:.2f}")
except Exception as e:  # noqa: BLE001
    import traceback; traceback.print_exc()
    L3 = [dict(error=repr(e))]

# %%
json.dump(dict(D=D, NS=NS, trials=TRIALS, L1=L1, L1b=L1b, L2=L2, L3=L3), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("đã ghi", OUT)
