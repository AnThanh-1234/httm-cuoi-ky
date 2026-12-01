# %% [markdown]
# # Ba kịch bản lý thuyết dự đoán Titans có lợi: so công bằng với TTT
#
# Dùng lại toàn bộ hạ tầng của `capacity_fair.py`: TTT bằng dual form của ttt_core, Titans bằng NeuralMemory
# (không cắt norm), cùng ngân sách tham số bộ nhớ P, dò siêu tham số riêng trên seed 0, báo cáo trên seed 1–3.
#
# 1. **repeat**: N sự kiện, mỗi sự kiện xuất hiện R lần ở vị trí ngẫu nhiên trong luồng. Hỏi mọi sự kiện.
# 2. **overwrite**: K khoá, mỗi khoá được gán lại U lần theo thứ tự ngẫu nhiên. Hỏi giá trị mới nhất.
#    Ứng viên là mọi giá trị từng được ghi; "stale" là trả về một giá trị cũ của chính khoá đó.
#    Titans được dò thêm hệ số quên α. TTT trong ttt_core không có cơ chế quên, nên có thêm đối chứng
#    "TTT + decay": W ← (1 − α)·W sau mỗi lô 16 token, α dò trên cùng lưới.
# 3. **cluster**: khoá là tâm cụm (16 cụm) cộng nhiễu σ, tức các khoá gần nhau. Mỗi sự kiện ghi R lần.
#
# Điều kiện thắng (đặt trước khi chạy): ở một ô, Titans "hơn" khi mọi seed của Titans cao hơn mọi seed
# của TTT cùng ngân sách và cùng loại bộ nhớ.

# %%
from __future__ import annotations
import json, math, os, sys, time, itertools, runpy
from pathlib import Path
import torch, torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
os.environ.update(CAP_NS="[]", CAP_EPOCHS="[]", CAP_OUT=os.devnull, CAP_ROOT=str(HERE.parent.parent))
C = runpy.run_path(str(HERE / "capacity_fair.py"))          # chỉ lấy hàm, không chạy lưới của bài dung lượng
pairs, run_ttt, run_titans, D = C["pairs"], C["run_ttt"], C["run_titans"], C["D"]
ALL = C["MODELS"]
MODELS = {k: ALL[k] for k in ["TTT-Linear", "Titans tuyến tính", "TTT-MLP h256", "Titans MLP e4 (A2)"]}
# Đối chứng: TTT thêm weight decay (không có trong paper TTT), dò hệ số decay như hệ số quên của Titans
MODELS["TTT-Linear + decay"] = ("ttt", dict(ALL["TTT-Linear"][1], decay=True), ALL["TTT-Linear"][2])
MODELS["TTT-MLP h256 + decay"] = ("ttt", dict(ALL["TTT-MLP h256"][1], decay=True), ALL["TTT-MLP h256"][2])
TTT_LR = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
TIT_LR = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
DECAY_BIAS = [-30.0, -8.0, -6.0, -4.0, -2.0]               # α = σ(bias) mỗi chunk 16 token: ≈0, 3e-4, 2,5e-3, 0,018, 0,12
TUNE_SEED, EVAL_SEEDS = 0, json.loads(os.environ.get("SC_EVAL_SEEDS", "[1, 2, 3]"))
QUICK = os.environ.get("SC_QUICK", "0") == "1"
OUT = os.environ.get("SC_OUT", "scenarios_fair.json")
rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))

# %% [markdown]
# ## Sinh luồng ghi cho từng kịch bản
# Mỗi hàm trả: K, V (luồng ghi), Q (câu hỏi), cand (ma trận ứng viên), gold (chỉ số đúng), stale (mặt nạ ứng viên cũ của cùng khoá)

# %%
def gen_repeat(seed, n, r):
    k, v = pairs(n, seed)
    g = torch.Generator().manual_seed(seed)
    order = torch.arange(n).repeat(r)[torch.randperm(n * r, generator=g)]
    return k[order], v[order], k, v, torch.arange(n), None


def gen_overwrite(seed, n, u):
    k, _ = pairs(n, seed)
    g = torch.Generator().manual_seed(seed)
    vals = rms(torch.randn(n, u, D, generator=g))
    keys = torch.arange(n).repeat(u)[torch.randperm(n * u, generator=g)]
    cnt = torch.zeros(n, dtype=torch.long); vi = torch.empty(n * u, dtype=torch.long)
    for t, key in enumerate(keys.tolist()):                # giá trị thứ cnt[key] của khoá đó, theo thứ tự thời gian
        vi[t] = key * u + cnt[key]; cnt[key] += 1
    cand = vals.reshape(n * u, D)
    gold = torch.arange(n) * u + (u - 1)
    owner = torch.arange(n * u) // u
    stale = (owner[None, :] == torch.arange(n)[:, None]) & (torch.arange(n * u)[None, :] != gold[:, None])
    return k[keys], cand[vi], k, cand, gold, stale


def gen_cluster(seed, n, r, sigma, n_clusters=16):
    g = torch.Generator().manual_seed(seed)
    centers = rms(torch.randn(n_clusters, D, generator=g))
    k = rms(centers[torch.arange(n) % n_clusters] + sigma * torch.randn(n, D, generator=g))
    v = rms(torch.randn(n, D, generator=g))
    order = torch.arange(n).repeat(r)[torch.randperm(n * r, generator=g)]
    return k[order], v[order], k, v, torch.arange(n), None


def evaluate(pred, cand, gold, stale):
    sim = F.normalize(pred, dim=-1) @ F.normalize(cand, dim=-1).T
    a = sim.argmax(-1)
    acc = float((a == gold).float().mean())
    st = float(stale[torch.arange(len(a)), a].float().mean()) if stale is not None else None
    return (0.0 if math.isnan(acc) else acc), st


def run(name, hp, data, seed):
    fam, cfg, _ = MODELS[name]
    K, V, Q, cand, gold, stale = data
    w = torch.ones(len(K))
    if fam == "ttt":
        pred = run_ttt(cfg["kind"], cfg["hidden"], K, V, hp["lr"] * w / D, Q, seed, decay=hp.get("decay", 0.0))
    else:
        pred = run_titans(cfg["depth"], cfg["expansion"], K, V, hp["lr"] * w, Q, seed, mom=hp["mom"], decay_bias=hp["decay"])
    return evaluate(pred, cand, gold, stale)


def tune(name, gen, tune_decay):
    """Dò trên seed 0. Titans: (lr, momentum) khi không quên → (nếu cần) hệ số quên → dò lại lr ở hệ số quên đó."""
    data = gen(TUNE_SEED)
    score = lambda hp: run(name, hp, data, TUNE_SEED)[0]
    if MODELS[name][0] == "ttt":
        best = max([dict(lr=lr) for lr in TTT_LR], key=score)
        if MODELS[name][1].get("decay") and tune_decay:      # cùng quy trình 2 bước như Titans, α = 0 nằm trong lưới
            alphas = [0.0] + [1 / (1 + math.exp(-b)) for b in DECAY_BIAS if b > -30]
            best = max([dict(best, decay=a) for a in alphas], key=score)
            best = max([dict(best, lr=lr) for lr in TTT_LR], key=score)
        return best
    grid = [dict(lr=lr, mom=m, decay=-30.0) for lr in TIT_LR for m in (None, 0.9)]
    best = max(grid, key=score)
    if tune_decay:
        best = max([dict(best, decay=db) for db in DECAY_BIAS], key=score)
        best = max([dict(best, lr=lr) for lr in TIT_LR], key=score)
    return best

# %% [markdown]
# ## Chạy

# %%
CELLS = []
for n, r in ([(256, 3)] if QUICK else [(128, 3), (256, 3), (512, 3), (1024, 3), (512, 1)]):
    CELLS.append(("repeat", dict(n=n, r=r), lambda s, n=n, r=r: gen_repeat(s, n, r), False))
for n, u in ([(64, 16)] if QUICK else [(32, 16), (64, 16), (64, 64), (256, 16)]):
    CELLS.append(("overwrite", dict(n=n, u=u), lambda s, n=n, u=u: gen_overwrite(s, n, u), True))
for n, sig, r in ([(256, 0.25, 3)] if QUICK else [(64, 0.5, 1), (256, 0.5, 3), (64, 0.25, 1), (256, 0.25, 3)]):
    CELLS.append(("cluster", dict(n=n, sigma=sig, r=r), lambda s, n=n, sig=sig, r=r: gen_cluster(s, n, r, sig), False))

RES = []
t0 = time.time()
for scen, params, gen, tune_decay in CELLS:
    for name in MODELS:
        hp = tune(name, gen, tune_decay)
        out = [run(name, hp, gen(s), s) for s in EVAL_SEEDS]
        accs = [o[0] for o in out]; stales = [o[1] for o in out]
        row = dict(scenario=scen, **params, model=name, family=MODELS[name][0], P=MODELS[name][2], hp=hp,
                   acc=sum(accs) / len(accs), per_seed=accs,
                   stale=(sum(stales) / len(stales)) if stales[0] is not None else None)
        if MODELS[name][0] == "titans" and hp["decay"] != -30.0:     # cùng siêu tham số, tắt quên
            nd = [run(name, dict(hp, decay=-30.0), gen(s), s)[0] for s in EVAL_SEEDS]
            row["acc_no_decay"] = sum(nd) / len(nd)
        RES.append(row)
        print(f"{scen:<9} {json.dumps(params):<34} {name:<20} acc={row['acc']:.3f}"
              + (f" stale={row['stale']:.3f}" if row["stale"] is not None else "")
              + (f" (tắt quên: {row['acc_no_decay']:.3f})" if "acc_no_decay" in row else "")
              + f"  hp={hp}  [{time.time() - t0:.0f}s]")

# %%
def verdicts():
    out = []
    pairs_ = [("Titans tuyến tính", "TTT-Linear"), ("Titans MLP e4 (A2)", "TTT-MLP h256"),
              ("Titans tuyến tính", "TTT-Linear + decay"), ("Titans MLP e4 (A2)", "TTT-MLP h256 + decay")]
    keyf = lambda r: (r["scenario"], json.dumps({k: r[k] for k in ("n", "r", "u", "sigma") if k in r}))
    cells = sorted({keyf(r) for r in RES})
    for c in cells:
        for t, o in pairs_:
            a = next(r for r in RES if keyf(r) == c and r["model"] == t)
            b = next(r for r in RES if keyf(r) == c and r["model"] == o)
            v = 1 if min(a["per_seed"]) > max(b["per_seed"]) else -1 if max(a["per_seed"]) < min(b["per_seed"]) else 0
            out.append(dict(scenario=c[0], params=json.loads(c[1]), titans=t, ttt=o, diff=a["acc"] - b["acc"], verdict=v))
    return out

V = verdicts()
print("\nTitans − TTT cùng ngân sách (1 = mọi seed Titans cao hơn, -1 = ngược lại, 0 = chồng lấn)")
for x in V:
    print(f"  {x['scenario']:<9} {json.dumps(x['params']):<34} {x['titans']:<20} − {x['ttt']:<21} {x['diff']*100:+6.1f} đ%  → {x['verdict']}")
json.dump(dict(D=D, tune_seed=TUNE_SEED, eval_seeds=EVAL_SEEDS, decay_bias_grid=DECAY_BIAS,
               models={k: dict(family=v[0], P=v[2], **v[1]) for k, v in MODELS.items()}, results=RES, verdicts=V),
          open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("đã ghi", OUT, f"({time.time() - t0:.0f}s)")
