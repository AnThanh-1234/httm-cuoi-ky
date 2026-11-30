"""Mô hình SWA → Memory → SWA dùng chung cho các notebook cơ chế (được chèn bằng @@INLINE; đọc hằng số cấu hình từ notebook)."""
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

class SurpriseGate(nn.Module):
    """Cổng ghi theo surprise thật (ý tưởng 2b): loss liên kết của token t được nhân với g = σ(a·(log ℓ_t − log τ)).
    g tính trên ℓ đã detach nên KHÔNG đổi hướng gradient theo trọng số memory, chỉ thu nhỏ bước ghi của token ít gây
    ngạc nhiên. τ học được ở vòng ngoài. Thay cho `default_loss_fn` của titans-pytorch."""
    def __init__(self, a=4.0):
        super().__init__(); self.a = float(a); self.log_tau = nn.Parameter(torch.zeros(()))
    def forward(self, pred, target):
        l = (pred - target).pow(2).mean(dim=-1)
        g = torch.sigmoid(self.a * (torch.log(l.detach() + 1e-6) - self.log_tau))
        return l * g

TITANS_FAMILY = ("titans", "no_decay", "no_momentum", "linear", "titans_lowbias", "titans_surprise", "titans_mask",
                 "titans_hc", "titans_mask_hc")

# Biến thể *_hc: thay softclamp của thư viện bằng cắt norm cứng. softclamp_grad_norm tính tanh(2‖g‖)·c/2 + c/2, nên ‖g‖ → 0
# vẫn ra c/2: mọi chunk, kể cả haystack có θ rất nhỏ, đều bị ghi với ‖g‖ ≥ 0,5 và θ mất tác dụng (xem result/mlp-kv-probe).
import titans_pytorch.neural_memory as _tnm
_SOFTCLAMP = _tnm.softclamp_grad_norm
HARD_CLIP = [False]                  # Net.mem_read bật/tắt theo biến thể trước mỗi lần gọi bộ nhớ
CLIP_CALLS = {"soft": 0, "hard": 0}  # bằng chứng trong output rằng bản vá thực sự được gọi

def _grad_clip(t, max_value):
    CLIP_CALLS["hard" if HARD_CLIP[0] else "soft"] += 1
    if not HARD_CLIP[0]:
        return _SOFTCLAMP(t, max_value)
    if t.numel() == 0:
        return t
    n = t.flatten(1).norm(dim=-1).clamp_min(1e-12)
    return t * (max_value / n).clamp(max=1.0).view(-1, *[1] * (t.dim() - 1))

_tnm.softclamp_grad_norm = _grad_clip

def base_variant(variant):
    return variant[:-3] if variant.endswith("_hc") else variant

def build_memory(variant, d, h, loss_fn=None):
    variant = base_variant(variant)
    if variant == "ttt_linear":
        return TTTMem(d, h, d // h, MEM_CHUNK, "linear")
    extra = {}
    if variant == "titans_lowbias":
        extra["init_adaptive_step_bias"] = -4.0        # θ khởi đầu ≈ cap·σ(−4) ≈ 0,018·cap: mặc định gần như không ghi
    if loss_fn is not None:
        extra["store_memory_loss_fn"] = loss_fn
    mem = NeuralMemory(dim=d, chunk_size=MEM_CHUNK, batch_size=MEM_BATCH, heads=h, dim_head=d // h,
                       momentum=(variant != "no_momentum"), default_step_transform_max_lr=INNER_LR_CAP,
                       default_model_kwargs=dict(depth=1 if variant == "linear" else 2, expansion_factor=4.0),
                       qk_rmsnorm=True, max_grad_norm=1.0, init_decay_bias=INIT_DECAY_BIAS, **extra)
    for i, p in enumerate(mem.memory_model_parameters):   # tham số tạo bằng repeat (stride 0) → clone để Adam ghi được
        mem.memory_model_parameters[i] = nn.Parameter(p.detach().clone().contiguous())
    if variant == "no_decay":
        mem.to_decay_factor.append(DecayCap(0.0))
    return mem

class Net(nn.Module):
    def __init__(self, variant):
        super().__init__()
        d = D_MODEL; self.variant = variant; self.base = base_variant(variant); self.hard_clip = variant.endswith("_hc")
        self.emb = nn.Embedding(VOCAB, d)
        self.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(7)])
        self.swa1, self.mlp1 = SWA(d, HEADS, SWA_WINDOW), MLP(d)
        self.surprise_gate = SurpriseGate() if self.base == "titans_surprise" else None
        self.mem = None if variant == "swa_only" else build_memory(variant, d, HEADS, loss_fn=self.surprise_gate)
        self.write_lr = None          # titans_mask: tốc độ ghi θ_t theo token (để tính loss phụ lúc train)
        self.mlp2 = MLP(d)
        self.swa3, self.mlp3 = SWA(d, HEADS, SWA_WINDOW), MLP(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.trace = None

    def mem_read(self, x):
        HARD_CLIP[0] = self.hard_clip
        if self.variant == "ttt_linear":
            r, _, info = self.mem(x, want_trace=self.trace is not None)
            if self.trace is not None:
                self.trace.update(surprise=info["surprise"].cpu().numpy(), lr=info["lr"].cpu().numpy())
            return r
        if self.base == "titans_mask" and self.training:
            r, _, sur = self.mem(x, return_surprises=True)
            self.write_lr = sur[1]                      # (b, heads, T), giá trị trong (0, INNER_LR_CAP)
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
