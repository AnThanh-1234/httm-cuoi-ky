"""Generator v24 = v23 + unfreeze 1 layer cuối của backbone.

Ly do: cac variant v16-v23 deu co corr(mem,reset)~0.99 -> hidden tai dap an khong
the hien duoc viec truy van fast-weight. README da de xuat unfreeze 1-2 layer cuoi
de query tot hon. v24 thử 1 layer (22/22) + final norm, LR backbone = LR/20.

Thay doi:
  - backbone float32 (tranh AdamW tren fp16), GradScaler tat
  - unfreeze lm.model.layers[-1] + lm.model.norm
  - trainable_parameters() tinh ca params backbone dang requires_grad
  - optimizer 2 group: backbone LR*0.05, adapter/memory LR
  - lich LR giu ti le 0.05 cho group backbone
  - clip_grad_norm_ lay tensor tu opt.param_groups

Cach dung: python make_titans_pair_v24.py <slug> <title>
"""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mk23", os.path.join(HERE, "make_titans_pair_v23.py"))
m23 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m23)
base = m23.base

OLD_DTYPE = '    _dt = torch.float16 if device == "cuda" else torch.float32\n'
NEW_DTYPE = '    _dt = torch.float32          # v24: train 1 layer cuoi -> fp32 on dinh\n'

OLD_FREEZE = (
    "for p in lm.parameters():\n"
    "    p.requires_grad_(False)\n"
)
NEW_FREEZE = (
    "for p in lm.parameters():\n"
    "    p.requires_grad_(False)\n"
    "UNFREEZE_LAYERS = 1                     # v24: chi layer cuoi + norm\n"
    "for _layer in lm.model.layers[-UNFREEZE_LAYERS:]:\n"
    "    for p in _layer.parameters():\n"
    "        p.requires_grad_(True)\n"
    "for p in lm.model.norm.parameters():\n"
    "    p.requires_grad_(True)\n"
)

OLD_TRAIN = (
    "    def trainable_parameters(self):\n"
    "        return [p for p in list(self.mem.parameters()) + list(self.out.parameters()) + [self.gate] if p.requires_grad]\n"
)
NEW_TRAIN = (
    "    def trainable_parameters(self):\n"
    "        return [p for p in list(self.lm.parameters()) + list(self.mem.parameters()) + list(self.out.parameters()) + [self.gate] if p.requires_grad]\n"
)

OLD_OPT = (
    "params = model.trainable_parameters()\n"
    "opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, betas=(0.9, 0.95))\n"
)
NEW_OPT = (
    "bb = [p for p in model.lm.parameters() if p.requires_grad]\n"
    "ad = [p for p in list(model.mem.parameters()) + list(model.out.parameters()) + [model.gate] if p.requires_grad]\n"
    "params = [{\"params\": bb, \"lr\": LR * 0.05}, {\"params\": ad, \"lr\": LR}]\n"
    "opt = torch.optim.AdamW(params, weight_decay=0.0, betas=(0.9, 0.95))\n"
)

OLD_SCALER = 'scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))\n'
NEW_SCALER = 'scaler = torch.amp.GradScaler("cuda", enabled=False)  # v24: fp32, khong can scale\n'

OLD_LR = (
    "    for g in opt.param_groups:\n"
    "        g[\"lr\"] = lr_at(step)\n"
)
NEW_LR = (
    "    for _gi, g in enumerate(opt.param_groups):\n"
    "        g[\"lr\"] = lr_at(step) * (0.05 if _gi == 0 else 1.0)\n"
)

OLD_CLIP = '    torch.nn.utils.clip_grad_norm_(params, 1.0)\n'
NEW_CLIP = '    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)\n'

base.PATCHES += [
    ("dtype24", OLD_DTYPE, NEW_DTYPE),
    ("freeze24", OLD_FREEZE, NEW_FREEZE),
    ("trainable24", OLD_TRAIN, NEW_TRAIN),
    ("opt24", OLD_OPT, NEW_OPT),
    ("scaler24", OLD_SCALER, NEW_SCALER),
    ("lr24", OLD_LR, NEW_LR),
    ("clip24", OLD_CLIP, NEW_CLIP),
]


def build24(slug, title):
    base.build(slug, title)
    src = os.path.join(base.BASE, "titans_pair_v16", "titans")
    dst = os.path.join(base.BASE, "titans_pair_v24", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build24(sys.argv[1], sys.argv[2])
