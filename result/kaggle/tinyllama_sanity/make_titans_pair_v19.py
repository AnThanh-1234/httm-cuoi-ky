"""Generator v19: v18 nhung chi 1 lan cap nhat fast-weight (store_mask bat 1 vi tri),
ha inner LR 0.2 -> 0.05, gate 0.7 -> 0.3 va clamp read de tranh NaN.

store_seq van dai SEG_LEN=256 de khop shape retrieve (fix loi v16d).

Cach dung: python make_titans_pair_v19.py <slug> <title>
"""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mk16", os.path.join(HERE, "make_titans_pair.py"))
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

OLD_LR_CAP = "TITANS_INNER_LR_CAP = 0.2              # v2 sanity: tăng tốc độ ghi (v1=0.1); nếu NaN hạ 0.1\n"
NEW_LR_CAP = "TITANS_INNER_LR_CAP = 0.05             # v19: ha lr ghi de tranh NaN khi ghi cap\n"
OLD_GATE = "        self.gate = nn.Parameter(torch.tensor(0.7))  # v3: gate vừa phải (v2=1.0)\n"
NEW_GATE = "        self.gate = nn.Parameter(torch.tensor(0.3))  # v19: gate nho de read khong lam no hidden\n"

NEW_HOOK19 = (
    "    def _hook(self, module, args, output):\n"
    "        if not self.enabled:\n"
    "            return output\n"
    "        h = output[0] if isinstance(output, tuple) else output\n"
    "        hf = h.float()\n"
    "        hh = hf[:, :-1]                     # khop token_weights da slice bo token dau\n"
    "        B, L, D = hh.shape\n"
    "        w = self.seg_w\n"
    "        store_seq, store_mask = None, None\n"
    "        if w is not None and B == 1:\n"
    "            em = (w[0] == 0)\n"
    "            if em.any():\n"
    "                idx = torch.nonzero(em).flatten()\n"
    "                if idx.numel() > 1:\n"
    "                    key = hh[0, idx[:-1]].mean(0)       # ngữ cảnh, KHÔNG gồm token đáp án\n"
    "                else:\n"
    "                    key = hh[0, idx[0]]\n"
    "                val = hh[0, idx[-1]]                    # token đáp án (cuối câu sự kiện)\n"
    "                k = key.view(1, 1, D).expand(1, SEG_LEN, -1)\n"
    "                v = val.view(1, 1, D).expand(1, SEG_LEN, -1)\n"
    "                store_seq = torch.stack([k, v], dim=0)\n"
    "                store_mask = torch.zeros(1, SEG_LEN, dtype=torch.bool, device=h.device)\n"
    "                store_mask[0, 0] = True                 # chi 1 lan cap nhat -> on dinh\n"
    "        if store_seq is None:\n"
    "            z = hh[:, :1].expand(-1, SEG_LEN, -1)\n"
    "            store_seq = torch.stack([z, z], dim=0)\n"
    "            store_mask = torch.zeros(B, SEG_LEN, dtype=torch.bool, device=h.device)\n"
    "        r, st = mem_call(self.mem, hf, self.state, store_seq, store_mask)\n"
    "        self.state = st\n"
    "        r = r.float().clamp(-20.0, 20.0)                # v19: tranh nổ hidden\n"
    "        self.last_read = r\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)\n"
    "        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)

mk.PATCHES = [(label, old, NEW_HOOK19 if label == "hook" else new)
              for label, old, new in mk.PATCHES]
mk.PATCHES += [("lr_cap", OLD_LR_CAP, NEW_LR_CAP), ("gate", OLD_GATE, NEW_GATE)]


def build19(slug, title):
    mk.build(slug, title)                      # viet vao titans_pair_v16
    src = os.path.join(mk.BASE, "titans_pair_v16", "titans")
    dst = os.path.join(mk.BASE, "titans_pair_v19", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build19(sys.argv[1], sys.argv[2])
