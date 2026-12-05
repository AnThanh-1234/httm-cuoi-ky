"""Generator v22: giu fast-weight state qua segment nhieu/query.

Phat hien tu v21: corr(mem,reset)=+0.994, top-1 memory ~0.28 -> doc read gan nhu
khong anh huong. Nguyen nhan: hook van goi mem va cap nhat state tren MOI segment,
nen cap event bi ghi de boi nhieu/query truoc khi eval.

v22:
  - segment nhieu (co w nhung khong co event/answer) va write_enabled=True -> return sớm,
    KHONG goi mem, KHONG doi state.
  - segment query/answer (write_enabled=False) -> goi mem de doc NHUNG KHONG cap nhat state.
  - chi segment su kien (write_enabled=True + co token 0) moi ghi cap va cap nhat state.
  - gate 0.3 -> 1.0 de duong doc anh huong ro hon (PAIR_AUX_LAMBDA giu 5 do script check token).
  - van giu LR 0.05, clamp read, store_seq natural 256, khong dung store_mask.

Cach dung: python make_titans_pair_v22.py <slug> <title>
"""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mk21", os.path.join(HERE, "make_titans_pair_v21.py"))
m21 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m21)
base = m21.mk.mk                               # module make_titans_pair goc

NEW_HOOK22 = (
    "    def _hook(self, module, args, output):\n"
    "        if not self.enabled:\n"
    "            return output\n"
    "        h = output[0] if isinstance(output, tuple) else output\n"
    "        hf = h.float()\n"
    "        hh = hf[:, :-1]                     # khop token_weights da slice bo token dau\n"
    "        B, L, D = hh.shape\n"
    "        w = self.seg_w\n"
    "        if w is not None and w.ndim == 1:\n"
    "            w = w.unsqueeze(0)\n"
    "        em = am = None\n"
    "        if w is not None and B == 1 and w.ndim == 2 and w.shape[0] > 0 and w.shape[1] > 0:\n"
    "            ww = w[0, :hh.size(1)]\n"
    "            em = (ww == 0)\n"
    "            am = (ww >= 3)\n"
    "        # v22: nhieu khong duoc ghi de state cua su kien.\n"
    "        if self.write_enabled and (em is None or not (bool(em.any()) or bool(am.any()))):\n"
    "            self.last_read = None\n"
    "            return output\n"
    "        kseq, vseq = hf.clone(), hf.clone()\n"
    "        if em is not None and bool(em.any()):\n"
    "            idx = torch.nonzero(em).flatten().clamp(max=hh.size(1) - 1)\n"
    "            if idx.numel() > 1:\n"
    "                key = hh[0, idx[:-1]].mean(0)\n"
    "            else:\n"
    "                key = hh[0, idx[0]]\n"
    "            val = hh[0, idx[-1]]\n"
    "            pos = idx[-1]\n"
    "            kseq[0, pos] = key\n"
    "            vseq[0, pos] = val\n"
    "        store_seq = torch.stack([kseq, vseq], dim = 0)\n"
    "        r, st = mem_call(self.mem, hf, self.state, store_seq, None)\n"
    "        if self.write_enabled:               # v22: query/answer chi DOC, khong GHI\n"
    "            self.state = st\n"
    "        r = r.float().clamp(-20.0, 20.0)\n"
    "        self.last_read = r\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)\n"
    "        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)

NEW_GATE22 = "        self.gate = nn.Parameter(torch.tensor(1.0))  # v22: gate lon de read anh huong ro\n"

_patches = []
for label, old, new in base.PATCHES:
    if label == "hook":
        new = NEW_HOOK22
    elif label == "gate":
        new = NEW_GATE22
    _patches.append((label, old, new))
base.PATCHES = _patches


def build22(slug, title):
    base.build(slug, title)                    # viet vao titans_pair_v16
    src = os.path.join(base.BASE, "titans_pair_v16", "titans")
    dst = os.path.join(base.BASE, "titans_pair_v22", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build22(sys.argv[1], sys.argv[2])
