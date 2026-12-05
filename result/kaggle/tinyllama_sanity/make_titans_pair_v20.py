"""Generator v20: bo hoan toan store_mask (nguon NaN), dung store_seq = natural hidden nhu v5
nhung THAY 1 cap tai vi tri dap an trong cau su kien: key = ngữ cảnh, value = hidden dap an.

Giu inner LR 0.05, gate 0.3, clamp read. store_seq dai SEG_LEN=256 (16 chunk) nhu v5.

Cach dung: python make_titans_pair_v20.py <slug> <title>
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
NEW_LR_CAP = "TITANS_INNER_LR_CAP = 0.05             # v20: ha lr ghi de tranh NaN khi ghi cap\n"
OLD_GATE = "        self.gate = nn.Parameter(torch.tensor(0.7))  # v3: gate vừa phải (v2=1.0)\n"
NEW_GATE = "        self.gate = nn.Parameter(torch.tensor(0.3))  # v20: gate nho de read khong lam no hidden\n"

NEW_HOOK20 = (
    "    def _hook(self, module, args, output):\n"
    "        if not self.enabled:\n"
    "            return output\n"
    "        h = output[0] if isinstance(output, tuple) else output\n"
    "        hf = h.float()\n"
    "        hh = hf[:, :-1]                     # khop token_weights da slice bo token dau\n"
    "        B, L, D = hh.shape\n"
    "        w = self.seg_w\n"
    "        kseq, vseq = hf.clone(), hf.clone()  # store_seq tu nhien nhu v5 (khong dung store_mask)\n"
    "        if w is not None and B == 1:\n"
    "            em = (w[0] == 0)\n"
    "            if em.any():\n"
    "                idx = torch.nonzero(em).flatten()\n"
    "                if idx.numel() > 1:\n"
    "                    key = hh[0, idx[:-1]].mean(0)       # ngữ cảnh, KHÔNG gồm token đáp án\n"
    "                else:\n"
    "                    key = hh[0, idx[0]]\n"
    "                val = hh[0, idx[-1]]                    # token đáp án (cuối câu sự kiện)\n"
    "                pos = idx[-1]                           # hh[j] = hf[j]\n"
    "                kseq[0, pos] = key\n"
    "                vseq[0, pos] = val\n"
    "        store_seq = torch.stack([kseq, vseq], dim=0)\n"
    "        r, st = mem_call(self.mem, hf, self.state, store_seq, None)\n"
    "        self.state = st\n"
    "        r = r.float().clamp(-20.0, 20.0)                # v20: tranh nổ hidden\n"
    "        self.last_read = r\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)\n"
    "        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)

mk.PATCHES = [(label, old, NEW_HOOK20 if label == "hook" else new)
              for label, old, new in mk.PATCHES]
mk.PATCHES += [("lr_cap", OLD_LR_CAP, NEW_LR_CAP), ("gate", OLD_GATE, NEW_GATE)]


def build20(slug, title):
    mk.build(slug, title)
    src = os.path.join(mk.BASE, "titans_pair_v16", "titans")
    dst = os.path.join(mk.BASE, "titans_pair_v20", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build20(sys.argv[1], sys.argv[2])
