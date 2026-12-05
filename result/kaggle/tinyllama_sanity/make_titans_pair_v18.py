"""Generator v18 = v17 nhung store_seq dai SEG_LEN(256) de khop shape retrieve cua NeuralMemory.

Loi v16d: RuntimeError 544 vs 64 trong memory_models.py do store_seq chi 16 token -> updates
co 1 chunk, retrieve_memories reshape khong khop. v5 chay duoc voi 256 token / 16 chunk.
v18 giu nhieu key khac nhau nhung dem len 256 (=16 chunk), store_mask van chi bat dong su kien.

Cach dung: python make_titans_pair_v18.py <slug> <title>
"""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mk16", os.path.join(HERE, "make_titans_pair.py"))
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

NEW_HOOK18 = (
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
    "                sel = idx[-MEM_CHUNK:]\n"
    "                if sel.numel() < MEM_CHUNK:\n"
    "                    sel = torch.cat([sel, sel[-1:].expand(MEM_CHUNK - sel.numel())])\n"
    "                k = hh[0, sel].unsqueeze(0).repeat(1, SEG_LEN // MEM_CHUNK, 1)\n"
    "                v = hh[0, idx[-1:]].expand(SEG_LEN, -1).unsqueeze(0)\n"
    "                store_seq = torch.stack([k, v], dim=0)\n"
    "                store_mask = torch.ones(1, SEG_LEN, dtype=torch.bool, device=h.device)\n"
    "        if store_seq is None:\n"
    "            z = hh[:, :1].expand(-1, SEG_LEN, -1)\n"
    "            store_seq = torch.stack([z, z], dim=0)\n"
    "            store_mask = torch.zeros(B, SEG_LEN, dtype=torch.bool, device=h.device)\n"
    "        r, st = mem_call(self.mem, hf, self.state, store_seq, store_mask)\n"
    "        self.state = st\n"
    "        self.last_read = r.float()\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)\n"
    "        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)

mk.PATCHES = [(label, old, NEW_HOOK18 if label == "hook" else new)
              for label, old, new in mk.PATCHES]


def build18(slug, title):
    mk.build(slug, title)                      # viet vao titans_pair_v16
    src = os.path.join(mk.BASE, "titans_pair_v16", "titans")
    dst = os.path.join(mk.BASE, "titans_pair_v18", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build18(sys.argv[1], sys.argv[2])
