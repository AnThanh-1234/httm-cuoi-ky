"""Generator v17 = v16 nhung ghi NHIEU KEY khac nhau (cac token cuoi cua su kien) -> 1 value.

Ly do: v16 dung 1 key trung binh (da chua ca token dap an) nen query prompt khong giong key.
v17 dung toi da MEM_CHUNK token cuoi cua cau su kien lam key (chung tu "sample X at station Y
was labeled" voi prompt) -> tang xac suat truy xuat that cua fast-weight.

Cach dung: python make_titans_pair_v17.py <slug> <title>
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mk16", os.path.join(HERE, "make_titans_pair.py"))
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

NEW_HOOK17 = (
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
    "                k = hh[0, sel].unsqueeze(0)              # (1, MEM_CHUNK, D)\n"
    "                v = hh[0, idx[-1:]].expand(MEM_CHUNK, -1).unsqueeze(0)\n"
    "                store_seq = torch.stack([k, v], dim=0)\n"
    "                store_mask = torch.ones(1, MEM_CHUNK, dtype=torch.bool, device=h.device)\n"
    "        if store_seq is None:\n"
    "            z = hh[:, :1].expand(-1, MEM_CHUNK, -1)\n"
    "            store_seq = torch.stack([z, z], dim=0)\n"
    "            store_mask = torch.zeros(B, MEM_CHUNK, dtype=torch.bool, device=h.device)\n"
    "        r, st = mem_call(self.mem, hf, self.state, store_seq, store_mask)\n"
    "        self.state = st\n"
    "        self.last_read = r.float()\n"
    "        h2 = h + (self.gate * self.out(r)).to(h.dtype)\n"
    "        return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)

mk.PATCHES = [(label, old, NEW_HOOK17 if label == "hook" else new)
              for label, old, new in mk.PATCHES]
# v17: ghi vao thu muc rieng, khong de v16 bi ghi de
_mk_build = mk.build


def build17(slug, title):
    import shutil
    dst = os.path.join(mk.BASE, "titans_pair_v17", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    _mk_build(slug, title)
    final_dst = os.path.join(mk.BASE, "titans_pair_v16", "titans")
    shutil.move(final_dst, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build17(sys.argv[1], sys.argv[2])
