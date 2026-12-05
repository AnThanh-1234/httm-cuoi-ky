"""Generator v21 = v20 nhung chuan hoa seg_w ve 2-D truoc khi dung.

Loi v20b: sau ~10 phut (duong eval) IndexError: index 0 is out of bounds for
dimension 0 with size 0 tai `em = (w[0] == 0)`. Nguyen nhan: score_item gan
`model.seg_w = ctx_w[...]` la tensor 1-D, trong khi doc_losses gan 2-D.

v21:
  - neu w.ndim == 1 -> unsqueeze(0)
  - chi xu ly khi w.shape[0] > 0 va w.shape[1] > 0
  - cat w ve hh.size(1) va clamp idx de tranh lech doan cuoi

Cach dung: python make_titans_pair_v21.py <slug> <title>
"""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mk20", os.path.join(HERE, "make_titans_pair_v20.py"))
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

OLD_W = (
    "        w = self.seg_w\n"
    "        kseq, vseq = hf.clone(), hf.clone()  # store_seq tu nhien nhu v5 (khong dung store_mask)\n"
    "        if w is not None and B == 1:\n"
    "            em = (w[0] == 0)\n"
    "            if em.any():\n"
    "                idx = torch.nonzero(em).flatten()\n"
)
NEW_W = (
    "        w = self.seg_w\n"
    "        kseq, vseq = hf.clone(), hf.clone()  # store_seq tu nhien nhu v5 (khong dung store_mask)\n"
    "        if w is not None and w.ndim == 1:\n"
    "            w = w.unsqueeze(0)\n"
    "        if w is not None and B == 1 and w.ndim == 2 and w.shape[0] > 0 and w.shape[1] > 0:\n"
    "            ww = w[0, :hh.size(1)]\n"
    "            em = (ww == 0)\n"
    "            if em.any():\n"
    "                idx = torch.nonzero(em).flatten().clamp(max=hh.size(1) - 1)\n"
)
NEW_HOOK21 = mk.NEW_HOOK20.replace(OLD_W, NEW_W)
assert NEW_HOOK21 != mk.NEW_HOOK20, "khong tim thay doan w can sua"

base = mk.mk                                   # module make_titans_pair goc
base.PATCHES = [(label, old, NEW_HOOK21 if label == "hook" else new)
                for label, old, new in base.PATCHES]


def build21(slug, title):
    base.build(slug, title)                    # viet vao titans_pair_v16
    src = os.path.join(base.BASE, "titans_pair_v16", "titans")
    dst = os.path.join(base.BASE, "titans_pair_v21", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build21(sys.argv[1], sys.argv[2])
