"""Generator v23 = v22 nhung giu gradient o segment nhieu.

Loi v22b: `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`
do skip hoan toan mem o segment nhieu -> loss khong noi vao params trainable.

v23: segment nhieu van goi mem che do DOC (tam tat write_enabled, KHONG gan state),
nhung chi cong `0.0 * gate * out(r)` vao hidden. Cau truc state van duoc bao ve,
con autograd co grad_fn de optimizer step hop le.

Cach dung: python make_titans_pair_v23.py <slug> <title>
"""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mk22", os.path.join(HERE, "make_titans_pair_v22.py"))
m22 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m22)
base = m22.base

OLD_SKIP = (
    "        # v22: nhieu khong duoc ghi de state cua su kien.\n"
    "        if self.write_enabled and (em is None or not (bool(em.any()) or bool(am.any()))):\n"
    "            self.last_read = None\n"
    "            return output\n"
)
NEW_SKIP = (
    "        # v23: nhieu van goi mem che do DOC de co grad, nhung KHONG cap nhat state.\n"
    "        if self.write_enabled and (em is None or not (bool(em.any()) or bool(am.any()))):\n"
    "            saved_write = self.write_enabled\n"
    "            self.write_enabled = False\n"
    "            k0, v0 = hf.clone(), hf.clone()\n"
    "            r0, _ = mem_call(self.mem, hf, self.state, torch.stack([k0, v0], dim = 0), None)\n"
    "            self.write_enabled = saved_write\n"
    "            r0 = r0.float().clamp(-20.0, 20.0)\n"
    "            self.last_read = None\n"
    "            h2 = h + (0.0 * self.gate * self.out(r0)).to(h.dtype)\n"
    "            return (h2,) + tuple(output[1:]) if isinstance(output, tuple) else h2\n"
)
NEW_HOOK23 = m22.NEW_HOOK22.replace(OLD_SKIP, NEW_SKIP)
assert NEW_HOOK23 != m22.NEW_HOOK22, "khong tim thay doan skip cua v22"

_patches = []
for label, old, new in base.PATCHES:
    if label == "hook":
        new = NEW_HOOK23
    _patches.append((label, old, new))
base.PATCHES = _patches


def build23(slug, title):
    base.build(slug, title)
    src = os.path.join(base.BASE, "titans_pair_v16", "titans")
    dst = os.path.join(base.BASE, "titans_pair_v23", "titans")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    print("OK ->", dst, "| slug:", slug)


if __name__ == "__main__":
    build23(sys.argv[1], sys.argv[2])
