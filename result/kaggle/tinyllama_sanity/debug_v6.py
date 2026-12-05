"""Thêm debug tạm vào v6 để tìm lý do group_loss không có grad_fn."""
import json
import os

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                 "tinyllama_sanity_v6_kv", "titans", "titans_tinyllama_memory.ipynb")
nb = json.load(open(P, encoding="utf-8"))


def rep(old, new, label):
    hits = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if old in s:
            assert s.count(old) == 1, (label, i, s.count(old))
            nb["cells"][i]["source"] = s.replace(old, new, 1).splitlines(keepends=True)
            hits += 1
    assert hits == 1, (label, hits)


rep("        self.last_read = None\n        lm.model.layers[self.layer].register_forward_hook(self._hook)",
    "        self.last_read = None\n"
    "        self.debug_n = 0\n"
    "        lm.model.layers[self.layer].register_forward_hook(self._hook)",
    "init_debug")
rep("    def _hook(self, module, args, output):\n"
    "        if not self.enabled:\n"
    "            return output",
    "    def _hook(self, module, args, output):\n"
    "        if self.debug_n < 6:\n"
    "            print(f'[KVDBG] hook enabled={self.enabled} write={self.write_enabled} keys={\"None\" if self.keys is None else tuple(self.keys.shape)}', flush=True)\n"
    "            self.debug_n += 1\n"
    "        if not self.enabled:\n"
    "            return output",
    "hook_debug")
rep("    scaler.unscale_(opt)\n",
    "    if step == 0:\n"
    "        print(f'[KVDBG] group_loss req_grad={group_loss.requires_grad} grad_fn={group_loss.grad_fn} '\n"
    "              f'params={[(tuple(p.shape), p.requires_grad) for p in params[:4]]}', flush=True)\n"
    "    scaler.unscale_(opt)\n",
    "train_debug")

for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"dbg:{i}", "exec")
json.dump(nb, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("OK debug patched")
