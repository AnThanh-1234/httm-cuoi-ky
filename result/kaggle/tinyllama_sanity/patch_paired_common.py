"""Chung cho v4/v5: patch doc_losses để lấy r_event/r_ans cho InfoNCE khi cần."""
import json
import os

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(BASE, "tinyllama_sanity_v3", "titans")
NB_NAME = "titans_tinyllama_memory.ipynb"


def load(variant):
    p = os.path.join(BASE, f"tinyllama_sanity_{variant}", "titans", NB_NAME)
    return p, json.load(open(p, encoding="utf-8"))


def save(p, nb):
    json.dump(nb, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def add_infonce(nb, lam=2.0):
    """Gắn InfoNCE giữa read tại token value của sự kiện và read tại token đáp án."""
    applied = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        new = src
        if "self.last_read = r" not in new:
            old = "        h2 = h + (self.gate * self.out(r)).to(h.dtype)"
            if old in new:
                new = new.replace(old, "        self.last_read = r   # v5: lưu read cho InfoNCE\n" + old, 1)
                applied.append((i, "hook_read"))
        if "ev_read = None" not in new:
            old = "def doc_losses(model, ids, train=False, scaler=None, reset_each=False, token_weights=None):"
            if old in new:
                new = new.replace(old, old + "\n    ev_read = None   # v5: read tại token value của sự kiện", 1)
                applied.append((i, "ev_read_init"))
        if "infonce" not in new.lower() and "if train and ev_read is not None" not in new:
            old = "            per_seg.append(l.item())\n            seg_loss = l"
            if old in new:
                rep = """            per_seg.append(l.item())
            seg_loss = l
            if train and ev_read is not None and s == 1:
                # v5: read tại đáp án phải khớp read tại value của sự kiện (cùng doc), không khớp doc khác.
                ans_read = model.last_read[:, -1, :].float()
                logits = (ans_read @ ev_read.float().T) / 0.07
                labels = torch.arange(ans_read.size(0), device=ans_read.device)
                info = F.cross_entropy(logits, labels)
                seg_loss = seg_loss + INFONCE_LAMBDA * torch.clamp(info, max=10.0)
            if s == 0 and train:
                ev_read = model.last_read[:, -1, :].float()"""
                new = new.replace(old, rep, 1)
                applied.append((i, "infonce"))
        if new != src:
            c["source"] = new.splitlines(keepends=True)
    # hằng số
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "PRIOR_REG      = 2.0" in src and "INFONCE_LAMBDA" not in src:
            new = src.replace("PRIOR_REG      = 2.0          # v3: KL(reset || window) trên token đáp án, chặn shortcut prior",
                              "PRIOR_REG      = 0.0          # v5: tắt KL (đã chứng minh gây nhiễu)\n"
                              "INFONCE_LAMBDA = 2.0          # v5: read đáp án khớp read sự kiện")
            c["source"] = new.splitlines(keepends=True)
            applied.append((i, "const"))
    labels = {x[1] for x in applied}
    assert labels == {"hook_read", "ev_read_init", "infonce", "const"}, (labels, applied)
    return applied


if __name__ == "__main__":
    import sys
    v = sys.argv[1]
    p, nb = load(v)
    print(add_infonce(nb))
    save(p, nb)
