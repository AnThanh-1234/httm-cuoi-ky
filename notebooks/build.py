"""Build Kaggle notebooks from notebooks/src/*.py (cells separated by '# %%').

- '# @@INLINE <file>' is replaced by the file's contents (looked up in notebooks/src, then web/reference).
- Writes notebooks/<name>.ipynb, a flattened notebooks/build/<name>.py for local DEBUG runs,
  and copies the notebook into .kaggle-demo/<slug>/ when that folder has a kernel-metadata.json.

Usage: python notebooks/build.py
"""
from __future__ import annotations
import json, re, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEARCH = [HERE / "src", ROOT / "web" / "reference"]
KERNELS = {  # notebook name -> Kaggle kernel folder
    "titans_sniah_mechanism": ROOT / ".kaggle-demo" / "titans-sniah-mechanism",
    "titans_qwen_sniah_v3": ROOT / ".kaggle-demo" / "titans-qwen-sniah-v3",
    "ttt_qwen_sniah_v3": ROOT / ".kaggle-demo" / "ttt-qwen-sniah-v3",
    "titans_sniah_a2_p1": ROOT / ".kaggle-demo" / "titans-sniah-a2-p1",
    "titans_sniah_a2_p2": ROOT / ".kaggle-demo" / "titans-sniah-a2-p2",
    "titans_sniah_a2_p3": ROOT / ".kaggle-demo" / "titans-sniah-a2-p3",
    "titans_sniah_a2_p4": ROOT / ".kaggle-demo" / "titans-sniah-a2-p4",
    "titans_sniah_a2_p5": ROOT / ".kaggle-demo" / "titans-sniah-a2-p5",
}


def inline(src: str) -> str:
    def rep(m):
        name = m.group(1).strip()
        for d in SEARCH:
            p = d / name
            if p.is_file():
                body = p.read_text(encoding="utf-8")
                # inlined modules share one namespace: drop imports between them and `from __future__` lines
                body = re.sub(r"^from (ttt_core|memlm) import .*$", "", body, flags=re.M)
                body = re.sub(r"^from __future__ import .*$", "", body, flags=re.M)
                return f"# ---- inlined from {name} ----\n{body.rstrip()}\n# ---- end {name} ----"
        raise FileNotFoundError(name)
    return re.sub(r"^# @@INLINE (.+)$", rep, src, flags=re.M)


def to_cells(src: str):
    cells, cur, kind = [], [], "code"
    for line in src.splitlines(keepends=True):
        m = re.match(r"^# %%( \[markdown\])?\s*$", line)
        if m:
            if "".join(cur).strip():
                cells.append((kind, cur))
            cur, kind = [], "markdown" if m.group(1) else "code"
            continue
        if kind == "markdown":
            line = re.sub(r"^# ?", "", line)
        cur.append(line)
    if "".join(cur).strip():
        cells.append((kind, cur))
    out = []
    for kind, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return out


def build(path: Path, overrides: dict[str, str] | None = None, name: str | None = None):
    name = name or path.stem
    src = inline(path.read_text(encoding="utf-8"))
    for pat, val in (overrides or {}).items():
        src, n = re.subn(pat, val, src, count=1, flags=re.M)
        assert n == 1, f"override not applied: {pat}"
    nb = {"cells": to_cells(src), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                               "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (HERE / f"{name}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "build").mkdir(exist_ok=True)
    flat = "\n".join(l for l in src.splitlines() if not l.startswith("# %%"))
    (HERE / "build" / f"{name}.py").write_text(flat, encoding="utf-8")
    ks = KERNELS.get(name) or []
    for k in ks if isinstance(ks, list) else [ks]:
        if (k / "kernel-metadata.json").is_file():
            shutil.copy(HERE / f"{name}.ipynb", k / f"{name}.ipynb")
    print("built", name, f"({len(nb['cells'])} cells)")


if __name__ == "__main__":
    build(HERE / "src" / "titans_sniah_mechanism.py")
    q = HERE / "src" / "qwen_sniah_v3.py"
    if q.is_file():
        build(q, {r'^MEMORY_KIND = .*$': 'MEMORY_KIND = "titans"'}, "titans_qwen_sniah_v3")
        build(q, {r'^MEMORY_KIND = .*$': 'MEMORY_KIND = "ttt_linear"'}, "ttt_qwen_sniah_v3")
    a2 = HERE / "src" / "titans_sniah_a2.py"
    build(a2, {r'^VARIANTS = .*$': 'VARIANTS = ["titans", "no_decay", "swa_only"]', r'^PART = .*$': 'PART = "p1"'}, "titans_sniah_a2_p1")
    build(a2, {r'^VARIANTS = .*$': 'VARIANTS = ["ttt_linear", "linear", "no_momentum"]', r'^PART = .*$': 'PART = "p2"'}, "titans_sniah_a2_p2")
    # Ý tưởng 2 · ép ghi chọn lọc: cùng cấu hình A2 v3 để ghép theo cặp với titans/ttt_linear đã có
    build(a2, {r'^VARIANTS = .*$': 'VARIANTS = ["titans_lowbias", "titans_surprise"]', r'^PART = .*$': 'PART = "p3"'}, "titans_sniah_a2_p3")
    build(a2, {r'^VARIANTS = .*$': 'VARIANTS = ["titans_mask"]', r'^PART = .*$': 'PART = "p4"'}, "titans_sniah_a2_p4")
    # Cắt norm cứng thay softclamp của thư viện (result/mlp-kv-probe): cùng cấu hình v3 để ghép theo cặp
    build(a2, {r'^VARIANTS = .*$': 'VARIANTS = ["titans_hc", "titans_mask_hc"]', r'^PART = .*$': 'PART = "p5"'}, "titans_sniah_a2_p5")
