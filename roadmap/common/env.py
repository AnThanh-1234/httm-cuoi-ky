"""Thiết lập môi trường chung: đường dẫn, thiết bị, ghi JSON, ghi đè cấu hình bằng biến môi trường.

- ttt_core.py lấy từ web/reference (không sửa file đó, theo web/AGENTS.md). Trên Kaggle, chép ttt_core.py vào cạnh thư mục
  roadmap/ hoặc đặt biến ROADMAP_TTT_DIR.
- Import module này sẽ áp bản vá cắt norm cứng (titans_patch) trước khi tạo bất kỳ NeuralMemory nào.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROADMAP = Path(__file__).resolve().parents[1]
ROOT = ROADMAP.parent

for cand in (os.environ.get("ROADMAP_TTT_DIR"), ROOT / "web" / "reference", ROADMAP, ROOT):
    if cand and (Path(cand) / "ttt_core.py").exists():
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        break

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

import torch  # noqa: E402

from roadmap.common import titans_patch  # noqa: E402,F401  (áp bản vá ngay khi import)

ON_KAGGLE = os.path.exists("/kaggle")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def default_out(step_dir: str) -> Path:
    """Thư mục kết quả mặc định: /kaggle/working trên Kaggle, roadmap/<bước>/out khi chạy trên máy."""
    p = Path("/kaggle/working") if ON_KAGGLE else ROADMAP / step_dir / "out"
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print("đã ghi", path)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
