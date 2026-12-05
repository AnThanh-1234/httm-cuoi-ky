"""Copy 1 variant staged sang slug moi (de thoat hang doi QUEUED)."""
import json
import os
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_name, dst_name, new_slug, new_title = sys.argv[1:5]
src = os.path.join(BASE, src_name, "titans")
dst = os.path.join(BASE, dst_name, "titans")
if os.path.exists(dst):
    shutil.rmtree(dst)
shutil.copytree(src, dst)
out_dir = os.path.join(dst, "output")
if os.path.exists(out_dir):
    shutil.rmtree(out_dir)
for name in os.listdir(dst):
    if name.startswith("logs_v"):
        os.remove(os.path.join(dst, name))
meta_path = os.path.join(dst, "kernel-metadata.json")
meta = json.load(open(meta_path, encoding="utf-8"))
meta["id"], meta["title"] = new_slug, new_title
json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("OK ->", dst, "| slug:", new_slug)
