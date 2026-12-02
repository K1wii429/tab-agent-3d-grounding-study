"""
下载 TAB 评测标注文件（几 MB）：
  data/scanref/scanref_val_250_refined.json  <- 单基准跑这个
  data/referit3d/nr3d_val_250_refined.json   <- 顺便存着（本次不跑）
HF 主站不通自动切 hf-mirror.com。
"""
import os
import sys
import requests

REPO = "WHB139426/Scannet"
KIT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(KIT, "data")
CANDIDATES = {
    "scanref_val_250_refined.json": ["scanref/scanref_val_250_refined.json",
                                     "scanref_val_250_refined.json"],
    "nr3d_val_250_refined.json": ["referit3d/nr3d_val_250_refined.json",
                                   "nr3d_val_250_refined.json"],
}
BASES = ["https://huggingface.co", "https://hf-mirror.com"]


def fetch(path):
    for b in BASES:
        url = f"{b}/datasets/{REPO}/resolve/main/{path}"
        try:
            r = requests.get(url, timeout=60, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 100:
                return r.content
            print(f"  [{r.status_code}] {url[:90]}")
        except Exception as e:
            print(f"  [err] {b}: {e}")
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    ok = True
    for name, paths in CANDIDATES.items():
        dest_dir = os.path.join(OUT, "scanref" if "scanref" in name else "referit3d")
        dest = os.path.join(dest_dir, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 100:
            print(f"[skip] {name} 已存在")
            continue
        os.makedirs(dest_dir, exist_ok=True)
        content = None
        for p in paths:
            print(f"[try] {p}")
            content = fetch(p)
            if content:
                break
        if content:
            with open(dest, "wb") as f:
                f.write(content)
            print(f"[ok] {name} -> {dest} ({len(content)/1024:.0f} KB)")
        else:
            ok = False
            print(f"[FAIL] {name} 两个候选路径都没有，手动去 HF 数据页找一下")
    if not ok:
        sys.exit(1)
    print("标注下载完成")


if __name__ == "__main__":
    main()
