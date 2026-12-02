"""
按评测标注批量抽取 ScanNet 场景数据（HTTP Range 按需读取，不下载 110GB 整包）
- 读 data/scanref/scanref_val_250_refined.json，收集所有涉及的 scene_id（约 100 个）
- 从 scannet-frames.zip (~99GB) 和 scannet-dataset.zip (~10.4GB) 里只抽这些场景
- 断点续传：已完整的文件跳过，任何中断重跑即可
- 总量约 8-12GB，AutoDL 实例数据盘 50GB 绰绰有余
运行: python download_scenes.py [--anno data/scanref/scanref_val_250_refined.json]
"""
import os
import sys
import json
import time
import zipfile
import argparse
import requests

REPO = "WHB139426/Scannet"
KIT = os.path.dirname(os.path.abspath(__file__))
BASES = ["https://huggingface.co", "https://hf-mirror.com"]


def pick_base():
    for b in BASES:
        try:
            r = requests.head(f"{b}/datasets/{REPO}/resolve/main/README.md",
                              allow_redirects=True, timeout=15)
            if r.status_code == 200:
                print(f"[base] 使用 {b}")
                return b
        except Exception as e:
            print(f"[base] {b} 不可达: {e}")
    raise SystemExit("两个镜像都不可达，检查网络/学术加速")


class HTTPRangeFile:
    """可 seek 的 HTTP 文件（Range 请求 + 单块缓存），供 zipfile 随机读取"""

    def __init__(self, url, s):
        self.url, self.s = url, s
        h = s.head(url, timeout=60)
        self.length = int(h.headers["Content-Length"])
        self.pos = 0
        self._buf = b""
        self._buf_start = 0
        print(f"[zip] 大小 {self.length/1e9:.2f} GB")

    def _fetch(self, start, end):
        r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=300)
        r.raise_for_status()
        return r.content

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.length - self.pos
        if n <= 0:
            return b""
        end = min(self.pos + n - 1, self.length - 1)
        if self._buf_start <= self.pos and end < self._buf_start + len(self._buf):
            off = self.pos - self._buf_start
            data = self._buf[off:off + n]
            self.pos += len(data)
            return data
        data = self._fetch(self.pos, end)
        self._buf, self._buf_start = data, self.pos
        self.pos += len(data)
        return data

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        elif whence == 2:
            self.pos = self.length + off
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True


def extract_scenes(zip_name, base, s, scenes, out_root):
    resolve = f"{base}/datasets/{REPO}/resolve/main/{zip_name}"
    r = s.head(resolve, allow_redirects=True, timeout=60)
    f = HTTPRangeFile(r.url, s)
    zf = zipfile.ZipFile(f)
    all_names = zf.namelist()
    print(f"[zip] {zip_name}: {len(all_names)} 条目")

    # 按场景分组
    grouped = {}
    for n in all_names:
        if n.endswith("/"):
            continue
        for sc in scenes:
            if n == sc or n.startswith(sc + "/") or f"/{sc}/" in n:
                grouped.setdefault(sc, []).append(n)
                break

    total = sum(len(v) for v in grouped.values())
    print(f"[zip] 命中 {len(grouped)}/{len(scenes)} 个场景，共 {total} 个文件")
    t0 = time.time()
    done = 0
    for sc in sorted(grouped):
        names = grouped[sc]
        prefix = names[0][:names[0].index(sc) + len(sc) + 1]
        for n in names:
            done += 1
            rel = n[len(prefix):]
            target = os.path.join(out_root, sc, *rel.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.exists(target) and os.path.getsize(target) > 0:
                continue
            part = target + ".part"
            if os.path.exists(part):
                os.remove(part)
            attempt = 0
            while True:
                attempt += 1
                try:
                    with zf.open(n) as src, open(part, "wb") as dst:
                        dst.write(src.read())
                    os.replace(part, target)
                    break
                except Exception:
                    if os.path.exists(part):
                        os.remove(part)
                    if attempt >= 8:
                        raise
                    time.sleep(15)
        if len(grouped) <= 20 or sorted(grouped).index(sc) % 5 == 0:
            print(f"  [{done}/{total}] {sc} 完成 ({time.time()-t0:.0f}s)")
    print(f"[zip] {zip_name} 全部抽取完成 ({time.time()-t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno", default=os.path.join(KIT, "data", "scanref", "scanref_val_250_refined.json"))
    ap.add_argument("--out_root", default="/root/autodl-tmp")
    args = ap.parse_args()

    with open(args.anno, "r", encoding="utf-8") as f:
        anno = json.load(f)
    if isinstance(anno, dict):
        for k in ("scanrefer", "annotations", "data", "items"):
            if k in anno:
                anno = anno[k]
                break
    scenes = sorted({item["scene_id"] for item in anno})
    print(f"[anno] {len(anno)} 条查询，涉及 {len(scenes)} 个场景")

    frames_root = os.path.join(args.out_root, "scannet-frames")
    info_root = os.path.join(args.out_root, "scannet-dataset")
    os.makedirs(frames_root, exist_ok=True)
    os.makedirs(info_root, exist_ok=True)

    base = pick_base()
    s = requests.Session()
    s.headers["User-Agent"] = "tab-repro/1.0"
    extract_scenes("scannet-dataset.zip", base, s, scenes, info_root)
    extract_scenes("scannet-frames.zip", base, s, scenes, frames_root)
    print(f"\n数据抽取完成:\n  frames: {frames_root}\n  info  : {info_root}")


if __name__ == "__main__":
    main()
