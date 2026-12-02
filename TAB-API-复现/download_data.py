"""
TAB 复现数据下载脚本（磁盘友好版）
- 从 HF 数据集 WHB139426/Scannet 的两个大 zip 里只抽取 scene0050_00（HTTP Range 按需读取，不下载整包）
  scannet-frames.zip 实际 99GB、scannet-dataset.zip 实际 10.4GB，整包下载不可行
- 下载 facebook/sam3 权重（只取 model.safetensors + 配置，跳过重复的 sam3.pt，省 3.45GB）
- huggingface.co 不可达时自动切 hf-mirror.com
运行： tabenv\Scripts\python.exe download_data.py
"""
import os
import sys
import zipfile
import time
import requests

REPO = "WHB139426/Scannet"
SCENE = "scene0050_00"
WORK = r"C:\Users\K1wii\Work"
OUT_ROOT = r"D:\tab_data"
OUT_FRAMES = os.path.join(OUT_ROOT, "scannet-frames")
OUT_INFO = os.path.join(OUT_ROOT, "scannet-dataset")
SAM3_DIR = os.path.join(OUT_ROOT, "sam3")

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
    raise SystemExit("huggingface.co 与 hf-mirror.com 都不可达，请检查网络/代理")


class HTTPRangeFile:
    """可 seek 的 HTTP 文件（Range 请求 + 单块缓存），供 zipfile 随机读取"""

    def __init__(self, url, s):
        self.url, self.s = url, s
        h = s.head(url, timeout=60)
        self.length = int(h.headers["Content-Length"])
        self.pos = 0
        self._buf = b""
        self._buf_start = 0
        print(f"[zip] {url[:80]}... 大小 {self.length/1e9:.2f} GB")

    def _fetch(self, start, end):
        r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=180)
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


def extract_scene(zip_name, base, s, out_root):
    resolve = f"{base}/datasets/{REPO}/resolve/main/{zip_name}"
    r = s.head(resolve, allow_redirects=True, timeout=60)
    cdn = r.url
    f = HTTPRangeFile(cdn, s)
    zf = zipfile.ZipFile(f)
    all_names = zf.namelist()
    names = [n for n in all_names if (n == SCENE or n.startswith(SCENE + "/") or f"/{SCENE}/" in n)
             and not n.endswith("/")]
    print(f"[zip] {zip_name}: 共 {len(all_names)} 条目，命中 {SCENE}: {len(names)} 个文件")
    if not names:
        # 打印样例帮助定位前缀
        print("[zip] 样例条目:", all_names[:5])
        raise SystemExit(f"{zip_name} 里没找到 {SCENE}")
    prefix = names[0][:names[0].index(SCENE) + len(SCENE) + 1]  # 截到 scene/ 后
    t0 = time.time()
    done_before = 0
    for i, n in enumerate(names, 1):
        rel = n[len(prefix):]
        target = os.path.join(out_root, SCENE, *rel.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.exists(target) and os.path.getsize(target) > 0:
            done_before += 1
            continue  # 断点续传：已完整的跳过
        part = target + ".part"
        if os.path.exists(part):
            os.remove(part)
        max_attempt = 0
        while True:
            max_attempt += 1
            try:
                with zf.open(n) as src, open(part, "wb") as dst:
                    dst.write(src.read())
                os.replace(part, target)
                break
            except Exception as e:
                os.remove(part) if os.path.exists(part) else None
                if max_attempt >= 8:
                    raise
                print(f"  [retry {max_attempt}] {rel}: {type(e).__name__}，20s 后重试")
                time.sleep(20)
        if (i - done_before) % 50 == 0:
            print(f"  {zip_name}: {i}/{len(names)} (新下 {i-done_before}) ({time.time()-t0:.0f}s)")
    print(f"[zip] {zip_name} 抽取完成: 新下 {i-done_before} / 跳过已有 {done_before} / 总 {len(names)} -> {out_root}\\{SCENE}")


def download_sam3(base, s):
    os.environ["HF_ENDPOINT"] = base
    from huggingface_hub import snapshot_download
    patterns = ["config.json", "model.safetensors", "processor_config.json",
                "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
                "vocab.json", "merges.txt"]
    p = snapshot_download("facebook/sam3", local_dir=SAM3_DIR, allow_patterns=patterns)
    print(f"[sam3] 下载完成 -> {p}")


if __name__ == "__main__":
    os.makedirs(OUT_FRAMES, exist_ok=True)
    os.makedirs(OUT_INFO, exist_ok=True)
    base = pick_base()
    s = requests.Session()
    s.headers["User-Agent"] = "tab-repro/1.0"
    extract_scene("scannet-dataset.zip", base, s, OUT_INFO)
    extract_scene("scannet-frames.zip", base, s, OUT_FRAMES)
    if "--with-sam3" in sys.argv:
        download_sam3(base, s)  # 注意：HF 上是 gated 仓库，需登录；一般走 modelscope 脚本
    print("\n数据抽取完成。目录：")
    print("  frames:", OUT_FRAMES)
    print("  info  :", OUT_INFO)
    print("  sam3  :", SAM3_DIR)
