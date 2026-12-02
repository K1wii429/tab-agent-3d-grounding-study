"""
ScanNet 场景批量抽取 — 大块连续 Range 版（v2）
原理：场景内文件在 zip 中连续存放；按 header_offset 排序后用 64MB 连续块一次拉取、
本地解析 local header 切分文件。请求数从数万降到数百，吞吐只受带宽限制。
断点续传：已存在的完整文件跳过，任何中断重跑即可。
运行: python download_scenes_bulk.py --anno .../scanrefer_val_250_refined.json
"""
import os
import time
import json
import zlib
import zipfile
import argparse
import requests

REPO = "WHB139426/Scannet"
KIT = os.path.dirname(os.path.abspath(__file__))
BASES = ["https://huggingface.co", "https://hf-mirror.com"]
CHUNK = 64 * 1024 * 1024  # 64MB 连续块


def pick_base():
    for b in BASES:
        try:
            r = requests.head(f"{b}/datasets/{REPO}/resolve/main/README.md",
                              allow_redirects=True, timeout=15)
            if r.status_code == 200:
                print(f"[base] 使用 {b}", flush=True)
                return b
        except Exception as e:
            print(f"[base] {b} 不可达: {e}", flush=True)
    raise SystemExit("两个镜像都不可达，检查网络/学术加速")


class HTTPRangeFile:
    """可 seek 的 HTTP 文件（Range 请求 + 单块缓存），供 zipfile 读取中央目录"""

    def __init__(self, url, s):
        self.url, self.s = url, s
        h = s.head(url, timeout=60)
        self.length = int(h.headers["Content-Length"])
        self.pos = 0
        self._buf = b""
        self._buf_start = 0
        print(f"[zip] 大小 {self.length/1e9:.2f} GB", flush=True)

    def _fetch(self, start, end):
        return fetch_range(self.s, self.url, start, end)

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


def fetch_range(s, url, start, end):
    """带重试的字节区间拉取，[start, end] 闭区间；快速超时防连接假死"""
    attempt = 0
    while True:
        attempt += 1
        try:
            r = s.get(url, headers={"Range": f"bytes={start}-{end}"},
                      timeout=(10, 45))
            r.raise_for_status()
            return r.content
        except Exception as e:
            if attempt >= 40:
                raise
            time.sleep(8)


def extract_bulk(zip_name, base, s, scenes, out_root):
    resolve = f"{base}/datasets/{REPO}/resolve/main/{zip_name}"
    r = s.head(resolve, allow_redirects=True, timeout=60)
    f = HTTPRangeFile(r.url, s)
    zf = zipfile.ZipFile(f)
    all_names = zf.namelist()
    print(f"[zip] {zip_name}: {len(all_names)} 条目", flush=True)

    # 按场景分组（与串行版完全一致的匹配规则）
    grouped = {}
    for n in all_names:
        if n.endswith("/"):
            continue
        for sc in scenes:
            if n == sc or n.startswith(sc + "/") or f"/{sc}/" in n:
                grouped.setdefault(sc, []).append(n)
                break
    total = sum(len(v) for v in grouped.values())
    print(f"[zip] 命中 {len(grouped)}/{len(scenes)} 个场景，共 {total} 个文件", flush=True)

    # 展平成 (ZipInfo, target) 并按 header_offset 排序
    infos = []
    for sc in sorted(grouped):
        names = grouped[sc]
        prefix = names[0][:names[0].index(sc) + len(sc) + 1]
        for n in names:
            rel = n[len(prefix):]
            target = os.path.join(out_root, sc, *rel.split("/"))
            infos.append((zf.getinfo(n), target))
    infos.sort(key=lambda t: t[0].header_offset)

    have = sum(os.path.getsize(t) for _, t in infos
               if os.path.exists(t) and os.path.getsize(t) > 0)
    print(f"[zip] 需要抽取，已有 {have/1e9:.2f}GB", flush=True)

    t0 = time.time()
    n_new = 0
    buf = b""
    buf_start = -1
    for k, (zi, target) in enumerate(infos):
        if os.path.exists(target) and os.path.getsize(target) > 0:
            continue
        hoff = zi.header_offset
        need_end = hoff + 512 + zi.compress_size
        if not (buf_start <= hoff and need_end <= buf_start + len(buf)):
            span = max(CHUNK, 1024 + zi.compress_size + 512)
            buf = fetch_range(s, r.url, hoff, hoff + span - 1)
            buf_start = hoff
        o = hoff - buf_start
        if buf[o:o + 4] != b"PK\x03\x04":
            raise RuntimeError(f"local header 签名不符 @ {hoff} for {zi.filename}")
        name_len = int.from_bytes(buf[o + 26:o + 28], "little")
        extra_len = int.from_bytes(buf[o + 28:o + 30], "little")
        data_off = o + 30 + name_len + extra_len
        if data_off + zi.compress_size > len(buf):
            raw = fetch_range(s, r.url, hoff + 30 + name_len + extra_len,
                              hoff + 30 + name_len + extra_len + zi.compress_size - 1)
        else:
            raw = buf[data_off:data_off + zi.compress_size]
        if zi.compress_type == zipfile.ZIP_STORED:
            data = raw
        elif zi.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(raw, -15)
        else:
            raise RuntimeError(f"不支持的压缩类型 {zi.compress_type}")
        if len(data) != zi.file_size:
            raise RuntimeError(f"解压长度不符 {zi.filename}: {len(data)} != {zi.file_size}")
        if zi.CRC and zlib.crc32(data) & 0xFFFFFFFF != zi.CRC & 0xFFFFFFFF:
            raise RuntimeError(f"CRC 校验失败 {zi.filename}")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        part = target + ".part"
        if os.path.exists(part):
            os.remove(part)
        with open(part, "wb") as dst:
            dst.write(data)
        os.replace(part, target)
        n_new += 1
        if n_new % 500 == 0:
            dt = time.time() - t0
            print(f"  [{k+1}/{total}] 新写 {n_new} ({dt:.0f}s, {n_new/max(dt,1):.1f} 文件/s)", flush=True)

    print(f"[zip] {zip_name} 全部抽取完成: 新写 {n_new} ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno", default=os.path.join(KIT, "data", "scanref", "scanrefer_val_250_refined.json"))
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
    print(f"[anno] {len(anno)} 条查询，涉及 {len(scenes)} 个场景", flush=True)

    frames_root = os.path.join(args.out_root, "scannet-frames")
    info_root = os.path.join(args.out_root, "scannet-dataset")
    os.makedirs(frames_root, exist_ok=True)
    os.makedirs(info_root, exist_ok=True)

    base = pick_base()
    s = requests.Session()
    s.headers["User-Agent"] = "tab-repro/1.0"
    extract_bulk("scannet-dataset.zip", base, s, scenes, info_root)
    extract_bulk("scannet-frames.zip", base, s, scenes, frames_root)
    print(f"\n✅ 数据抽取完成:\n  frames: {frames_root}\n  info  : {info_root}", flush=True)


if __name__ == "__main__":
    main()
