"""并行从远端 zip 抽取指定场景的文件（Range 请求 + 线程池）
用途：scannet-frames.zip 里 2 个场景共 1802 个文件，串行太慢。
"""
import argparse
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

REPO = "WHB139426/Scannet"
BASE = "https://hf-mirror.com"
UA = {"User-Agent": "tab-repro/2.0"}


class Remote(io.RawIOBase):
    def __init__(self, url, session):
        self.url, self.s = url, session
        r = session.head(url, allow_redirects=True, timeout=60, headers=UA)
        self.length = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.length + off)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.length - self.pos
        if n <= 0:
            return b""
        end = min(self.pos + n - 1, self.length - 1)
        r = self.s.get(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end}"}, timeout=300)
        r.raise_for_status()
        self.pos += len(r.content)
        return r.content


def fetch(url, start, end, session):
    r = session.get(url, headers={**UA, "Range": f"bytes={start}-{end}"}, timeout=300)
    r.raise_for_status()
    return r.content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="scannet-frames.zip")
    ap.add_argument("--out_root", default="/root/autodl-tmp/scannet-frames")
    ap.add_argument("--scenes", default="scene0527_00,scene0606_00")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]

    s = requests.Session()
    url = f"{BASE}/datasets/{REPO}/resolve/main/{args.zip}"
    r = s.head(url, allow_redirects=True, timeout=60, headers=UA)
    real_url = r.url
    print(f"[zip] {args.zip} {int(r.headers['Content-Length'])/1e9:.2f} GB", flush=True)

    remote = Remote(real_url, s)
    zf = zipfile.ZipFile(remote)
    todo = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        for sc in scenes:
            if info.filename.startswith(sc + "/") or f"/{sc}/" in info.filename:
                if "/" in info.filename.split(sc)[-1]:
                    todo.append((sc, info))
                break
    print(f"[zip] 待抽取 {len(todo)} 个文件（压缩类型 {todo[0][1].compress_type if todo else '?'}）", flush=True)

    total_bytes = sum(i.compress_size for _, i in todo)
    print(f"[zip] 总大小 {total_bytes/1e6:.1f} MB", flush=True)

    def one(item):
        sc, info = item
        rel = info.filename.split(sc, 1)[1].lstrip("/")
        target = os.path.join(args.out_root, sc, *rel.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.exists(target) and os.path.getsize(target) == info.file_size:
            return 0
        # 读本地文件头拿到文件名/extra 长度
        for attempt in range(6):
            try:
                hdr = fetch(real_url, info.header_offset, info.header_offset + 29, s)
                nlen = int.from_bytes(hdr[26:28], "little")
                elen = int.from_bytes(hdr[28:30], "little")
                start = info.header_offset + 30 + nlen + elen
                data = fetch(real_url, start, start + info.compress_size - 1, s)
                raw = zlib_decompress(data, info)
                tmp = target + ".part"
                with open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, target)
                return info.compress_size
            except Exception as e:
                if attempt == 5:
                    print(f"[ERR] {info.filename}: {type(e).__name__} {e}", flush=True)
                    return -1
                time.sleep(2 + attempt)
        return -1

    t0 = time.time()
    done_files = 0
    done_bytes = 0
    fails = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, it): it for it in todo}
        for fut in as_completed(futs):
            got = fut.result()
            done_files += 1
            if got < 0:
                fails += 1
            else:
                done_bytes += got
            if done_files % 100 == 0 or done_files == len(todo):
                el = time.time() - t0
                rate = done_bytes / 1e6 / max(el, 0.1)
                eta = (len(todo) - done_files) * el / done_files
                print(f"  [{done_files}/{len(todo)}] {done_bytes/1e6:.0f}MB {rate:.2f}MB/s ETA {eta/60:.1f}min 失败{fails}", flush=True)
    print(f"[done] {done_files} 个文件，{time.time()-t0:.0f}s，失败 {fails}", flush=True)


def zlib_decompress(data, info):
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    import zlib
    return zlib.decompressobj(-15).decompress(data)


if __name__ == "__main__":
    main()
