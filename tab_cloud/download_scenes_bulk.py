"""
ScanNet 场景批量抽取 — 精准区间合并并发版（v3）
原理：按 ZipInfo.header_offset 排序后，仅对缺失文件按最大空洞（默认 256KB）与上限分块（默认 8MB）
合并 HTTP Range 区间，并发短块拉取并本地切分校验，消除 64MB 盲目过拉与单连接限速假死。
断点续传：校验已存在且字节大小匹配的文件并跳过，任何中断重跑即可。
运行: python download_scenes_bulk.py --anno .../scanrefer_val_250_refined.json
      python download_scenes_bulk.py --scenes scene0064_00,scene0086_00 --out_root ./cache
"""
import os
import time
import json
import zlib
import zipfile
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

REPO = "WHB139426/Scannet"
KIT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASES = ["https://hf-mirror.com", "https://huggingface.co"]
SUB_CHUNK = 4 * 1024 * 1024  # 单个 HTTP Range 请求上限 4MB，防止长连接被限速

_TLS = threading.local()


def _get_session(reset=False):
    sess = getattr(_TLS, "session", None)
    if reset and sess is not None:
        try:
            sess.close()
        except Exception:
            pass
        sess = None
    if sess is None:
        sess = requests.Session()
        sess.headers["User-Agent"] = "tab-repro/3.0"
        _TLS.session = sess
    return sess


def pick_base(explicit_base=""):
    """Select reachable HuggingFace endpoint or return explicit --base."""
    if explicit_base:
        b = explicit_base.rstrip("/")
        print(f"[base] 指定镜像 {b}", flush=True)
        return b
    for b in DEFAULT_BASES:
        try:
            r = requests.head(
                f"{b}/datasets/{REPO}/resolve/main/README.md",
                allow_redirects=True,
                timeout=8,
            )
            if r.status_code in (200, 301, 302):
                print(f"[base] 使用 {b}", flush=True)
                return b
        except Exception as e:
            print(f"[base] {b} 不可达: {e}", flush=True)
    raise SystemExit("镜像均不可达，请检查网络或手动传入 --base")


def fetch_range_once(url, start, end, timeout=(10, 30), max_retries=12):
    """Fetch exact closed byte range [start, end] with session reset on stall/error."""
    expected = end - start + 1
    if expected <= 0:
        return b""
    last_err = None
    for attempt in range(1, max_retries + 1):
        sess = _get_session(reset=(attempt > 1))
        try:
            r = sess.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=timeout,
            )
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.content
            if r.status_code == 200 and start == 0 and len(data) >= expected:
                data = data[:expected]
            if len(data) != expected:
                raise RuntimeError(
                    f"Range 长度不符 [{start}-{end}]: got={len(data)} expected={expected}"
                )
            return data
        except Exception as e:
            last_err = e
            wait = min(15.0, 1.5 * attempt)
            time.sleep(wait)
    raise RuntimeError(f"Range [{start}-{end}] 重试 {max_retries} 次失败: {last_err}")


def fetch_range_chunked(url, start, end, sub_chunk=SUB_CHUNK, workers=1):
    """Fetch [start, end] in <= sub_chunk pieces, optionally in parallel."""
    total = end - start + 1
    if total <= 0:
        return b""
    if total <= sub_chunk:
        return fetch_range_once(url, start, end)
    spans = []
    cur = start
    while cur <= end:
        nxt = min(end, cur + sub_chunk - 1)
        spans.append((cur, nxt))
        cur = nxt + 1
    if workers <= 1 or len(spans) <= 1:
        return b"".join(fetch_range_once(url, a, b) for a, b in spans)
    parts = [None] * len(spans)
    with ThreadPoolExecutor(max_workers=min(workers, len(spans))) as ex:
        futs = {ex.submit(fetch_range_once, url, a, b): i for i, (a, b) in enumerate(spans)}
        for fut in as_completed(futs):
            parts[futs[fut]] = fut.result()
    return b"".join(parts)


class HTTPRangeFile:
    """Seekable HTTP file with 4MB read-ahead and parallel large-CD reading for zipfile."""

    def __init__(self, url, length=None, workers=4):
        self.url = url
        self.workers = max(1, int(workers))
        if length is None:
            sess = _get_session()
            h = sess.head(url, allow_redirects=True, timeout=30)
            h.raise_for_status()
            length = int(h.headers["Content-Length"])
        self.length = int(length)
        self.pos = 0
        self._buf = b""
        self._buf_start = 0
        self.bytes_fetched = 0
        print(f"[zip] 大小 {self.length / 1e9:.2f} GB", flush=True)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.length - self.pos
        if n <= 0 or self.pos >= self.length:
            return b""
        n = min(n, self.length - self.pos)
        end = self.pos + n - 1
        if self._buf_start <= self.pos and end < self._buf_start + len(self._buf):
            off = self.pos - self._buf_start
            data = self._buf[off:off + n]
            self.pos += len(data)
            return data
        if n > SUB_CHUNK:
            data = fetch_range_chunked(
                self.url, self.pos, end, sub_chunk=SUB_CHUNK, workers=self.workers
            )
            self.bytes_fetched += len(data)
            self.pos += len(data)
            return data
        fetch_end = min(self.length - 1, max(end, self.pos + SUB_CHUNK - 1))
        buf = fetch_range_once(self.url, self.pos, fetch_end)
        self.bytes_fetched += len(buf)
        self._buf, self._buf_start = buf, self.pos
        data = buf[:n]
        self.pos += len(data)
        return data

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        elif whence == 2:
            self.pos = self.length + off
        self.pos = max(0, min(self.pos, self.length))
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True


def _build_batches(missing_infos, total_length, max_chunk, max_gap):
    """Coalesce sorted ZipInfo entries into tight contiguous byte batches."""
    batches = []
    cur_items = []
    b_start = 0
    b_end = -1
    for zi, target in missing_infos:
        name_len = len(zi.filename.encode("utf-8", "ignore"))
        lo = zi.header_offset
        hi = min(total_length - 1, lo + 512 + name_len + zi.compress_size)
        if not cur_items:
            cur_items = [(zi, target)]
            b_start, b_end = lo, hi
            continue
        new_end = max(b_end, hi)
        gap = lo - b_end
        if gap <= max_gap and (new_end - b_start + 1) <= max_chunk:
            cur_items.append((zi, target))
            b_end = new_end
        else:
            batches.append((b_start, b_end, cur_items))
            cur_items = [(zi, target)]
            b_start, b_end = lo, hi
    if cur_items:
        batches.append((b_start, b_end, cur_items))
    return batches


def _verify_and_write_entry(zi, target, raw_payload):
    if zi.compress_type == zipfile.ZIP_STORED:
        data = raw_payload
    elif zi.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw_payload, -15)
    else:
        raise RuntimeError(f"不支持的压缩类型 {zi.compress_type} for {zi.filename}")
    if len(data) != zi.file_size:
        raise RuntimeError(f"解压长度不符 {zi.filename}: {len(data)} != {zi.file_size}")
    if zi.CRC and (zlib.crc32(data) & 0xFFFFFFFF) != (zi.CRC & 0xFFFFFFFF):
        raise RuntimeError(f"CRC 校验失败 {zi.filename}")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = f"{target}.{threading.get_ident()}.part"
    if os.path.exists(part):
        os.remove(part)
    with open(part, "wb") as dst:
        dst.write(data)
    os.replace(part, target)


def _process_batch(url, b_start, b_end, items, total_length):
    """Download one coalesced Range batch and extract its zip entries."""
    buf = fetch_range_chunked(url, b_start, b_end, sub_chunk=SUB_CHUNK, workers=1)
    fetched = len(buf)
    tid = len(items)
    for zi, target in items:
        hoff = zi.header_offset
        o = hoff - b_start
        if o < 0 or o + 30 > len(buf):
            hdr = fetch_range_once(url, hoff, min(total_length - 1, hoff + 511))
            fetched += len(hdr)
            if hdr[:4] != b"PK\x03\x04":
                raise RuntimeError(f"local header 签名不符 @ {hoff} for {zi.filename}")
            name_len = int.from_bytes(hdr[26:28], "little")
            extra_len = int.from_bytes(hdr[28:30], "little")
            data_abs = hoff + 30 + name_len + extra_len
            raw = fetch_range_chunked(
                url, data_abs, data_abs + zi.compress_size - 1, sub_chunk=SUB_CHUNK, workers=1
            ) if zi.compress_size > 0 else b""
            fetched += len(raw)
        else:
            if buf[o:o + 4] != b"PK\x03\x04":
                raise RuntimeError(f"local header 签名不符 @ {hoff} for {zi.filename}")
            name_len = int.from_bytes(buf[o + 26:o + 28], "little")
            extra_len = int.from_bytes(buf[o + 28:o + 30], "little")
            data_off = o + 30 + name_len + extra_len
            if data_off + zi.compress_size > len(buf):
                data_abs = hoff + 30 + name_len + extra_len
                raw = fetch_range_chunked(
                    url, data_abs, data_abs + zi.compress_size - 1, sub_chunk=SUB_CHUNK, workers=1
                ) if zi.compress_size > 0 else b""
                fetched += len(raw)
            else:
                raw = buf[data_off:data_off + zi.compress_size]
        _verify_and_write_entry(zi, target, raw)
    return tid, fetched


def _resolve_url(base, zip_name):
    if base.endswith(".zip"):
        return base
    resolve = f"{base}/datasets/{REPO}/resolve/main/{zip_name}"
    r = requests.head(resolve, allow_redirects=True, timeout=30)
    r.raise_for_status()
    return r.url


def extract_bulk(
    zip_name,
    base,
    scenes,
    out_root,
    workers=6,
    max_chunk_mb=8,
    max_gap_kb=256,
    zip_url=None,
):
    """Extract only requested scenes from remote zip via parallel coalesced Range requests."""
    url = zip_url or _resolve_url(base, zip_name)
    rf = HTTPRangeFile(url, workers=workers)
    zf = zipfile.ZipFile(rf)
    all_infos = zf.infolist()
    print(f"[zip] {zip_name}: {len(all_infos)} 条目 (CD读取 {rf.bytes_fetched / 1e6:.2f}MB)", flush=True)

    scene_set = set(scenes)
    grouped = {}
    for zi in all_infos:
        n = zi.filename
        if n.endswith("/"):
            continue
        parts = n.split("/")
        sc = None
        if n in scene_set:
            sc = n
        else:
            for p in parts[:-1]:
                if p in scene_set:
                    sc = p
                    break
        if sc is not None:
            grouped.setdefault(sc, []).append(zi)

    total_matched = sum(len(v) for v in grouped.values())
    print(f"[zip] 命中 {len(grouped)}/{len(scenes)} 个场景，共 {total_matched} 个文件", flush=True)

    all_targets = []
    for sc in sorted(grouped):
        for zi in grouped[sc]:
            n = zi.filename
            if n == sc:
                rel = ""
            else:
                prefix_idx = n.index(sc) + len(sc) + 1
                rel = n[prefix_idx:]
            target = os.path.join(out_root, sc, *rel.split("/")) if rel else os.path.join(out_root, sc)
            all_targets.append((zi, target))

    missing = []
    have_bytes = 0
    for zi, target in all_targets:
        if os.path.exists(target):
            sz = os.path.getsize(target)
            if (zi.file_size == 0 and sz == 0) or (zi.file_size > 0 and sz == zi.file_size):
                have_bytes += sz
                continue
        missing.append((zi, target))

    missing.sort(key=lambda t: t[0].header_offset)
    need_c_bytes = sum(zi.compress_size for zi, _ in missing)
    need_u_bytes = sum(zi.file_size for zi, _ in missing)
    print(
        f"[zip] 已有完整 {have_bytes / 1e9:.2f}GB，待下载 {len(missing)}/{len(all_targets)} 个文件 "
        f"(压缩约 {need_c_bytes / 1e6:.1f}MB / 解压 {need_u_bytes / 1e6:.1f}MB)",
        flush=True,
    )

    if not missing:
        print(f"[zip] {zip_name} 无需新增下载，全部完整", flush=True)
        return {"matched": total_matched, "missing": 0, "downloaded": 0, "http_bytes": rf.bytes_fetched}

    max_chunk = max(64 * 1024, int(float(max_chunk_mb) * 1024 * 1024))
    max_gap = max(0, int(float(max_gap_kb) * 1024))
    batches = _build_batches(missing, rf.length, max_chunk=max_chunk, max_gap=max_gap)
    est_batch_bytes = sum(b_end - b_start + 1 for b_start, b_end, _ in batches)
    print(
        f"[zip] 合并为 {len(batches)} 个并发批次 (计划拉取 {est_batch_bytes / 1e6:.1f}MB, "
        f"workers={workers}, max_chunk={max_chunk_mb}MB, max_gap={max_gap_kb}KB)",
        flush=True,
    )

    t0 = time.time()
    lock = threading.Lock()
    done_files = 0
    done_bytes = 0
    last_log_t = t0

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [
            ex.submit(_process_batch, url, bs, be, items, rf.length)
            for bs, be, items in batches
        ]
        for fut in as_completed(futs):
            n_files, b_bytes = fut.result()
            with lock:
                done_files += n_files
                done_bytes += b_bytes
                now = time.time()
                if (now - last_log_t >= 10.0) or (done_files == len(missing)):
                    dt = max(now - t0, 1e-3)
                    mb_done = done_bytes / 1048576.0
                    mb_tot = est_batch_bytes / 1048576.0
                    speed = mb_done / dt
                    eta_s = max(0.0, (mb_tot - mb_done) / max(speed, 1e-3))
                    print(
                        f"  [{done_files}/{len(missing)}] {mb_done:.1f}/{mb_tot:.1f}MB "
                        f"({speed:.2f} MB/s, ETA {eta_s:.0f}s)",
                        flush=True,
                    )
                    last_log_t = now

    total_http = rf.bytes_fetched + done_bytes
    print(
        f"[zip] {zip_name} 完成: 新写 {done_files} 文件，耗时 {time.time() - t0:.1f}s "
        f"(HTTP总拉取 {total_http / 1e6:.2f}MB)",
        flush=True,
    )
    return {
        "matched": total_matched,
        "missing": len(missing),
        "downloaded": done_files,
        "http_bytes": total_http,
    }


def _load_scenes(args):
    if args.scenes:
        if os.path.isfile(args.scenes):
            with open(args.scenes, "r", encoding="utf-8") as f:
                scenes = sorted({ln.strip() for ln in f if ln.strip()})
        else:
            scenes = sorted({s.strip() for s in args.scenes.split(",") if s.strip()})
        print(f"[scenes] 显式指定 {len(scenes)} 个场景", flush=True)
        return scenes

    with open(args.anno, "r", encoding="utf-8") as f:
        anno = json.load(f)
    if isinstance(anno, dict):
        for k in ("scanrefer", "annotations", "data", "items"):
            if k in anno:
                anno = anno[k]
                break
    scenes = sorted({item["scene_id"] for item in anno})
    print(f"[anno] {len(anno)} 条查询，涉及 {len(scenes)} 个场景", flush=True)
    return scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno", default=os.path.join(KIT, "data", "scanref", "scanrefer_val_250_refined.json"))
    ap.add_argument("--scenes", default="", help="逗号分隔场景名或包含场景列表的 txt 文件路径")
    ap.add_argument("--out_root", default="/root/autodl-tmp")
    ap.add_argument("--base", default="", help="显式指定镜像地址，如 https://hf-mirror.com")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_chunk_mb", type=int, default=8)
    ap.add_argument("--max_gap_kb", type=int, default=256)
    ap.add_argument("--which", choices=["all", "dataset", "frames"], default="all")
    args = ap.parse_args()

    scenes = _load_scenes(args)
    frames_root = os.path.join(args.out_root, "scannet-frames")
    info_root = os.path.join(args.out_root, "scannet-dataset")
    os.makedirs(frames_root, exist_ok=True)
    os.makedirs(info_root, exist_ok=True)

    base = pick_base(args.base)
    if args.which in ("all", "dataset"):
        extract_bulk(
            "scannet-dataset.zip", base, scenes, info_root,
            workers=args.workers, max_chunk_mb=args.max_chunk_mb, max_gap_kb=args.max_gap_kb,
        )
    if args.which in ("all", "frames"):
        extract_bulk(
            "scannet-frames.zip", base, scenes, frames_root,
            workers=args.workers, max_chunk_mb=args.max_chunk_mb, max_gap_kb=args.max_gap_kb,
        )
    print(f"\n✅ 数据抽取完成:\n  frames: {frames_root}\n  info  : {info_root}", flush=True)


if __name__ == "__main__":
    main()
