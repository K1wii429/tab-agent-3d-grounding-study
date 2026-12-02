"""从 ModelScope 镜像下载 facebook/sam3（免登录、国内直连、断点续传）"""
import os
import time
import requests

MS_BASE = "https://modelscope.cn/models/facebook/sam3/resolve/master"
OUT = r"D:\tab_data\sam3"

SIZES = {
    ".gitattributes": 2138,
    "config.json": 25843,
    "configuration.json": 73,
    "merges.txt": 524619,
    "model.safetensors": 3439938512,
    "processor_config.json": 1712,
    "special_tokens_map.json": 588,
    "tokenizer.json": 3642073,
    "tokenizer_config.json": 799,
    "vocab.json": 862328,
}

s = requests.Session()
s.headers["User-Agent"] = "tab-repro/1.0"


def fetch(path, size):
    dst = os.path.join(OUT, path.replace("/", os.sep))
    os.makedirs(os.path.dirname(dst) or OUT, exist_ok=True)
    url = f"{MS_BASE}/{path}"
    attempt = 0
    while True:
        attempt += 1
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if have == size:
            print(f"[skip] {path} 已完整 ({have})")
            return
        headers = {}
        mode = "wb"
        if have:
            headers["Range"] = f"bytes={have}-"
            mode = "ab"
        try:
            with s.get(url, headers=headers, stream=True, timeout=(20, 180)) as r:
                if have and r.status_code == 200:  # 服务器不支持 Range，从头下
                    mode, have = "wb", 0
                r.raise_for_status()
                t0, last = time.time(), have
                with open(dst, mode) as f:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            have += len(chunk)
                            if have - last >= 300 * 1024 * 1024:
                                spd = (have - last) / max(time.time() - t0, 1) / 1e6
                                print(f"  {path}: {have/1e9:.2f}/{size/1e9:.2f} GB ({spd:.1f} MB/s)")
                                t0, last = time.time(), have
        except Exception as e:
            print(f"[warn] {path} 第{attempt}次中断: {e}")
            time.sleep(min(5 * attempt, 30))
            continue
        if have >= size:
            print(f"[done] {path}: {have} bytes")
            return
        print(f"[retry] {path}: {have}/{size}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    small = [k for k in SIZES if k != "model.safetensors"]
    for p in small:
        fetch(p, SIZES[p])
    fetch("model.safetensors", SIZES["model.safetensors"])
    print("\nSAM3 权重就绪:", OUT)
