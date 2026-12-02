"""为 torch 2.4.1 全依赖生成 aria2 下载清单（阿里云镜像，多连接下载）"""
import re
import sys
import urllib.parse
import urllib.request

BASE = "https://mirrors.aliyun.com/pypi/simple"

# torch 2.4.1 (linux x86_64, cu121) 的完整依赖
PKGS = [
    ("torch", "2.4.1"),
    ("torchvision", "0.19.1"),
    ("nvidia-cuda-nvrtc-cu12", "12.1.105"),
    ("nvidia-cuda-runtime-cu12", "12.1.105"),
    ("nvidia-cuda-cupti-cu12", "12.1.105"),
    ("nvidia-cudnn-cu12", "8.9.2.26"),
    ("nvidia-cublas-cu12", "12.1.3.1"),
    ("nvidia-cufft-cu12", "11.0.2.54"),
    ("nvidia-curand-cu12", "10.3.2.106"),
    ("nvidia-cusolver-cu12", "11.4.5.107"),
    ("nvidia-cusparse-cu12", "12.1.0.106"),
    ("nvidia-nccl-cu12", "2.19.3"),
    ("nvidia-nvtx-cu12", "12.1.105"),
    ("nvidia-nvjitlink-cu12", "12.1.105"),
    ("triton", "3.0.0"),
    ("sympy", "1.13.3"),
    ("mpmath", "1.3.0"),
    ("networkx", "3.4.2"),
    ("jinja2", "3.1.6"),
    ("markupsafe", "3.0.3"),
    ("filelock", "3.20.2"),
    ("fsspec", "2025.12.0"),
    ("typing-extensions", "4.15.0"),
    ("plotly", "6.5.1"),
    ("tenacity", "9.1.2"),
]


def page(name):
    url = f"{BASE}/{name}/"
    req = urllib.request.Request(url, headers={"User-Agent": "wheel-builder/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def pick(name, ver):
    norm = name.replace("-", "_")
    html = page(name)
    hrefs = re.findall(r'href="([^"]+)"', html)
    cands = []
    for h in hrefs:
        fn = h.split("/")[-1].split("#")[0]
        if not fn.endswith(".whl"):
            continue
        if not (fn.startswith(norm + "-" + ver + "-") or fn.startswith(name + "-" + ver + "-")):
            continue
        low = fn.lower()
        if "aarch64" in low or "arm64" in low:
            continue
        if "manylinux" in low and "x86_64" in low:
            score = 3
            if "cp310" in low:
                score = 5
        elif low.endswith("none-any.whl"):
            score = 2
        else:
            score = 0
        if score:
            cands.append((score, h, fn))
    if not cands:
        return None, None
    cands.sort(key=lambda x: -x[0])
    h = cands[0][1]
    h = urllib.parse.urljoin(f"{BASE}/{name}/", h)
    h = h.split("#")[0]
    return h, cands[0][2]


lines = []
tsv = []
missing = []
for name, ver in PKGS:
    try:
        url, fn = pick(name, ver)
    except Exception as e:
        print(f"[ERR] {name}=={ver}: {type(e).__name__} {e}", file=sys.stderr)
        missing.append(f"{name}=={ver}")
        continue
    if not url:
        print(f"[MISS] {name}=={ver} 未找到轮子", file=sys.stderr)
        missing.append(f"{name}=={ver}")
        continue
    print(f"[ok] {fn}")
    lines.append(f"{url}\n  out={fn}\n  dir=/root/wheels\n  allow-overwrite=true")
    tsv.append(f"{url}\t{fn}")

open("/root/wheels2.txt", "w").write("\n".join(lines) + "\n")
open("/root/urls.tsv", "w").write("\n".join(tsv) + "\n")
print(f"\n共 {len(lines)} 个轮子，缺失 {len(missing)}: {missing}")
