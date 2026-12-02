"""从已下载的 torch 轮子 METADATA 读取真实依赖，生成 aria2 下载清单（阿里云镜像）"""
import glob
import re
import sys
import urllib.parse
import urllib.request
import zipfile

BASE = "https://mirrors.aliyun.com/pypi/simple"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

torch_whl = sorted(glob.glob("/root/wheels/torch-2.4.1-*.whl"))[0]
zf = zipfile.ZipFile(torch_whl)
meta_name = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")][0]
meta = zf.read(meta_name).decode("utf-8", "replace")

deps = []
for line in meta.splitlines():
    if not line.startswith("Requires-Dist:"):
        continue
    spec = line.split(":", 1)[1].strip()
    if "extra ==" in spec:          # 跳过 optional extra
        continue
    m = re.match(r"^([A-Za-z0-9_.\-]+)\s*([<>=!~][^;]*)?", spec)
    if not m:
        continue
    name, ver = m.group(1), (m.group(2) or "").strip()
    if ";" in spec:                  # 平台条件
        cond = spec.split(";", 1)[1]
        if "platform_system" in cond and "Linux" not in cond:
            continue
    deps.append((name, ver))

print("torch 2.4.1 依赖：")
for n, v in deps:
    print(f"  {n} {v}")


def page(name):
    req = urllib.request.Request(f"{BASE}/{name}/", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def pick(name, ver_expr):
    ver = re.sub(r"^[=<>!~]+", "", ver_expr).strip()
    norm = name.replace("-", "_").lower()
    html = page(name)
    hrefs = re.findall(r'href="([^"]+)"', html)
    cands = []
    for h in hrefs:
        fn = h.split("/")[-1].split("#")[0]
        if not fn.endswith(".whl"):
            continue
        low = fn.lower()
        base = low.split("-")[0]
        if base not in (norm, name.lower()):
            # nvidia_cudnn_cu12 vs nvidia-cudnn-cu12 归一化
            if base.replace("_", "") != norm.replace("_", ""):
                continue
        if ver and f"-{ver}-" not in low:
            continue
        if "aarch64" in low or "arm64" in low:
            continue
        score = 0
        if "manylinux" in low and "x86_64" in low:
            score = 3 + (2 if "cp310" in low else 0)
        elif low.endswith("none-any.whl"):
            score = 2
        if score:
            cands.append((score, h, fn))
    if not cands:
        return None, None
    cands.sort(key=lambda x: -x[0])
    url = urllib.parse.urljoin(f"{BASE}/{name}/", cands[0][1]).split("#")[0]
    return url, cands[0][2]


tsv, missing = [], []
for name, ver in deps:
    try:
        url, fn = pick(name, ver)
    except Exception as e:
        print(f"[ERR] {name} {ver}: {type(e).__name__} {e}", file=sys.stderr)
        missing.append(f"{name}{ver}")
        continue
    if not url:
        print(f"[MISS] {name} {ver}", file=sys.stderr)
        missing.append(f"{name}{ver}")
        continue
    print(f"[ok] {fn}")
    tsv.append(f"{url}\t{fn}")

open("/root/urls2.tsv", "w").write("\n".join(tsv) + "\n")
print(f"\n共 {len(tsv)}，缺失 {len(missing)}：{missing}")
