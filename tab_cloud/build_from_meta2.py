"""正确版：解析 torch 轮子 METADATA 的依赖约束，从阿里云镜像选最高兼容版本"""
import glob
import re
import sys
import urllib.parse
import urllib.request
import zipfile

from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version

BASE = "https://mirrors.aliyun.com/pypi/simple"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
OUT = "/root/urls3.tsv"


def page(name):
    req = urllib.request.Request(f"{BASE}/{name}/", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def wheel_version(fn, name):
    """从 wheel 文件名解析版本：<name>-<ver>-...whl"""
    stem = fn[:-4]
    parts = stem.split("-")
    if len(parts) < 2:
        return None
    return parts[1]


def pick(req: Requirement):
    name = req.name
    html = page(name)
    hrefs = re.findall(r'href="([^"]+)"', html)
    best = None
    for h in hrefs:
        fn = urllib.parse.unquote(h.split("/")[-1].split("#")[0])
        if not fn.endswith(".whl"):
            continue
        low = fn.lower()
        if "aarch64" in low or "arm64" in low or "win" in low or "macos" in low:
            continue
        ver = wheel_version(fn, name)
        if not ver:
            continue
        try:
            v = Version(ver)
        except InvalidVersion:
            continue
        if v not in req.specifier:
            continue
        if "manylinux" in low and "x86_64" in low:
            arch = 3 if "cp310" in low else 2
        elif low.endswith("none-any.whl"):
            arch = 1
        else:
            continue
        key = (arch, v)
        if best is None or key > best[0]:
            url = urllib.parse.urljoin(f"{BASE}/{name}/", h).split("#")[0]
            best = (key, url, fn, str(v))
    return best


torch_whl = sorted(glob.glob("/root/wheels/torch-2.4.1-*.whl"))[0]
zf = zipfile.ZipFile(torch_whl)
meta_name = [n for n in zf.namelist() if n.endswith(".dist-info/METADATA")][0]
meta = zf.read(meta_name).decode("utf-8", "replace")

TSV = ["%s\t%s" % (u, f) for u, f in []]
rows, missing = [], []
for line in meta.splitlines():
    if not line.startswith("Requires-Dist:"):
        continue
    spec = line.split(":", 1)[1].strip()
    if "extra ==" in spec:
        continue
    if ";" in spec:
        cond = spec.split(";", 1)[1]
        if "platform_system" in cond and "Linux" not in cond:
            continue
        if "platform_machine" in cond and "x86_64" not in cond:
            continue
    try:
        req = Requirement(spec)
    except Exception:
        continue
    got = pick(req)
    if not got:
        missing.append(spec)
        print(f"[MISS] {spec}", file=sys.stderr)
        continue
    _, url, fn, ver = got
    print(f"[ok] {req.name} {req.specifier or '(any)'} -> {ver}  {fn}")
    rows.append(f"{url}\t{fn}")

open(OUT, "w").write("\n".join(rows) + "\n")
print(f"\n共 {len(rows)} 个依赖，缺失 {len(missing)}: {missing}")
