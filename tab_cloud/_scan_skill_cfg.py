# -*- coding: utf-8 -*-
"""在 app.asar 里找 skill 目录的环境变量/配置键。"""
import re

P = r"D:\DSH dektop\resources\app.asar"
pats = [b"DSH_SKILL", b"SKILLS_DIR", b"skillsDir", b"skillDirs", b"skillRoots",
        b"own-skills", b"userSkills", b"\\.dsh/skills", b"skills_root"]

CHUNK = 8 * 1024 * 1024
OVER = 4096
found = {p: [] for p in pats}
with open(P, "rb") as f:
    off = 0
    prev = b""
    while True:
        buf = f.read(CHUNK)
        if not buf:
            break
        data = prev + buf
        for p in pats:
            s = 0
            while len(found[p]) < 6:
                i = data.find(p, s)
                if i == -1:
                    break
                found[p].append(off - len(prev) + i)
                s = i + 1
        prev = data[-OVER:]
        off += len(buf)

for p, locs in found.items():
    print(f"\n=== {p.decode('ascii', 'ignore')} : {len(locs)} 处 ===")
    for a in locs[:4]:
        with open(P, "rb") as f:
            f.seek(max(0, a - 220))
            ctx = f.read(440)
        print("   ", re.sub(rb"[^\x20-\x7e]", b".", ctx).decode("ascii", "ignore"))
