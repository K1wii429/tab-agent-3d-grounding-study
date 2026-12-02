# -*- coding: utf-8 -*-
"""在 app.asar 里定位 skill 发现逻辑，找出 DSH 期望的 skills 目录约定。"""
import os
import re

P = r"D:\DSH dektop\resources\app.asar"
if not os.path.exists(P):
    raise SystemExit(f"找不到 {P}")

size = os.path.getsize(P)
print(f"asar 大小: {size/1024/1024:.1f} MB")

patterns = [b"SKILL.md", b"own-skills", b"skills"]
hits = {p: [] for p in patterns}
CHUNK = 8 * 1024 * 1024
OVER = 4096
with open(P, "rb") as f:
    off = 0
    prev = b""
    while True:
        buf = f.read(CHUNK)
        if not buf:
            break
        data = prev + buf
        for p in patterns:
            start = 0
            while True:
                i = data.find(p, start)
                if i == -1:
                    break
                abs_i = off - len(prev) + i
                if len(hits[p]) < 40:
                    hits[p].append(abs_i)
                start = i + 1
        prev = data[-OVER:]
        off += len(buf)

# 打印 SKILL.md 附近的上下文，推断目录约定
with open(P, "rb") as f:
    for abs_i in hits[b"SKILL.md"][:12]:
        f.seek(max(0, abs_i - 300))
        ctx = f.read(600)
        txt = re.sub(rb"[^\x20-\x7e]", b".", ctx).decode("ascii", "ignore")
        print(f"\n--- @{abs_i} ---\n{txt}")

print("\n=== 'own-skills' 出现次数 ===", len(hits[b"own-skills"]))
for abs_i in hits[b"own-skills"][:6]:
    with open(P, "rb") as f:
        f.seek(max(0, abs_i - 250))
        ctx = f.read(500)
    txt = re.sub(rb"[^\x20-\x7e]", b".", ctx).decode("ascii", "ignore")
    print(f"\n--- @{abs_i} ---\n{txt}")
