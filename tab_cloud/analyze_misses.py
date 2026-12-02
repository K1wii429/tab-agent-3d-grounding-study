# -*- coding: utf-8 -*-
"""分析 multiple 子集中失败案例的描述特征，找出 VLM 选错物体的模式。"""
import json
import re
import numpy as np

rows = [json.loads(l) for l in open(r"D:\tab_cloud\results_full250\results.jsonl", encoding="utf-8") if l.strip()]
anno = {a["idx"]: a for a in json.load(open(r"D:\tab_cloud\anno_250_with_gt.json", encoding="utf-8"))}

for r in rows:
    r["type"] = anno[r["idx"]]["type"]

mult = [r for r in rows if r["type"] == "multiple"]
miss = [r for r in mult if r["iou"] < 1e-9]
hit = [r for r in mult if r["iou"] > 1e-9]

print(f"multiple 共 {len(mult)}，失败(零分) {len(miss)}（{len(miss)/len(mult)*100:.1f}%），命中 {len(hit)}")

FEATS = {
    "序数词(second/last/third…)": r"\b(first|second|third|fourth|fifth|last|middle)\b",
    "左右方位": r"\b(left|right|leftmost|rightmost)\b",
    "前后方位": r"\b(front|behind|back|forward|backward)\b",
    "between(夹在中间)": r"\bbetween\b",
    "next to / beside / near": r"\b(next to|beside|alongside|near|close to|adjacent)\b",
    "墙上/角落": r"\b(wall|corner)\b",
    "颜色属性": r"\b(black|white|gray|grey|brown|blue|red|green|yellow|dark|light)\b",
    "材质属性": r"\b(wood|wooden|metal|metallic|glass|leather|plastic|fabric|ceramic)\b",
    "尺寸属性": r"\b(small|large|big|tall|short|long|tiny|huge)\b",
    "最高级(最左/最近/最大)": r"\b(closest|farthest|furthest|nearest|biggest|smallest|largest|tallest)\b",
    "否定/排除(not,except)": r"\b(not|except|isn't|aren't)\b",
    "same/another/other(同类对比)": r"\b(same|another|other)\b",
    "包含关系(on/in/under)": r"\b(on|in|under|inside|above|below)\b",
    "多句描述(>=2 句)": None,
}

print("\n=== 描述特征 vs 失败率（multiple 子集，基准失败率 %.1f%%）===" % (len(miss) / len(mult) * 100))
print(f"{'特征':<30}{'含该特征':>10}{'失败率':>9}{'不含':>8}{'失败率':>9}{'提升':>8}")
results = []
for name, pat in FEATS.items():
    if pat is None:
        with_f = [r for r in mult if r["query"].count(".") >= 2]
    else:
        rx = re.compile(pat, re.I)
        with_f = [r for r in mult if rx.search(r["query"])]
    without = [r for r in mult if r not in with_f]
    if len(with_f) < 8:
        continue
    mw = sum(1 for r in with_f if r["iou"] < 1e-9) / len(with_f) * 100
    mo = sum(1 for r in without if r["iou"] < 1e-9) / len(without) * 100 if without else 0
    results.append((name, len(with_f), mw, len(without), mo, mw - mo))
for name, nw, mw, no, mo, lift in sorted(results, key=lambda x: -x[5]):
    print(f"{name:<28}{nw:>10}{mw:>8.1f}%{no:>8}{mo:>8.1f}%{lift:>+7.1f}")

# 词数分析
print("\n=== 描述长度 vs 失败率 ===")
for lo, hi in [(0, 12), (12, 18), (18, 25), (25, 99)]:
    grp = [r for r in mult if lo <= len(r["query"].split()) < hi]
    if not grp:
        continue
    m = sum(1 for r in grp if r["iou"] < 1e-9) / len(grp) * 100
    print(f"  {lo:>2}-{hi:<2} 词: n={len(grp):>3}  失败率 {m:>5.1f}%")

# 失败样例（按特征标注）
print("\n=== 失败样例（前 18 条，标注命中的特征）===")
for r in miss[:18]:
    tags = []
    for name, pat in FEATS.items():
        if pat is None:
            if r["query"].count(".") >= 2:
                tags.append("多句")
        elif re.search(pat, r["query"], re.I):
            tags.append(name.split("(")[0])
    print(f"[{r['idx']:>3}] {r['object_name']:<8} | {'/'.join(tags) if tags else '无结构特征'}")
    print(f"      {r['query'][:150]}")

# 命中样例对照
print("\n=== 命中样例对照（前 10 条）===")
for r in hit[:10]:
    tags = []
    for name, pat in FEATS.items():
        if pat is None:
            if r["query"].count(".") >= 2:
                tags.append("多句")
        elif re.search(pat, r["query"], re.I):
            tags.append(name.split("(")[0])
    print(f"[{r['idx']:>3}] IoU={r['iou']:.2f} | {'/'.join(tags) if tags else '无结构特征'}")
    print(f"      {r['query'][:150]}")
