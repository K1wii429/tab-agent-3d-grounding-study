# -*- coding: utf-8 -*-
"""门禁实验深入分析：把每次消歧决策与最终 IoU 关联起来。"""
import json
import os
import re
import glob

BASE = r"D:\tab_cloud\gate_results\extracted"
OFF = os.path.join(BASE, "autodl-tmp", "gate_off")
ON = os.path.join(BASE, "autodl-tmp", "gate_on")
LOG = os.path.join(BASE, "gate", "gate.log")
BASE250 = r"D:\tab_cloud\results_full250"

IDX = [9, 17, 31, 70, 80, 88, 93, 116, 121, 122, 127, 130, 149, 165, 187, 224, 235, 242, 247,
       10, 25, 34, 48, 72, 99, 105, 120, 132, 158, 186]
ORD = set([9, 17, 31, 70, 80, 88, 93, 116, 121, 122, 127, 130, 149, 165, 187, 224, 235, 242, 247])


def load(d):
    out = {}
    for p in glob.glob(os.path.join(d, "res_q*.json")):
        try:
            r = json.load(open(p, encoding="utf-8"))
            out[r["idx"]] = r
        except Exception:
            pass
    return out


off, on, base = load(OFF), load(ON), load(BASE250)

# ---- 从日志里按 query 切分，抽取 disambig 决策 ----
txt = open(LOG, encoding="utf-8", errors="ignore").read()
chunks = re.split(r"\[query (\d+)/250\]", txt)
# chunks: [前导, idx1, body1, idx2, body2, ...]
per_query = {}
for i in range(1, len(chunks) - 1, 2):
    idx = int(chunks[i]) - 1          # query N -> 0-based idx
    body = chunks[i + 1]
    # 同一 query 可能跑过两臂，取最后一次出现的（on 臂在后）
    dec = []
    for m in re.finditer(r"\[disambig\] selected ID: (\d+)", body):
        dec.append(int(m.group(1)))
    reasons = re.findall(r"\[disambig\][^\n]*VLM agreed=(True|False)[^\n]*", body)
    falls = len(re.findall(r"\[disambig\] 未给出结论", body))
    per_query[idx] = {"ids": dec, "vlm_agree": reasons, "fallback": falls, "raw": body}

print("=" * 100)
print("逐条：消歧决策 vs 结果")
print("=" * 100)
print(f"{'idx':>4} {'组':<4} {'base':>6} {'off':>6} {'on':>6} {'消歧次数':>8} {'选中id':<16} {'VLM一致?':<14} {'回退':>4}")
rows = []
for i in IDX:
    b = base.get(i, {}).get("iou")
    o = off.get(i, {}).get("iou")
    n = on.get(i, {}).get("iou")
    q = per_query.get(i, {"ids": [], "vlm_agree": [], "fallback": 0})
    grp = "序数" if i in ORD else "其他"
    fmt = lambda x: "-" if x is None else f"{x:6.3f}"
    print(f"{i:>4} {grp:<4} {fmt(b)} {fmt(o)} {fmt(n)} {len(q['ids']):>8} "
          f"{str(q['ids'])[:16]:<16} {str(q['vlm_agree'])[:14]:<14} {q['fallback']:>4}")
    rows.append(dict(idx=i, grp=grp, base=b, off=o, on=n, ids=q["ids"],
                     agree=q["vlm_agree"], fb=q["fallback"]))

# ---- 决策层面统计 ----
print()
print("=" * 100)
print("决策层面统计")
print("=" * 100)
tot_dec = sum(len(r["ids"]) for r in rows)
geo_override = sum(1 for r in rows for a in r["agree"] if a == "False")
print(f"总决策次数 {tot_dec}；其中「几何与 VLM 意见不同」{geo_override} 次")

# 只看有序数需求、且几何生效的条目
ord_rows = [r for r in rows if r["grp"] == "序数" and r["ids"]]
print(f"\n序数组中有消歧决策的 {len(ord_rows)} 条：")
impr = [r for r in ord_rows if r["on"] and r["off"] is not None and r["on"] > r["off"] + 1e-9]
worse = [r for r in ord_rows if r["on"] is not None and r["off"] is not None and r["on"] < r["off"] - 1e-9]
print(f"  变好 {len(impr)} 条: {[(r['idx'], round(r['off'],3), round(r['on'],3)) for r in impr]}")
print(f"  变差 {len(worse)} 条: {[(r['idx'], round(r['off'],3), round(r['on'],3)) for r in worse]}")

# 稳定性：base 与 off 都失败、on 成功 -> 可信的救回
solid = [r for r in rows if r["grp"] == "序数" and (r["base"] or 0) < 1e-9 and (r["off"] or 0) < 1e-9 and (r["on"] or 0) > 1e-9]
print(f"\n『基线+OFF 两次都失败，ON 成功』的条目（最可信的救回）{len(solid)} 条：")
for r in solid:
    print(f"  idx={r['idx']:>3}  on IoU={r['on']:.3f}  选中id={r['ids']}  VLM一致={r['agree']}")

# 反向：两次都成功、ON 失败
solid_bad = [r for r in rows if (r["base"] or 0) > 1e-9 and (r["off"] or 0) > 1e-9 and (r["on"] or 0) < 1e-9]
print(f"\n『基线+OFF 都成功，ON 失败』{len(solid_bad)} 条：{[r['idx'] for r in solid_bad]}")

# 翻转率：base vs off（同代码两次跑）
flip = [r for r in rows if r["base"] is not None and r["off"] is not None
        and abs(r["base"] - r["off"]) > 0.3]
print(f"\n同代码两次跑（base vs off）IoU 差 >0.3 的：{len(flip)}/{len(rows)} 条 -> "
      f"{[(r['idx'], round(r['base'],2), round(r['off'],2)) for r in flip]}")

# 非序数组
other = [r for r in rows if r["grp"] == "其他"]
print(f"\n非序数 11 条：off acc@0.5 = {sum(1 for r in other if (r['off'] or 0)>=.5)}，"
      f"on acc@0.5 = {sum(1 for r in other if (r['on'] or 0)>=.5)}")
for r in other:
    if abs((r["off"] or 0) - (r["on"] or 0)) > 1e-9:
        print(f"  idx={r['idx']:>3} off={r['off']:.3f} on={r['on']:.3f} 选中id={r['ids']} VLM一致={r['agree']}")

# 耗时
sec_off = [r["off_sec"] if False else off[i]["seconds"] for i in IDX if i in off]
sec_on = [on[i]["seconds"] for i in IDX if i in on]
if sec_off and sec_on:
    print(f"\n耗时：off 平均 {sum(sec_off)/len(sec_off):.0f}s，on 平均 {sum(sec_on)/len(sec_on):.0f}s "
          f"(+{(sum(sec_on)/len(sec_on))/(sum(sec_off)/len(sec_off))*100-100:.0f}%)")
