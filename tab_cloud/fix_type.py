# -*- coding: utf-8 -*-
"""重建 results.jsonl：用论文官方 type 标签覆盖运行期启发式推出的 type，并输出统计。"""
import json
import numpy as np

RES = r"D:\tab_cloud\results_full250\results.jsonl"
PRE = r"D:\tab_cloud\results_full250_pre_fix\results.jsonl.pre"   # 修正前的快照（云端备份拉回来的）
ANNO = r"D:\tab_cloud\anno_250_with_gt.json"
OUT_JSON = r"D:\tab_cloud\复现成果-图表\summary.json"

anno = {a["idx"]: a for a in json.load(open(ANNO, encoding="utf-8"))}

rows = [json.loads(l) for l in open(RES, encoding="utf-8") if l.strip()]
rows.sort(key=lambda r: r["idx"])

fixed_type = 0
for r in rows:
    official = anno[r["idx"]]["type"]
    if r.get("type") != official:
        fixed_type += 1
    r["type"] = official

with open(RES, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"已用官方标签覆盖 type：{fixed_type} 处与原来不同；共 {len(rows)} 条")


def stats(rs, tag):
    o = np.array([r["iou"] for r in rs])
    p = np.array([anno[r["idx"]]["paper_iou"] for r in rs])
    u = np.array([anno[r["idx"]]["type"] == "unique" for r in rs])
    return {
        "tag": tag, "n": len(rs),
        "ok": int(sum(1 for r in rs if r["status"] == "ok")),
        "iou": round(float(o.mean()), 4), "paper_iou": round(float(p.mean()), 4),
        "a25": round(float((o >= .25).mean() * 100), 2), "paper_a25": round(float((p >= .25).mean() * 100), 2),
        "a50": round(float((o >= .5).mean() * 100), 2), "paper_a50": round(float((p >= .5).mean() * 100), 2),
        "better": int((o > p + 1e-9).sum()), "tie": int((np.abs(o - p) <= 1e-9).sum()), "worse": int((o < p - 1e-9).sum()),
        "zero": int((o < 1e-9).sum()), "paper_zero": int((p < 1e-9).sum()),
        "u_n": int(u.sum()), "u_iou": round(float(o[u].mean()), 4), "u_paper_iou": round(float(p[u].mean()), 4),
        "u_a50": round(float((o[u] >= .5).mean() * 100), 2), "u_paper_a50": round(float((p[u] >= .5).mean() * 100), 2),
        "m_n": int((~u).sum()), "m_iou": round(float(o[~u].mean()), 4), "m_paper_iou": round(float(p[~u].mean()), 4),
        "m_a50": round(float((o[~u] >= .5).mean() * 100), 2), "m_paper_a50": round(float((p[~u] >= .5).mean() * 100), 2),
    }


now = stats(rows, "修正后")

before = None
try:
    brows = [json.loads(l) for l in open(PRE, encoding="utf-8") if l.strip()]
    before = stats(brows, "修正前")
except FileNotFoundError:
    print("未找到修正前快照，跳过对比")

out = {"now": now, "before": before, "type_fixed": fixed_type}
json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
