# -*- coding: utf-8 -*-
"""图6：修正前后对比（修正前 / 修正后 / 论文）"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in [r"C:\Windows\Fonts\msyh.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\tab_cloud\复现成果-图表"
anno = {a["idx"]: a for a in json.load(open(r"D:\tab_cloud\anno_250_with_gt.json", encoding="utf-8"))}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


before = load(r"D:\tab_cloud\results_full250_pre_fix\results.jsonl.pre")
after = load(r"D:\tab_cloud\results_full250\results.jsonl")


def vals(rs):
    o = np.array([r["iou"] for r in rs])
    p = np.array([anno[r["idx"]]["paper_iou"] for r in rs])
    return [o.mean(), (o >= .25).mean() * 100, (o >= .5).mean() * 100], [p.mean(), (p >= .25).mean() * 100, (p >= .5).mean() * 100]


b_ours, b_paper = vals(before)
a_ours, a_paper = vals(after)

labels = ["平均 IoU", "acc@0.25", "acc@0.5"]
x = np.arange(3)
w = 0.26
fig, ax = plt.subplots(figsize=(9.4, 4.2))
r1 = ax.bar(x - w, b_ours, w, label="修正前（12 条失败）", color="#C7CDD4")
r2 = ax.bar(x, a_ours, w, label="修正后（1 条失败）", color="#2F6FA8")
r3 = ax.bar(x + w, a_paper, w, label="论文官方", color="#E3B778")

for bars, color in ((r1, "#4A4A4A"), (r2, "#123E63"), (r3, "#7A5A22")):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2,
                f"{h:.3f}" if h < 1.5 else f"{h:.1f}", ha="center", fontsize=8.5, color=color)

# 标注提升量
for i, (bb, aa) in enumerate(zip(b_ours, a_ours)):
    d = aa - bb
    txt = f"+{d:.3f}" if aa < 1.5 else f"+{d:.1f} pt"
    ax.annotate(txt, xy=(x[i], max(bb, aa) + 5.5), ha="center", fontsize=9,
                color="#C0504D", fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("数值（IoU 0–1，其余为 %）")
ax.set_ylim(0, 82)
ax.set_title("修正两处代码缺陷前后：12 条失败 → 1 条", fontsize=12)
ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center")
ax.grid(axis="y", alpha=.25, ls="--")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "06_修正前后对比.png"), dpi=170)
plt.close()
print("图6 已生成；修正前", [round(v, 4) if v < 1.5 else round(v, 2) for v in b_ours],
      "修正后", [round(v, 4) if v < 1.5 else round(v, 2) for v in a_ours])
