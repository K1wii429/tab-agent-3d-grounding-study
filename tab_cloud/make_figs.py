# -*- coding: utf-8 -*-
"""生成复现成果图表（5 张）到 D:/tab_cloud/复现成果-图表/"""
import json, os, statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体
for f in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\tab_cloud\复现成果-图表"
os.makedirs(OUT, exist_ok=True)

rows = [json.loads(l) for l in open(r"D:\tab_cloud\results_full250\results.jsonl", encoding="utf-8") if l.strip()]
anno = {a["idx"]: a for a in json.load(open(r"D:\tab_cloud\anno_250_with_gt.json", encoding="utf-8"))}
for r in rows:
    r["paper"] = anno[r["idx"]]["paper_iou"]

ours = np.array([r["iou"] for r in rows], dtype=float)
paper = np.array([r["paper"] for r in rows], dtype=float)
is_u = np.array([anno[r["idx"]]["type"] == "unique" for r in rows])
secs = np.array([r["seconds"] for r in rows], dtype=float)

C_OURS, C_PAPER = "#2F6FA8", "#B9C4CF"

def acc(x, t):
    return float((x >= t).mean() * 100)

def m(x):
    return float(x.mean())

# ---------- 图1：总体 + 分类型 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
labels = ["平均 IoU", "acc@0.25", "acc@0.5"]
ov = [m(ours), acc(ours, .25), acc(ours, .5)]
pv = [m(paper), acc(paper, .25), acc(paper, .5)]
x = np.arange(3); w = 0.36
b1 = ax.bar(x - w/2, ov, w, label="本次复现（35B MoE via API）", color=C_OURS)
b2 = ax.bar(x + w/2, pv, w, label="论文官方", color=C_PAPER)
for bars in (b1, b2):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x()+b.get_width()/2, h+1.2, f"{h:.3f}" if h < 1.5 else f"{h:.1f}%",
                ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 82)
ax.set_ylabel("数值（IoU 为 0–1，其余为 %）")
ax.set_title("总体成绩：250 条", fontsize=12)
ax.legend(fontsize=8, loc="upper right", frameon=False)
ax.grid(axis="y", alpha=.25, ls="--")
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = axes[1]
groups = [("unique（92 条）", is_u), ("multiple（158 条）", ~is_u)]
x = np.arange(2); w = 0.2
vals_o = [m(ours[g[1]]) for g in groups]
vals_p = [m(paper[g[1]]) for g in groups]
a25_o = [acc(ours[g[1]], .25) for g in groups]
a25_p = [acc(paper[g[1]], .25) for g in groups]
ax.bar(x - 1.5*w, vals_o, w, color=C_OURS, label="本次 IoU")
ax.bar(x - 0.5*w, vals_p, w, color=C_PAPER, label="论文 IoU")
ax.bar(x + 0.5*w, a25_o, w, color=C_OURS, alpha=.55, hatch="//", label="本次 acc@0.25")
ax.bar(x + 1.5*w, a25_p, w, color=C_PAPER, alpha=.55, hatch="//", label="论文 acc@0.25")
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups])
ax.set_ylim(0, 95); ax.set_title("按描述类型拆分", fontsize=12)
ax.legend(fontsize=7.5, ncol=2, frameon=False, loc="upper center")
ax.grid(axis="y", alpha=.25, ls="--")
for s in ("top", "right"): ax.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "01_总体与分类型成绩.png"), dpi=170)
plt.close()

# ---------- 图2：IoU 分布 ----------
fig, ax = plt.subplots(figsize=(9.2, 4.2))
bins = np.arange(0, 1.05, 0.05)
ax.hist(paper, bins=bins, color=C_PAPER, edgecolor="white", label="论文官方", alpha=.95)
ax.hist(ours, bins=bins, color=C_OURS, edgecolor="white", label="本次复现", alpha=.72)
ax.axvline(.25, color="#D9534F", ls="--", lw=1.2)
ax.axvline(.5, color="#D9534F", ls="--", lw=1.2)
ax.text(.25, ax.get_ylim()[1]*.96, " acc@0.25 阈值", color="#D9534F", fontsize=8, va="top")
ax.text(.5, ax.get_ylim()[1]*.96, " acc@0.5 阈值", color="#D9534F", fontsize=8, va="top")
ax.set_xlabel("单条 IoU（0 = 完全没框对，1 = 完全重合）")
ax.set_ylabel("条数")
ax.set_title("250 条逐条 IoU 分布：本次 vs 论文", fontsize=12)
ax.legend(frameon=False); ax.grid(axis="y", alpha=.25, ls="--")
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "02_IoU分布对比.png"), dpi=170); plt.close()

# ---------- 图3：逐条胜负 ----------
better = int((ours > paper + 1e-9).sum()); tie = int((np.abs(ours-paper) <= 1e-9).sum()); worse = int((ours < paper - 1e-9).sum())
fig, ax = plt.subplots(figsize=(9.2, 3.2))
cats = [("全部 250 条", better, tie, worse),
        ("unique 92", int((ours[is_u] > paper[is_u]+1e-9).sum()), int((np.abs(ours[is_u]-paper[is_u])<=1e-9).sum()), int((ours[is_u] < paper[is_u]-1e-9).sum())),
        ("multiple 158", int((ours[~is_u] > paper[~is_u]+1e-9).sum()), int((np.abs(ours[~is_u]-paper[~is_u])<=1e-9).sum()), int((ours[~is_u] < paper[~is_u]-1e-9).sum()))]
y = np.arange(len(cats))[::-1]
colors = ["#4C9F70", "#C9CCD1", "#C0504D"]
for i, (name, b, t, w_) in enumerate(cats):
    left = 0
    for val, c, lab in ((b, colors[0], "本次更好"), (t, colors[1], "持平"), (w_, colors[2], "论文更好")):
        ax.barh(y[i], val, left=left, color=c, edgecolor="white", height=.55,
                label=lab if i == 0 else None)
        if val > 0:
            ax.text(left + val/2, y[i], str(val), ha="center", va="center",
                    fontsize=9, color="white" if c != "#C9CCD1" else "#333")
        left += val
ax.set_yticks(y); ax.set_yticklabels([c[0] for c in cats])
ax.set_xlabel("条数"); ax.set_xlim(0, 250)
ax.set_title("逐条对比：本次与论文谁更准（IoU 逐条相减）", fontsize=12)
ax.legend(ncol=3, fontsize=8.5, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.42))
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "03_逐条胜负.png"), dpi=170, bbox_inches="tight"); plt.close()

# ---------- 图4：IoU 阈值累积曲线 ----------
th = np.arange(0, 1.01, 0.05)
fig, ax = plt.subplots(figsize=(9.2, 4.2))
ax.plot(th, [acc(ours, t) for t in th], "-o", ms=3.5, color=C_OURS, label="本次复现")
ax.plot(th, [acc(paper, t) for t in th], "-s", ms=3.5, color="#8894A0", label="论文官方")
for t in (.25, .5):
    ax.axvline(t, color="#D9534F", ls=":", lw=1)
    ax.annotate(f"acc@{t}：{acc(ours,t):.1f}% vs {acc(paper,t):.1f}%",
                xy=(t, acc(paper, t)), xytext=(t+0.03, acc(paper, t)+11),
                fontsize=8.5, color="#B03A38")
ax.set_xlabel("IoU 阈值"); ax.set_ylabel("达到阈值的比例（%）")
ax.set_title("不同 IoU 阈值下的成功率曲线（越高越好）", fontsize=12)
ax.legend(frameon=False); ax.grid(alpha=.25, ls="--")
ax.set_xlim(0, 1); ax.set_ylim(0, 102)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "04_IoU阈值曲线.png"), dpi=170); plt.close()

# ---------- 图5：耗时分布 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.hist(secs/60, bins=24, color=C_OURS, edgecolor="white")
med = statistics.median(secs)/60
ax.axvline(med, color="#D9534F", ls="--", lw=1.2)
ax.text(med+0.15, ax.get_ylim()[1]*.9, f"中位数 {med:.1f} 分钟", fontsize=8.5, color="#B03A38")
ax.set_xlabel("单条耗时（分钟）"); ax.set_ylabel("条数")
ax.set_title("单条推理耗时分布", fontsize=12)
ax.grid(axis="y", alpha=.25, ls="--")
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = axes[1]
ok = np.array([r["status"] == "ok" for r in rows])
fail = ~ok
lbl = ["推理成功\n有预测框", "失败\n无预测框"]
cnt = [int(ok.sum()), int(fail.sum())]
bars = ax.bar(lbl, cnt, color=["#4C9F70", "#C0504D"], width=.5)
for b, c in zip(bars, cnt):
    ax.text(b.get_x()+b.get_width()/2, c+2, f"{c} 条（{c/250*100:.1f}%）", ha="center", fontsize=9)
ax.set_ylim(0, 270); ax.set_ylabel("条数")
ax.set_title("任务完成情况", fontsize=12)
ax.grid(axis="y", alpha=.25, ls="--")
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "05_耗时与完成率.png"), dpi=170); plt.close()

# ---------- 数字汇总 ----------
summary = {
    "n": len(rows),
    "ours_iou": round(m(ours), 4), "paper_iou": round(m(paper), 4),
    "ours_a25": round(acc(ours, .25), 2), "paper_a25": round(acc(paper, .25), 2),
    "ours_a50": round(acc(ours, .5), 2), "paper_a50": round(acc(paper, .5), 2),
    "unique_n": int(is_u.sum()),
    "unique_ours_iou": round(m(ours[is_u]), 4), "unique_paper_iou": round(m(paper[is_u]), 4),
    "unique_ours_a50": round(acc(ours[is_u], .5), 2), "unique_paper_a50": round(acc(paper[is_u], .5), 2),
    "multi_n": int((~is_u).sum()),
    "multi_ours_iou": round(m(ours[~is_u]), 4), "multi_paper_iou": round(m(paper[~is_u]), 4),
    "multi_ours_a50": round(acc(ours[~is_u], .5), 2), "multi_paper_a50": round(acc(paper[~is_u], .5), 2),
    "better": better, "tie": tie, "worse": worse,
    "ok": int(ok.sum()), "fail": int(fail.sum()),
    "sec_mean": round(float(secs.mean()), 1), "sec_median": round(float(np.median(secs)), 1),
    "sec_max": round(float(secs.max()), 1), "sec_min": round(float(secs.min()), 1),
    "zero_iou_ours": int((ours < 1e-9).sum()), "zero_iou_paper": int((paper < 1e-9).sum()),
    "both_zero": int(((ours < 1e-9) & (paper < 1e-9)).sum()),
    "gt05_ours": int((ours >= .5).sum()), "gt05_paper": int((paper >= .5).sum()),
}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("图表输出 ->", OUT)
