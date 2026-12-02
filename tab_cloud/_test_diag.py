# -*- coding: utf-8 -*-
"""离线验证 patch_diag.py + diag_candidates 的纯函数。"""
import os
import shutil
import subprocess
import sys

BASE = r"D:\tab_cloud\_diag_test"
TAB = os.path.join(BASE, "tab-agent")
CLOUD = os.path.join(BASE, "tab_cloud")
REPO = r"C:\Users\K1wii\Work\TAB-Agent"

shutil.rmtree(BASE, ignore_errors=True)
os.makedirs(os.path.join(TAB, "agent", "tools"))
os.makedirs(CLOUD)

# 造"未打诊断补丁"的副本（从已含消歧钩子的本地文件出发，去掉 diag 块即可）
for rel, src_dir in (("agent/tools/grounding.py", REPO),):
    shutil.copy2(os.path.join(src_dir, rel), os.path.join(TAB, rel))
shutil.copy2(os.path.join(REPO, "agent/tools/diag_candidates.py"),
             os.path.join(TAB, "agent/tools/diag_candidates.py"))
shutil.copy2(r"D:\tab_cloud\run_benchmark.py", os.path.join(CLOUD, "run_benchmark.py"))

# 去掉可能已有的 diag 块，模拟干净状态
import re
g = os.path.join(TAB, "agent/tools/grounding.py")
s = open(g, encoding="utf-8").read()
s = re.sub(r"\n *\# --- 归因诊断.*?\n(?= *if os\.environ\.get\(\"TAB_DISAMBIG\")", "\n", s, flags=re.S)
open(g, "w", encoding="utf-8").write(s)
print("grounding 含 TAB_DIAG:", "TAB_DIAG" in open(g, encoding="utf-8").read())

r = os.path.join(CLOUD, "run_benchmark.py")
s2 = open(r, encoding="utf-8").read()
s2 = re.sub(r"\n *if os\.environ\.get\(\"TAB_DIAG\".*?(?=\n\n)", "", s2, flags=re.S)
open(r, "w", encoding="utf-8").write(s2)
print("run_benchmark 含 TAB_DIAG_IDX:", "TAB_DIAG_IDX" in open(r, encoding="utf-8").read())

env = dict(os.environ, TAB_DIR=TAB, CLOUD_DIR=CLOUD, PYTHONIOENCODING="utf-8")
for i in (1, 2):
    p = subprocess.run([sys.executable, r"D:\tab_cloud\patch_diag.py"], env=env,
                       capture_output=True, text=True, encoding="utf-8")
    print(f"--- 第{i}次 rc={p.returncode} ---")
    print(p.stdout.strip())
    if p.returncode != 0:
        print(p.stderr[-1500:])
        raise SystemExit(1)

g = open(g, encoding="utf-8").read()
assert g.count("TAB_DIAG") >= 2
print("\ngrounding 里 TAB_DIAG 出现次数:", g.count("TAB_DIAG"))

# ---- _iou_3d 单元测试 ----
sys.path.insert(0, TAB)
from agent.tools.diag_candidates import _iou_3d  # noqa: E402

fails = []


def ck(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else f" -> {extra}"))
    if not cond:
        fails.append(name)


print("\n_iou_3d 测试：")
ck("完全相同 -> 1.0", abs(_iou_3d([0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]) - 1.0) < 1e-9)
ck("不相交 -> 0", _iou_3d([0, 0, 0, 1, 1, 1], [5, 5, 5, 1, 1, 1]) == 0.0)
# 同心、每维 2 倍 -> 1/8
ck("同心2倍 -> 1/8", abs(_iou_3d([0, 0, 0, 1, 1, 1], [0, 0, 0, 2, 2, 2]) - 1 / 8) < 1e-9)
# 沿 x 平移 0.5（边长 1）-> 相交 0.5，union 1.5 -> 1/3
ck("平移半个边长 -> 1/3", abs(_iou_3d([0, 0, 0, 1, 1, 1], [0.5, 0, 0, 1, 1, 1]) - 1 / 3) < 1e-6)
ck("空输入不崩", _iou_3d([], [1, 2, 3, 4, 5, 6]) == 0.0)

print("\n===== 结果 =====")
print("全部通过" if not fails else f"失败 {fails}")
shutil.rmtree(BASE, ignore_errors=True)
