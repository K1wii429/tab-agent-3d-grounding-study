# -*- coding: utf-8 -*-
"""把 run_diag.sh 的样本改成全部 54 条 multiple 零分样本。"""
import re

p = r"D:\tab_cloud\run_diag.sh"
s = open(p, encoding="utf-8").read()

IDX = ("9,10,11,17,25,31,34,48,54,55,57,63,72,76,79,80,82,93,99,105,106,107,120,121,122,125,127,"
       "130,132,133,144,153,154,158,160,165,167,173,177,180,186,187,195,199,211,213,217,220,224,"
       "232,234,237,240,242")
REST = IDX.split(',', 1)[1]
N = len(IDX.split(','))

# 替换剩余样本列表
s = re.sub(r'REST="[^"]*"', f'REST="{REST}"', s)
# 替换标题里的条数
s = s.replace('# 归因诊断 v2：14 条 multiple 零分样本',
              f'# 归因诊断 v3：全部 {N} 条 multiple 零分样本（一次跑完）')
s = s.replace('echo "✅ 坐标系自检通过，继续跑剩余 13 条"',
              f'echo "✅ 坐标系自检通过，继续跑剩余 {N-1} 条"')
s = s.replace('echo "================ 剩余 13 条 ================"',
              f'echo "================ 剩余 {N-1} 条 ================"')
s = s.replace('fail "坐标系未对齐（scene_iou 全为 0），已中止，避免浪费后续 13 条"',
              'fail "坐标系未对齐（scene_iou 全为 0），已中止"')
open(p, "w", encoding="utf-8").write(s)

print(f"样本数 {N}，自检 1 条 + 剩余 {N-1} 条")
assert f'REST="{REST}"' in open(p, encoding="utf-8").read()
print("已更新 run_diag.sh")
