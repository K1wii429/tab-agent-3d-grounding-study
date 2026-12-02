# -*- coding: utf-8 -*-
"""给云端打「归因诊断」补丁（幂等、自动备份、语法校验）。

两处最小改动：
  1) agent/tools/grounding.py      —— 在 argmax_image_and_seg_id 里转储每帧候选与 GT 的 IoU
  2) tab_cloud/run_benchmark.py    —— 每条查询前把 idx 和 GT 框写进环境变量
"""
import os
import re
import shutil
import sys

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
CLOUD = os.environ.get('CLOUD_DIR', '/root/autodl-tmp/tab_cloud')
G = os.path.join(TAB, 'agent/tools/grounding.py')
R = os.path.join(CLOUD, 'run_benchmark.py')

changed = []


def backup(p):
    b = p + '.bak.diag'
    if not os.path.exists(b):
        shutil.copy2(p, b)


# ---------------------------------------------------------------- 1) grounding 钩子
src = open(G, encoding='utf-8').read()
if 'TAB_DIAG' in src:
    print('[skip] grounding.py 已有诊断钩子')
else:
    anchor = "            identify the target object\n            \"\"\""
    if anchor not in src:
        # 退而求其次：定位 vlm_identify_id 调用前的打印行
        m = re.search(r'(\n[ \t]*print\(f?"\\nThe VLM is trying to identify the target object\.\.\."\)\n)', src)
        if not m:
            print('[FAIL] grounding.py 找不到插入锚点')
            sys.exit(1)
        pos = m.end()
    else:
        pos = src.find(anchor) + len(anchor) + 1

    hook = '''
            # --- 归因诊断（TAB_DIAG=1 时转储本帧每个候选与 GT 的 IoU）---
            if os.environ.get("TAB_DIAG", "0") == "1":
                try:
                    from agent.tools.diag_candidates import dump_frame_candidates as _dump_diag
                    _dump_diag(
                        reference_image_file,
                        results,
                        self.context.scannet_info_path,
                        os.environ.get("TAB_DIAG_OUT", "/root/diag/candidates.jsonl"),
                        os.environ.get("TAB_DIAG_IDX", "-1"),
                    )
                except Exception as _de:
                    print(f"[diag] 本帧跳过（{_de}）")
'''
    backup(G)
    src = src[:pos] + hook + src[pos:]
    open(G, 'w', encoding='utf-8').write(src)
    changed.append('grounding.py 诊断钩子')

# ---------------------------------------------------------------- 2) run_benchmark 环境变量
src = open(R, encoding='utf-8').read()
if 'TAB_DIAG_IDX' in src:
    print('[skip] run_benchmark.py 已有诊断环境变量')
else:
    anchor = "            item = getitem(q, args.scannet_info_path)"
    if anchor not in src:
        print('[FAIL] run_benchmark.py 找不到 getitem 锚点')
        sys.exit(1)
    add = anchor + '''
            if os.environ.get("TAB_DIAG", "0") == "1":
                try:
                    os.environ["TAB_DIAG_IDX"] = str(idx)
                    os.environ["TAB_DIAG_GT"] = json.dumps(
                        item['bbox'][0].cpu().numpy().tolist())
                except Exception as _de:
                    print(f"[diag] 设置环境变量失败: {_de}")'''
    backup(R)
    src = src.replace(anchor, add, 1)
    open(R, 'w', encoding='utf-8').write(src)
    changed.append('run_benchmark.py 诊断环境变量')

print('已改动:', changed if changed else '无（均已存在）')

import py_compile
for f in (G, R, os.path.join(TAB, 'agent/tools/diag_candidates.py')):
    py_compile.compile(f, doraise=True)
print('语法检查通过')

s1 = open(G, encoding='utf-8').read()
s2 = open(R, encoding='utf-8').read()
assert 'TAB_DIAG' in s1 and 'TAB_DIAG_IDX' in s2
print('自检通过：诊断钩子 + 环境变量均已就位')
