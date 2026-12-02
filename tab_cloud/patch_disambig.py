# -*- coding: utf-8 -*-
"""在云端给 TAB-Agent 打「消歧增强」补丁（幂等）。

只做两处最小改动，不覆盖整文件：
  1) agent/tools/grounding.py   —— 在 argmax_image_and_seg_id 里接入消歧模块（TAB_DISAMBIG=1 生效）
  2) tab_cloud/run_benchmark.py —— 新增 --only_idx 参数，支持只跑指定下标

每次改动都会先备份为 *.bak.disambig，改完做 py_compile 校验。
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


def backup(path):
    bak = path + '.bak.disambig'
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    return bak


# ---------------------------------------------------------------- 1. grounding 钩子
src = open(G, encoding='utf-8').read()

if 'TAB_DISAMBIG' in src:
    print('[skip] grounding.py 已接入消歧模块')
else:
    anchor = ("            target_id = vlm_identify_id(reference_image_with_mask_box_id_file, "
              "self.context.client, query, parsed_query)")
    if anchor not in src:
        print('[FAIL] grounding.py 找不到接入锚点，请人工确认')
        sys.exit(1)
    hook = '''            target_id = -1
            # --- 消歧增强（序数几何排序 + 约束清单校验）：TAB_DISAMBIG=1 时生效，异常自动回退 ---
            if os.environ.get("TAB_DISAMBIG", "0") == "1":
                try:
                    from agent.tools.disambiguation import identify_target_id as _identify_disambig
                    _stem = os.path.splitext(os.path.basename(reference_image_file))[0]
                    _log = os.path.join(self.context.cache_dir, f"disambig_{_stem}.json")
                    _id = _identify_disambig(
                        self.context.client,
                        reference_image_with_mask_box_id_file,
                        results,
                        query,
                        parsed_query,
                        n_votes=int(os.environ.get("TAB_DISAMBIG_VOTES", "1")),
                        log_path=_log,
                    )
                    if _id is not None and int(_id) >= 0:
                        target_id = int(_id)
                        print(f"[disambig] selected ID: {target_id}  (report: {_log})")
                    else:
                        print("[disambig] 未给出结论，回退默认逻辑")
                except Exception as _e:
                    print(f"[disambig] 本帧跳过（{_e}），回退默认逻辑")
                    target_id = -1
            if target_id == -1:
                target_id = vlm_identify_id(reference_image_with_mask_box_id_file, self.context.client, query, parsed_query)'''
    backup(G)
    src = src.replace(anchor, hook, 1)
    if 'import os' not in src.split('\n\n')[0] and not re.search(r'^import os$', src, re.M):
        src = 'import os\n' + src
    open(G, 'w', encoding='utf-8').write(src)
    changed.append('grounding.py 钩子')

# ---------------------------------------------------------------- 2. run_benchmark 参数
src = open(R, encoding='utf-8').read()

if '--only_idx' in src:
    print('[skip] run_benchmark.py 已有 --only_idx')
else:
    a_anchor = re.search(r"^(\s*)ap\.add_argument\('--start'.*\)\s*$", src, re.M)
    if not a_anchor:
        print('[FAIL] run_benchmark.py 找不到 --start 参数行')
        sys.exit(1)
    indent = a_anchor.group(1)
    add_arg = (a_anchor.group(0) + "\n" +
               f"{indent}ap.add_argument('--only_idx', type=str, default='', "
               "help='只跑指定下标，逗号分隔，如 \"9,17,31\"')")
    src = src.replace(a_anchor.group(0), add_arg, 1)

    l_anchor = re.search(r"^(\s*)for idx in range\(args\.start, n_total\):\s*$", src, re.M)
    if not l_anchor:
        print('[FAIL] run_benchmark.py 找不到主循环')
        sys.exit(1)
    li = l_anchor.group(1)
    add_loop = (l_anchor.group(0) + "\n" +
                f"{li}    if args.only_idx:\n"
                f"{li}        _only = {{int(x) for x in str(args.only_idx).replace(' ', '').split(',') if x}}\n"
                f"{li}        if idx not in _only:\n"
                f"{li}            continue")
    src = src.replace(l_anchor.group(0), add_loop, 1)

    backup(R)
    open(R, 'w', encoding='utf-8').write(src)
    changed.append('run_benchmark.py --only_idx')

print('已改动:', changed if changed else '无（均已存在）')

import py_compile
for f in (G, R):
    py_compile.compile(f, doraise=True)
print('语法检查通过')

# 自检：确认钩子与参数真的生效
s1 = open(G, encoding='utf-8').read()
s2 = open(R, encoding='utf-8').read()
assert 'TAB_DISAMBIG' in s1, '钩子未生效'
assert '--only_idx' in s2 and '_only' in s2, '参数未生效'
print('自检通过：消歧钩子 + --only_idx 均可用')
