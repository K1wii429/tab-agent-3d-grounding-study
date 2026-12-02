# -*- coding: utf-8 -*-
"""对云端 TAB-Agent 打两个修复补丁（幂等，可重复执行）。

补丁 1（grounding.py）：类别名里的斜杠会破坏掩码缓存文件路径 -> 转义。
补丁 2（run_benchmark.py）：预测框解析改为"优先从末尾找最后一条 Finish[...] 里成组的 6 个数"，
                          避免因中途插入的格式重试消息导致 chat_history[-2] 错位；
                          同时避免把 "Finish[The 3D bounding box ... [0.176, ...]]" 里的 "3" 误当坐标。

用法：python patch_fixes.py
"""
import re
import sys

G = '/root/autodl-tmp/tab-agent/agent/tools/grounding.py'
R = '/root/autodl-tmp/tab_cloud/run_benchmark.py'

added = []

# ---------- 补丁 1 ----------
src = open(G, encoding='utf-8').read()
old1 = "        ck = parsed_query.get('target_class', 'obj') + f\"_t{threshold}\""
new1 = ("        _tc = str(parsed_query.get('target_class', 'obj'))\n"
        "        _tc = _tc.replace('/', '_').replace('\\\\', '_').replace('..', '_')  # 类别名含斜杠会破坏缓存路径\n"
        "        ck = _tc + f\"_t{threshold}\"")
if '_tc = str(' in src:
    print('[skip] grounding.py 补丁已存在')
elif old1 in src:
    src = src.replace(old1, new1)
    open(G, 'w', encoding='utf-8').write(src)
    added.append('grounding.py 类别名转义')
else:
    print('[!!] grounding.py 未匹配到目标代码行，需人工检查')

# ---------- 补丁 2 ----------
src = open(R, encoding='utf-8').read()
if 'def parse_pred_bbox' not in src:
    print('[!!] run_benchmark.py 未找到 parse_pred_bbox')
    sys.exit(1)

new_func = '''def parse_pred_bbox(cache_dir):
    """优先取末尾 Finish[...] 中成组的 6 个数；找不到再退回论文原始逻辑（[-2]）。"""
    # 恰好 6 个逗号分隔数字的一组（允许两侧空白）
    SIX = re.compile(r"\\[\\s*([-+]?\\d*\\.?\\d+(?:\\s*,\\s*[-+]?\\d*\\.?\\d+){5})\\s*\\]")
    try:
        from mm_utils.utils import load_json
        chat_history = load_json(os.path.join(cache_dir, 'chat_history.json'))

        # 1) 优先：最后一条带 Finish[ 的消息
        for msg in reversed(chat_history):
            try:
                txt = msg['content'][0]['text']
            except Exception:
                continue
            if 'Finish[' not in txt:
                continue
            tail = txt.split('Finish[', 1)[1]
            groups = SIX.findall(tail)
            if groups:
                nums = [float(x) for x in groups[0].split(',')]
                return np.array(nums, dtype=float)

        # 2) 退回论文原始逻辑
        final_observation = chat_history[-2]['content'][0]['text']
        pred = np.array(re.findall(r"[-+]?\\d*\\.\\d+|\\d+", final_observation), dtype=float)
        return pred if pred.size == 6 else None
    except Exception:
        return None

'''

m = re.search(r"def parse_pred_bbox\(cache_dir\):.*?\n(?=\ndef main\()", src, re.S)
if not m:
    print('[!!] parse_pred_bbox 代码块未匹配')
else:
    old_block = m.group(0)
    if "成组的 6 个数" in old_block:
        print('[skip] run_benchmark.py 补丁已存在（新版）')
    else:
        src = src.replace(old_block, new_func)
        open(R, 'w', encoding='utf-8').write(src)
        added.append('run_benchmark.py 解析器（成组 6 数）')

print('已应用:', added if added else '无（均已存在）')

# 语法自检
import py_compile
for f in (G, R):
    py_compile.compile(f, doraise=True)
print('语法检查通过')

# ---------- 解析器自测 ----------
import numpy as np
SIX = re.compile(r"\[\s*([-+]?\d*\.?\d+(?:\s*,\s*[-+]?\d*\.?\d+){5})\s*\]")


def _parse(txts):
    for t in reversed(txts):
        if 'Finish[' not in t:
            continue
        tail = t.split('Finish[', 1)[1]
        g = SIX.findall(tail)
        if g:
            return np.array([float(x) for x in g[0].split(',')])
    return None


cases = [
    ("Finish[The 3D bounding box for the gray curtain by the white table is [0.176, -1.529, 0.636, 2.612, 0.399, 1.304].]",
     [0.176, -1.529, 0.636, 2.612, 0.399, 1.304]),
    ("Finish[bbox: [1, 2, 3, 4, 5, 6]]", [1, 2, 3, 4, 5, 6]),
    ("Finish[[-0.5,-1.25,0.75,1.5,2.0,0.25]]", [-0.5, -1.25, 0.75, 1.5, 2.0, 0.25]),
]
ok = True
for txt, want in cases:
    got = _parse([txt])
    good = got is not None and np.allclose(got, want)
    ok &= good
    print(('  [OK] ' if good else '  [FAIL] ') + txt[:60], '->', None if got is None else got.tolist())
print('解析器自测', '通过' if ok else '失败')
sys.exit(0 if ok else 2)
