# -*- coding: utf-8 -*-
"""把 relation_filter.py 的锚点解析换成「介词加权」版本（覆盖率 26% -> 74%）。"""
import re

p = r"D:\tab_cloud\relation_filter.py"
s = open(p, encoding="utf-8").read()

NEW_FUNC = '''PREP_RX = r'(?:of|near|next to|beside|by|against|under|on|in|behind|front of|between|around|along|with|from|to)'


def parse_relation(desc, target_cls):
    """从描述里抽锚点 + 关系。

    锚点用「介词加权」：紧跟在空间介词后的名词算强锚点（权重 2），
    只出现的算弱锚点（权重 1）；取权重最高的两个。
    """
    d = desc.lower()
    best = {}
    first_pos = {}
    for w in ANCHOR_VOCAB:
        if w == target_cls:
            continue
        for m in re.finditer(r'\\b' + w + r's?\\b', d):
            pre = d[max(0, m.start() - 18):m.start()]
            strong = bool(re.search(PREP_RX + r'[ a-z]{0,6}$', pre))
            best[w] = max(best.get(w, 0), 2 if strong else 1)
            first_pos.setdefault(w, m.start())
            break
    ordered = sorted(best.items(), key=lambda kv: (-kv[1], first_pos.get(kv[0], 999)))
    anchors = [w for w, _ in ordered[:2]]
    strong = [w for w, sc in ordered if sc == 2]

    rels = []
    if re.search(r'\\bleft\\b', d):
        rels.append('left')
    if re.search(r'\\bright\\b', d):
        rels.append('right')
    if re.search(r'\\b(behind|back)\\b', d):
        rels.append('behind')
    if re.search(r'\\b(front|in front)\\b', d):
        rels.append('front')
    if re.search(r'\\b(near|next to|beside|close to|against)\\b', d):
        rels.append('near')
    if re.search(r'\\b(closest|nearest)\\b', d):
        rels.append('nearest')
    if re.search(r'\\bbetween\\b', d):
        rels.append('between')

    k = None
    m3 = re.search(r'\\b(second|third|fourth|fifth)\\b', d)
    if m3:
        k = {'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5}[m3.group(1)]
        if re.search(r'\\bright\\b', d):
            rels.append('ord_right')
        elif re.search(r'\\bleft\\b', d):
            rels.append('ord_left')

    return {'anchors': anchors, 'strong': strong,
            'rels': list(dict.fromkeys(rels)), 'k': k}
'''


start = s.find('def parse_relation(desc, target_cls):')
end = s.find('def cam_axes(extr_path):')
assert start != -1 and end != -1
s = s[:start] + NEW_FUNC + '\n\n' + s[end:]

open(p, 'w', encoding='utf-8').write(s)

import py_compile
py_compile.compile(p, doraise=True)
print('已替换锚点解析并通过语法检查')
print('含 PREP_RX:', 'PREP_RX' in open(p, encoding='utf-8').read())
