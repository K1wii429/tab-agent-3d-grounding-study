# -*- coding: utf-8 -*-
"""门禁实验配对对比：off 臂 vs on 臂，并给出 McNemar 精确检验。

用法: python compare_gate.py <off_dir> <on_dir> <idx_csv> [baseline_dir]
输出: 控制台表格 + /root/gate/compare_result.md
"""
import json
import os
import sys
from math import comb

ORD_IDX = {9, 17, 31, 70, 80, 88, 93, 116, 121, 122, 127, 130, 149, 165, 187, 224, 235, 242, 247}


def load(d):
    out = {}
    if not d or not os.path.isdir(d):
        return out
    for name in os.listdir(d):
        if not (name.startswith('res_q') and name.endswith('.json')):
            continue
        try:
            r = json.load(open(os.path.join(d, name), encoding='utf-8'))
            out[r['idx']] = r
        except Exception:
            pass
    return out


def mcnemar_exact(b, c):
    """双尾精确 McNemar：b = off失败→on成功, c = off成功→on失败"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def main():
    off_dir = sys.argv[1] if len(sys.argv) > 1 else '/root/autodl-tmp/gate_off'
    on_dir = sys.argv[2] if len(sys.argv) > 2 else '/root/autodl-tmp/gate_on'
    idx_csv = sys.argv[3] if len(sys.argv) > 3 else ''
    base_dir = sys.argv[4] if len(sys.argv) > 4 else ''

    idxs = [int(x) for x in idx_csv.replace(' ', '').split(',') if x.strip()] if idx_csv else []
    off, on, base = load(off_dir), load(on_dir), load(base_dir)

    rows = []
    for i in idxs:
        o = off.get(i, {})
        n = on.get(i, {})
        b = base.get(i, {})
        rows.append({
            'idx': i,
            'ordinal': i in ORD_IDX,
            'off': float(o.get('iou', 0.0)) if o else None,
            'on': float(n.get('iou', 0.0)) if n else None,
            'base': float(b.get('iou', 0.0)) if b else None,
            'off_st': o.get('status'), 'on_st': n.get('status'),
            'off_sec': o.get('seconds'), 'on_sec': n.get('seconds'),
        })

    valid = [r for r in rows if r['off'] is not None and r['on'] is not None]
    missing = [r['idx'] for r in rows if r['off'] is None or r['on'] is None]

    lines = []
    def p(s=''):
        print(s)
        lines.append(s)

    p('# 门禁实验对比（30 条 × 两臂）')
    p()
    p(f'有效配对 **{len(valid)}** 条' + (f'；缺失 {missing}' if missing else '；无缺失'))
    p()
    p('| idx | 类别 | off IoU | on IoU | Δ | 备注 |')
    p('|---|---|---|---|---|---|')
    for r in rows:
        if r['off'] is None or r['on'] is None:
            p(f"| {r['idx']} | {'序数' if r['ordinal'] else '其他'} | "
              f"{'-' if r['off'] is None else f'{r.off:.3f}'} | "
              f"{'-' if r['on'] is None else f'{r.on:.3f}'} | - | 缺失 |")
            continue
        d = r['on'] - r['off']
        flag = '↑' if d > 1e-9 else ('↓' if d < -1e-9 else '=')
        note = ''
        if r['off'] < 1e-9 <= r['on']:
            note = '**救回**'
        elif r['on'] < 1e-9 <= r['off']:
            note = '**弄坏**'
        p(f"| {r['idx']} | {'序数' if r['ordinal'] else '其他'} | {r['off']:.3f} | {r['on']:.3f} | {d:+.3f} {flag} | {note} |")

    def agg(rs, key):
        xs = [r[key] for r in rs if r[key] is not None]
        if not xs:
            return (0, 0, 0, 0)
        return (sum(xs) / len(xs),
                100 * sum(1 for x in xs if x >= .25) / len(xs),
                100 * sum(1 for x in xs if x >= .5) / len(xs),
                100 * sum(1 for x in xs if x < 1e-9) / len(xs))

    p()
    p('## 汇总')
    p()
    p('| 口径 | 臂 | 平均 IoU | acc@0.25 | acc@0.5 | 零分率 |')
    p('|---|---|---|---|---|---|')
    n_ord = sum(1 for r in valid if r['ordinal'])
    n_oth = len(valid) - n_ord
    for label, key in ((f'全部 {len(valid)}', None), (f'序数 {n_ord}', True), (f'其他 {n_oth}', False)):
        rs = valid if key is None else [r for r in valid if r['ordinal'] == key]
        if not rs:
            continue
        for arm in ('off', 'on'):
            m, a25, a50, z = agg(rs, arm)
            p(f'| {label} | {arm} | {m:.3f} | {a25:.1f}% | {a50:.1f}% | {z:.1f}% |')

    # McNemar（acc@0.5）
    b = sum(1 for r in valid if r['off'] < .5 <= r['on'])
    c = sum(1 for r in valid if r['on'] < .5 <= r['off'])
    pval = mcnemar_exact(b, c)
    p()
    p('## McNemar（acc@0.5，配对）')
    p()
    p(f'- off 不达标 → on 达标：**{b}** 条')
    p(f'- on 不达标 → off 达标：**{c}** 条')
    p(f'- 精确双尾 p 值：**{pval:.4f}**')
    p(f'- 结论：{"显著（p<0.05）" if pval < 0.05 else "不显著（样本量小，只能定性）"}')

    # 与历史基线对照
    if any(r['base'] is not None for r in rows):
        rb = [r for r in rows if r['base'] is not None]
        mb = sum(r['base'] for r in rb) / len(rb)
        p()
        p(f'参考：这批样本历史基线（模块未加入时跑的全量）平均 IoU = {mb:.3f}，'
          f'acc@0.5 = {100*sum(1 for r in rb if r["base"] >= .5)/len(rb):.1f}%')

    # 耗时
    secs_on = [r['on_sec'] for r in valid if r['on_sec']]
    secs_off = [r['off_sec'] for r in valid if r['off_sec']]
    if secs_on and secs_off:
        p()
        p(f'耗时：off 中位 {sorted(secs_off)[len(secs_off)//2]:.0f}s，'
          f'on 中位 {sorted(secs_on)[len(secs_on)//2]:.0f}s')

    out_md = os.environ.get('GATE_OUT', '/root/gate/compare_result.md')
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\n已写出 {out_md}')


if __name__ == '__main__':
    main()
