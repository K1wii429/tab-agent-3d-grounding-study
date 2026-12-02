# -*- coding: utf-8 -*-
"""汇总归因诊断结果：判断每条失败是「选错候选」还是「召回缺失」。

用法: python summarize_diag.py <candidates.jsonl> <out_dir> <idx_csv>
"""
import json
import os
import sys
from collections import defaultdict


def main():
    jsonl = sys.argv[1] if len(sys.argv) > 1 else '/root/diag/candidates.jsonl'
    out_dir = sys.argv[2] if len(sys.argv) > 2 else '/root/autodl-tmp/diag_out'
    idx_csv = sys.argv[3] if len(sys.argv) > 3 else ''

    idxs = [int(x) for x in idx_csv.replace(' ', '').split(',') if x.strip()]

    per = defaultdict(list)
    if os.path.exists(jsonl):
        for line in open(jsonl, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            per[int(r.get('query_idx', -1))].append(r)

    # 最终 IoU（来自 diag_out）
    final = {}
    if os.path.isdir(out_dir):
        for f in os.listdir(out_dir):
            if f.startswith('res_q') and f.endswith('.json'):
                try:
                    d = json.load(open(os.path.join(out_dir, f), encoding='utf-8'))
                    final[d['idx']] = d
                except Exception:
                    pass

    lines = ['# 归因诊断报告（15 条 multiple 零分样本）', '']
    lines.append('| idx | 帧数 | 候选总数 | **最佳候选 IoU** | 最终 IoU | 判定 |')
    lines.append('|---|---|---|---|---|---|')

    cnt = {'selection_good': 0, 'selection_loose': 0, 'recall': 0, 'nodata': 0}
    for i in idxs:
        recs = per.get(i, [])
        if not recs:
            lines.append(f'| {i} | 0 | 0 | - | - | ⚠️ 无诊断数据 |')
            cnt['nodata'] += 1
            continue
        frames = {r.get('frame') for r in recs}
        best = max((r.get('iou_gt', 0.0) for r in recs), default=0.0)
        fi = final.get(i, {}).get('iou')
        if best >= 0.5:
            verdict = '✅ **选择错误**（正确候选存在且框得好）'
            cnt['selection_good'] += 1
        elif best >= 0.25:
            verdict = '🟡 **选择错误**（候选存在但框松）'
            cnt['selection_loose'] += 1
        else:
            verdict = '❌ **召回缺失**（SAM3 没切出目标）'
            cnt['recall'] += 1
        lines.append(f"| {i} | {len(frames)} | {len(recs)} | **{best:.3f}** | "
                     f"{'-' if fi is None else f'{fi:.3f}'} | {verdict} |")

    lines += ['', '## 汇总', '']
    total = sum(cnt.values())
    lines.append(f'- 选择错误（IoU≥0.5）：**{cnt["selection_good"]}** 条')
    lines.append(f'- 选择错误（0.25≤IoU<0.5）：**{cnt["selection_loose"]}** 条')
    lines.append(f'- 召回缺失（IoU<0.25）：**{cnt["recall"]}** 条')
    lines.append(f'- 无数据：{cnt["nodata"]} 条（共 {total} 条）')
    lines.append('')
    sel = cnt['selection_good'] + cnt['selection_loose']
    if total - cnt['nodata'] > 0:
        lines.append(f'**结论**：{sel}/{total - cnt["nodata"]} 条属于「选择错误」，'
                     f'{cnt["recall"]}/{total - cnt["nodata"]} 条属于「召回缺失」。'
                     f'→ 下一条改进路线应主攻 **{"候选选择/验证" if sel >= cnt["recall"] else "SAM3 召回与重建"}**。')

    md = '\n'.join(lines) + '\n'
    print(md)
    os.makedirs('/root/diag', exist_ok=True)
    open('/root/diag/summary.md', 'w', encoding='utf-8').write(md)


if __name__ == '__main__':
    main()
