"""
汇总评测结果: acc@0.25 / acc@0.5 / mean IoU（ScanRefer 标准指标），按 unique/multiple 分组
运行: python summarize_results.py --out_dir /root/autodl-tmp/results
"""
import os
import json
import argparse

KIT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='/root/autodl-tmp/results')
    args = ap.parse_args()

    res_list = []
    for name in sorted(os.listdir(args.out_dir)):
        if name.startswith('res_q') and name.endswith('.json'):
            with open(os.path.join(args.out_dir, name), 'r', encoding='utf-8') as f:
                res_list.append(json.load(f))

    if not res_list:
        print("没有找到 res_q*.json，先跑 run_benchmark.py")
        return

    def stats(items):
        n = len(items)
        ok25 = sum(1 for r in items if r['iou'] > 0.25)
        ok50 = sum(1 for r in items if r['iou'] > 0.5)
        mean_iou = sum(r['iou'] for r in items) / max(n, 1)
        return n, ok25 / max(n, 1), ok50 / max(n, 1), mean_iou

    overall = stats(res_list)
    unique = stats([r for r in res_list if r.get('type') == 'unique'])
    multi = stats([r for r in res_list if r.get('type') == 'multiple'])
    failed = [r for r in res_list if r['status'] != 'ok']

    lines = []
    lines.append("# ScanRefer 250 条评测汇总（TAB 复现, 4090D + Qwen3-VL-32B-AWQ int4）\n")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    lines.append(f"| 样本数 | {overall[0]} |")
    lines.append(f"| **acc@0.25** | **{overall[1]*100:.1f}%** |")
    lines.append(f"| **acc@0.5** | **{overall[2]*100:.1f}%** |")
    lines.append(f"| mean IoU | {overall[3]:.4f} |")
    lines.append(f"| unique 子集 acc@0.25/0.5 | {unique[1]*100:.1f}% / {unique[2]*100:.1f}% (n={unique[0]}) |")
    lines.append(f"| multiple 子集 acc@0.25/0.5 | {multi[1]*100:.1f}% / {multi[2]*100:.1f}% (n={multi[0]}) |")
    lines.append(f"| 失败条目（Abort/未解析出框） | {len(failed)} |")
    lines.append("\n> 注: VLM 为 Qwen3-VL-32B-Instruct 量化版 (int4, vLLM 本地部署)，")
    lines.append("> 与论文的 bf16 原版权重存在量化差异，属近似复现口径。\n")

    report = "\n".join(lines)
    with open(os.path.join(args.out_dir, "汇总.md"), "w", encoding="utf-8") as f:
        f.write(report)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"overall": overall, "unique": unique, "multiple": multi,
                   "failed": len(failed)}, f, ensure_ascii=False, indent=2)
    print(report)
    if failed:
        print("\n失败条目 idx:", [r['idx'] for r in failed][:20])


if __name__ == "__main__":
    main()
