#!/bin/bash
echo "=== 进度 ==="
echo "off: $(ls /root/autodl-tmp/gate_off/res_q*.json 2>/dev/null | wc -l) / 30"
echo "on : $(ls /root/autodl-tmp/gate_on/res_q*.json 2>/dev/null | wc -l) / 30"
echo "消歧报告数: $(find /root/gate/reports -name '*.json' 2>/dev/null | wc -l)"
df -h /root/autodl-tmp | tail -1
echo
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json, glob, os

IDX = [9,17,31,70,80,88,93,116,121,122,127,130,149,165,187,224,235,242,247,
       10,25,34,48,72,99,105,120,132,158,186]
ORD = set([9,17,31,70,80,88,93,116,121,122,127,130,149,165,187,224,235,242,247])

def load(d):
    r = {}
    for p in glob.glob(os.path.join(d, 'res_q*.json')):
        try:
            x = json.load(open(p))
            r[x['idx']] = x
        except Exception:
            pass
    return r

off = load('/root/autodl-tmp/gate_off')
on  = load('/root/autodl-tmp/gate_on')
base= load('/root/autodl-tmp/results_full250')

print('=== OFF 臂 vs 历史基线（同 30 条）===')
print(f"{'idx':>4} {'组':>4} {'base':>6} {'off':>6} {'Δ':>6}")
diffs = []
for i in IDX:
    b = base.get(i, {}).get('iou')
    o = off.get(i, {}).get('iou')
    g = '序数' if i in ORD else '其他'
    if o is None:
        print(f'{i:>4} {g:>4} {"-":>6} {"缺失":>6}')
        continue
    d = (o - b) if b is not None else None
    if d is not None:
        diffs.append(d)
    print(f'{i:>4} {g:>4} {b if b is None else f"{b:6.3f}"} {o:6.3f} {"-" if d is None else f"{d:+6.3f}"}')

print()
if diffs:
    print('OFF 臂与基线的平均差: %+.4f （这个数应该接近 0，说明环境一致）' % (sum(diffs)/len(diffs)))

print()
print('=== ON 臂已完成部分（仅进度，暂不解读）===')
for i in sorted(on):
    x = on[i]
    print(f"  idx={i:>3} IoU={x['iou']:.3f} status={x['status']} {x.get('seconds',0):.0f}s")
PY
