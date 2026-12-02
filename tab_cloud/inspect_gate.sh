#!/bin/bash
echo "=== 小试结果 (gate_on/idx9) ==="
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import json
d = json.load(open('/root/autodl-tmp/gate_on/res_q009.json'))
print('status=%s iou=%.4f seconds=%.0f' % (d['status'], d['iou'], d.get('seconds', 0)))
print('pred:', [round(x, 3) for x in (d.get('pred_bbox') or [])])
PY

echo
echo "=== 消歧报告 ==="
find /root/autodl-tmp -name 'disambig_*' 2>/dev/null | head -5
echo "报告数量: $(find /root/autodl-tmp -name 'disambig_*' 2>/dev/null | wc -l)"

echo
echo "=== 日志中 disambig 相关行 ==="
grep -a 'disambig' /root/gate/gate.log | head -8
echo "行数: $(grep -ac 'disambig' /root/gate/gate.log)"

echo
echo "=== 进度 ==="
echo "off: $(ls /root/autodl-tmp/gate_off/res_q*.json 2>/dev/null | wc -l) / 30"
echo "on : $(ls /root/autodl-tmp/gate_on/res_q*.json 2>/dev/null | wc -l) / 30"
df -h /root/autodl-tmp | tail -1
