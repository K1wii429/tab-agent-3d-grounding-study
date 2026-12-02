#!/bin/bash
# 列出中转站支持的模型（只读，不消耗额度）
KEY=$(cat /root/relay_key | tr -d '\r\n ')
BASE="${DASHSCOPE_BASE_URL:-https://tokendance.space/gateway/v1}"
echo "BASE=$BASE"
/root/autodl-tmp/tabenv/bin/python - "$BASE" "$KEY" <<'PYEOF'
import json, sys, urllib.request, urllib.error
base, key = sys.argv[1].rstrip('/'), sys.argv[2]
req = urllib.request.Request(base + '/models', headers={'Authorization': 'Bearer ' + key})
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode())
    ids = sorted(m.get('id', '') for m in d.get('data', []))
    print('模型数:', len(ids))
    for i in ids:
        print('  ', i)
except urllib.error.HTTPError as e:
    print('HTTP', e.code, e.read().decode('utf-8', 'ignore')[:300])
except Exception as e:
    print('ERR', type(e).__name__, str(e)[:200])
PYEOF
