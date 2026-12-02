# -*- coding: utf-8 -*-
"""修 run_gate2.sh：单测在干净环境里跑（避免实验变量污染单测）。"""
p = r"D:\tab_cloud\run_gate2.sh"
s = open(p, encoding="utf-8").read()

old = '  "$PY" /root/test_disambiguation_cloud.py || fail "单测未通过"'
new = '  env -u TAB_DISAMBIG -u TAB_DISAMBIG_MODE "$PY" /root/test_disambiguation_cloud.py || fail "单测未通过"'

if 'env -u TAB_DISAMBIG' in s:
    print('[skip] 已隔离')
elif old in s:
    s = s.replace(old, new, 1)
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print('[ok] 单测已在干净环境中运行')
else:
    raise SystemExit('[FAIL] 锚点未找到，请人工检查')

# 顺带确认：小试之前不再依赖 TAB_DISAMBIG_MODE 的默认值
body = open(p, encoding="utf-8").read()
assert body.count('env -u TAB_DISAMBIG') == 1
print('自检通过')
