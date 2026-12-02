# -*- coding: utf-8 -*-
"""把消歧报告的输出目录从 workspace 改到持久目录（幂等）。

原因：workspace 在样本出结果后会被守护进程删除，报告随之丢失。
新路径：$TAB_DISAMBIG_LOG_DIR（默认 /root/gate/reports）
"""
import os
import re
import shutil
import sys

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
G = os.path.join(TAB, 'agent/tools/grounding.py')

src = open(G, encoding='utf-8').read()

OLD = '''                    _log = os.path.join(self.context.cache_dir, f"disambig_{_stem}.json")'''
NEW = '''                    _log_dir = os.environ.get("TAB_DISAMBIG_LOG_DIR", "/root/gate/reports")
                    os.makedirs(_log_dir, exist_ok=True)
                    _log = os.path.join(_log_dir, f"{_stem}_q{os.getpid()}.json")'''

if 'TAB_DISAMBIG_LOG_DIR' in src:
    print('[skip] 已改为持久目录')
elif OLD in src:
    shutil.copy2(G, G + '.bak.reportpath')
    src = src.replace(OLD, NEW, 1)
    open(G, 'w', encoding='utf-8').write(src)
    print('[ok] 报告路径已改为持久目录')
else:
    print('[FAIL] 找不到报告路径锚点')
    sys.exit(1)

import py_compile
py_compile.compile(G, doraise=True)
print('语法检查通过')
assert 'TAB_DISAMBIG_LOG_DIR' in open(G, encoding='utf-8').read()
print('自检通过')
