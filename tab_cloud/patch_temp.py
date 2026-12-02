# -*- coding: utf-8 -*-
"""给云端 client.py 加温度覆盖开关（幂等、锚点容错）。

新增环境变量 TAB_GEN_TEMPERATURE：设置后覆盖 API 模式采样温度；
设为 0 时把 top_p 置 1，用于消除跑间抖动（消融实验用）。
"""
import os
import re
import shutil
import sys

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
C = os.path.join(TAB, 'agent/client.py')

src = open(C, encoding='utf-8').read()

if 'TAB_GEN_TEMPERATURE' in src:
    print('[skip] client.py 已有温度覆盖开关')
    sys.exit(0)

BLOCK = '''
        # 消融实验用：固定温度消除跑间抖动（TAB_GEN_TEMPERATURE=0）；默认不设，保持 0.7/1.0
        _t = os.environ.get("TAB_GEN_TEMPERATURE", "").strip()
        if _t:
            try:
                gen["temperature"] = float(_t)
                if float(_t) == 0.0:
                    gen["top_p"] = 1.0
            except ValueError:
                pass'''

# 锚点 1（首选）：gen 合并 kwargs 之后
pat1 = re.compile(r"(?P<line>[ \t]*gen\.update\(kwargs\)[ \t]*\n)", re.M)
# 锚点 2：gen = dict(self.VL_GEN ...) 行
pat2 = re.compile(r"(?P<line>[ \t]*gen = dict\(self\.VL_GEN[^\n]*\n)", re.M)

m = pat1.search(src) or pat2.search(src)
if not m:
    print('[FAIL] client.py 里既没有 gen.update(kwargs) 也没有 gen = dict(self.VL_GEN ...)')
    print('       前 40 行含 _response_api 的片段：')
    i = src.find('_response_api')
    print(src[max(0, i - 200):i + 400])
    sys.exit(1)

indent_of_block = BLOCK
pos = m.end()
shutil.copy2(C, C + '.bak.temp')
src = src[:pos] + indent_of_block.lstrip('\n') + '\n' + src[pos:]
open(C, 'w', encoding='utf-8').write(src)

import py_compile
py_compile.compile(C, doraise=True)
print('[ok] 已加入 TAB_GEN_TEMPERATURE 开关（锚点：%s），语法检查通过'
      % ('gen.update(kwargs)' if pat1.search(open(C, encoding='utf-8').read()) else 'gen=dict'))
assert 'TAB_GEN_TEMPERATURE' in open(C, encoding='utf-8').read()
print('自检通过')
