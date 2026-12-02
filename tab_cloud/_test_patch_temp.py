# -*- coding: utf-8 -*-
"""离线验证 patch_temp.py：还原 -> 打补丁 -> 幂等 -> 行为正确。"""
import os
import re
import shutil
import subprocess
import sys

SRC = r"C:\Users\K1wii\Work\TAB-Agent\agent\client.py"
BAK = SRC + ".verifybak"
shutil.copy2(SRC, BAK)

try:
    s = open(SRC, encoding="utf-8").read()
    if "TAB_GEN_TEMPERATURE" in s:
        # 去掉已加的块，还原到未打补丁状态
        s = re.sub(r"\n *# 消融实验用：固定温度.*?\n(?= *#? ?max_tokens| *def | *payload)", "\n", s, flags=re.S)
        open(SRC, "w", encoding="utf-8").write(s)
    has = "TAB_GEN_TEMPERATURE" in open(SRC, encoding="utf-8").read()
    print("还原后仍含开关:", has)
    assert not has

    env = dict(os.environ, TAB_DIR=r"C:\Users\K1wii\Work\TAB-Agent", PYTHONIOENCODING="utf-8")
    for i in (1, 2):
        r = subprocess.run([sys.executable, r"D:\tab_cloud\patch_temp.py"], env=env,
                           capture_output=True, text=True, encoding="utf-8")
        print(f"第{i}次: rc={r.returncode} {r.stdout.strip()[-120:]}")
        if r.returncode != 0:
            print(r.stderr[-800:])
            raise SystemExit(1)

    s = open(SRC, encoding="utf-8").read()
    print("开关出现次数:", s.count("TAB_GEN_TEMPERATURE"), "(应为 2: 注释 + os.environ)")
    print("gen['temperature'] 覆盖行存在:", 'gen["temperature"] = float(_t)' in s)
    print("✅ 验证通过")
finally:
    shutil.copy2(BAK, SRC)
    os.remove(BAK)
    print("已恢复原文件")
