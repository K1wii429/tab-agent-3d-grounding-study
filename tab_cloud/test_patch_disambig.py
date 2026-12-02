# -*- coding: utf-8 -*-
"""离线验证 patch_disambig.py：还原 -> 打补丁 -> 幂等 -> 语法/自检。"""
import os
import re
import shutil
import subprocess
import sys

BASE = r"D:\tab_cloud\_patch_test"
TAB = os.path.join(BASE, "tab-agent")
CLOUD = os.path.join(BASE, "tab_cloud")
REPO = r"C:\Users\K1wii\Work\TAB-Agent"

shutil.rmtree(BASE, ignore_errors=True)
os.makedirs(os.path.join(TAB, "agent", "tools"))
os.makedirs(CLOUD)

# 1) 造"未打补丁"的 grounding.py（去掉我手工加的钩子）
src = open(os.path.join(REPO, "agent", "tools", "grounding.py"), encoding="utf-8").read()
start = src.find('            target_id = -1\n            # --- 消歧增强')
if start == -1:
    print("!! 本地 grounding.py 里没找到钩子，无法还原")
    sys.exit(1)
end = src.find('target_id = vlm_identify_id(reference_image_with_mask_box_id_file, self.context.client, query, parsed_query)', start)
end = src.find('\n', end) + 1
orig = src[:start] + '            target_id = vlm_identify_id(reference_image_with_mask_box_id_file, self.context.client, query, parsed_query)\n' + src[end:]
assert 'TAB_DISAMBIG' not in orig, "还原后仍残留 TAB_DISAMBIG"
open(os.path.join(TAB, "agent", "tools", "grounding.py"), "w", encoding="utf-8").write(orig)

# 2) 造"未打补丁"的 run_benchmark.py
rb = open(r"D:\tab_cloud\run_benchmark.py", encoding="utf-8").read()
rb = re.sub(r"\n\s*ap\.add_argument\('--only_idx'.*?\n", "\n", rb, flags=re.S)
rb = re.sub(r"\n(\s*)if args\.only_idx:\n(?:\1\s+.*\n)+", "\n", rb)
assert '--only_idx' not in rb and '_only' not in rb, "还原 run_benchmark 失败"
open(os.path.join(CLOUD, "run_benchmark.py"), "w", encoding="utf-8").write(rb)

print("已还原到未打补丁状态")

env = dict(os.environ, TAB_DIR=TAB, CLOUD_DIR=CLOUD, PYTHONIOENCODING="utf-8")
py = sys.executable

print("\n=== 第一次打补丁 ===")
r = subprocess.run([py, r"D:\tab_cloud\patch_disambig.py"], env=env, capture_output=True, text=True, encoding="utf-8")
print(r.stdout.strip())
if r.returncode != 0:
    print("STDERR:", r.stderr[-2000:])
    sys.exit(1)

g = open(os.path.join(TAB, "agent", "tools", "grounding.py"), encoding="utf-8").read()
print("\n钩子出现次数:", g.count('TAB_DISAMBIG'), "(应为 2: if + 注释)")
print("if target_id == -1 出现次数:", g.count('if target_id == -1:'), "(应为 1)")

print("\n=== 第二次打补丁（幂等）===")
r2 = subprocess.run([py, r"D:\tab_cloud\patch_disambig.py"], env=env, capture_output=True, text=True, encoding="utf-8")
print(r2.stdout.strip())
assert "[skip]" in r2.stdout, "第二次应当是 skip"
assert r2.returncode == 0

rb2 = open(os.path.join(CLOUD, "run_benchmark.py"), encoding="utf-8").read()
print("\n--only_idx 出现次数:", rb2.count('--only_idx'), "(应为 2: 参数 + help)")
print("_only 出现次数:", rb2.count('_only'))

# 备份存在性
print("\n备份文件:", [f for f in os.listdir(os.path.join(TAB, "agent", "tools")) if "bak.disambig" in f],
      [f for f in os.listdir(CLOUD) if "bak.disambig" in f])

print("\n=== 结果 ===")
print("✅ 补丁脚本验证通过" if g.count('TAB_DISAMBIG') >= 2 and 'only_idx' in rb2 else "❌ 验证失败")
