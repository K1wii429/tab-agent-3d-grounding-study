# -*- coding: utf-8 -*-
"""给 gate_driver.py 加 --artifacts（自定义下载产物列表）+ 上传诊断文件。"""
import re

p = r"D:\tab_cloud\gate_driver.py"
s = open(p, encoding="utf-8").read()

# 1) 新参数
if "--artifacts" not in s:
    s = s.replace(
        "    ap.add_argument('--local-dir', default=r'D:\\tab_cloud\\gate_results', help='本地落盘目录')",
        "    ap.add_argument('--local-dir', default=r'D:\\tab_cloud\\gate_results', help='本地落盘目录')\n"
        "    ap.add_argument('--artifacts', default='',\n"
        "                    help='逗号分隔的远端产物路径；留空则按 gate/gate2 约定推导')",
        1,
    )

# 2) 上传列表加诊断相关文件
s = s.replace(
    'for f in ("patch_disambig.py", "patch_temp.py", "test_disambiguation_cloud.py",\n'
    '              "compare_gate.py", "run_gate.sh", "run_gate2.sh"):',
    'for f in ("patch_disambig.py", "patch_temp.py", "test_disambiguation_cloud.py",\n'
    '              "compare_gate.py", "run_gate.sh", "run_gate2.sh",\n'
    '              "patch_diag.py", "summarize_diag.py", "run_diag.sh"):',
    1,
)
# 诊断模块也要上传到 tab-agent
s = s.replace(
    '    upload(sftp, os.path.join(TAB_LOCAL, r"agent\\tools\\disambiguation.py"),\n'
    '           f"{TAB}/agent/tools/disambiguation.py")',
    '    upload(sftp, os.path.join(TAB_LOCAL, r"agent\\tools\\disambiguation.py"),\n'
    '           f"{TAB}/agent/tools/disambiguation.py")\n'
    '    upload(sftp, os.path.join(TAB_LOCAL, r"agent\\tools\\diag_candidates.py"),\n'
    '           f"{TAB}/agent/tools/diag_candidates.py")',
    1,
)

# 3) 下载列表支持 --artifacts
old = re.search(r"        prefix = 'gate2' if 'gate2' in GATE else 'gate'\n(?:.*?\n)*?        for remote, local in items:", s)
if not old:
    raise SystemExit('[FAIL] 下载段锚点未找到')
new = (
    "        prefix = 'gate2' if 'gate2' in GATE else 'gate'\n"
    "        local_dir = args.local_dir\n"
    "        if getattr(args, 'artifacts', ''):\n"
    "            items = [(r.strip(), f'{local_dir}/' + r.strip().split('/')[-1])\n"
    "                     for r in args.artifacts.split(',') if r.strip()]\n"
    "        else:\n"
    "            items = [\n"
    "                (f'{GATE}/{prefix}_results.tgz', f'{local_dir}/{prefix}_results.tgz'),\n"
    "                (f'{GATE}/{prefix}_reports.tgz', f'{local_dir}/{prefix}_reports.tgz'),\n"
    "                (f'{GATE}/compare_result.md', f'{local_dir}/compare_result.md'),\n"
    "            ]\n"
    "            for _lp in (f'{GATE}/gate.log', f'{GATE}/gate2.log'):\n"
    "                items.append((_lp, f'{local_dir}/' + _lp.split('/')[-1]))\n"
    "        for remote, local in items:"
)
s = s[:old.start()] + new + s[old.end():]

open(p, "w", encoding="utf-8").write(s)

import py_compile
py_compile.compile(p, doraise=True)
print('driver 已支持 --artifacts 并上传诊断文件')
for kw in ("--artifacts", "run_diag.sh", "diag_candidates.py"):
    print(f"  含 {kw}:", kw in open(p, encoding="utf-8").read())
