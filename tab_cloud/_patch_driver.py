# -*- coding: utf-8 -*-
"""把 gate_driver.py 参数化：支持 --gate-dir / --script / 多脚本上传。"""
import re

p = r"D:\tab_cloud\gate_driver.py"
s = open(p, encoding="utf-8").read()

# 1) 新增参数
if "--gate-dir" not in s:
    s = s.replace(
        "    ap.add_argument('--no-start', action='store_true',",
        "    ap.add_argument('--gate-dir', default='/root/gate', help='云端产物目录')\n"
        "    ap.add_argument('--script', default='/root/run_gate.sh', help='云端编排脚本')\n"
        "    ap.add_argument('--no-start', action='store_true',",
        1,
    )

# 2) 上传列表加上 patch_temp.py / run_gate2.sh
s = s.replace(
    'for f in ("patch_disambig.py", "test_disambiguation_cloud.py", "compare_gate.py", "run_gate.sh"):',
    'for f in ("patch_disambig.py", "patch_temp.py", "test_disambiguation_cloud.py",\n'
    '              "compare_gate.py", "run_gate.sh", "run_gate2.sh"):',
    1,
)

# 3) 注入 GATE / SCRIPT
if "GATE = args.gate_dir" not in s:
    s = s.replace(
        "    H, P, U, W = args.host, args.port, args.user, args.password",
        "    H, P, U, W = args.host, args.port, args.user, args.password\n"
        "    GATE = args.gate_dir.rstrip('/')\n"
        "    SCRIPT = args.script",
        1,
    )

# 4) 启动命令
s = re.sub(
    r"code, out, err = run\(c, 'mkdir -p /root/gate;.*?echo STARTED'\)",
    "code, out, err = run(c, f'mkdir -p {GATE}; rm -f {GATE}/DONE {GATE}/FAILED {GATE}/SHUTDOWN_NOW; '\n"
    "                           f'nohup bash {SCRIPT} > {GATE}/boot.log 2>&1 & echo STARTED')",
    s, count=1, flags=re.S,
)

# 5) 轮询命令（整段替换）
s = re.sub(
    r"'ls /root/gate/DONE.*?wc -l'",
    "f'ls {GATE}/DONE 2>/dev/null; ls {GATE}/FAILED 2>/dev/null; '\n"
    "                f'tail -3 {GATE}/gate*.log 2>/dev/null | tr -d \"\\\\r\"; '\n"
    "                f'echo \"---\"; grep -ac \"ARM .* 完成\" {GATE}/gate*.log 2>/dev/null; '\n"
    "                f'ls /root/autodl-tmp/gate_off/res_q*.json 2>/dev/null | wc -l; '\n"
    "                f'ls /root/autodl-tmp/gate_on/res_q*.json 2>/dev/null | wc -l'",
    s, count=1, flags=re.S,
)

# 6) 哨兵
s = s.replace(
    "code, out, err = run(c, 'touch /root/gate/SHUTDOWN_NOW; echo OK')",
    "code, out, err = run(c, f'touch {GATE}/SHUTDOWN_NOW; echo OK')",
    1,
)

# 7) 下载列表：按产物前缀自动匹配
s = re.sub(
    r"        for remote, local in \(\n(?:.*?\n)*?        \):",
    "        prefix = 'gate2' if 'gate2' in GATE else 'gate'\n"
    "        local_dir = args.local_dir\n"
    "        items = [\n"
    "            (f'{GATE}/{prefix}_results.tgz', f'{local_dir}/{prefix}_results.tgz'),\n"
    "            (f'{GATE}/{prefix}_reports.tgz', f'{local_dir}/{prefix}_reports.tgz'),\n"
    "            (f'{GATE}/compare_result.md', f'{local_dir}/compare_result.md'),\n"
    "        ]\n"
    "        for _lp in (f'{GATE}/gate.log', f'{GATE}/gate2.log'):\n"
    "            items.append((_lp, f'{local_dir}/' + _lp.split('/')[-1]))\n"
    "        for remote, local in items:",
    s, count=1, flags=re.S,
)

# 8) 本地目录用参数
s = s.replace('os.makedirs(r"D:\\tab_cloud\\gate_results", exist_ok=True)',
              'os.makedirs(args.local_dir, exist_ok=True)', 1)
s = re.sub(r"r'D:\\tab_cloud\\gate_results\\compare_result\.md'",
           "os.path.join(args.local_dir, 'compare_result.md')", s)

open(p, "w", encoding="utf-8").write(s)

import py_compile
py_compile.compile(p, doraise=True)
print("已参数化并通过语法检查")
for kw in ("--gate-dir", "GATE = args.gate_dir", "prefix = 'gate2'", "patch_temp.py"):
    print(f"  含 {kw}:", kw in open(p, encoding="utf-8").read())
