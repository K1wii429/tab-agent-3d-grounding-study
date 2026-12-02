# -*- coding: utf-8 -*-
"""复验前的预检：上传 -> 打补丁 -> 语法 -> 单测。不启动正式实验。"""
import os
import sys

sys.path.insert(0, r"D:\tab_cloud")
from gate_driver import conn, run, upload, log  # noqa: E402

LOCAL = r"D:\tab_cloud"
TAB_LOCAL = r"C:\Users\K1wii\Work\TAB-Agent"
H = os.environ.get('TAB_SSH_HOST', '')
P = int(os.environ.get('TAB_SSH_PORT', '22'))
U = os.environ.get('TAB_SSH_USER', 'root')
W = os.environ.get('TAB_SSH_PASSWORD', '')

c = conn(H, P, U, W)
code, out, _ = run(c, 'for d in /root/autodl-tmp/tab-agent /root/tab-agent; do [ -d "$d" ] && echo $d && break; done')
TAB = out.strip().splitlines()[0] if out.strip() else None
code, out, _ = run(c, 'for d in /root/autodl-tmp/tab_cloud /root/tab_cloud; do [ -d "$d" ] && echo $d && break; done')
CLOUD = out.strip().splitlines()[0] if out.strip() else None
PY = '/root/autodl-tmp/tabenv/bin/python'
log(f"TAB={TAB}  CLOUD={CLOUD}")

log("上传文件 ...")
sftp = c.open_sftp()
upload(sftp, os.path.join(TAB_LOCAL, r"agent\tools\disambiguation.py"), f"{TAB}/agent/tools/disambiguation.py")
for f in ("patch_disambig.py", "patch_temp.py", "test_disambiguation_cloud.py",
          "compare_gate.py", "run_gate.sh", "run_gate2.sh"):
    upload(sftp, os.path.join(LOCAL, f), f"/root/{f}")
sftp.close()

log("打补丁 ...")
code, out, err = run(c, f'export TAB_DIR={TAB} CLOUD_DIR={CLOUD}; '
                        f'{PY} /root/patch_disambig.py; echo "---"; {PY} /root/patch_temp.py', timeout=180)
print(out)
if code != 0:
    log("❌ 补丁失败")
    c.close()
    sys.exit(1)

log("语法检查 ...")
code, out, err = run(c, f'{PY} -m py_compile {TAB}/agent/tools/disambiguation.py && '
                        f'{PY} -m py_compile {TAB}/agent/tools/grounding.py && '
                        f'{PY} -m py_compile {TAB}/agent/client.py && '
                        f'{PY} -m py_compile {CLOUD}/run_benchmark.py && echo COMPILE_OK')
print(out.strip() or err.strip()[-500:])
if 'COMPILE_OK' not in out:
    log("❌ 语法检查失败")
    c.close()
    sys.exit(1)

log("单元测试（干净环境）...")
code, out, err = run(c, f'env -u TAB_DISAMBIG -u TAB_DISAMBIG_MODE {PY} /root/test_disambiguation_cloud.py', timeout=180)
tail = '\n'.join(out.strip().splitlines()[-6:])
print(tail)
print(f"rc={code}")
if code != 0:
    log("❌ 单测失败，终止（不启动正式实验）")
    c.close()
    sys.exit(1)

log("✅ 预检全部通过，可以启动正式复验")
c.close()
