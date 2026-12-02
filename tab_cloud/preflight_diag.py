# -*- coding: utf-8 -*-
"""诊断前的预检：上传 -> 打诊断补丁 -> 语法 -> _iou_3d 单测。不启动正式实验。"""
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

REMOTE_TEST = """cd __TAB__ && __PY__ - <<'PYEOF'
import sys
sys.path.insert(0, "__TAB__")
from agent.tools.diag_candidates import _iou_3d
cases = [
    ("same", [0,0,0,1,1,1], [0,0,0,1,1,1], 1.0),
    ("disjoint", [0,0,0,1,1,1], [5,5,5,1,1,1], 0.0),
    ("2x", [0,0,0,1,1,1], [0,0,0,2,2,2], 0.125),
    ("shift", [0,0,0,1,1,1], [0.5,0,0,1,1,1], 0.333333),
]
ok = True
for name, a, b, want in cases:
    got = _iou_3d(a, b)
    good = abs(got - want) < 1e-4
    ok = ok and good
    print(("  OK   " if good else "  FAIL ") + name + " -> " + str(round(got, 4)))
print("IOU_TEST_OK" if ok else "IOU_TEST_FAIL")
PYEOF"""


def main():
    c = conn(H, P, U, W)
    code, out, _ = run(c, 'for d in /root/autodl-tmp/tab-agent /root/tab-agent; do [ -d "$d" ] && echo $d && break; done')
    TAB = out.strip().splitlines()[0] if out.strip() else None
    code, out, _ = run(c, 'for d in /root/autodl-tmp/tab_cloud /root/tab_cloud; do [ -d "$d" ] && echo $d && break; done')
    CLOUD = out.strip().splitlines()[0] if out.strip() else None
    PY = '/root/autodl-tmp/tabenv/bin/python'
    if not TAB or not CLOUD:
        log("❌ 目录探测失败")
        return 1
    log(f"TAB={TAB}  CLOUD={CLOUD}")

    log("磁盘/GPU ...")
    code, out, _ = run(c, 'df -h /root/autodl-tmp | tail -1; nvidia-smi --query-gpu=memory.used --format=csv,noheader; '
                          'ls /root/relay_key >/dev/null && echo RELAY_OK')
    print(out.strip())

    log("上传 ...")
    sftp = c.open_sftp()
    upload(sftp, os.path.join(TAB_LOCAL, r"agent\tools\diag_candidates.py"),
           f"{TAB}/agent/tools/diag_candidates.py")
    for f in ("patch_diag.py", "summarize_diag.py", "run_diag.sh"):
        upload(sftp, os.path.join(LOCAL, f), f"/root/{f}")
    sftp.close()

    log("打补丁 ...")
    code, out, err = run(c, f'export TAB_DIR={TAB} CLOUD_DIR={CLOUD}; {PY} /root/patch_diag.py', timeout=180)
    print(out.strip())
    if code != 0:
        log("❌ 补丁失败")
        print(err[-1500:])
        c.close()
        return 1

    log("语法检查 ...")
    code, out, err = run(c, f'{PY} -m py_compile {TAB}/agent/tools/diag_candidates.py && '
                            f'{PY} -m py_compile {TAB}/agent/tools/grounding.py && '
                            f'{PY} -m py_compile {CLOUD}/run_benchmark.py && echo COMPILE_OK')
    print(out.strip() or err.strip()[-800:])
    if 'COMPILE_OK' not in out:
        log("❌ 语法失败")
        c.close()
        return 1

    log("_iou_3d 自测 ...")
    cmd = REMOTE_TEST.replace('__TAB__', TAB).replace('__PY__', PY)
    code, out, err = run(c, cmd, timeout=120)
    print(out.strip() or err.strip()[-800:])
    if 'IOU_TEST_OK' not in out:
        log("❌ 自测失败")
        c.close()
        return 1

    log("✅ 预检全部通过，可以启动诊断")
    c.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
