# -*- coding: utf-8 -*-
"""在云端用真实 scene 文件快速验证 diag_candidates 的帧反投影链路。"""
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

REMOTE = r"""cd __TAB__ && __PY__ - <<'PYEOF'
import sys, os, glob, json
sys.path.insert(0, "__TAB__")
import numpy as np
from agent.tools.diag_candidates import _load_info, _frame_points, _iou_3d

SCENE = "scene0314_00"
FRAMES = "/root/autodl-tmp/scannet-frames/" + SCENE
INFO = "/root/autodl-tmp/scannet-dataset/" + SCENE + "/" + SCENE + ".txt"
print("info exists:", os.path.exists(INFO))
info = _load_info(INFO)
print("keys:", sorted(list(info.keys()))[:8])
print("fx_depth=%r colorHeight=%r" % (info.get('fx_depth'), info.get('colorHeight')))

jpgs = sorted(glob.glob(os.path.join(FRAMES, "*.jpg")))
print("frames:", len(jpgs))
ok = 0
for f in jpgs[:3]:
    fp = _frame_points(f, info, "/root/autodl-tmp/scannet-dataset", SCENE)
    if fp is None:
        print("  none:", os.path.basename(f))
        continue
    pts, ui, vi, ch, cw = fp
    print("  %s -> pts=%d color=%dx%d" % (os.path.basename(f), pts.shape[0], ch, cw))
    ok += 1
print("FRAME_TEST_OK" if ok else "FRAME_TEST_FAIL")
PYEOF"""


def main():
    c = conn(H, P, U, W)
    code, out, _ = run(c, 'for d in /root/autodl-tmp/tab-agent /root/tab-agent; do [ -d "$d" ] && echo $d && break; done')
    TAB = out.strip().splitlines()[0]
    PY = '/root/autodl-tmp/tabenv/bin/python'

    sftp = c.open_sftp()
    upload(sftp, os.path.join(TAB_LOCAL, r"agent\tools\diag_candidates.py"),
           f"{TAB}/agent/tools/diag_candidates.py")
    sftp.close()

    cmd = REMOTE.replace('__TAB__', TAB).replace('__PY__', PY)
    code, out, err = run(c, cmd, timeout=300)
    print(out.strip())
    if err.strip():
        print("--- stderr ---")
        print(err.strip()[-2000:])
    c.close()
    return 0 if 'FRAME_TEST_OK' in out else 1


if __name__ == '__main__':
    sys.exit(main())
