# -*- coding: utf-8 -*-
"""用整场景（多帧并集）验证坐标对齐：GT 框中心必须落在点云并集内。"""
import json
import os
import sys

sys.path.insert(0, r"D:\tab_cloud")
from gate_driver import conn, run, upload, log  # noqa: E402

TAB_LOCAL = r"C:\Users\K1wii\Work\TAB-Agent"
H = os.environ.get('TAB_SSH_HOST', '')
P = int(os.environ.get('TAB_SSH_PORT', '22'))
U = os.environ.get('TAB_SSH_USER', 'root')
W = os.environ.get('TAB_SSH_PASSWORD', '')

GT = json.load(open(r"D:\tab_cloud\anno_250_with_gt.json", encoding="utf-8"))
CASES = [a for a in GT if a["idx"] in (9, 17, 121)]
payload = json.dumps([{ "idx": a["idx"], "scene": a["scene_id"], "gt": a["gt_bbox"]} for a in CASES])

REMOTE = r"""cd __TAB__ && __PY__ - <<'PYEOF'
import sys, os, glob, json
sys.path.insert(0, "__TAB__")
import numpy as np
from agent.tools.diag_candidates import _load_info, _frame_points, _iou_3d

cases = json.loads('''__PAYLOAD__''')
DATA = "/root/autodl-tmp/scannet-dataset"
for c in cases:
    scene = c["scene"]
    frames = sorted(glob.glob(f"/root/autodl-tmp/scannet-frames/{scene}/*.jpg"))
    info = _load_info(os.path.join(DATA, scene, scene + ".txt"))
    mn = np.array([1e9]*3); mx = np.array([-1e9]*3)
    step = max(1, len(frames)//30)
    used = 0
    for f in frames[::step]:
        fp = _frame_points(f, info, DATA, scene)
        if fp is None: continue
        pts = fp[0]
        mn = np.minimum(mn, pts.min(axis=0)); mx = np.maximum(mx, pts.max(axis=0)); used += 1
    g = np.asarray(c["gt"], dtype=float)
    center = g[:3]
    inside = bool(np.all(center >= mn - 0.6) and np.all(center <= mx + 0.6))
    union_box = list((mn+mx)/2) + list(mx-mn)
    print("idx=%d scene=%s frames=%d union_min=%s union_max=%s" % (
        c["idx"], scene, used, np.round(mn,2).tolist(), np.round(mx,2).tolist()))
    print("    GT center=%s  inside=%s  union_iou=%.4f" % (
        np.round(center,2).tolist(), inside, _iou_3d(c["gt"], union_box)))
print("UNION_TEST_OK")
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
    cmd = REMOTE.replace('__TAB__', TAB).replace('__PY__', PY).replace('__PAYLOAD__', payload)
    code, out, err = run(c, cmd, timeout=600)
    print(out.strip())
    if err.strip():
        print("--- stderr ---")
        print(err.strip()[-1200:])
    c.close()
    return 0 if 'UNION_TEST_OK' in out else 1


if __name__ == '__main__':
    sys.exit(main())
