# -*- coding: utf-8 -*-
"""验证坐标对齐：GT 框必须落在该帧点云的包围盒内。

不做对齐时 GT 框会跑到点云外面（这就是上一轮 IoU 恒为 0 的原因）。
"""
import os
import sys

sys.path.insert(0, r"D:\tab_cloud")
from gate_driver import conn, run, upload, log  # noqa: E402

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
ANNO = "/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json"

anno = json.load(open(ANNO))
gt = None
for a in anno:
    if a["scene_id"] == SCENE:
        gt = a.get("gt_bbox") or a.get("bbox")
        if gt is not None:
            break
print("该场景的 GT(若 anno 里有):", gt)

info = _load_info(INFO)
jpgs = sorted(glob.glob(os.path.join(FRAMES, "*.jpg")))
pts, ui, vi, ch, cw = _frame_points(jpgs[0], info, "/root/autodl-tmp/scannet-dataset", SCENE)
print("点云 %d 点, bounds min=%s max=%s" % (
    pts.shape[0], np.round(pts.min(axis=0), 2).tolist(), np.round(pts.max(axis=0), 2).tolist()))

if gt is not None:
    g = np.asarray(gt, dtype=float).reshape(-1)[:6]
    c, s = g[:3], g[3:]
    mn, mx = c - s / 2, c + s / 2
    pmin, pmax = pts.min(axis=0), pts.max(axis=0)
    inside = bool(np.all(mn >= pmin - 0.5) and np.all(mx <= pmax + 0.5))
    print("GT 中心", np.round(c, 2).tolist(), " 是否落在点云范围内:", inside)
    print("ALIGN_TEST_OK" if inside else "ALIGN_TEST_FAIL")
else:
    print("anno 里没有该场景，跳过 GT 校验；只验证点云可生成")
    print("ALIGN_TEST_OK")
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
        print(err.strip()[-1500:])
    c.close()
    return 0 if 'ALIGN_TEST_OK' in out else 1


if __name__ == '__main__':
    sys.exit(main())
