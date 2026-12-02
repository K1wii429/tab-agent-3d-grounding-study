# -*- coding: utf-8 -*-
"""给 voxel_cover.py 加健壮性：空点云/单样本异常不再中断整轮。"""
p = r"D:\tab_cloud\voxel_cover.py"
s = open(p, encoding="utf-8").read()

# 1) trim_pts 空数组保护
old1 = '''def trim_pts(pts, frac):
    if frac <= 0:
        return pts'''
new1 = '''def trim_pts(pts, frac):
    if pts is None or len(pts) == 0:
        return pts
    if frac <= 0:
        return pts'''
assert old1 in s
s = s.replace(old1, new1, 1)

# 2) pts_box 空数组保护
old2 = '''def pts_box(pts):
    mn, mx = pts.min(axis=0), pts.max(axis=0)'''
new2 = '''def pts_box(pts):
    if pts is None or len(pts) == 0:
        return np.zeros(6)
    mn, mx = pts.min(axis=0), pts.max(axis=0)'''
assert old2 in s
s = s.replace(old2, new2, 1)

# 3) 每个轴裁剪后若为空则回退
old3 = '''    for ax in range(3):
        lo, hi = np.percentile(pts[:, ax], [frac * 100, 100 - frac * 100])
        pts = pts[(pts[:, ax] >= lo) & (pts[:, ax] <= hi)]
    return pts'''
new3 = '''    for ax in range(3):
        if len(pts) == 0:
            break
        lo, hi = np.percentile(pts[:, ax], [frac * 100, 100 - frac * 100])
        cand = pts[(pts[:, ax] >= lo) & (pts[:, ax] <= hi)]
        if len(cand) >= 10:
            pts = cand
    return pts'''
assert old3 in s
s = s.replace(old3, new3, 1)

# 4) 单条查询整体加 try/except：出错就记一行、继续下一条
old4 = '''    for n, idx in enumerate(idx_list, 1):
        a = anno[idx]'''
new4 = '''    for n, idx in enumerate(idx_list, 1):
      try:
        a = anno[idx]'''
assert old4 in s
s = s.replace(old4, new4, 1)

# 给循环体整体缩进 2 格：从 "        a = anno[idx]" 到 "        fout.flush()" 结束的那一段
start = s.find('      try:\n        a = anno[idx]')
end_marker = '''        fout.flush()
        print(f"[vc] {n}/{len(idx_list)} idx={idx} 候选{len(cands)} oracle={oracle:.3f} "
              f"pick={v_single:.3f}/{v_union:.3f} sup={chosen['sup']} base={rec['base']}", flush=True)
'''
end = s.find(end_marker)
assert start != -1 and end != -1
body_start = start + len('      try:\n')
body_end = end + len(end_marker)
body = s[body_start:body_end]
body_indented = '\n'.join(('  ' + ln) if ln.strip() else ln for ln in body.split('\n'))
except_block = '''      except Exception as _e:
        import traceback
        print(f"[vc] idx={idx} 异常，跳过：{_e}", flush=True)
        traceback.print_exc()
        try:
            fout.write(json.dumps({'idx': idx, 'error': str(_e)[:200]}, ensure_ascii=False) + '\\n')
            fout.flush()
        except Exception:
            pass
'''
s = s[:body_start] + body_indented + except_block + s[body_end:]

open(p, "w", encoding="utf-8").write(s)

import py_compile
py_compile.compile(p, doraise=True)
print("已加固并通过语法检查")
