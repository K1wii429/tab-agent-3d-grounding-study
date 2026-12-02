# -*- coding: utf-8 -*-
"""实验 B5：多视角 3D Visual + Spatial Harness + 结构化逐步排除（CoT）
在 B4-full（48.1%，难例 45.5%，p=0.0014）基础上再做四项针对性升级：
  1. 双互补第一人称视角：View 1（候选最全广角帧）+ View 2（与 View 1 视角差异最大/更近细节帧，同颜色同编号 1..N）
  2. Heading-Up BEV 俯视图：旋转至 View 1 相机朝上（CAM1 青色箭头），同时标出 View 2 位置（CAM2 品红箭头）
  3. 增强 3D 空间表：同时给出从左到右（L->R）与从右到左（R->L）排名、近到远排名、尺寸、离地高度与最近 4 个地标表面距离
  4. 结构化逐步排除 CoT：允许模型先逐条核对约束、淘汰不符合候选，最后输出 {"pick": <int>, "reason": "<short>"}
"""
import glob
import json
import os
import re
import sys

import numpy as np

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
DATA = os.environ.get('SCENE_DIR', '/root/autodl-tmp/scannet-dataset')
FRAMES_ROOT = os.environ.get('FRAMES_DIR', '/root/autodl-tmp/scannet-frames')
OUT = os.environ.get('B5_OUT', '/root/autodl-tmp/b5_results/results_b5_a3b_54.jsonl')
IMGDIR = os.environ.get('B5_IMGDIR', '/root/autodl-tmp/b5_results/imgs')

sys.path.insert(0, TAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw  # noqa: E402
from gt_b4_harness import (  # noqa: E402
    COLORS,
    load_font,
    load_scene_bundle,
    project_raw,
    compute_heading_basis,
    to_heading_xy,
    render_heading_bev,
    parse_pick,
)


def render_fp_view(frame_path, projs, order, f_badge):
    base = Image.open(frame_path).convert('RGB')
    over = base.copy()
    dr = ImageDraw.Draw(over)
    visible_ids = []
    for i, cid in enumerate(order, 1):
        u, v = projs[cid]
        if len(u) < 25:
            continue
        visible_ids.append(i)
        c = COLORS[(i - 1) % len(COLORS)]
        for du in range(-1, 2):
            for dv in range(-1, 2):
                dr.point(list(zip((u + du).astype(int), (v + dv).astype(int))), fill=c)
        dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)
    fp_img = Image.blend(base, over, 0.52)
    d2 = ImageDraw.Draw(fp_img)
    for i, cid in enumerate(order, 1):
        u, v = projs[cid]
        if len(u) < 25:
            continue
        tx, ty = float(u.mean()), float(np.percentile(v, 5))
        d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
        d2.text((tx - 8, ty - 12), str(i), fill=(255, 255, 0), font=f_badge)
    return fp_img, visible_ids


def build_enhanced_spatial_table(pts_aligned, inst, order, T_d2w, axis):
    cam_pos, fwd_2d, right_2d = compute_heading_basis(T_d2w, axis)
    cam_xy = cam_pos[:2]
    z_floor = float(np.percentile(pts_aligned[:, 2], 2))

    order_set = set(order)
    others = []
    for oid_k, v in inst.items():
        if oid_k in order_set:
            continue
        lbl = v['label'].lower().strip()
        if not lbl or lbl in ('wall', 'floor', 'ceiling'):
            continue
        p = v['pts_aligned']
        mn, mx = p.min(axis=0), p.max(axis=0)
        ctr = (mn + mx) * 0.5
        hxy = to_heading_xy(ctr[:2][None, :], cam_xy, right_2d, fwd_2d)[0]
        others.append((lbl, ctr, mn, mx, hxy))

    cand_meta = []
    for i, cid in enumerate(order, 1):
        p = inst[cid]['pts_aligned']
        mn, mx = p.min(axis=0), p.max(axis=0)
        ctr = (mn + mx) * 0.5
        sz = mx - mn
        hxy = to_heading_xy(ctr[:2][None, :], cam_xy, right_2d, fwd_2d)[0]
        dist_cam = float(np.linalg.norm(ctr - cam_pos))
        z0 = max(0.0, float(mn[2] - z_floor))
        z1 = max(0.0, float(mx[2] - z_floor))

        near = []
        for lbl, octr, omn, omx, ohxy in others:
            gap = np.maximum(0.0, np.maximum(mn - omx, omn - mx))
            d_surf = float(np.linalg.norm(gap))
            d_ctr = float(np.linalg.norm(ctr - octr))
            dx = float(hxy[0] - ohxy[0])
            dy = float(hxy[1] - ohxy[1])
            dz = float(ctr[2] - octr[2])
            dirs = []
            if abs(dx) > 0.25:
                dirs.append("right of" if dx > 0 else "left of")
            if abs(dy) > 0.25:
                dirs.append("behind" if dy > 0 else "in front of")
            if dz < -0.35 and d_surf < 0.35:
                dirs.append("under")
            elif dz > 0.35 and d_surf < 0.35:
                dirs.append("above")
            rel = "/".join(dirs) if dirs else "next to"
            near.append((d_surf, d_ctr, lbl, rel))
        near.sort(key=lambda x: (x[0], x[1]))
        top4 = []
        seen_lbl = {}
        for d_s, _, lbl, rel in near:
            if seen_lbl.get(lbl, 0) >= 2:
                continue
            seen_lbl[lbl] = seen_lbl.get(lbl, 0) + 1
            top4.append(f"{rel} {lbl} ({d_s:.2f}m)")
            if len(top4) >= 4:
                break

        cand_meta.append({
            'num': i,
            'hx': float(hxy[0]),
            'hy': float(hxy[1]),
            'dist_cam': dist_cam,
            'sz': sz,
            'z0': z0,
            'z1': z1,
            'near': top4,
        })

    n = len(cand_meta)
    lr_sorted = [m['num'] for m in sorted(cand_meta, key=lambda x: x['hx'])]
    rl_sorted = list(reversed(lr_sorted))
    fb_sorted = [m['num'] for m in sorted(cand_meta, key=lambda x: x['hy'])]
    lr_rank = {num: r for r, num in enumerate(lr_sorted, 1)}
    rl_rank = {num: r for r, num in enumerate(rl_sorted, 1)}

    lines = [
        f"3D Metric Spatial Summary (View 1 Camera-Heading Frame; N={n} candidates):",
        f"- Left-to-Right order (from View 1 camera): {lr_sorted}  (1st from left={lr_sorted[0]}, last/rightmost={lr_sorted[-1]})",
        f"- Right-to-Left order (from View 1 camera): {rl_sorted}  (1st from right={rl_sorted[0]}, 2nd from right={rl_sorted[1] if n>=2 else rl_sorted[0]})",
        f"- Near-to-Far order (from View 1 camera): {fb_sorted}  (closest={fb_sorted[0]}, farthest={fb_sorted[-1]})",
    ]
    for m in cand_meta:
        s = m['sz']
        floor_tag = " [on floor]" if m['z0'] < 0.12 else ""
        lines.append(
            f"- Candidate {m['num']}: "
            f"{lr_rank[m['num']]} from LEFT, {rl_rank[m['num']]} from RIGHT, "
            f"cam_dist={m['dist_cam']:.2f}m, pos(right={m['hx']:+.2f}m, fwd={m['hy']:+.2f}m), "
            f"size={s[0]:.2f}x{s[1]:.2f}x{s[2]:.2f}m, height_above_floor={m['z0']:.2f}-{m['z1']:.2f}m{floor_tag}; "
            f"nearest: {', '.join(m['near']) if m['near'] else 'none'}"
        )
    return "\n".join(lines)


def ask_b5(client, fp1_path, fp2_path, vis2, bev_path, spatial_table, desc, max_id):
    sys_p = (
        "You are an expert 3D visual grounding verifier. You are given:\n"
        "- Image 1: Primary first-person RGB camera view with candidates 1..N highlighted in distinct colors.\n"
        + ("- Image 2: Secondary first-person RGB view from a DIFFERENT angle/distance using the EXACT SAME colors & numbers 1..N.\n" if fp2_path else "")
        + "- Final Image: Heading-Up Top-Down BEV map rotated so Image 1's camera faces STRAIGHT UP "
        "(Image Left = Camera Left, Image Right = Camera Right). Numbers 1..N match across ALL images.\n"
        "- A 3D Metric Spatial Summary with exact Left-to-Right and Right-to-Left ranks, sizes, floor heights, and nearest 3D landmarks.\n\n"
        "Follow this exact reasoning procedure (keep it concise, under 120 words):\n"
        "Step 1: List the key distinguishing clues in the target description (appearance/color, landmark relations, ordinal/left-right position, height/floor).\n"
        "Step 2: Briefly eliminate candidates that violate visual appearance, landmark proximity, or exact 3D position/ordinal order.\n"
        "Step 3: On the LAST line, output ONLY a valid JSON object: {\"pick\": <int 1..N>, \"reason\": \"<short summary>\"}"
    )

    content = [
        {'type': 'text', 'text': 'Image 1 (Primary First-Person View):'},
        {'type': 'image', 'image': fp1_path},
    ]
    if fp2_path:
        content += [
            {'type': 'text', 'text': f'Image 2 (Secondary Angle First-Person View; visible IDs: {vis2}):'},
            {'type': 'image', 'image': fp2_path},
        ]
    content += [
        {'type': 'text', 'text': 'Top-Down Heading-Up BEV Map (Image 1 Camera Faces UP):'},
        {'type': 'image', 'image': bev_path},
        {'type': 'text', 'text': spatial_table + f'\n\nTarget Description: "{desc}"\n\nFollow Step 1-3 and end with {{"pick": <1..{max_id}>, "reason": "<short>"}}.'},
    ]

    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': content},
    ]
    for _ in range(2):
        out = client.response(msgs)
        pick, why = parse_pick(out, max_id)
        if 1 <= pick <= max_id:
            return pick, why
        msgs.append({'role': 'assistant', 'content': [{'type': 'text', 'text': out or ''}]})
        msgs.append({'role': 'user', 'content': [{'type': 'text', 'text': f'Output ONLY JSON: {{"pick": <integer 1..{max_id}>, "reason": "short"}}'}]})
    return 0, ''


def main():
    idx_list = [int(x) for x in sys.argv[1].replace(' ', '').split(',') if x.strip()]
    anno_path = sys.argv[2] if len(sys.argv) > 2 else '/root/anno_250_with_gt.json'
    anno = {a['idx']: a for a in json.load(open(anno_path, encoding='utf-8'))}

    from agent.client import Client
    from agent.tools.sub_tools import load_extrinsics
    client = Client(os.environ.get('RC_MODEL', 'api:qwen3.5-35b-a3b'))

    os.makedirs(IMGDIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fout = open(OUT, 'w', encoding='utf-8')
    cache = {}
    f_badge = load_font(22)

    for n, idx in enumerate(idx_list, 1):
        try:
            a = anno[idx]
            scene, oid, desc = a['scene_id'], int(a['object_id']), a['description']
            if scene not in cache:
                cache.clear()
                cache[scene] = load_scene_bundle(scene)
            sb = cache[scene]
            inst, info, axis = sb['inst'], sb['info'], sb['axis']
            if oid not in inst:
                fout.write(json.dumps({'idx': idx, 'skip': 'oid_missing'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            key = inst[oid]['label'].lower().split()[0]
            siblings = [i for i, v in inst.items() if i != oid and v['label'].lower().split()[0] == key]
            cand_ids = sorted([oid] + siblings[:7])
            if len(cand_ids) < 2:
                fout.write(json.dumps({'idx': idx, 'skip': 'single_instance'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            frames = sorted(glob.glob(os.path.join(FRAMES_ROOT, scene, '*.jpg')))
            step = max(1, len(frames) // 24)
            frame_cands = []
            best = None
            for f in frames[::step][:24]:
                ext = f.replace('.jpg', '.txt')
                if not os.path.exists(ext):
                    continue
                T = load_extrinsics(ext)
                if hasattr(T, 'cpu'):
                    T = T.cpu().numpy()
                T = np.asarray(T, float)
                if not np.isfinite(T).all():
                    continue
                projs, vis, tot = {}, 0, 0
                for cid in cand_ids:
                    u, v = project_raw(inst[cid]['pts_raw'], T, info)
                    projs[cid] = (u, v)
                    if len(u) >= 30:
                        vis += 1
                    tot += min(len(u), 400)
                if len(projs[oid][0]) < 30:
                    continue
                rec_f = {'f': f, 'T': T, 'projs': projs, 'vis': vis, 'tot': tot}
                frame_cands.append(rec_f)
                if best is None or (vis, tot) > (best['vis'], best['tot']):
                    best = rec_f

            if best is None or best['vis'] < 2:
                fout.write(json.dumps({'idx': idx, 'skip': 'gt_not_rendered'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            order = [cid for cid in cand_ids if len(best['projs'][cid][0]) >= 30]
            if len(order) < 2 or oid not in order:
                fout.write(json.dumps({'idx': idx, 'skip': 'gt_not_rendered'}, ensure_ascii=False) + '\n')
                fout.flush()
                continue

            # 选择互补视角 View 2：在其余帧里最大化（与 View 1 相机位移 + 朝向夹角）同时至少可见 2 个 order 内候选
            cam1_pos, fwd1, _ = compute_heading_basis(best['T'], axis)
            best2, best2_score = None, -1.0
            for fc in frame_cands:
                if fc['f'] == best['f']:
                    continue
                vis_ord = sum(1 for cid in order if len(fc['projs'][cid][0]) >= 25)
                if vis_ord < 2:
                    continue
                cam2_pos, fwd2, _ = compute_heading_basis(fc['T'], axis)
                disp = float(np.linalg.norm(cam2_pos[:2] - cam1_pos[:2]))
                cos_ang = float(np.clip(np.dot(fwd1, fwd2), -1.0, 1.0))
                ang_div = 1.0 - cos_ang  # 0..2
                score = vis_ord * 1.5 + min(disp, 2.5) + 1.5 * ang_div
                if score > best2_score:
                    best2_score, best2 = score, fc

            fp1_img, _ = render_fp_view(best['f'], best['projs'], order, f_badge)
            fp1_path = os.path.join(IMGDIR, f'q{idx:03d}_fp1.jpg')
            fp1_img.save(fp1_path, quality=92)

            fp2_path, vis2 = None, []
            if best2 is not None:
                fp2_img, vis2 = render_fp_view(best2['f'], best2['projs'], order, f_badge)
                fp2_path = os.path.join(IMGDIR, f'q{idx:03d}_fp2.jpg')
                fp2_img.save(fp2_path, quality=92)

            bev_img = render_heading_bev(
                sb['pts_aligned'], sb['cols_u8'], inst, order, key, best['T'], axis, size=800
            )
            bev_path = os.path.join(IMGDIR, f'q{idx:03d}_hbev.jpg')
            bev_img.save(bev_path, quality=92)

            spatial_table = build_enhanced_spatial_table(
                sb['pts_aligned'], inst, order, best['T'], axis
            )

            pick, why = ask_b5(client, fp1_path, fp2_path, vis2, bev_path, spatial_table, desc, len(order))
            gt_pos = order.index(oid) + 1
            ok = (pick == gt_pos)
            rec = {
                'idx': idx,
                'model': os.environ.get('RC_MODEL', 'api:qwen3.5-35b-a3b'),
                'cls': inst[oid]['label'],
                'frame1': os.path.basename(best['f']),
                'frame2': os.path.basename(best2['f']) if best2 else None,
                'n_cand': len(order),
                'random_p': round(1.0 / len(order), 4),
                'pick': pick,
                'gt_pos': gt_pos,
                'ok': bool(ok),
                'why': why,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fout.flush()
            print(f"[b5] {n}/{len(idx_list)} idx={idx} 候选={len(order)} 选={pick} GT={gt_pos} "
                  f"{'✅' if ok else '❌'} | {why[:44]}", flush=True)
            if n > 5:
                for p_rm in (fp1_path, fp2_path, bev_path):
                    if p_rm:
                        try:
                            os.remove(p_rm)
                        except Exception:
                            pass
        except Exception as e:
            import traceback
            print(f'[b5] idx={idx} 异常: {e}', flush=True)
            traceback.print_exc()

    fout.close()
    print('[b5] DONE', flush=True)


if __name__ == '__main__':
    main()
