# -*- coding: utf-8 -*-
"""里程碑 2：证伪门控 3D 空间核验器（Falsification-Gated 3D Spatial Verification）

针对双路径空间分歧样本（IoU(TAB-Base, E2E) < 0.30），解决无先验对称盲选在 4:1 先验下的误杀问题：
  1. 广角上下文原色对比图（Image 3）：为 Primary(#1) 与 Challenger(#2) 各自挑出最清晰 RGB 帧，
     以 2.4x 广角边距裁剪并排呈现，完整保留周围桌/门/窗/白板等局部语义地标且不涂色遮挡原色；
  2. 同步提供 Image 1（最佳共视第一人称）+ Image 2（纯 RGB-D 彩色 Heading-Up BEV）+ 3D 空间表；
  3. 非对称证伪门控协议（Default-Hold + Falsification）：
     - Primary (#1) 为默认保留提案；
     - 仅当思考模式 VLM 明确证伪 Primary（primary_valid=false）、确证 Challenger（challenger_valid=true）
       且给出高置信度（flip_confidence="high"）时，才触发翻转至 Challenger (#2)。
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

TAB = os.environ.get('TAB_DIR', '/root/autodl-tmp/tab-agent')
sys.path.insert(0, TAB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_our_method_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
if _our_method_root not in sys.path:
    sys.path.insert(0, _our_method_root)
from our_method.view_consensus import project_aligned_to_frame  # noqa: E402
from gt_b4_harness import (  # noqa: E402
    COLORS,
    load_font,
    render_heading_bev,
    build_spatial_table,
)
from dual_path_arbitrate import (  # noqa: E402
    iou_3d,
    crop_points_in_bbox,
    load_scene_bundle,
)


def render_wide_context_pair(pts_1, pts_2, frames_meta, axis_inv, info, img_cache, out_path):
    """为候选 #1 (Primary) 和 #2 (Challenger) 渲染 2.4x 广角上下文无遮挡原色对比图。"""
    cell_w, cell_h = 400, 360
    canvas = Image.new('RGB', (cell_w * 2, cell_h + 28), (18, 18, 18))
    d_top = ImageDraw.Draw(canvas)
    f_hdr = load_font(14)
    f_tag = load_font(20)
    d_top.text(
        (8, 6),
        "Wide-Context True-Color Comparison: Left = #1 (Primary Proposal), Right = #2 (Challenger Proposal)",
        fill=(235, 235, 235),
        font=f_hdr,
    )

    pair_colors = [(0, 220, 90), (255, 70, 70)]  # #1 绿框, #2 红框
    pair_labels = ["#1 Primary", "#2 Challenger"]

    for idx_c, pts in enumerate((pts_1, pts_2)):
        best_cnt = -1
        best_box = None
        best_rgb_p = None
        for fm in frames_meta:
            u, v, _ = project_aligned_to_frame(pts, fm['T_d2w'], axis_inv, info, depth_m=fm['depth_m'])
            if len(u) > best_cnt:
                best_cnt = len(u)
                best_rgb_p = fm['rgb_path']
                if len(u) >= 5:
                    best_box = (int(u.min()), int(v.min()), int(u.max()), int(v.max()))

        ox, oy = idx_c * cell_w, 28
        bcol = pair_colors[idx_c]

        if best_rgb_p is not None and best_box is not None:
            im = img_cache.get(best_rgb_p)
            if im is None:
                im = Image.open(best_rgb_p).convert('RGB')
                img_cache[best_rgb_p] = im
            W, H = im.size
            x0, y0, x1, y1 = best_box
            bw, bh = max(24, x1 - x0), max(24, y1 - y0)
            # 2.4x 广角上下文（单边外扩 0.7x + 48px），清晰保留周边地标物体
            pad_x = int(bw * 0.70) + 48
            pad_y = int(bh * 0.70) + 48
            cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
            crop = im.crop((cx0, cy0, cx1, cy1))
            cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
            scale = min((cell_w - 8) / cw, (cell_h - 8) / ch)
            nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
            crop_rs = crop.resize((nw, nh), Image.BILINEAR)
            bx0 = int((x0 - cx0) * scale)
            by0 = int((y0 - cy0) * scale)
            bx1 = int((x1 - cx0) * scale)
            by1 = int((y1 - cy0) * scale)
            dc = ImageDraw.Draw(crop_rs)
            dc.rectangle([bx0, by0, bx1, by1], outline=bcol, width=3)
            px = ox + (cell_w - nw) // 2
            py = oy + (cell_h - nh) // 2
            canvas.paste(crop_rs, (px, py))

        d_cell = ImageDraw.Draw(canvas)
        d_cell.rectangle([ox + 1, oy + 1, ox + cell_w - 2, oy + cell_h - 2], outline=bcol, width=2)
        d_cell.rectangle([ox + 4, oy + 4, ox + 150, oy + 32], fill=(0, 0, 0), outline=bcol, width=2)
        d_cell.text((ox + 10, oy + 6), pair_labels[idx_c], fill=(255, 255, 0), font=f_tag)

    canvas.save(out_path, quality=92)
    return out_path


def parse_verify_json(out):
    """稳健解析证伪门控 JSON，异常时默认保守保留 Primary (#1)。"""
    default = {
        'primary_valid': True,
        'challenger_valid': False,
        'flip_confidence': 'low',
        'pick': 1,
        'reason': '',
    }
    if not out:
        return default
    for m in reversed(list(re.finditer(r'\{[^{}]*\}', out, re.S))):
        try:
            d = json.loads(m.group(0))
            if 'pick' in d or 'primary_valid' in d:
                pv = bool(d.get('primary_valid', True))
                cv = bool(d.get('challenger_valid', False))
                conf = str(d.get('flip_confidence', 'low')).strip().lower()
                if conf not in ('high', 'medium', 'low'):
                    conf = 'low'
                pk = int(d.get('pick', 1))
                pk = 2 if pk == 2 else 1
                return {
                    'primary_valid': pv,
                    'challenger_valid': cv,
                    'flip_confidence': conf,
                    'pick': pk,
                    'reason': str(d.get('reason', ''))[:100],
                }
        except Exception:
            continue
    return default


def ask_falsification_verify(client, fp_path, bev_path, wide_path, spatial_table, desc):
    sys_p = (
        "You are a strict 3D visual grounding verifier performing FALSIFICATION-GATED VERIFICATION.\n"
        "Candidate 1 is the Primary Proposal (default-keep, usually more reliable unless clearly wrong).\n"
        "Candidate 2 is the Challenger Proposal from a multi-view clustering path.\n"
        "You are given:\n"
        "1) Image 1: First-person camera view showing Candidate 1 and Candidate 2.\n"
        "2) Image 2: Heading-Up Top-Down BEV map of the colored RGB-D room (Camera faces STRAIGHT UP; Left=Left, Right=Right).\n"
        "3) Image 3: Wide-Context True-Color Comparison (Left=#1 Primary in green box, Right=#2 Challenger in red box) "
        "preserving surrounding furniture/landmarks without mask overlay.\n"
        "4) 3D Spatial Summary with exact camera-frame left/right order, distance, size, and height above floor.\n\n"
        "DECISION RULE (CONSERVATIVE):\n"
        "- Only flip to Candidate 2 with flip_confidence=\"high\" if you have CLEAR, UNAMBIGUOUS evidence that "
        "Candidate 1 VIOLATES the query (wrong object type, wrong color/size, or wrong 3D spatial side/landmark) "
        "AND Candidate 2 clearly satisfies ALL visual and 3D spatial constraints.\n"
        "- If both seem plausible, or the view is ambiguous/occluded, KEEP Candidate 1 (flip_confidence=\"low\" or \"medium\").\n\n"
        "Return ONLY compact JSON:\n"
        "{\"primary_valid\": true/false, \"challenger_valid\": true/false, \"flip_confidence\": \"high\"|\"medium\"|\"low\", \"pick\": 1 or 2, \"reason\": \"<under 18 words>\"}"
    )
    content = [
        {'type': 'text', 'text': 'Image 1 (First-Person Co-Visible View):'},
        {'type': 'image', 'image': fp_path},
        {'type': 'text', 'text': 'Image 2 (Heading-Up Colored RGB-D BEV, Camera Faces UP):'},
        {'type': 'image', 'image': bev_path},
        {'type': 'text', 'text': 'Image 3 (Wide-Context True-Color Comparison: Left=#1 Primary, Right=#2 Challenger):'},
        {'type': 'image', 'image': wide_path},
        {'type': 'text', 'text': spatial_table + f'\n\nTarget Description: "{desc}"\nReturn ONLY JSON.'},
    ]
    msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': sys_p}]},
        {'role': 'user', 'content': content},
    ]
    out = client.response(msgs)
    return parse_verify_json(out)


def verify_pair(idx, scene, desc, bbox_a, bbox_b, sc_data, client, out_img_dir):
    t0 = time.time()
    info = sc_data['info']
    axis = sc_data['axis']
    axis_inv = sc_data['axis_inv']
    frames_meta = sc_data['frames_meta']
    pts_scene = sc_data['pts_scene']
    cols_scene = sc_data['cols_scene']

    pts_1 = crop_points_in_bbox(pts_scene, bbox_a)
    pts_2 = crop_points_in_bbox(pts_scene, bbox_b)
    inst_dict = {
        1: {'label': 'candidate', 'pts_aligned': pts_1},
        2: {'label': 'candidate', 'pts_aligned': pts_2},
    }
    order = [1, 2]

    best_frame = None
    for fm in frames_meta:
        projs, vis_cnt, tot_pts = {}, 0, 0
        for cid in order:
            u, v, _ = project_aligned_to_frame(inst_dict[cid]['pts_aligned'], fm['T_d2w'], axis_inv, info, depth_m=fm['depth_m'])
            projs[cid] = (u, v)
            if len(u) >= 15:
                vis_cnt += 1
            tot_pts += min(len(u), 400)
        if best_frame is None or (vis_cnt, tot_pts) > (best_frame['vis'], best_frame['tot']):
            best_frame = {'rgb_path': fm['rgb_path'], 'T': fm['T_d2w'], 'projs': projs, 'vis': vis_cnt, 'tot': tot_pts}

    f_badge = load_font(22)
    base_img = sc_data['img_cache'].get(best_frame['rgb_path'])
    if base_img is None:
        base_img = Image.open(best_frame['rgb_path']).convert('RGB')
        sc_data['img_cache'][best_frame['rgb_path']] = base_img
    over = base_img.copy()
    dr = ImageDraw.Draw(over)
    for i, cid in enumerate(order):
        u, v = best_frame['projs'][cid]
        if len(u) < 15:
            continue
        c = COLORS[i % len(COLORS)]
        for du in range(-1, 2):
            for dv in range(-1, 2):
                dr.point(list(zip((u + du).tolist(), (v + dv).tolist())), fill=c)
        dr.rectangle([int(u.min()), int(v.min()), int(u.max()), int(v.max())], outline=c, width=3)
    fp_img = Image.blend(base_img, over, 0.45)
    d2 = ImageDraw.Draw(fp_img)
    for i, cid in enumerate(order):
        u, v = best_frame['projs'][cid]
        if len(u) < 15:
            continue
        tx, ty = float(u.mean()), float(np.percentile(v, 5))
        d2.rectangle([tx - 16, ty - 16, tx + 16, ty + 16], fill=(0, 0, 0))
        d2.text((tx - 8, ty - 12), str(i + 1), fill=(255, 255, 0), font=f_badge)

    os.makedirs(out_img_dir, exist_ok=True)
    fp_path = os.path.join(out_img_dir, f'fgv_q{idx:03d}_fp.jpg')
    bev_path = os.path.join(out_img_dir, f'fgv_q{idx:03d}_hbev.jpg')
    wide_path = os.path.join(out_img_dir, f'fgv_q{idx:03d}_wide.jpg')
    fp_img.save(fp_path, quality=92)

    bev_img = render_heading_bev(pts_scene, cols_scene, inst_dict, order, 'candidate', best_frame['T'], axis, size=800)
    bev_img.save(bev_path, quality=92)

    render_wide_context_pair(pts_1, pts_2, frames_meta, axis_inv, info, sc_data['img_cache'], wide_path)
    spatial_table = build_spatial_table(pts_scene, inst_dict, order, 'candidate', best_frame['T'], axis)

    res = ask_falsification_verify(client, fp_path, bev_path, wide_path, spatial_table, desc)
    return res, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base_jsonl', default='/root/autodl-tmp/results_full250/results.jsonl')
    ap.add_argument('--e2e_jsonl', default='/root/autodl-tmp/e2e_results/results_e2e_full250_v21.jsonl')
    ap.add_argument('--scene_dir', default='/root/autodl-tmp/scannet-dataset')
    ap.add_argument('--frames_dir', default='/root/autodl-tmp/scannet-frames')
    ap.add_argument('--model', default='api:qwen3.5-35b-a3b')
    ap.add_argument('--ov_thresh', type=float, default=0.30)
    ap.add_argument('--out', default='/root/autodl-tmp/e2e_results/results_fgv250.jsonl')
    ap.add_argument('--img_dir', default='/root/autodl-tmp/e2e_results/imgs_fgv')
    args = ap.parse_args()

    from agent.client import Client

    base = {int(r['idx']): r for r in (json.loads(l) for l in open(args.base_jsonl, encoding='utf-8') if l.strip())}
    e2e = {int(r['idx']): r for r in (json.loads(l) for l in open(args.e2e_jsonl, encoding='utf-8') if l.strip())}
    idxs = sorted(set(base) & set(e2e))

    dis_list = []
    for i in idxs:
        pb = base[i].get('pred_bbox')
        pe = e2e[i].get('pred_bbox')
        pb = pb if (pb and len(pb) == 6) else None
        pe = pe if (pe and len(pe) == 6) else None
        if pb and pe and iou_3d(pb, pe) < args.ov_thresh:
            dis_list.append((base[i]['scene_id'], i, pb, pe))
    dis_list.sort(key=lambda x: (x[0], x[1]))

    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    done.add(int(json.loads(line)['idx']))
    print(f"[fgv] 总分歧样本={len(dis_list)} 条（ov<{args.ov_thresh}），已完成跳过={len(done)} 条", flush=True)

    client = Client(args.model)
    scene_cache = {}
    fout = open(args.out, 'a', encoding='utf-8')

    for k, (scene, idx, pb, pe) in enumerate(dis_list, 1):
        if idx in done:
            continue
        if scene not in scene_cache:
            scene_cache.clear()
            scene_cache[scene] = load_scene_bundle(scene, args.scene_dir, args.frames_dir, k_frames=24)
        sc_data = scene_cache[scene]
        desc = base[idx].get('query', '')
        gt = base[idx]['gt_bbox']
        iou_a = float(base[idx]['iou'])
        iou_b = float(e2e[idx]['pred_iou'])

        for _att in range(3):
            try:
                res, dt = verify_pair(idx, scene, desc, pb, pe, sc_data, client, args.img_dir)
                flip = (
                    (not res['primary_valid'])
                    and res['challenger_valid']
                    and res['flip_confidence'] == 'high'
                    and res['pick'] == 2
                )
                chosen = pe if flip else pb
                chosen_iou = iou_3d(gt, chosen)
                rec = {
                    'idx': idx,
                    'scene_id': scene,
                    'type': base[idx].get('type', 'unknown'),
                    'n_clusters': int(e2e[idx].get('n_clusters', 0)),
                    'ov': round(iou_3d(pb, pe), 4),
                    'primary_valid': res['primary_valid'],
                    'challenger_valid': res['challenger_valid'],
                    'flip_confidence': res['flip_confidence'],
                    'pick': res['pick'],
                    'flipped': flip,
                    'iou_base': round(iou_a, 4),
                    'iou_e2e': round(iou_b, 4),
                    'iou_fgv': round(chosen_iou, 4),
                    'why': res['reason'],
                    'elapsed_s': dt,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                fout.flush()
                print(
                    f"[fgv] {k}/{len(dis_list)} idx={idx:3d} ({rec['type'][:4]}) flip={int(flip)} "
                    f"(pv={int(res['primary_valid'])} cv={int(res['challenger_valid'])} {res['flip_confidence'][:3]}) "
                    f"base={iou_a:.3f} e2e={iou_b:.3f} -> fgv={chosen_iou:.3f} {dt}s",
                    flush=True,
                )
                if k > 12:
                    for suf in ('_fp.jpg', '_hbev.jpg', '_wide.jpg'):
                        p_rm = os.path.join(args.img_dir, f'fgv_q{idx:03d}{suf}')
                        if os.path.exists(p_rm):
                            try:
                                os.remove(p_rm)
                            except Exception:
                                pass
                break
            except Exception as e:
                print(f"[fgv] idx={idx} 第{_att+1}次异常: {e}", flush=True)
                if _att < 2:
                    time.sleep(5)
    fout.close()
    print("[fgv] DONE", flush=True)


if __name__ == '__main__':
    main()
