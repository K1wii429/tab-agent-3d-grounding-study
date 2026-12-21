"""Offline regressions for R1, local vLLM routing, profiling and paired frontend runs."""
import ast
import base64
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

CLOUD = Path(__file__).resolve().parent
AGENT = Path(os.environ['TAB_DIR']) if os.environ.get('TAB_DIR') else (
    CLOUD.parent / 'TAB-Agent' if (CLOUD.parent / 'TAB-Agent').exists() else CLOUD.parent / 'tab-agent'
)
sys.path[:0] = [str(CLOUD), str(AGENT)]

from agent.tools import view_consensus as vc

# The B4 module imports Open3D for scene loading. No scene loader is needed here.
with mock.patch.dict(sys.modules, {'open3d': mock.MagicMock()}):
    import gt_b4_harness as b4
    import e2e_harness_eval as e2e
    import run_r7_frontend_ablation as r7


class ClientTests(unittest.TestCase):
    def _request(self, base, content, model):
        env = {
            'DASHSCOPE_BASE_URL': base, 'DASHSCOPE_API_KEY': 'EMPTY',
            'TAB_THINKING': '0', 'TAB_API_MAX_TOKENS': '1024',
            'TAB_IMG_MAX_SIDE': '640', 'TAB_FORCE_MULTI_IMAGE': '1',
            'TAB_GEN_TEMPERATURE': '0',
        }
        deps = {name: mock.MagicMock() for name in ('torch', 'transformers', 'qwen_vl_utils')}
        with mock.patch.dict(os.environ, env), mock.patch.dict(sys.modules, deps), \
                mock.patch.object(urllib.request, 'urlopen') as urlopen:
            # API_BASE is resolved at import time. Load an isolated copy each time.
            spec = importlib.util.spec_from_file_location('agent.client', AGENT / 'agent' / 'client.py')
            client = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(client)
            urlopen.return_value.__enter__.return_value.read.return_value = (
                b'{"choices":[{"message":{"content":"ok"}}]}'
            )
            output = client.Client('api:' + model)._response_api([{'role': 'user', 'content': content}])
            self.assertEqual(output, 'ok')
            urlopen.assert_called_once()
            req = urlopen.call_args.args[0]
            return req.full_url, json.loads(req.data)

    def test_t10_confounds_reach_request_and_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input.jpg'
            Image.new('RGB', (1600, 900)).save(path)
            _, body = self._request('https://example.invalid/v1',
                                    [{'type': 'image', 'image': str(path)}], 'qwen3.5-35b-a3b')
        self.assertIs(body['enable_thinking'], False)
        self.assertEqual(body['max_tokens'], 1024)
        self.assertEqual(body['temperature'], 0)
        url = body['messages'][0]['content'][0]['image_url']['url']
        header, payload = url.split(',', 1)
        self.assertEqual(header, 'data:image/jpeg;base64')
        with Image.open(io.BytesIO(base64.b64decode(payload))) as img:
            self.assertEqual(img.format, 'JPEG')
            self.assertEqual(img.size, (640, 360))

    def test_t11_environment_finally(self):
        keys = ('TAB_THINKING', 'TAB_API_MAX_TOKENS')
        for func, args, limit in ((e2e.parse_query_targets, ('a chair',), '256'),
                                  (b4.ask_single_cluster_verify, ('unused.jpg', 'a chair'), '128')):
            tree = ast.parse(inspect.getsource(func))
            guards = [n for n in ast.walk(tree) if isinstance(n, ast.Try) and n.finalbody
                      and any(isinstance(x, ast.Attribute) and x.attr == 'response'
                              for statement in n.body for x in ast.walk(statement))]
            self.assertEqual(len(guards), 1)
            final = ast.dump(ast.Module(body=guards[0].finalbody, type_ignores=[]))
            for key in keys:
                self.assertIn(key, final)

            for initial in (('1', '4096'), (None, None)):
                for fail in (False, True):
                    with self.subTest(func=func.__name__, initial=initial, fail=fail), \
                            mock.patch.dict(os.environ):
                        for key, value in zip(keys, initial):
                            if value is None:
                                os.environ.pop(key, None)
                            else:
                                os.environ[key] = value

                        def respond(messages):
                            self.assertEqual(tuple(os.environ.get(k) for k in keys), ('0', limit))
                            if fail:
                                raise RuntimeError('mock failure')
                            return '{"target_class":"chair","match_quality":"strong"}'

                        client = mock.Mock()
                        client.response.side_effect = respond
                        if fail:
                            with self.assertRaisesRegex(RuntimeError, 'mock failure'):
                                func(client, *args)
                        else:
                            func(client, *args)
                        client.response.assert_called_once()
                        self.assertEqual(tuple(os.environ.get(k) for k in keys), initial)

    def test_t12_vllm_exact_url(self):
        model = 'Qwen/Qwen3-VL-32B-Instruct'
        url, body = self._request('http://127.0.0.1:8000/v1', 'hello', model)
        self.assertEqual(url, 'http://127.0.0.1:8000/v1/chat/completions')
        self.assertEqual(body['model'], model)


class ProfileTests(unittest.TestCase):
    def test_t13_manifest_and_output_opt_in(self):
        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = False
        deps = {'torch': torch, 'transformers': mock.MagicMock(), 'agent.client': mock.MagicMock()}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, deps):
            anno = Path(tmp) / 'input.json'
            anno.write_text('[{"idx":1,"scene_id":"s","description":"chair"}]', encoding='utf-8')
            path = Path(tmp) / 'out.jsonl'
            cli = ['eval', '--anno', str(anno), '--out', str(path)]
            manifest = Path(str(path) + '.manifest.json')
            with mock.patch.object(sys, 'argv', cli), \
                    mock.patch.object(e2e, 'run_single_query_e2e', return_value={'idx': 1}):
                e2e.main()
            cfg = json.loads(manifest.read_text(encoding='utf-8'))['cfg']
            self.assertEqual(len(cfg), 52)
            self.assertNotIn('profile_stages', cfg)
            row = json.loads(path.read_text(encoding='utf-8'))
            self.assertNotIn('stage_timings', row)
            self.assertNotIn('peak_vram_mb', row)
            torch.cuda.is_available.assert_not_called()
            with mock.patch.object(sys, 'argv', cli + ['--profile_stages']):
                with self.assertRaisesRegex(RuntimeError, 'run_id'):
                    e2e.main()
            with mock.patch.object(sys, 'argv', cli + ['--allow_legacy_resume', '--profile_stages']):
                e2e.main()
            profiled = Path(tmp) / 'profiled.jsonl'
            with mock.patch.object(sys, 'argv', cli[:-1] + [str(profiled), '--profile_stages']), \
                    mock.patch.object(e2e, 'run_single_query_e2e', return_value={'idx': 1}):
                e2e.main()
            prof_cfg = json.loads(Path(str(profiled) + '.manifest.json').read_text(encoding='utf-8'))['cfg']
            self.assertEqual(prof_cfg, dict(cfg, profile_stages=True))
            self.assertIn('stage_timings', json.loads(profiled.read_text(encoding='utf-8')))

    def test_t14_exclusive_nested_stage_and_exception(self):
        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = False

        @e2e._profile_query
        def query():
            def refine():
                with self.assertRaises(ValueError):
                    e2e._stage_call('sam3', int, 'bad')
            e2e._stage_call('core_refine', refine)
            return {}

        with mock.patch.dict(sys.modules, {'torch': torch}), \
                mock.patch.object(e2e.time, 'perf_counter', side_effect=[0., 1., 2., 5., 7., 8.]):
            self.assertEqual(query(), {})
            row = query(profile_stages=True)
        self.assertIsNone(row['peak_vram_mb'])
        torch.cuda.synchronize.assert_not_called()
        self.assertIsNone(e2e._active_profiler.get())
        timings = row['stage_timings']
        self.assertEqual(timings['t_sam3_s'], 3.0)
        self.assertEqual(timings['t_core_refine_s'], 3.0)
        self.assertEqual(timings['unattributed_s'], 2.0)
        self.assertEqual(timings['query_total_s'], 8.0)
        self.assertTrue(all(isinstance(t, float) and t >= 0 for t in timings.values()))
        self.assertLessEqual(sum(v for k, v in timings.items() if k.startswith('t_')),
                             timings['query_total_s'] + 1e-3)

    def test_t15_cuda_opt_in_and_early_return(self):
        torch = mock.MagicMock()
        torch.cuda.is_available.return_value = True
        torch.cuda.max_memory_allocated.return_value = 3 * 1024**2
        deps = {name: mock.MagicMock() for name in (
            'agent.tools.diag_candidates', 'agent.tools.sub_tools', 'datasets.scanref')}
        deps['torch'] = torch
        cache = {'s': {'info': {}, 'axis': np.eye(4), 'all_triples': [],
                       'anchor_triples': [], 'jpgs': []}}
        args = (1, 's', 'chair', None, None, None, None, '', '', '', cache)
        options = dict(parsed_override={'target_cls': 'chair'}, oracle_only=True,
                       fallback_coarse_frames=0)
        with mock.patch.dict(sys.modules, deps), \
                mock.patch.object(e2e, 'scan_class_clusters', return_value=([], [])):
            row = e2e.run_single_query_e2e(*args, **options)
            self.assertNotIn('stage_timings', row)
            self.assertNotIn('peak_vram_mb', row)
            torch.cuda.is_available.assert_not_called()
            profiled = e2e.run_single_query_e2e(*args, profile_stages=True, **options)
        self.assertEqual(profiled['status'], 'no_clusters')
        self.assertEqual(profiled['peak_vram_mb'], 3.0)
        self.assertEqual(len(profiled['stage_timings']), 8)
        torch.cuda.reset_peak_memory_stats.assert_called_once()
        torch.cuda.max_memory_allocated.assert_called_once()
        torch.cuda.synchronize.assert_called()


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.info = dict(colorWidth=32, colorHeight=32, fx_color=20, fy_color=20,
                         mx_color=16, my_color=16, fx_depth=20, fy_depth=20,
                         mx_depth=16, my_depth=16)
        self.axis = np.eye(4)
        pts = np.array([[x * .03, y * .03, 2 + z * .03]
                        for x in range(4) for y in range(4) for z in range(2)])
        self.nodes = [dict(frame_idx=i, local_id=0, pts=pts.copy(), score=0.9) for i in range(2)]
        self.frames = [dict(T_d2w=np.eye(4), label_map=np.zeros((32, 32), dtype=np.int32),
                            depth_m=np.full((32, 32), 2.0)) for _ in range(3)]
        self.args = (self.nodes, self.frames, self.axis, self.info)
        clean = mock.patch.object(vc, '_clean_instance_points', side_effect=lambda pts, **kw: pts)
        clean.start()
        self.addCleanup(clean.stop)

    def test_t16_frozen_defaults_and_same_frame_mutex(self):
        defaults = dict(use_mutex=True, use_depth_buffer=True, consensus_mode='label_map')
        scores, counts = vc.compute_view_consensus_matrix(*self.args)
        np.testing.assert_array_equal(scores, np.ones((2, 2)))
        np.testing.assert_array_equal(counts, [[0, 3], [3, 0]])
        for old, explicit in zip((scores, counts), vc.compute_view_consensus_matrix(*self.args, **defaults)):
            np.testing.assert_array_equal(old, explicit)
        old = vc.cluster_masks_view_consensus(*self.args)
        explicit = vc.cluster_masks_view_consensus(*self.args, **defaults)
        self.assertEqual(len(old), 1)
        self.assertEqual(len(explicit), 1)
        for key in old[0]:
            np.testing.assert_array_equal(old[0][key], explicit[0][key])

        self.nodes[1].update(frame_idx=0, local_id=1)
        self.assertEqual(vc.compute_view_consensus_matrix(*self.args)[0][0, 1], 0)
        self.assertAlmostEqual(vc.compute_view_consensus_matrix(*self.args, use_mutex=False)[0][0, 1],
                               2 / 3, places=6)
        self.assertEqual(len(vc.cluster_masks_view_consensus(*self.args)), 2)
        self.assertEqual(len(vc.cluster_masks_view_consensus(*self.args, use_mutex=False)), 1)
        # Disable the linkage path to exercise the second, deduplication gate alone.
        for mutex, expected in ((True, 2), (False, 1)):
            clusters = vc.cluster_masks_view_consensus(
                *self.args, min_covis=4, dedup_iou=0.9, use_mutex=mutex)
            self.assertEqual(len(clusters), expected)

    def test_t17_containment_checks_source_masks_directly(self):
        # Half of the visible points land on each label. Label 1 wins the
        # first-seen tie, but the source mask 0 also exceeds the 45% cutoff.
        self.frames[0]['label_map'][:, :17] = 1
        args = (self.nodes, self.frames[:2], self.axis, self.info)
        self.assertEqual(vc.compute_view_consensus_matrix(*args)[0][0, 1], 0.5)
        scores, _ = vc.compute_view_consensus_matrix(*args, consensus_mode='containment')
        self.assertEqual(scores[0, 1], 1.0)

    def test_t17_depth_occlusion_and_containment(self):
        for frame in self.frames:
            frame['depth_m'].fill(1.0)
        self.assertEqual(vc.compute_view_consensus_matrix(*self.args)[1][0, 1], 0)
        self.assertEqual(vc.compute_view_consensus_matrix(
            *self.args, use_depth_buffer=False, two_sided_depth=True)[1][0, 1], 3)
        self.assertEqual(len(vc.cluster_masks_view_consensus(*self.args)), 2)
        self.assertEqual(len(vc.cluster_masks_view_consensus(*self.args, use_depth_buffer=False)), 1)
        for frame in self.frames:
            frame['depth_m'].fill(2.0)
        # Both nodes carry ID 0. A failed reverse projection in a source
        # view must not be counted just because the source observes itself.
        self.frames[0]['label_map'].fill(-1)
        self.nodes[1]['pts'][:, 0] += .3
        self.frames[2]['label_map'][:, 18:] = 2
        normal, _ = vc.compute_view_consensus_matrix(*self.args)
        scores, counts = vc.compute_view_consensus_matrix(*self.args, consensus_mode='containment')
        self.assertEqual(counts[0, 1], 3)
        self.assertAlmostEqual(normal[0, 1], 1 / 3, places=6)
        self.assertAlmostEqual(scores[0, 1], 2 / 3, places=6)
        np.testing.assert_array_equal(scores, scores.T)
        self.assertTrue(np.all((0 <= scores) & (scores <= 1)))
        self.assertEqual(len(vc.cluster_masks_view_consensus(*self.args, consensus_mode='containment')), 1)
        for func in (vc.compute_view_consensus_matrix, vc.cluster_masks_view_consensus):
            with self.assertRaises(ValueError):
                func(*self.args, consensus_mode='unknown')


class FrontendTests(unittest.TestCase):
    def test_t18_equal_budgets_and_sampling(self):
        gt = [0, 0, 0, 1, 1, 1]
        miss = [2, 2, 2, 1, 1, 1]
        ids = r7.uniform_frame_ids(11, 3)
        self.assertEqual(ids, [0, 5, 10])
        self.assertEqual(r7.uniform_frame_ids(2, 48), [0, 1])
        self.assertEqual(r7.uniform_frame_ids(0, 24), [])
        for k in (12, 24, 48):
            self.assertEqual(r7.uniform_frame_ids(101, k), np.rint(np.linspace(0, 100, k)).tolist())
        boxes = {'a': [miss] * 5 + [gt] * 12, 'b': [gt] + [miss] * 4}
        min_c, scores = r7.oracle_metrics(boxes, gt, ids)
        self.assertEqual(min_c, 5)
        self.assertEqual(scores['a']['oracle_iou_at_k'], {'5': 0., '10': 1., '14': 1.})
        self.assertEqual(scores['a']['oracle_iou'], 1.)
        self.assertEqual(len(scores['a']['top14_bboxes']), 14)
        self.assertEqual(scores['a']['oracle_iou_eq_min'], 0.)
        self.assertEqual(scores['b']['oracle_iou_eq_min'], 1.)
        self.assertEqual(scores['b']['frame_ids'], ids)
        boxes['c'] = []
        self.assertEqual(r7.oracle_metrics(boxes, gt, ids)[1]['b']['oracle_iou_eq_min'], 0.)
        self.assertIsNone(r7.oracle_metrics(boxes, None, ids)[1]['a']['oracle_iou'])

    def test_t19_cached_parse_is_strict(self):
        annotations = [{'idx': 1, 'object_name': 'Chair', 'description': 'a chair'}]
        self.assertEqual(r7._targets(annotations, None), {1: 'chair'})
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache.jsonl'
            cache.write_text('{"idx":1,"target_cls":"seat"}\n', encoding='utf-8')
            self.assertEqual(r7._targets(annotations, cache), {1: 'seat'})
            for content in ('', '{"idx":2}', '{"idx":1,"target_cls":""}',
                            '{"idx":1,"target_cls":"seat","description_sha256":"wrong"}'):
                cache.write_text(content, encoding='utf-8')
                with self.assertRaises(ValueError):
                    r7._targets(annotations, cache)

    def test_t20_one_mask_pass_per_budget_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            anno = Path(tmp) / 'anno.json'
            anno.write_text('[{"idx":1,"scene_id":"s","object_name":"chair"}]', encoding='utf-8')
            common = ['r7', '--anno', str(anno), '--out_dir', tmp, '--only_idx', '1', '--oracle_only']
            deps = {'torch': mock.MagicMock(), 'transformers': mock.MagicMock()}
            nodes, frames = [], []
            scene = ({}, np.eye(4), [0], [('first.jpg', 'first.png', np.eye(4))])
            with mock.patch.dict(sys.modules, deps), \
                    mock.patch.object(r7, '_load_scene', return_value=scene), \
                    mock.patch.object(r7, 'extract_mask_nodes_for_frames', return_value=(nodes, frames)) as sam, \
                    mock.patch.object(r7, 'cluster_masks_aabb_baseline', return_value=[]) as aabb, \
                    mock.patch.object(r7, 'cluster_masks_view_consensus', return_value=[]) as cluster:
                for mode in ('components', 'k_scale'):
                    with mock.patch.object(sys, 'argv', common + ['--mode', mode]):
                        r7.main()
                        r7.main()
                self.assertEqual(sam.call_count, 4)
                self.assertEqual(aabb.call_count, 4)
                self.assertEqual(cluster.call_count, 7)
                for call in cluster.call_args_list:
                    self.assertIs(call.args[0], nodes)
                    self.assertIs(call.args[1], frames)
                self.assertTrue(all(call.args[0] is nodes for call in aabb.call_args_list))
            outputs = list(Path(tmp).glob('*/oracle_only/smoke/*.jsonl'))
            self.assertEqual(len(outputs), 4)
            run_ids = set()
            for path in outputs:
                row = json.loads(path.read_text(encoding='utf-8'))
                run_ids.add(row['run_id'])
                expected = {'vc_full', 'aabb_union'}
                if row['mode'] == 'components':
                    expected.update(('vc_no_mutex', 'vc_no_depth', 'vc_containment'))
                self.assertEqual(set(row['variants']), expected)
                self.assertEqual(row['frame_ids'], [0])
            self.assertEqual(len(run_ids), 4)

    def test_t21_reject_mixing_and_recover_partial_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.jsonl'
            mf = {'run_id': 'a', 'planned_ids': [1, 2], 'cfg': {}}
            path.write_bytes(b'{"idx":1,"run_id":"a"}\n')
            with self.assertRaisesRegex(RuntimeError, 'Missing manifest'):
                r7._resume(path, mf)
            path.write_bytes(b'')
            self.assertEqual(r7._resume(path, mf), set())
            with self.assertRaisesRegex(RuntimeError, 'Manifest mismatch'):
                r7._resume(path, dict(mf, run_id='b'))
            path.write_bytes(b'{"idx":1,"run_id":"b"}\n')
            with self.assertRaisesRegex(RuntimeError, 'Invalid resume'):
                r7._resume(path, mf)
            path.write_bytes(b'{"idx":1,"run_id":"a"}\n{"idx":')
            self.assertEqual(r7._resume(path, mf), {1})
            self.assertEqual(path.read_bytes(), b'{"idx":1,"run_id":"a"}\n')


class ScriptTests(unittest.TestCase):
    def test_t22_shell_guards_and_frozen_parameters(self):
        scripts = []
        for name, marker in (('run_r1_confound_check.sh', 'R1_CONFOUND_DONE'),
                             ('run_r2_qwen3vl32b.sh', 'R2_QWEN3VL32B_DONE'),
                             ('run_r7_frontend_ablation.sh', 'R7_ABLATION_DONE')):
            raw = (CLOUD / name).read_bytes()
            self.assertNotIn(b'\r', raw)
            body = raw.decode('utf-8')
            for term in ('set -euo pipefail', 'AUTO_SHUTDOWN', 'trap ', 'sleep 900; shutdown -h now',
                         'ONLY_IDX', marker):
                self.assertIn(term, body)
            scripts.append(body)
        r1, r2, frontend = scripts
        self.assertNotIn('run_e2e_v63.sh', r1)
        for value in ('TAB_THINKING=0', 'TAB_IMG_MAX_SIDE=640', 'TAB_API_MAX_TOKENS=1024',
                      'TAB_GEN_TEMPERATURE=0', 'TAB_FORCE_MULTI_IMAGE=1'):
            self.assertIn('export ' + value + '\n', r1)
        frozen = (CLOUD / 'run_e2e_v63.sh').read_text(encoding='utf-8')
        flags = frozen[frozen.index('--k_frames 24'):frozen.index('--no_floor_ground') + len('--no_floor_ground')]
        for script in (r1, r2):
            self.assertIn(flags, script)
            self.assertIn('--profile_stages', script)
            self.assertIn('SAVE_DIR="$SAVE_DIR/smoke"', script)
        self.assertIn('127.0.0.1', r2)
        self.assertIn('DASHSCOPE_BASE_URL="$VLLM_URL"', r2)
        self.assertIn('DASHSCOPE_API_KEY="EMPTY"', r2)
        self.assertNotIn('relay_key', r2)
        self.assertIn('nvidia-smi', r2)
        self.assertLess(r2.index('/models'), r2.index('e2e_harness_eval.py'))
        self.assertIn("<<'PY' || exit 2", r2)
        self.assertIn('if model_name not in ids:', r2)
        self.assertIn("entry['id']", r2)
        self.assertIn('--model "api:$' + '{MODEL_NAME}"', r2)
        self.assertIn('--oracle_only', frontend)
        self.assertIn('--cached_parse', frontend)


if __name__ == '__main__':
    unittest.main()
