"""Synthetic, CPU-only regression tests for the Round 1 audit."""
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __package__:
    from . import audit_r1_revision as audit
else:
    import audit_r1_revision as audit


class RoundOneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = audit.Archive(self.root)

    def write_rows(self, path, rows):
        dest = self.root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes("".join(json.dumps(r)+"\n" for r in rows).encode("utf-8"))
        return dest

    @staticmethod
    def sample(n):
        return [dict(idx=i, scene_id=f"s{i//2}", status="ok") for i in range(n)]

    def test_T01_full_a2_exact_path_and_integrity(self):
        full = "e2e_results/suite_a_full_clustering_aabb_vs_vc.jsonl"
        self.write_rows("e2e_results/suite_a_clustering_aabb_vs_vc.jsonl", [])
        rows = self.sample(250)
        path = self.write_rows(full, rows)
        self.assertEqual(self.archive.load_a2(), rows)
        self.assertEqual(list(self.archive.sources), [full])
        meta = self.archive.sources[full]
        self.assertTrue(meta["required_full"])
        self.assertEqual(meta["unique_idx"], 250)
        self.assertEqual(meta["lines"], 250)
        self.assertEqual(meta["bytes"], path.stat().st_size)
        self.assertEqual(meta["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.write_rows(full, rows[:-1])
        with self.assertRaisesRegex(ValueError, "250"):
            self.archive.load_a2()
        self.write_rows(full, rows[:-1]+[rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate idx"):
            self.archive.load_a2()

    def test_T02_empty_jsonl(self):
        self.write_rows("empty.jsonl", [])
        with self.assertRaisesRegex(ValueError, "empty input"):
            self.archive.rows("empty.jsonl")

    def check_subset(self, size, scope):
        self.write_rows("subset.jsonl", self.sample(size))
        rows = self.archive.rows("subset.jsonl", required_full=False)
        c = audit.coverage(rows, smoke=scope == "smoke")
        self.assertEqual(c["n_observed"], size)
        self.assertEqual(c["n_expected"], 250)
        self.assertEqual(c["coverage"], size/250)
        self.assertEqual(c["evaluation_scope"], scope)
        self.assertFalse(c["comparable_to_full250"])
        self.assertEqual(c["status_counts"], {"ok": size})

    def test_T03_partial(self):
        self.check_subset(151, "partial")

    def test_T04_smoke(self):
        self.check_subset(16, "smoke")

    def test_T05_validate_pairs_and_disjoint_scenes(self):
        gt = self.sample(3)
        self.assertEqual(audit.align(gt, gt[::-1])[1], gt)
        with self.assertRaisesRegex(ValueError, "scene_id"):
            audit.align(gt, [dict(gt[0], scene_id="different")]+gt[1:])
        with self.assertRaisesRegex(ValueError, "idx"):
            audit.align(gt, [dict(gt[0], idx=42)]+gt[1:])
        with self.assertRaises(AssertionError):
            audit.disjoint(gt, [dict(idx=91, scene_id="s1")])
        audit.disjoint(gt, [dict(idx=0, scene_id="other")])

    def test_T06_null_is_not_zero(self):
        self.assertIsNone(audit.complete_mean([1.0, None]))
        self.assertEqual(audit.complete_mean([0.]), 0.)
        row = dict(idx=0, scene_id="a", type="unique", gt_bbox=[0, 0, 0, 1, 1, 1])
        self.assertEqual(audit.coverage([row])["status_counts"], {"unrecorded": 1})
        with self.assertRaises(ValueError):
            audit.scores([row], [row])
        out = audit.dev_metrics([row], np.array([.5]))
        self.assertIsNone(out["multiple50"])
        self.assertIn('"multiple50": null', json.dumps(out))
        info = audit.log_usage("[usage] call=1 in=2 out=3 | TOTAL in=2 out=3")
        self.assertIsNone(info["wall_clock_h"])

    def test_T07_exact_binary_and_mde(self):
        a = np.arange(10) < 7
        b = np.zeros(10, dtype=bool)
        result = audit.binary(self.sample(10), a, b)
        self.assertEqual((result["b_wins"], result["c_wins"]), (7, 0))
        self.assertEqual(result["mcnemar_exact_p"], .015625)
        self.assertEqual(audit.mcnemar_exact(0, 7), .015625)
        mde = result["mde_80pct_power"]
        self.assertEqual(mde["p_disc"], .7)
        self.assertAlmostEqual(mde["mde_pp"], 100*2.80158*math.sqrt(.07))
        self.assertTrue(mde["two_sided"])
        self.assertEqual((mde["alpha"], mde["power"]), (.05, .8))

    def test_T08_cluster_bootstrap_and_scene_signflip(self):
        gt = self.sample(3)  # two adjacent observations in s0, one in s1
        totals = audit.scene_totals(gt, [1., 1., 0.])
        draws = audit.bootstrap(totals, np.random.default_rng(42), draws=100)
        np.testing.assert_array_equal(draws, audit.bootstrap(totals, np.random.default_rng(42), 100))
        self.assertEqual(set(draws), {0., 2/3, 1.})
        with patch.object(audit, "mcnemar_exact", side_effect=AssertionError("continuous test")):
            # Inside s0 the two differences cancel under every valid scene flip.
            x, y = np.array([.8, .1, .3]), np.array([.1, .8, .1])
            result = audit.continuous(gt, x, y)
            self.assertEqual(result["scene_signflip_perm_p"], 1.)
            self.assertEqual(result, audit.continuous(gt, x, y))
            p = audit.signflip(gt, np.array([1., 1., 1.]))
            self.assertAlmostEqual(p, .5, delta=.03)

    def test_T09_holm_monotonicity_and_original_order(self):
        ps = [.0001, .0019, .0156, .0357]
        adjusted = audit.holm_bonferroni(ps)
        np.testing.assert_allclose(adjusted, [.0004, .0057, .0312, .0357])
        self.assertEqual(adjusted, sorted(adjusted))
        self.assertEqual(audit.holm_bonferroni(ps[::-1]), adjusted[::-1])
        np.testing.assert_allclose(audit.holm_bonferroni([.04, .041, .042]), [.12]*3)
        self.assertEqual(audit.holm_bonferroni([.9, .95]), [1., 1.])

    def test_T10_cost_direction(self):
        self.assertEqual(audit.cost(10, 3, 1), 13)
        self.assertEqual(audit.cost(10, 3, 4), 22)
        self.assertEqual(audit.cost(10, 3, 6), 28)
        self.assertEqual(audit.cost(0, 1, 6), 6*audit.cost(1, 0, 6))

    def test_usage_resets_retries_and_wall_time(self):
        result = audit.usage_totals([(1, 3, 4, 3, 4), (2, 1, 1, 4, 5), (1, 2, 2, 2, 2)])
        self.assertEqual((result["calls"], result["total_tokens"]), (3, 13))
        with self.assertRaises(ValueError):
            audit.usage_totals([(1, 3, 4, 3, 9)])
        text = ("START (run) 2026-12-10 23:30:00\n"
                "[usage] call=1 in=2 out=3 | TOTAL in=2 out=3\n"
                "第1次异常: The read operation timed out\n"
                "EXIT(rc=0) 2026-12-11 01:00:00\n")
        info = audit.log_usage(text)
        self.assertEqual(info["wall_clock_h"], 1.5)
        self.assertEqual(info["retry_lines"], 1)

    def test_pre_bins_and_post_transitions(self):
        rows = [dict(idx=i, n_clusters=int(raw > 0), raw_oracle_iou=raw, oracle_iou=kept,
                     pred_iou_pre_refine=pre, core_refined=i in (0, 3))
                for i, (raw, kept, pre) in enumerate([
                    (.7, .7, .5), (.6, .6, .1), (.6, .4, .4),
                    (.3, .3, .3), (.1, .1, .1), (0., 0., 0.)])]
        result = audit.decompose(rows, np.array([.4, .1, .4, .5, .1, 0.]))
        for key in ("hit_pre", "hit_final", "be_or_ref_miss_pre", "topk_truncated",
                    "tightness_025_050", "frontend_miss_lt025", "zero_cluster"):
            self.assertEqual(result[key], 1)
        self.assertEqual(result["core_refine_cross_threshold_rescues_idx"], [3])
        self.assertEqual(result["core_refine_cross_threshold_regressions_idx"], [0])

    def test_mesh_summary_requires_unique_counts(self):
        gt = [dict(scene_id="a", easy_or_hard="easy", dep_or_indep="dep"),
              dict(scene_id="b", easy_or_hard="hard", dep_or_indep="indep")]
        groups = audit.nr3d_groups(gt, gt[:1])
        summary = ("[E2E-Frozen (Nr3D)] n=2 match_mode=ReferIt3D-Mesh-ID | OfficialMatch=1/2 "
                   "(50.00%) | @0.5=0/2 (0.00%)\n  Match sub: easy=100.0%(n=1) hard=0.0%(n=1) "
                   "dep=100.0%(n=1) indep=0.0%(n=1) dev_overlap=100.0%(n=1) unseen=0.0%(n=1)")
        counts, h50 = audit.mesh_counts(summary, "E2E-Frozen", groups)
        self.assertEqual((counts["overall"], counts["unseen"], h50), (1, 0, 0))
        with self.assertRaises(ValueError):
            audit.mesh_counts(summary.replace("easy=100.0", "easy=50.0"), "E2E-Frozen", groups)

    def write_phase_run(self, path, rows, run_id):
        self.write_rows(path, [dict(r, run_id=run_id) for r in reversed(rows)])
        self.write_rows(path+".manifest.json", [dict(run_id=run_id, planned_ids=list(range(len(rows))))])

    @patch.object(audit, "N", 4)
    def test_r1_stage_timings_vram_and_cost(self):
        box = [0, 0, 0, 1, 1, 1]
        dev = [dict(r, type="multiple" if r["idx"] % 2 else "unique", gt_bbox=box)
               for r in self.sample(4)]
        rows = []
        for i, a in enumerate(dev):
            times = dict(t_parse_api_s=2, t_sam3_s=1, t_vc_cluster_s=1, t_fusion_bev_s=1,
                         t_reason_api_s=1, t_core_refine_s=1, unattributed_s=1, query_total_s=8)
            if i >= 2:
                times.update(unattributed_s=5, query_total_s=12)
            rows.append(dict(a, stage_timings=times, peak_vram_mb=100*(i+1), pred_bbox=box,
                             oracle_iou=.7, pred_iou_pre_refine=.5 if i < 2 else .4,
                             pred_iou_single_view=.5 if i == 0 else .3, pass1_conf="none",
                             dual_view_triggered=i < 2, dual_view_disagreed=i == 0,
                             rescue_triggered=i == 1, rescue_succeeded=False))
        del rows[2]["pass1_conf"]
        rows[3].update(status="no_clusters", pred_bbox=None, oracle_iou=0, pred_iou_pre_refine=0)
        del rows[3]["pred_iou_single_view"]
        self.write_phase_run(audit.R1_PATH, rows, "r1")
        log_path = "e2e_results/run_r1_full.log"
        log = (b"[usage] call=1 in=4 out=1 | TOTAL in=4 out=1\n"
               b"[usage] call=2 in=6 out=2 | TOTAL in=10 out=3\n"
               b"EXIT(rc=0) - 900s to auto-shutdown\n")
        (self.root / log_path).write_bytes(log)
        ref = dict(calls=6, input_tokens=40, output_tokens=6)
        base = [dict(seconds=s) for s in (10, 20, 20, 70)]
        v63 = [dict(elapsed_s=15)]*4
        zero = np.zeros(4)
        result = audit.r1_confound_and_profiler(self.archive, dev, base, v63, ref, zero, zero, zero)
        self.assertEqual(self.archive.sources[log_path]["sha256"], hashlib.sha256(log).hexdigest())
        self.assertEqual(result["metrics"]["multiple25"], .5)
        self.assertEqual(result["paired"]["R1 vs TAB-Base"]["acc50"]["diff_pp"], 75)
        stage = result["stage_timings"]
        self.assertEqual(stage["t_parse_api_s"]["share_pct"], 20)
        self.assertEqual(stage["query_total_s"]["share_pct"], 100)
        for key, expected in dict(mean=250, p50=250, p95=385, min=100, max=400).items():
            self.assertAlmostEqual(result["peak_vram_mb"][key], expected)
        usage = result["token_accounting"]
        self.assertIsNone(usage["wall_clock_h"])
        self.assertEqual(usage["total_tokens"], 13)
        self.assertEqual(usage["compute_sum_h"], 40/3600)
        self.assertEqual(usage["mean_elapsed_s"], 10)
        self.assertEqual(usage["p95_elapsed_s"], 12)
        self.assertEqual(usage["calls_ratio_vs_base"], 3)
        self.assertEqual(usage["input_savings_vs_base"], 4)
        self.assertEqual(usage["output_savings_vs_base"], 2)
        self.assertEqual(usage["speedup_vs_base_mean"], 3)
        self.assertEqual(usage["speedup_vs_base_median"], 2)
        self.assertEqual(usage["speedup_vs_v63_mean"], 1.5)
        self.assertEqual(usage["savings_factor"], {"1": 46/13, "4": 64/22, "6": 76/28})
        backend = result["backend_diagnostics"]
        self.assertEqual(backend["pass1_conf_counts"], {"none": 3, "absent": 1})
        self.assertEqual(backend["dual_view_triggered"], 2)
        self.assertEqual(backend["dual_view_disagreed"], 1)
        self.assertEqual(backend["rescue_triggered"], 1)
        self.assertEqual(backend["rescue_succeeded"], 0)
        self.assertEqual(backend["cond_pre_refine"]["unique"]["pre_refine_rate"], .5)
        self.assertEqual(backend["cond_pre_refine"]["multiple"]["oracle50_n"], 1)
        self.assertEqual([backend[k+"_acc50_hits"] for k in ("sv", "pre_refine", "final")], [1, 2, 3])
        times = rows[0]["stage_timings"]
        times["t_sam3_s"] = 1.0009
        audit.r1_profile(rows)
        for bad in (1.002, -1, math.inf, math.nan, None, "1", True):
            with self.subTest(timing=bad), self.assertRaises(ValueError):
                audit.r1_profile([dict(rows[0], stage_timings=dict(times, t_sam3_s=bad))])
        for bad in (-1, math.inf, math.nan, None, False):
            with self.subTest(peak=bad), self.assertRaises(ValueError):
                audit.r1_profile([dict(rows[0], peak_vram_mb=bad)])
        del times["unattributed_s"]
        with self.assertRaisesRegex(ValueError, "unattributed_s"):
            audit.r1_profile(rows)

    @patch.object(audit, "N", 4)
    def test_r7_components_top14_vs_eq_min(self):
        path = "e2e_results/r7_frontend_ablation/components/cached_parse/components_k24.jsonl"
        dev = self.sample(4)
        rows = []
        for i, a in enumerate(dev):
            top = [0, .6, .5, 0][i]
            eq = [0, .5, .25, 0][i]
            other = dict(n_clusters=1 if top else 0, oracle_iou=eq, oracle_iou_eq_min=eq,
                         oracle_iou_at_k={"5": eq, "10": eq, "14": eq})
            variants = {name: other for name in ("aabb_union", "vc_no_mutex", "vc_no_depth", "vc_containment")}
            variants["vc_full"] = dict(other, oracle_iou=top, n_clusters=14 if top else 0,
                                       oracle_iou_at_k={"5": eq, "10": top, "14": top})
            rows.append(dict(a, n_masks=20 if top else 0, variants=variants))
        self.write_phase_run(path, rows, "components")
        result = audit.r7_components(self.archive, dev)
        self.assertEqual(result["manifest_run_id"], "components")
        self.assertIn(path+".manifest.json", self.archive.sources)
        self.assertEqual(result["n_masks_zero_idxs"], [0, 3])
        self.assertEqual(result["n_masks_zero_count"], 2)
        vc = result["variants"]["vc_full"]
        self.assertEqual(vc["top14"]["oracle50_hits"], 2)
        self.assertEqual(vc["eq_min"]["oracle50_hits"], 1)
        self.assertEqual(vc["eq_min"]["oracle25"], .5)
        self.assertEqual(vc["at_k5_oracle50"], .25)
        self.assertEqual(vc["at_k10_oracle50"], .5)
        self.assertEqual(vc["mean_n_clusters"], 7)
        pairs = result["paired_vs_vc_full"]
        self.assertEqual(len(pairs), 4)
        for pair in pairs.values():
            self.assertEqual(pair["top14"]["oracle50"]["diff_pp"], 25)
            self.assertAlmostEqual(pair["top14"]["oracle_iou"]["diff"], .35/4)
            self.assertEqual(pair["eq_min"]["oracle50"]["diff_pp"], 0)
        for error, bad in (("expected", rows[:-1]), ("duplicate idx", rows[:-1]+[rows[0]]),
                           ("scene_id", rows[:-1]+[dict(rows[-1], scene_id="wrong")])):
            self.write_rows(path, bad)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                audit.r7_components(self.archive, dev)

    @patch.object(audit, "N", 4)
    def test_r7_k_scale_transitions(self):
        dev = [dict(r, type="multiple" if r["idx"] % 2 else "unique") for r in self.sample(4)]

        def variant(x):
            return dict(n_clusters=3, oracle_iou=x, oracle_iou_eq_min=min(x, .4))

        for k, vc in (("12", [0, .5, 0, 0]), ("24", [.5, .5, .25, 0]), ("48", [.5]*4)):
            path = f"e2e_results/r7_frontend_ablation/k_scale/cached_parse/k_scale_k{k}.jsonl"
            rows = [dict(a, n_masks=i, variants=dict(vc_full=variant(vc[i]),
                                                    aabb_union=variant(.5 if i % 2 == 0 else 0)))
                    for i, a in enumerate(dev)]
            self.write_phase_run(path, rows, "scale"+k)
        result = audit.r7_k_scale(self.archive, dev)
        self.assertEqual(len(self.archive.sources), 6)
        group = result["by_k"]["24"]
        self.assertEqual(group["manifest_run_id"], "scale24")
        self.assertEqual(group["mean_n_masks"], 1.5)
        self.assertEqual(group["vc_full"]["unique25"], 1)
        self.assertEqual(group["vc_full"]["multiple25"], .5)
        self.assertEqual(group["vc_full"]["eq_min50"], 0)
        for name, d50, d25, diou in (("24_vs_12", 25, 50, .1875), ("48_vs_24", 50, 25, .1875),
                                     ("48_vs_12", 75, 75, .375)):
            pair = result["paired_vc_transitions"][name]
            self.assertEqual(pair["oracle50"]["diff_pp"], d50)
            self.assertEqual(pair["oracle25"]["diff_pp"], d25)
            self.assertEqual(pair["oracle_iou"]["diff"], diou)
        for k, diff in (("12", 50), ("24", 50), ("48", 100)):
            pair = result["paired_vc_vs_aabb_by_k"][k]["multiple50"]
            self.assertEqual(pair["n"], 2)
            self.assertEqual(pair["diff_pp"], diff)


if __name__ == "__main__":
    unittest.main()
