"""Offline Round 1 audit. Run from any directory with NumPy and the archives present."""
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_validation_suites as avs
else:
    import audit_validation_suites as avs


ROOT = Path(__file__).resolve().parent
N, B, SEED = 250, 10000, 42
A2_PATH = "e2e_results/suite_a_full_clustering_aabb_vs_vc.jsonl"
R1_PATH = "e2e_results/r1_confound_nothink640/results.jsonl"
R7_ROOT = "e2e_results/r7_frontend_ablation"
R1_STAGES = ("t_parse_api_s", "t_sam3_s", "t_vc_cluster_s", "t_fusion_bev_s",
             "t_reason_api_s", "t_core_refine_s", "unattributed_s")
VERSIONS = ("21", "31", "43", "52", "60", "61", "62", "63", "64")
ARMS = ("world_notbl", "hbev_notbl", "world_tbl", "hbev_tbl")
RUNS = {
    "dev_v63": ("results_e2e_full250_v63.jsonl", "run_v63.log"),
    "holdout_e2e": ("suite_b_holdout/results_e2e_holdout.jsonl", "suite_b_holdout/run_suite_b_e2e.log"),
    "nr3d_e2e": ("suite_c_nr3d/results_e2e_nr3d.jsonl", "suite_c_nr3d/run_suite_c_e2e.log"),
}
mcnemar_exact = avs.mcnemar_exact
iou = avs.iou_3d_exact


def indexed(rows, label):
    result = {}
    for row in rows:
        idx = row.get("idx")
        if type(idx) is not int or idx in result:
            raise ValueError(f"{label}: invalid or duplicate idx {idx!r}")
        result[idx] = row
    return result


class Archive:
    def __init__(self, root):
        self.root = Path(root)
        self.sources = {}

    def read(self, path):
        raw = (self.root / path).read_bytes()
        content = raw.decode("utf-8-sig")
        if not content.strip():
            raise ValueError(f"{path}: empty input (0 records)")
        self.sources[path] = dict(path=path, sha256=hashlib.sha256(raw).hexdigest(),
                                  bytes=len(raw), lines=len(content.splitlines()),
                                  unique_idx=None, required_full=False)
        return content

    def rows(self, path, required_full=True, has_idx=True):
        content = self.read(path)
        rows = ([json.loads(s) for s in content.splitlines() if s.strip()]
                if path.endswith(".jsonl") else json.loads(content))
        if not isinstance(rows, list) or not rows or (required_full and len(rows) != N):
            raise ValueError(f"{path}: expected {'250' if required_full else 'nonempty'} records")
        meta = self.sources[path]
        meta.update(required_full=required_full, records=len(rows))
        if has_idx:
            meta["unique_idx"] = len(indexed(rows, path))
        return rows

    def load_a2(self):
        return self.rows(A2_PATH)


def align(gt, rows, subset=False):
    """Return both lists in annotation order, never pair by JSONL position."""
    expected, got = indexed(gt, "annotations"), indexed(rows, "predictions")
    if got.keys() - expected.keys() or (not subset and expected.keys() != got.keys()):
        raise ValueError("idx mismatch between annotations and predictions")
    anno = [a for a in gt if a["idx"] in got]
    ordered = [got[a["idx"]] for a in anno]
    for a, r in zip(anno, ordered):
        if not a.get("scene_id") or a["scene_id"] != r.get("scene_id"):
            raise ValueError(f"scene_id mismatch for idx {a['idx']}")
    return anno, ordered


def disjoint(dev, holdout):
    overlap = {a["scene_id"] for a in dev} & {a["scene_id"] for a in holdout}
    if overlap:
        raise AssertionError(f"Dev/Holdout scene overlap: {sorted(overlap)}")


def coverage(rows, smoke=False):
    size = len(indexed(rows, "coverage"))
    scope = "smoke" if smoke else ("full_250" if size == N else "partial")
    counts = Counter(r.get("status") or r.get("error") or "unrecorded" for r in rows)
    return dict(n_observed=size, n_expected=N, coverage=size/N, evaluation_scope=scope,
                comparable_to_full250=scope == "full_250", status_counts=dict(counts))


def complete_mean(values):
    values = list(values)
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values, dtype=np.float64))


def values(rows, field):
    if any(r.get(field) is None for r in rows):
        raise ValueError(f"missing required field {field}")
    result = np.asarray([r[field] for r in rows], dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"nonfinite {field}")
    return result


def scores(gt, rows):
    result = []
    for a, r in zip(gt, rows):
        if not avs.is_valid_bbox(a["gt_bbox"]) or "pred_bbox" not in r:
            raise ValueError(f"missing prediction field or invalid GT at idx {a['idx']}")
        if r["pred_bbox"] is None and (r.get("status") or r.get("error")) not in (
                "no_clusters", "no_bbox", "inv_box"):
            raise ValueError(f"unexplained null prediction at idx {a['idx']}")
        result.append(iou(a["gt_bbox"], r["pred_bbox"]))
    return np.asarray(result, dtype=np.float64)


def metrics(v):
    return dict(n=len(v), hits50=int(sum(v >= .5)), acc50=complete_mean(v >= .5),
                acc25=complete_mean(v >= .25), miou=complete_mean(v))


def subgroup_rates(gt, v, thresholds):
    return {tag + str(pct): complete_mean(x >= pct/100 for a, x in zip(gt, v) if a["type"] == tag)
            for tag in ("unique", "multiple") for pct in thresholds}


def dev_metrics(gt, v):
    return dict(metrics(v), **subgroup_rates(gt, v, (50,)))


def scene_totals(gt, v):
    if len(gt) != len(v) or not len(gt):
        raise ValueError("inconsistent or empty cluster sample")
    groups = {}
    for a, x in zip(gt, v):
        groups.setdefault(a["scene_id"], []).append(float(x))
    return (np.array([math.fsum(g) for g in groups.values()], dtype=np.float64),
            np.array([len(g) for g in groups.values()], dtype=np.float64))


def bootstrap(totals, rng, draws=B):
    sums, sizes = totals
    ids = rng.integers(0, len(sizes), size=(draws, len(sizes)))
    return sums[ids].sum(axis=1) / sizes[ids].sum(axis=1)


def ci(sample, scale=1):
    return np.percentile(sample * scale, [2.5, 97.5]).tolist()


def two_sided(sample, observed):
    extreme = np.count_nonzero(np.abs(sample) >= abs(observed) - 1e-12)
    return (int(extreme) + 1) / (len(sample) + 1)


def signflip(gt, delta, draws=B, seed=SEED):
    sums, _ = scene_totals(gt, delta)
    signs = np.random.default_rng(seed).integers(0, 2, size=(draws, len(sums))) * 2 - 1
    return two_sided((signs * sums).sum(axis=1), sums.sum())


def continuous(gt, a, b):
    delta = a - b
    boot = bootstrap(scene_totals(gt, delta), np.random.default_rng(SEED))
    return dict(a_mean=float(a.mean()), b_mean=float(b.mean()), diff=float(delta.mean()),
                scene_boot_ci95=ci(boot), scene_signflip_perm_p=signflip(gt, delta))


def mde_80pct_power(b, c, n):
    disc = (b + c) / n
    return dict(alpha=.05, power=.8, two_sided=True, p_disc=disc,
                mde_pp=100 * (1.95996 + .84162) * math.sqrt(disc / n),
                note="Normal approximation using observed discordance, ignoring scene dependence.")


def binary(gt, a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    wins, losses = int((a & ~b).sum()), int((b & ~a).sum())
    boot = avs.scene_clustered_bootstrap_binary(gt, a, b, n_boot=B, seed=SEED)
    return dict(a_hits=int(a.sum()), b_hits=int(b.sum()), n=len(gt),
                a_pct=100 * float(a.mean()), b_pct=100 * float(b.mean()),
                diff_pp=boot["acc_diff_pp"], b_wins=wins, c_wins=losses,
                mcnemar_exact_p=mcnemar_exact(wins, losses), scene_boot_ci95_pp=boot["acc_ci95"],
                mde_80pct_power=mde_80pct_power(wins, losses, len(gt)))


def paired(gt, a, b, subgroups=False):
    out = dict(acc50=binary(gt, a >= .5, b >= .5), acc25=binary(gt, a >= .25, b >= .25),
               miou=continuous(gt, a, b))
    if subgroups:
        for tag in ("unique", "multiple"):
            mask = np.array([x["type"] == tag for x in gt])
            out[tag + "50"] = binary([x for x in gt if x["type"] == tag],
                                     a[mask] >= .5, b[mask] >= .5)
        out["mde_80pct_power"] = out["acc50"]["mde_80pct_power"]
    return out


def wilson(hits, n):
    z = 1.959963984540054
    p = hits / n
    center = p + z*z/(2*n)
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return [(center + s*radius) / (1 + z*z/n) for s in (-1, 1)]


def cluster_summary(gt, hits):
    sums, sizes = scene_totals(gt, hits)
    n, k = len(gt), len(sizes)
    m_bar = n/k
    m_eff = float(sizes @ sizes / n)
    m_anova = (n - m_eff)/(k - 1)
    p = float(hits.mean())
    between = float((sizes * (sums/sizes - p)**2).sum()) / (k - 1)
    within = float((sums * (1 - sums/sizes)).sum()) / (n - k)
    den = between + (m_anova - 1) * within
    icc = (between - within)/den if den else None
    deff = 1 + (m_bar - 1) * max(icc, 0) if icc is not None else None
    return dict(n_queries=n, n_scenes=k, min_q_per_scene=int(min(sizes)),
                mean_q_per_scene=m_bar, max_q_per_scene=int(max(sizes)),
                m_eff=m_eff, m_anova=m_anova, icc=icc, deff=deff,
                n_eff=n/deff if deff else None, acc50=p, hits50=int(hits.sum()),
                wilson_ci95=wilson(int(hits.sum()), n),
                scene_boot_ci95=ci(bootstrap((sums, sizes), np.random.default_rng(SEED))))


def independent_diff(first, second):
    rng = np.random.default_rng(SEED)
    a, b = (float(x.sum()/n.sum()) for x, n in (first, second))
    boot = bootstrap(first, rng) - bootstrap(second, rng)
    return dict(a_mean=a, b_mean=b, diff_pp=100*(a-b), ci95_pp=ci(boot, 100),
                two_sided_p=two_sided(boot - (a-b), a-b))


def strata(gt, hits):
    groups = []
    for flag in (True, False):
        rows = [a for a in gt if a["in_nr3d_scenes"] is flag]
        groups.append(scene_totals(rows, hits[[a["in_nr3d_scenes"] is flag for a in gt]]))
    (x, nx), (y, ny) = groups
    if len(x) + len(y) != len({a["scene_id"] for a in gt}) or nx.sum()+ny.sum() != len(gt):
        raise ValueError("in_nr3d_scenes must be a scene-level boolean")
    result = dict(note="True minus False. Non-causal stratification. Permutation assumes "
                       "exchangeable scene labels, holding the number of scenes per group fixed.",
                  true_group=dict(n=int(nx.sum()), n_scenes=len(x)),
                  false_group=dict(n=int(ny.sum()), n_scenes=len(y)))
    rng = np.random.default_rng(SEED)
    permutations = np.array([rng.permutation(len(x)+len(y)) for _ in range(B)])
    left, right = permutations[:, :len(x)], permutations[:, len(x):]
    for name, a, b in (("query_weighted", (x, nx), (y, ny)),
                       ("scene_weighted", (x/nx, np.ones_like(nx)), (y/ny, np.ones_like(ny)))):
        summary = independent_diff(a, b)
        sums, sizes = (np.concatenate(pair) for pair in zip(a, b))
        diff = (sums[left].sum(1)/sizes[left].sum(1) - sums[right].sum(1)/sizes[right].sum(1))
        summary["bootstrap_two_sided_p"] = summary.pop("two_sided_p")
        summary["scene_permutation_p"] = two_sided(diff, summary["diff_pp"]/100)
        result[name] = summary
    return result


def diagnostics(dev, hold, d, h):
    p = (int(h.sum()) + int(d.sum()))/(len(h) + len(d))
    z = float(h.mean() - d.mean()) / math.sqrt(p*(1-p)*(1/len(h) + 1/len(d)))
    return dict(overlap=[], dev=cluster_summary(dev, d), holdout=cluster_summary(hold, h),
                note="One-way ANOVA ICC. m_eff=sum(m_i^2)/n. DEFF uses mean cluster size "
                     "and nonnegative ICC. Independent bootstrap p uses centered replicates.",
                holdout_minus_dev=dict(
                    iid_z_test=dict(z=z, p=math.erfc(abs(z)/math.sqrt(2)), role="reference only"),
                    scene_clustered_bootstrap=independent_diff(scene_totals(hold, h), scene_totals(dev, d))),
                holdout_in_nr3d_scenes=strata(hold, h))


def holm_bonferroni(ps):
    adjusted = [None] * len(ps)
    running = 0.
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        running = max(running, min(1., (len(ps)-rank)*ps[i]))
        adjusted[i] = running
    return adjusted


def family(tests):
    ps = list(tests.values())
    return {name: dict(raw_p=p, adjusted_p=adj)
            for (name, p), adj in zip(tests.items(), holm_bonferroni(ps))}


def pooled(gt, delta):
    boot = bootstrap(scene_totals(gt, delta), np.random.default_rng(SEED))
    return dict(diff_pp=float(delta.mean())*100, scene_boot_ci95_pp=ci(boot, 100),
                scene_signflip_perm_p=signflip(gt, delta))


def single_view_scores(rows):
    # No candidates means both views have the same recorded pre-refine result.
    return values([dict(r, pred_iou_single_view=r["pred_iou_pre_refine"])
                   if r.get("pred_iou_single_view") is None and r["status"] == "no_clusters"
                   else r for r in rows], "pred_iou_single_view")


def suite_a(archive, gt, frozen, final):
    _, rows = align(gt, archive.load_a2())
    a2, oracle = {}, {}
    for method, label in (("aabb", "AABB-Union"), ("vc", "View-Consensus")):
        v = np.array([max((iou(a["gt_bbox"], box) for box in r[method+"_top14_bboxes"]),
                          default=0.) for a, r in zip(gt, rows)], dtype=np.float64)
        oracle[method] = v
        a2[label] = dict(n=len(v), oracle50=float((v >= .5).mean()),
                         oracle25=float((v >= .25).mean()), oracle_miou=float(v.mean()),
                         mean_clusters=complete_mean(r.get(method+"_n_clusters") for r in rows))
    a2["vc_vs_aabb"] = paired(gt, oracle["vc"], oracle["aabb"])

    cells, arm_scores, contrasts = {}, {}, {}
    directional = np.array([avs.is_directional_query(a["description"]) for a in gt])
    for arm in ARMS:
        path = f"e2e_results/suite_a_backend_{arm.split('_')[0]}/results_{arm}.jsonl"
        _, rows = align(gt, archive.rows(path))
        if any(r["arm"] != arm for r in rows):
            raise ValueError(f"arm mismatch: {arm}")
        v = arm_scores[arm] = scores(gt, rows)
        cells[arm] = dict(metrics(v), dir_acc50=complete_mean(v[directional] >= .5),
                          non_dir_acc50=complete_mean(v[~directional] >= .5),
                          n_dir=int(directional.sum()), n_non_dir=int((~directional).sum()))
    for i, j in ((1, 0), (2, 0), (3, 2), (3, 1), (3, 0)):
        a, b = ARMS[i], ARMS[j]
        contrasts[a+" vs "+b] = paired(gt, arm_scores[a], arm_scores[b])
    h00, h10, h01, h11 = ((arm_scores[k] >= .5).astype(np.float64) for k in ARMS)
    a1 = dict(cells=cells, contrasts=contrasts,
              heading_up_pooled=pooled(gt, .5*((h10+h11)-(h00+h01))),
              table_pooled=pooled(gt, .5*((h01+h11)-(h00+h10))),
              interaction=avs.interaction_2x2_bootstrap(gt, h00, h10, h01, h11, B, SEED))

    pre = values(frozen, "pred_iou_pre_refine")
    fallback = [r["idx"] for r in frozen if r.get("pred_iou_single_view") is None]
    sv = single_view_scores(frozen)
    a0 = dict(single_view_pre=metrics(sv), dual_view_pre=metrics(pre),
              dual_view_core_refine=metrics(final), no_clusters_pre_fallback_idx=fallback,
              dv_vs_sv=paired(gt, pre, sv), final_vs_dv=paired(gt, final, pre),
              final_vs_sv=paired(gt, final, sv))
    tests = {"A2 VC vs AABB": a2["vc_vs_aabb"]["acc50"]["mcnemar_exact_p"]}
    tests.update({"A1 "+name: x["acc50"]["mcnemar_exact_p"] for name, x in contrasts.items()})
    tests["A0 DV vs SV"] = a0["dv_vs_sv"]["acc50"]["mcnemar_exact_p"]
    primary = ("A2 VC vs AABB", "A1 hbev_tbl vs world_notbl", "A0 DV vs SV")
    return dict(a2_clustering=a2, a1_backend_2x2=a1, a0_dual_view=a0,
                holm_bonferroni=dict(metric="McNemar @0.5, excluding interaction",
                                     displayed_7_family=family(tests),
                                     primary_3_confirmatory=family({k: tests[k] for k in primary})))


def decompose(rows, final):
    oracle = values(rows, "oracle_iou")
    raw = values(rows, "raw_oracle_iou")
    pre = values(rows, "pred_iou_pre_refine") >= .5
    post = final >= .5
    zero = values(rows, "n_clusters") == 0
    ok = oracle >= .5
    lost = ~zero & ~ok & (raw >= .5)
    rest = ~zero & ~ok & ~lost
    bins = dict(hit_pre=pre, be_or_ref_miss_pre=ok & ~pre, topk_truncated=lost,
                tightness_025_050=rest & (oracle >= .25),
                frontend_miss_lt025=rest & (oracle < .25), zero_cluster=zero)
    counts = {key: int(mask.sum()) for key, mask in bins.items()}
    assert np.all(np.stack(list(bins.values())).sum(axis=0) == 1)
    assert sum(counts.values()) == len(rows)
    assert counts["hit_pre"] + counts["be_or_ref_miss_pre"] == ok.sum()
    assert not np.any((pre != post) & ~np.array([r["core_refined"] for r in rows], dtype=bool))
    counts.update(n=len(rows), oracle50=int(ok.sum()), oracle25=int((oracle >= .25).sum()),
                  hit_final=int(post.sum()))
    for name, mask in (("rescues", post & ~pre), ("regressions", pre & ~post)):
        key = "core_refine_cross_threshold_" + name
        counts[key] = int(mask.sum())
        counts[key+"_idx"] = [r["idx"] for r, flag in zip(rows, mask) if flag]
    assert counts["hit_final"] == (counts["hit_pre"] + counts["core_refine_cross_threshold_rescues"]
                                   - counts["core_refine_cross_threshold_regressions"])
    return counts


def refinement(dev, hold, runs, final):
    out = dict(
        note="Pre bins partition queries. Top-k means raw oracle >=0.5 but retained oracle <0.5. "
             "Post transitions are changes to that partition, not extra queries.",
        no_active_rescue_counterfactual=None,
        reason="No predictions with active rescue disabled were logged for these same trials.",
        active_rescue={})
    for key, gt, required in (("dev_v63", dev, 1), ("holdout_e2e", hold, 88)):
        rows = runs[key]
        out[key] = {"ALL": decompose(rows, final[key])}
        for tag in ("unique", "multiple"):
            mask = np.array([a["type"] == tag for a in gt])
            out[key][tag] = decompose([r for r, use in zip(rows, mask) if use], final[key][mask])
        assert required in out[key]["ALL"]["core_refine_cross_threshold_rescues_idx"]
        assert sum(out[key][k]["n"] for k in ("unique", "multiple")) == len(gt)
    for key, rows in runs.items():
        conf = Counter(r["pass1_conf"] for r in rows if r.get("pass1_conf") is not None)
        missing = len(rows) - sum(conf.values())
        stats = dict(n=len(rows), pass1_conf=dict(missing=missing, missing_rate=missing/len(rows),
                                                   counts=dict(conf)))
        for field in ("rescue_triggered", "rescue_succeeded"):
            stats[field] = (sum(r[field] for r in rows)
                            if all(type(r.get(field)) is bool for r in rows) else None)
        out["active_rescue"][key] = stats
    return out


def geo_eval(gt, base, other, strategy, low=.30, high=.50):
    branches = []
    scores_out = []
    for a, t, e in zip(gt, base, other):
        tab, e2e = t["pred_bbox"], e["pred_bbox"]
        if not (avs.is_valid_bbox(tab) and avs.is_valid_bbox(e2e)):
            pred = tab if avs.is_valid_bbox(tab) else e2e
            branch = "unavailable_pair"
        else:
            overlap = iou(tab, e2e)
            avg = (np.asarray(tab, dtype=np.float64) + np.asarray(e2e, dtype=np.float64))/2
            if overlap >= high:
                branch = "high"
                pred = {"standard_e2e": e2e, "swap_tab": tab,
                        "swap_avg": avg, "always_avg": avg}[strategy]
            elif overlap >= low:
                branch, pred = "middle", avg
            else:
                branch, pred = "low", avg if strategy == "always_avg" else tab
        branches.append(branch)
        scores_out.append(iou(a["gt_bbox"], pred))
    return np.asarray(scores_out, dtype=np.float64), np.array(branches)


def geo_refine(gt, base, versions):
    result = dict(out_of_sample_validated=False,
                  note="Dev only. High >=0.50, middle [0.30,0.50), low <0.30. "
                       "Unavailable pairs use the sole valid box if present and are counted separately.")
    hits = {}
    unique = np.array([a["type"] == "unique" for a in gt])
    for version, rows in versions.items():
        policies, grid = {}, []
        for policy in ("standard_e2e", "swap_tab", "swap_avg", "always_avg"):
            v, branches = geo_eval(gt, base, rows, policy)
            policies[policy] = dev_metrics(gt, v)
            if policy == "standard_e2e":
                hits[version] = {a["idx"] for a, ok in zip(gt, unique & (v >= .5)) if ok}
                detail = {}
                for branch in ("high", "middle", "low", "unavailable_pair"):
                    mask = branches == branch
                    detail[branch] = dict(all=metrics(v[mask]), unique=metrics(v[mask & unique]))
        for low, high in ((.2, .4), (.25, .45), (.3, .5), (.35, .55), (.4, .6)):
            v, _ = geo_eval(gt, base, rows, "standard_e2e", low, high)
            grid.append(dict(low=low, high=high, **dev_metrics(gt, v)))
        result[version] = dict(strategies=policies, standard_e2e_grid=grid,
                               standard_e2e_branches=detail, unique_hits=len(hits[version]))
    a, b = hits["v2.1"], hits["v6.3"]
    result["unique"] = dict(n=int(unique.sum()), intersection=sorted(a & b),
                            intersection_n=len(a & b), v21_only=sorted(a-b), v63_only=sorted(b-a),
                            difference_n=len(a ^ b),
                            explanation=f"Shared hits {len(a & b)}, v2.1-only {len(a-b)}, "
                                        f"v6.3-only {len(b-a)} out of {int(unique.sum())} unique queries.")
    return result


def nr3d_groups(gt, dev):
    scenes = {x["scene_id"] for x in dev}
    groups = {"overall": np.ones(len(gt), dtype=bool)}
    for field, tags in (("easy_or_hard", ("easy", "hard")), ("dep_or_indep", ("dep", "indep"))):
        for tag in tags:
            groups[tag] = np.array([x[field] == tag for x in gt])
        if not np.all(groups[tags[0]] ^ groups[tags[1]]):
            raise ValueError(f"Unexpected Nr3D {field}")
    groups["dev_overlap"] = np.array([a["scene_id"] in scenes for a in gt])
    groups["unseen"] = ~groups["dev_overlap"]
    return groups


def mesh_counts(summary, label, groups):
    """Recover integer numerators only when the archived precision identifies them uniquely."""
    pattern = (re.escape("["+label+" (Nr3D)]") +
               r" n=(\d+) match_mode=ReferIt3D-Mesh-ID .*?OfficialMatch=(\d+)/(\d+)"
               r".*?@0\.5=(\d+)/(\d+).*?\n\s*Match sub: ([^\n]+)")
    match = re.search(pattern, summary)
    if not match:
        raise ValueError(f"Missing Nr3D mesh summary for {label}")
    n, hits, denom, hits50, denom50 = map(int, match.groups()[:5])
    if not n == denom == denom50 == len(groups["overall"]):
        raise ValueError("Nr3D summary denominator mismatch")
    counts = {"overall": hits}
    for tag, rate, size in re.findall(r"(\w+)=([\d.]+)%\(n=(\d+)\)", match.group(6)):
        size = int(size)
        candidates = [i for i in range(size+1) if abs(i*100/size - float(rate)) <= .0500000001]
        if size != groups[tag].sum() or len(candidates) != 1:
            raise ValueError(f"Ambiguous Nr3D numerator or mismatched denominator: {tag}")
        counts[tag] = candidates[0]
    for a, b in (("easy", "hard"), ("dep", "indep"), ("dev_overlap", "unseen")):
        if counts[a] + counts[b] != hits:
            raise ValueError("Nr3D mesh counts do not close")
    return counts, hits50


def official_nr3d(gt, rows):
    exact, norm = {}, {}
    for r in rows:
        scene, obj, text = r["scene_id"], int(r["object_id"]), r["query"].strip()
        exact[scene, obj, text] = r
        norm.setdefault((scene, obj, " ".join(text.lower().split())), r)
    aligned = []
    for a in gt:
        scene, obj, text = a["scene_id"], int(a["object_id"]), a["description"].strip()
        row = exact.get((scene, obj, text)) or norm.get((scene, obj, " ".join(text.lower().split())))
        if row is None:
            raise ValueError(f"Unmatched TAB-Official Nr3D idx {a['idx']}")
        aligned.append(row)
    return aligned, len(rows)-len(exact)


def nr3d_audit(archive, gt, dev, rows, v):
    raw = archive.rows("data_nr3d/nr3d_val_250_refined.json", has_idx=False)
    orig = [a.get("orig_idx", a["idx"]) for a in gt]
    if sorted(orig) != list(range(len(raw))):
        raise ValueError("Nr3D raw coverage mismatch")
    for a, i in zip(gt, orig):
        for k in ("scene_id", "object_id", "description", "easy_or_hard", "dep_or_indep"):
            if str(a[k]) != str(raw[i][k]):
                raise ValueError(f"Nr3D raw mismatch {i} {k}")
    official, duplicates = official_nr3d(
        gt, archive.rows("../TAB-Agent/results/nr3d_results.json", has_idx=False))
    summary = archive.read("e2e_results/suite_c_nr3d/summary_suite_c_nr3d.txt")
    groups = nr3d_groups(gt, dev)
    result = dict(n_scenes=len({a["scene_id"] for a in gt}), diagnostics={},
                  duplicate_official_keys=duplicates,
                  note="OfficialMatch uses archived ReferIt3D mesh-ID totals and unique integer "
                       "solutions for subgroup rates. IoUs use local GT and predictions. "
                       "As in audit_nr3d, last exact query match wins, first normalized match is fallback.")
    for label, pred in (("TAB-Official", scores(gt, official)), ("E2E-Frozen", v)):
        counts, hits50 = mesh_counts(summary, label, groups)
        if int((pred >= .5).sum()) != hits50:
            raise ValueError(f"{label} Nr3D IoU50 disagrees with archived summary")
        result[label] = {}
        for tag, mask in groups.items():
            vals = pred[mask]
            n, hits = len(vals), counts[tag]
            h50 = int((vals >= .5).sum())
            result[label][tag] = dict(n=n, official_match_hits=hits, official_match=hits/n,
                                      official_match_wilson_ci95=wilson(hits, n),
                                      iou50_hits=h50, iou50=h50/n, iou25=float((vals >= .25).mean()),
                                      miou=float(vals.mean()), conversion_rate=h50/hits if hits else None)
    for key in ("indep", "dep", "easy", "hard"):
        part = [r for r, flag in zip(rows, groups[key]) if flag]
        clusters = values(part, "n_clusters")
        result["diagnostics"][key] = dict(
            n=len(part), mean_n_clusters=float(clusters.mean()),
            at_cap_14_rate=float((clusters == 14).mean()),
            raw_gt_14_trunc_rate=float((values(part, "n_raw_clusters") > 14).mean()),
            has_anchors_rate=complete_mean(bool(r["anchors"]) if r.get("anchors") is not None
                                           else None for r in part),
            has_explicit_anchors_rate=complete_mean(bool(r["explicit_anchors"])
                                                    if r.get("explicit_anchors") is not None
                                                    else None for r in part),
            no_clusters_count=sum(r["status"] == "no_clusters" for r in part),
            zero_cluster_count=int((clusters == 0).sum()))
    return result


def cost(t_in, t_out, r):
    return t_in + r*t_out


def savings_factors(ref, rec):
    return {str(r): cost(ref["input_tokens"], ref["output_tokens"], r) /
                    cost(rec["input_tokens"], rec["output_tokens"], r) for r in (1, 4, 6)}


def usage_totals(records):
    """Validate cumulative counters within each reset-delimited segment."""
    segments = []
    for calls, tin, tout, total_in, total_out in records:
        if calls == 1:
            segments.append(dict(calls=0, input_tokens=0, output_tokens=0))
        if not segments:
            raise ValueError("Missing initial usage record")
        seg = segments[-1]
        seg["calls"] += 1
        seg["input_tokens"] += tin
        seg["output_tokens"] += tout
        if (seg["calls"], seg["input_tokens"], seg["output_tokens"]) != (calls, total_in, total_out):
            raise ValueError(f"Cumulative usage mismatch at call {calls}")
    if not segments:
        raise ValueError("No usage records")
    result = {k: sum(seg[k] for seg in segments) for k in segments[0]}
    result["total_tokens"] = result["input_tokens"] + result["output_tokens"]
    result["segments"] = segments
    return result


def log_usage(text):
    lines = [s for s in text.splitlines() if "[usage]" in s]
    pattern = re.compile(r"\[usage\] call=(\d+) in=(\d+) out=(\d+) \| TOTAL in=(\d+) out=(\d+)")
    records = []
    for line in lines:
        m = pattern.search(line)
        if not m:
            raise ValueError("Malformed [usage] line")
        records.append(tuple(map(int, m.groups())))
    result = usage_totals(records)
    result["usage_lines"] = len(lines)
    result["final_total"] = dict(input_tokens=records[-1][3], output_tokens=records[-1][4])
    result["retry_lines"] = sum(bool(re.search(r"读超时|异常|read (?:operation )?timed out", s, re.I))
                                for s in text.splitlines())
    stamp = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)"
    starts = re.findall(r"\bSTART\b[^\n]*?"+stamp, text)
    exits = re.findall(r"EXIT\(rc=0\)\s+"+stamp, text)
    result["wall_clock_h"] = None
    if len(starts) == len(exits) == 1:
        seconds = (datetime.fromisoformat(exits[0]) - datetime.fromisoformat(starts[0])).total_seconds()
        if seconds < 0:
            raise ValueError("EXIT precedes START")
        result.update(start=starts[0], exit=exits[0], wall_clock_h=seconds/3600)
    return result


def token_accounting(archive, base, runs):
    usage = archive.rows("results_full250/usage.jsonl", required_full=False, has_idx=False)
    ref = usage_totals((r["calls"], r["in"], r["out"], r["total_in"], r["total_out"]) for r in usage)
    ref.update(wall_clock_h=None, retry_lines=None, usage_lines=len(usage))
    out = {"dev_base": ref}
    for key, (_, path) in RUNS.items():
        out[key] = log_usage(archive.read("e2e_results/"+path))
    for key, rec in out.items():
        elapsed = ([r.get("seconds") for r in base] if key == "dev_base"
                   else [r.get("elapsed_s") for r in runs[key]])
        rec["compute_sum_h"] = math.fsum(elapsed)/3600 if None not in elapsed else None
        for field in ("input", "output", "total"):
            rec[field+"_ratio_vs_base"] = rec[field+"_tokens"]/ref[field+"_tokens"]
        rec["savings_factor"] = savings_factors(ref, rec)
        reasons = dict(reasoning_tokens_split="No reasoning breakdown.",
                       retry_failed_tokens="Unknown whether failed attempts consumed billable tokens.",
                       stage_timings="Only query durations available.",
                       peak_vram_mb="No peak VRAM measurement.",
                       billed_usd="No billing records.")
        rec.update({field: None for field in reasons})
        if rec["retry_lines"] is None:
            reasons["retry_lines"] = "Base usage has no error log."
        if rec["wall_clock_h"] is None:
            reasons["wall_clock_h"] = "No unique dated START and successful EXIT pair."
        if rec["compute_sum_h"] is None:
            reasons["compute_sum_h"] = "Incomplete per-query timing."
        rec["reason"] = reasons
    out["formula"] = ("C(r) = T_input + r * T_output. r is output/input unit price (1, 4, 6). "
                      "Ratios are run/base. Savings factors are C_base(r)/C_run(r).")
    out["note"] = ("All recorded calls including reset segments. Retry lines count timeout or "
                   "exception messages, not billable calls. compute_sum_h sums query durations only.")
    return out


def phase_a_run(archive, dev, path):
    _, rows = align(dev, archive.rows(path, required_full=True))
    manifest = json.loads(archive.read(path+".manifest.json"))
    expected = list(range(N))
    if sorted(r["idx"] for r in rows) != expected:
        raise ValueError(f"{path}: expected idx 0 through {N-1}")
    if (sorted(manifest["planned_ids"]) != expected
            or any(r.get("run_id") != manifest["run_id"] for r in rows)):
        raise ValueError(f"{path}: manifest mismatch")
    return rows, manifest["run_id"]


def r1_profile(rows):
    fields = R1_STAGES + ("query_total_s",)
    samples = {key: [] for key in fields}
    peaks = []

    def measurement(record, key, idx):
        x = record.get(key) if isinstance(record, dict) else None
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError(f"idx {idx}: missing or invalid {key}")
        return x

    for row in rows:
        idx, times = row["idx"], row.get("stage_timings")
        for key in fields:
            samples[key].append(measurement(times, key, idx))
        if math.fsum(times[k] for k in R1_STAGES) > times["query_total_s"] + 1e-3:
            raise ValueError(f"idx {idx}: exclusive timings exceed query_total_s")
        peaks.append(measurement(row, "peak_vram_mb", idx))

    def summary(xs):
        p50, p95 = np.percentile(xs, [50, 95]).tolist()
        return dict(mean=complete_mean(xs), p50=p50, p95=p95, max=max(xs))

    total = math.fsum(samples["query_total_s"])
    timings = {}
    for key, xs in samples.items():
        seconds = math.fsum(xs)
        timings[key] = dict(summary(xs), sum_s=seconds,
                            share_pct=100*seconds/total if total else None)
    return timings, dict(summary(peaks), min=min(peaks))


def r1_usage(archive, elapsed, ref, base, v63_rows):
    rec = log_usage(archive.read("e2e_results/run_r1_full.log"))
    base_s = values(base, "seconds")
    v63_s = values(v63_rows, "elapsed_s")

    def ratio(a, b):
        return float(a)/b if b else None

    rec.update(compute_sum_h=elapsed["sum_s"]/3600, mean_elapsed_s=elapsed["mean"],
               p50_elapsed_s=elapsed["p50"], p95_elapsed_s=elapsed["p95"],
               calls_ratio_vs_base=ratio(ref["calls"], rec["calls"]),
               input_savings_vs_base=ratio(ref["input_tokens"], rec["input_tokens"]),
               output_savings_vs_base=ratio(ref["output_tokens"], rec["output_tokens"]),
               speedup_vs_base_mean=ratio(base_s.mean(), elapsed["mean"]),
               speedup_vs_base_median=ratio(np.median(base_s), elapsed["p50"]),
               speedup_vs_v63_mean=ratio(v63_s.mean(), elapsed["mean"]),
               savings_factor=savings_factors(ref, rec))
    return rec


def r1_backend(dev, rows, final):
    conf = Counter(r["pass1_conf"] if r.get("pass1_conf") is not None else "absent" for r in rows)
    out = dict(pass1_conf_counts=dict(conf), cond_pre_refine={})
    for key in ("dual_view_triggered", "dual_view_disagreed", "rescue_triggered", "rescue_succeeded"):
        out[key] = sum(r.get(key) is True for r in rows)
    pre = values(rows, "pred_iou_pre_refine") >= .5
    for label, hits in (("sv", single_view_scores(rows) >= .5),
                        ("pre_refine", pre), ("final", final >= .5)):
        out[label+"_acc50_hits"] = int(hits.sum())
        out[label+"_acc50"] = complete_mean(hits)
    oracle = values(rows, "oracle_iou") >= .5
    for tag in ("unique", "multiple"):
        eligible = oracle & np.array([a["type"] == tag for a in dev])
        hits = pre[eligible]
        out["cond_pre_refine"][tag] = dict(oracle50_n=len(hits), pre_refine_hits=int(hits.sum()),
                                            pre_refine_rate=complete_mean(hits))
    return out


def r1_confound_and_profiler(archive, dev, base, v63_rows, ref, tab, v63, official):
    rows, run_id = phase_a_run(archive, dev, R1_PATH)
    final = scores(dev, rows)
    timings, peaks = r1_profile(rows)
    comparisons = {"TAB-Base": tab, "v6.3": v63, "TAB-Official": official}
    return dict(
        coverage=coverage(rows), manifest_run_id=run_id,
        config_overrides=dict(TAB_THINKING=0, TAB_IMG_MAX_SIDE=640, TAB_API_MAX_TOKENS=1024,
                              TAB_GEN_TEMPERATURE=0, TAB_FORCE_MULTI_IMAGE=1, profile_stages=True),
        metrics=dict(dev_metrics(dev, final), **subgroup_rates(dev, final, (25,))),
        paired={"R1 vs "+name: paired(dev, final, other, True) for name, other in comparisons.items()},
        stage_timings=timings, peak_vram_mb=peaks,
        token_accounting=r1_usage(archive, timings["query_total_s"], ref, base, v63_rows),
        backend_diagnostics=r1_backend(dev, rows, final))


def oracle_metrics(v):
    return dict(oracle50=complete_mean(v >= .5), oracle50_hits=int((v >= .5).sum()),
                oracle25=complete_mean(v >= .25), oracle25_hits=int((v >= .25).sum()),
                miou=complete_mean(v))


def oracle_pair(dev, a, b):
    return dict(oracle50=binary(dev, a >= .5, b >= .5), oracle_iou=continuous(dev, a, b))


def r7_components(archive, dev):
    path = R7_ROOT + "/components/cached_parse/components_k24.jsonl"
    rows, run_id = phase_a_run(archive, dev, path)
    zero = sorted(r["idx"] for r in rows if r["n_masks"] == 0)
    variants, vectors = {}, {}
    for name in ("aabb_union", "vc_full", "vc_no_mutex", "vc_no_depth", "vc_containment"):
        data = [r["variants"][name] for r in rows]
        at_k = [d["oracle_iou_at_k"] for d in data]
        vectors[name] = dict(top14=values(data, "oracle_iou"), eq_min=values(data, "oracle_iou_eq_min"))
        variants[name] = dict(
            top14=oracle_metrics(vectors[name]["top14"]), eq_min=oracle_metrics(vectors[name]["eq_min"]),
            at_k5_oracle50=complete_mean(values(at_k, "5") >= .5),
            at_k10_oracle50=complete_mean(values(at_k, "10") >= .5),
            mean_n_clusters=complete_mean(values(data, "n_clusters")))
    pairs = {}
    for name, budgets in vectors.items():
        if name != "vc_full":
            pairs[name] = {key: oracle_pair(dev, vectors["vc_full"][key], other)
                           for key, other in budgets.items()}
    return dict(manifest_run_id=run_id, n_masks_zero_count=len(zero), n_masks_zero_idxs=zero,
                variants=variants, paired_vs_vc_full=pairs)


def r7_k_scale(archive, dev):
    by_k, vc, pairs, transitions = {}, {}, {}, {}
    multiple = [a for a in dev if a["type"] == "multiple"]
    mask = np.array([a["type"] == "multiple" for a in dev])
    for k in ("12", "24", "48"):
        path = f"{R7_ROOT}/k_scale/cached_parse/k_scale_k{k}.jsonl"
        rows, run_id = phase_a_run(archive, dev, path)
        by_k[k] = dict(manifest_run_id=run_id, mean_n_masks=complete_mean(values(rows, "n_masks")))
        vectors = {}
        for name in ("aabb_union", "vc_full"):
            data = [r["variants"][name] for r in rows]
            v = vectors[name] = values(data, "oracle_iou")
            by_k[k][name] = dict(oracle_metrics(v), **subgroup_rates(dev, v, (50, 25)),
                                 eq_min50=complete_mean(values(data, "oracle_iou_eq_min") >= .5),
                                 mean_n_clusters=complete_mean(values(data, "n_clusters")))
        vc[k], aabb = vectors["vc_full"], vectors["aabb_union"]
        pairs[k] = oracle_pair(dev, vc[k], aabb)
        pairs[k]["multiple50"] = binary(multiple, vc[k][mask] >= .5, aabb[mask] >= .5)
    for hi, lo in (("24", "12"), ("48", "24"), ("48", "12")):
        pair = oracle_pair(dev, vc[hi], vc[lo])
        pair["oracle25"] = binary(dev, vc[hi] >= .25, vc[lo] >= .25)
        transitions[f"{hi}_vs_{lo}"] = pair
    return dict(by_k=by_k, paired_vc_transitions=transitions, paired_vc_vs_aabb_by_k=pairs)


def configuration(archive, runs):
    configs = {}
    for name, (path, _) in RUNS.items():
        manifest = json.loads(archive.read("e2e_results/"+path+".manifest.json"))
        rows = runs[name]
        if (sorted(manifest["planned_ids"]) != sorted(r["idx"] for r in rows)
                or any(r["run_id"] != manifest["run_id"] for r in rows)):
            raise ValueError(f"Manifest mismatch for {name}")
        configs[name] = manifest["cfg"]
    union = set.union(*(set(c) for c in configs.values()))
    common = set.intersection(*(set(c) for c in configs.values()))
    same, diff = {}, {}
    for k in sorted(union):
        vals = {name: cfg.get(k) for name, cfg in configs.items()}
        if k in common and len({json.dumps(v, sort_keys=True) for v in vals.values()}) == 1:
            same[k] = next(iter(vals.values()))
        else:
            diff[k] = dict(values=vals, absent_in=[name for name, cfg in configs.items() if k not in cfg])
    settings = ("TAB_THINKING", "TAB_IMG_MAX_SIDE", "TAB_API_MAX_TOKENS")
    exports = {key: {} for key in settings}
    for path in ("run_full250.sh", "run_e2e_v63.sh"):
        lines = archive.read(path).splitlines()
        for k in settings:
            matches = [(i, m.group(1)) for i, line in enumerate(lines, 1)
                       for m in [re.match(r"^\s*export\s+"+k+r"""=['"]?(\d+)""", line)] if m]
            exports[k][path] = (dict(line=matches[-1][0], value=int(matches[-1][1]))
                                if matches else None)
    overrides = {}
    for path, stage in (("e2e_harness_eval.py", "target and anchor extraction"),
                        ("gt_b4_harness.py", "candidate match verification")):
        assignments = []
        for i, line in enumerate(archive.read(path).splitlines(), 1):
            match = re.search(r"os\.environ\['(TAB_THINKING|TAB_API_MAX_TOKENS)'\] = '(\d+)'", line)
            if match:
                assignments.append(dict(line=i, name=match[1], value=int(match[2])))
        overrides[path] = dict(stage=stage, temporary_assignments=assignments,
                               note="Prior values restored in finally. Exports alone do not describe every call.")
    return dict(union_count=len(union), common_count=len(common), identical_count=len(same),
                identical=same, differences=diff, exports=exports, local_overrides=overrides)


def null_paths(value, path=""):
    if value is None:
        yield path
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from null_paths(v, f"{path}/{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from null_paths(v, f"{path}/{i}")


def audit(root=ROOT):
    archive = Archive(root)
    dev = archive.rows("anno_250_with_gt.json")
    hold = archive.rows("holdout_data/scanrefer_holdout_250.json")
    nr = archive.rows("data_nr3d/nr3d_250_with_gt.json")
    disjoint(dev, hold)
    _, base = align(dev, archive.rows("results_full250/results.jsonl"))
    tab = scores(dev, base)
    official = values(dev, "paper_iou")
    cov = {"dev_base": coverage(base)}
    predictions, history, version_rows = {}, [], {}
    for version in VERSIONS:
        smoke = version == "64"
        full = version not in ("31", "64")
        path = ("smoke_v64_16.jsonl" if smoke else f"results_e2e_full250_v{version}.jsonl")
        data = archive.rows("e2e_results/"+path, required_full=full)
        gt, rows = align(dev, data, subset=not full)
        label = f"v{version[0]}.{version[1]}" + ("_smoke" if smoke else "")
        cov["dev_v"+version] = coverage(rows, smoke)
        version_rows[label] = rows
        v = predictions[label] = scores(gt, rows)
        history.append(dict(version=label, **cov["dev_v"+version], **dev_metrics(gt, v),
                            mean_elapsed_s=complete_mean(r.get("elapsed_s") for r in rows)))
    v63, v62 = predictions["v6.3"], predictions["v6.2"]
    runs, final = {"dev_v63": version_rows["v6.3"]}, {"dev_v63": v63}
    for name, gt in (("holdout_e2e", hold), ("nr3d_e2e", nr)):
        _, rows = align(gt, archive.rows("e2e_results/"+RUNS[name][0]))
        runs[name], final[name], cov[name] = rows, scores(gt, rows), coverage(rows)

    geo_v63, _ = geo_eval(dev, base, version_rows["v6.3"], "standard_e2e")
    geo_v21, _ = geo_eval(dev, base, version_rows["v2.1"], "standard_e2e")
    pairs = {"v6.3 vs TAB-Base": paired(dev, v63, tab, True),
             "v6.3 vs TAB-Official": paired(dev, v63, official, True),
             "Geo-Refine (v6.3) vs TAB-Base": paired(dev, geo_v63, tab, True),
             "Geo-Refine (v2.1) vs TAB-Base": paired(dev, geo_v21, tab, True)}
    comparisons = {"v6.3 vs v6.2": binary(dev, v63 >= .5, v62 >= .5),
                   "v6.2 vs TAB-Official": binary(dev, v62 >= .5, official >= .5),
                   "v6.3 vs TAB-Official": pairs["v6.3 vs TAB-Official"]["acc50"]}
    report = dict(
        schema_version="1.0", sources=archive.sources, coverage=cov,
        paired_statistics=dict(pairs, B=B, seed=SEED,
                               note="First minus second. b_wins is first only, c_wins second only. "
                                    "All bootstrap CIs are scene percentiles. Monte Carlo permutation "
                                    "p-values use the plus-one correction."),
        cluster_diagnostics=diagnostics(dev, hold, v63 >= .5, final["holdout_e2e"] >= .5),
        version_history=dict(versions=history, paired_acc50=comparisons,
                             note="Repeated Dev selection creates winner's-curse risk."),
        suite_a=suite_a(archive, dev, runs["dev_v63"], v63),
        refinement=refinement(dev, hold, runs, final),
        token_accounting=token_accounting(archive, base, runs),
        geo_refine=geo_refine(dev, base, {k: version_rows[k] for k in ("v2.1", "v6.3")}),
        nr3d=nr3d_audit(archive, nr, dev, runs["nr3d_e2e"], final["nr3d_e2e"]),
        configuration_diff=configuration(archive, runs))
    report["r1_confound_and_profiler"] = r1_confound_and_profiler(
        archive, dev, base, runs["dev_v63"], report["token_accounting"]["dev_base"], tab, v63, official)
    report["r7_frontend_ablation"] = dict(components=r7_components(archive, dev),
                                          k_scale=r7_k_scale(archive, dev))
    report["limitations"] = dict(
        null_paths=list(null_paths(report)),
        notes=[
            "Rates are fractions except *_pct (%) and *_pp (percentage points). "
            "Refinement bins are counts. All resampling uses B=10000, seed=42.",
            "unique_idx is null for non-indexed sources. Manifest absent_in distinguishes absent "
            "keys from explicit nulls. Missing timings and empty subgroups have null means.",
            "Status uses error when status is unavailable, otherwise unrecorded. Explicit failed "
            "boxes and empty proposal sets are misses under the original evaluation.",
            "Float64 recomputation cannot restore precision of stored oracle and pre-refine IoUs. "
            "A0 and R1 reuse recorded pre-refine IoU only for no-cluster single-view omissions. "
            "Literal pass1_conf 'none' is a recorded category.",
            "Partial and smoke sets are not comparable with full Dev. Geo policies lack independent validation.",
            "Holdout and Dev are unpaired. Scene strata are observational. IID intervals and power "
            "calculations ignore clustering. Few scenes limit precision.",
            "No per-query Nr3D mesh decisions in these archives. Mesh counts come from the archive "
            "summary, precluding new matched-pair tests. Conversion is a ratio of marginal counts.",
            "R1 records exclusive stage timings and peak VRAM. Historical runs lack both. "
            "R1 elapsed statistics use query_total_s. R1 savings and speedups divide reference "
            "values by R1 values. R1 has no dated run bounds.",
            "No active-rescue counterfactual, reasoning/content token split, failed-retry billing "
            "details or invoice. Base has no dated run bounds or retry log. Token totals cover "
            "the entire usage file, with no query IDs to assign calls to individual predictions.",
        ])
    return report


def render(report):
    """Compact headline tables followed by a complete, indented field reference."""
    lines = ["Round 1 revision audit | schema "+report["schema_version"],
             "Rates in headline tables are percentages. B=10000, seed=42.",
             "", "Dev history", "Version        Scope         n   Acc50   Acc25    mIoU   Unique50  Multiple50"]

    def fmt(x, scale=1):
        return "n/a" if x is None else f"{x*scale:.4f}"

    for v in report["version_history"]["versions"]:
        lines.append(f"{v['version']:<14} {v['evaluation_scope']:<11} {v['n']:3} "
                     f"{fmt(v['acc50'],100):>8} {fmt(v['acc25'],100):>8} {fmt(v['miou']):>7} "
                     f"{fmt(v['unique50'],100):>10} {fmt(v['multiple50'],100):>11}")
    lines.extend(["", "Dev paired accuracy at IoU 0.50"])
    for name, pair in report["paired_statistics"].items():
        if isinstance(pair, dict):
            a = pair["acc50"]
            lo, hi = a["scene_boot_ci95_pp"]
            lines.append(f"{name}  {a['diff_pp']:+.3f} pp  CI [{lo:.3f}, {hi:.3f}]  "
                         f"McNemar p={a['mcnemar_exact_p']:.6g}")
    lines.extend(["", "Token use", "Run                 Calls      Input     Output   Compute h    Wall h"])
    for k, t in report["token_accounting"].items():
        if isinstance(t, dict):
            lines.append(f"{k:<18} {t['calls']:6} {t['input_tokens']:10} {t['output_tokens']:10} "
                         f"{fmt(t['compute_sum_h']):>11} {fmt(t['wall_clock_h']):>9}")

    r1 = report["r1_confound_and_profiler"]
    m, t = r1["metrics"], r1["token_accounting"]
    lines.extend(["", "R1 confound & profiler",
                  "  Acc50    Acc25    mIoU   Calls   Mean s    P95 s    Peak MB",
                  f"{fmt(m['acc50'],100):>7} {fmt(m['acc25'],100):>8} {fmt(m['miou']):>7} "
                  f"{t['calls']:7} {fmt(t['mean_elapsed_s']):>8} {fmt(t['p95_elapsed_s']):>8} "
                  f"{fmt(r1['peak_vram_mb']['max']):>10}"])
    r7 = report["r7_frontend_ablation"]
    lines.extend(["", "R7 frontend ablation",
                  "Experiment   Variant           Top14@50  Eq_min@50   Mean clusters"])
    for name, v in r7["components"]["variants"].items():
        lines.append(f"Components24 {name:<17} {fmt(v['top14']['oracle50'],100):>9} "
                     f"{fmt(v['eq_min']['oracle50'],100):>10} {fmt(v['mean_n_clusters']):>15}")
    for k, group in r7["k_scale"]["by_k"].items():
        for name in ("aabb_union", "vc_full"):
            v = group[name]
            lines.append(f"Scale k={k:<4} {name:<17} {fmt(v['oracle50'],100):>9} "
                         f"{fmt(v['eq_min50'],100):>10} {fmt(v['mean_n_clusters']):>15}")

    def detail(k, value, indent):
        prefix = " " * indent + str(k)
        if isinstance(value, dict) and value:
            lines.append(prefix)
            for name, sub in value.items():
                detail(name, sub, indent+2)
        elif isinstance(value, list) and any(isinstance(v, (str, dict)) for v in value):
            lines.append(prefix)
            for i, sub in enumerate(value):
                detail(i+1, sub, indent+2)
        else:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            lines.append(prefix+" = "+text)

    for k, v in report.items():
        lines.append("")
        detail(k, v, 0)
    return "\n".join(lines)+"\n"


def main():
    report = audit()
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    readable = render(report)
    for ext, body in (("json", content), ("txt", readable)):
        path = ROOT / "e2e_results" / ("audit_r1_revision."+ext)
        path.write_bytes(body.encode("utf-8"))
        print(path)


if __name__ == "__main__":
    main()
