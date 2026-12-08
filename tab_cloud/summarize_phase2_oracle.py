# -*- coding: utf-8 -*-
"""Summarize Phase 2 zero-API oracle R@0.5 / R@0.25 results across JSONL sweeps."""
import argparse
import json
import os
import sys


def load_jsonl_dedup(path):
    records = {}
    dups = 0
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[warn] {path}:{line_no} JSON decode error ignored: {e}", file=sys.stderr)
                continue
            idx = int(rec["idx"])
            if idx in records:
                dups += 1
            records[idx] = rec
    return records, dups


def compute_stats(records, anno_map, ref_records=None):
    n = len(records)
    if n == 0:
        return None
    r05 = sum(1 for r in records.values() if float(r.get("oracle_iou") or 0.0) >= 0.5)
    raw05 = sum(1 for r in records.values() if float(r.get("raw_oracle_iou") or 0.0) >= 0.5)
    r25 = sum(1 for r in records.values() if float(r.get("oracle_iou") or 0.0) >= 0.25)

    uniq_ids = [i for i, a in anno_map.items() if a.get("type") == "unique" and i in records]
    mult_ids = [i for i, a in anno_map.items() if a.get("type") == "multiple" and i in records]
    u05 = sum(1 for i in uniq_ids if float(records[i].get("oracle_iou") or 0.0) >= 0.5)
    m05 = sum(1 for i in mult_ids if float(records[i].get("oracle_iou") or 0.0) >= 0.5)

    zero_c = sum(1 for r in records.values() if int(r.get("n_clusters") or 0) == 0)
    m2_mean = sum(float(r.get("n_m2_added") or 0.0) for r in records.values()) / n
    elap_mean = sum(float(r.get("elapsed_s") or 0.0) for r in records.values()) / n

    gain = loss = 0
    common = 0
    if ref_records is not None:
        common_ids = set(records.keys()) & set(ref_records.keys())
        common = len(common_ids)
        for i in common_ids:
            cur_hit = float(records[i].get("oracle_iou") or 0.0) >= 0.5
            ref_hit = float(ref_records[i].get("oracle_iou") or 0.0) >= 0.5
            if cur_hit and not ref_hit:
                gain += 1
            elif ref_hit and not cur_hit:
                loss += 1

    return {
        "n": n,
        "r05": r05,
        "raw05": raw05,
        "r25": r25,
        "u05": u05,
        "u_tot": len(uniq_ids),
        "m05": m05,
        "m_tot": len(mult_ids),
        "zero_c": zero_c,
        "m2_mean": m2_mean,
        "elap_mean": elap_mean,
        "common": common,
        "gain": gain,
        "loss": loss,
        "net": gain - loss,
    }


def fmt_pct(hit, tot):
    if tot <= 0:
        return "N/A"
    return f"{100.0 * hit / tot:5.2f}% ({hit:3d}/{tot:<3d})"


def main():
    default_anno = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anno_250_with_gt.json")
    ap = argparse.ArgumentParser(description="Summarize Phase 2 zero-API oracle metrics.")
    ap.add_argument("--anno", default=default_anno, help="Path to annotation JSON (with idx and type).")
    ap.add_argument("--files", nargs="+", required=True, help="One or more Phase 2 JSONL files (first is baseline).")
    args = ap.parse_args()

    anno_list = json.load(open(args.anno, encoding="utf-8"))
    anno_map = {int(a["idx"]): a for a in anno_list}
    expected_n = len(anno_map)

    loaded = []
    for p in args.files:
        if not os.path.exists(p):
            print(f"[warn] missing file skipped: {p}", file=sys.stderr)
            continue
        recs, dups = load_jsonl_dedup(p)
        if dups > 0:
            print(f"[warn] {p}: deduplicated {dups} duplicate idx rows (kept last)", file=sys.stderr)
        missing = set(anno_map.keys()) - set(recs.keys())
        if missing:
            print(f"[warn] {p}: missing {len(missing)}/{expected_n} rows (first 5: {sorted(missing)[:5]})", file=sys.stderr)
        loaded.append((os.path.basename(p), recs))

    if not loaded:
        print("No valid JSONL files found.", file=sys.stderr)
        sys.exit(1)

    ref_recs = loaded[0][1]
    name_w = max(18, max(len(name) for name, _ in loaded) + 2)
    header = (
        f"{'Run':<{name_w}} {'n':>4}  {'R@0.5':<15} {'raw_R@0.5':<15} {'R@0.25':<15} "
        f"{'unique R@0.5':<15} {'multiple R@0.5':<15} {'0-cls':>5} {'m2_add':>6} {'s/q':>6}  {'vs ref (gain/loss/net)'}"
    )
    print(header)
    print("-" * len(header))

    for i, (name, recs) in enumerate(loaded):
        st = compute_stats(recs, anno_map, ref_records=None if i == 0 else ref_recs)
        if st is None:
            print(f"{name:<{name_w}}    0  (empty)")
            continue
        vs_str = "ref" if i == 0 else f"+{st['gain']}/-{st['loss']} (net {st['net']:+d}, n={st['common']})"
        print(
            f"{name:<{name_w}} {st['n']:>4}  "
            f"{fmt_pct(st['r05'], st['n']):<15} "
            f"{fmt_pct(st['raw05'], st['n']):<15} "
            f"{fmt_pct(st['r25'], st['n']):<15} "
            f"{fmt_pct(st['u05'], st['u_tot']):<15} "
            f"{fmt_pct(st['m05'], st['m_tot']):<15} "
            f"{st['zero_c']:>5} "
            f"{st['m2_mean']:>6.2f} "
            f"{st['elap_mean']:>6.1f}  "
            f"{vs_str}"
        )


if __name__ == "__main__":
    main()
