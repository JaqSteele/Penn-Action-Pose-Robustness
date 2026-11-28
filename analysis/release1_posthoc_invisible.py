"""POST-HOC, EXPLORATORY follow-up to release1_posthoc.py (protocol v0.16; run after Batch E): properties of the retained invisible ground-truth coordinates
(D-07b rule 1; not placeholders) in the fitting, validation and test subsets, and the C1/C2 outcome
on test videos stratified by them. Exploratory and descriptive; reads saved predictions only.

For every invisible, non-placeholder ground-truth joint observation (12 primary joints):
- discrepancy from the RTMPose estimate in the recogniser-input space (both normalised by the same
  c_v and s_v; units of s_v);
- whether the annotated coordinate lies outside the image (x < 0, y < 0, x >= W or y >= H);
- whether it is frozen (identical to the same joint's coordinate in the previous frame).

Outputs (aggregates only): results/tables/posthoc_invisible_*.csv.
Usage: .venv\\Scripts\\python.exe -B analysis\\release1_posthoc_invisible.py --allow-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "analysis"))

import release1_posthoc as base  # noqa: E402
from penn_pose import dataset, labels, mapping  # noqa: E402

FAR = 0.5            # descriptive cut-off chosen AFTER seeing the results (units of s_v); not a protocol threshold


def invisible_stats(meas):
    disc, out, frozen, per_video = [], [], [], []
    for m in meas:
        v = m["video"]
        inv = m["cat"] == "invisible_retained"
        raw = mapping.penn_to_primary(v.x, v.y)
        outside = (raw[..., 0] < 0) | (raw[..., 1] < 0) | (raw[..., 0] >= v.image_width) | (raw[..., 1] >= v.image_height)
        same = np.zeros(inv.shape, dtype=bool)
        same[1:] = np.all(raw[1:] == raw[:-1], axis=-1)
        d = m["disc"][inv]
        disc.append(d)
        out.append(outside[inv])
        frozen.append(same[inv])
        n = inv.sum()
        per_video.append({"far_share_of_all_obs": float((m["disc"] > FAR)[inv].sum() / inv.size),
                          "far_obs": int((d > FAR).sum()), "invisible_obs": int(n)})
    return np.concatenate(disc), np.concatenate(out), np.concatenate(frozen), per_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if not args.allow_test:
        ap.error("needs --allow-test (reads the official test partition)")
    outs = [base.TABLES / f"posthoc_invisible_{n}.csv" for n in ("by_split", "by_action", "test_strata")]
    if any(p.exists() for p in outs):
        sys.exit("Refusing to overwrite existing outputs")
    membership = dict(dataset.training_split())
    split_ids = {"fitting": sorted(k for k, s in membership.items() if s == "fitting"),
                 "validation": sorted(k for k, s in membership.items() if s == "validation")}
    t_ids, t_y, t_pred = base.test_predictions()
    split_ids["test"] = t_ids
    rows, act_rows, strata_rows = [], [], []
    for split, ids in split_ids.items():
        is_test = split == "test"
        vids = [labels.load_video(v, allow_test=is_test) for v in ids]
        meas = [base.video_measures(v, base.TEST_POSES if is_test else base.TRAIN_POSES) for v in vids]
        d, o, f, pv = invisible_stats(meas)
        rows.append({"split": split, "videos": len(vids), "invisible_retained_obs": len(d),
                     "median_discrepancy_sv": float(np.median(d)), "p90_discrepancy_sv": float(np.percentile(d, 90)),
                     "p99_discrepancy_sv": float(np.percentile(d, 99)), f"share_discrepancy>{FAR}": float((d > FAR).mean()),
                     "share_outside_image": float(o.mean()), "share_frozen": float(f.mean()),
                     "videos_with_any_far_obs": sum(1 for x in pv if x["far_obs"]),
                     f"share_of_far_obs_outside_image": float(o[d > FAR].mean()) if (d > FAR).any() else float("nan")})
        actions = np.array([v.action for v in vids])
        for a in dataset.CLASS_NAMES:
            sel = [i for i, x in enumerate(actions) if x == a]
            if not sel:
                continue
            dd, oo, ff, _ = invisible_stats([meas[i] for i in sel])
            act_rows.append({"split": split, "action": a, "videos": len(sel), "invisible_retained_obs": len(dd),
                             f"share_discrepancy>{FAR}": float((dd > FAR).mean()) if len(dd) else float("nan"),
                             "share_outside_image": float(oo.mean()) if len(oo) else float("nan"),
                             "share_frozen": float(ff.mean()) if len(ff) else float("nan")})
        if is_test:
            correct = {c: np.array([t_pred[c][s] == t_y for s in base.SEEDS]) for c in t_pred}
            far = np.array([x["far_share_of_all_obs"] for x in pv])
            c1, c2, c3 = (correct[c].mean(axis=0) for c in ("C1", "C2", "C3"))
            for name, mask in (("far_invisible_share==0", far == 0), ("0<far_invisible_share<0.05", (far > 0) & (far < 0.05)),
                               ("far_invisible_share>=0.05", far >= 0.05)):
                n = int(mask.sum())
                strata_rows.append({"stratum": name, "videos": n, "C1_accuracy": float(c1[mask].mean()) if n else float("nan"),
                                    "C2_accuracy": float(c2[mask].mean()) if n else float("nan"),
                                    "C3_accuracy": float(c3[mask].mean()) if n else float("nan"),
                                    "seed_video_pairs_C1_wrong_C2_right": int((~correct["C1"] & correct["C2"])[:, mask].sum()),
                                    "seed_video_pairs_C1_right_C2_wrong": int((correct["C1"] & ~correct["C2"])[:, mask].sum())})
    base.write_csv(outs[0], rows, list(rows[0]))
    base.write_csv(outs[1], act_rows, list(act_rows[0]))
    base.write_csv(outs[2], strata_rows, list(strata_rows[0]))
    print("written:", [p.name for p in outs])


if __name__ == "__main__":
    main()
