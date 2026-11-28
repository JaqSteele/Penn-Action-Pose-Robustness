"""POST-HOC, EXPLORATORY Release 1.0 analyses after the frozen Batch E evaluation (protocol v0.16;
descriptive, Sections 5.4, 5.5, 10.6; H6 exploratory). Not part of the confirmatory H1/H2 analysis.

Runs only after Batch E (it reads the saved Batch E predictions). It never retrains, re-evaluates a
model, changes an input or informs any modelling decision. It reads:
- official test videos: label files (ground-truth joints, visibility, boxes), RTMPose test outputs,
  the saved Batch E predictions (``experiments/release1/final_evaluation/predictions.npz``);
- validation videos (training partition): label files, RTMPose training outputs and the saved
  Stage A C2/C3 predictions, for the validation-versus-test contrast.

Pose-error measurement follows protocol Section 5.4 / D-06a / D-06b / D-07a / D-34a exactly:
12 primary joints; eligible joint instance = visible ground truth that is not a corner placeholder
(x < 1 and y < 1); Euclidean error in units of s_v (median valid-box diagonal, D-12) on valid
estimates only; pixels descriptively; invalid rate separately; PCK(alpha) = eligible instances with a
valid estimate and error < alpha * s_v, over all eligible instances (invalid counts as incorrect);
alpha = 0.05 (primary) and 0.10; curve 0.00..0.20 step 0.01; normalised trapezoidal AUC.

Outputs:
- outside Git (identifiers allowed): ``experiments/release1/posthoc/per_video.csv`` and summary;
- in the repository (aggregates only, no identifiers): ``results/tables/posthoc_*.csv``,
  ``results/figures/posthoc_*.png`` and ``results/posthoc_summary.json``.

Usage (main environment, repository root):
    .venv\\Scripts\\python.exe -B analysis\\release1_posthoc.py --allow-test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from penn_pose import (boxes, dataset, est_preprocess, gt_preprocess, labels, mapping, metrics,  # noqa: E402
                       pose_io, splits, test_inputs)

DATA = labels.DEFAULT_DATA_ROOT
EXP = DATA / "experiments" / "release1"
OUT_EXT = EXP / "posthoc"
TABLES = REPO / "results" / "tables"
FIGURES = REPO / "results" / "figures"
SUMMARY = REPO / "results" / "posthoc_summary.json"
TRAIN_POSES = est_preprocess.DEFAULT_POSE_DIR
TEST_POSES = test_inputs.POSE_DIR
JOINTS = mapping.PRIMARY_JOINTS
CLASSES = dataset.CLASS_NAMES
ALPHAS = np.round(np.arange(0, 21) * 0.01, 2)
SEEDS = (0, 1, 2)
CATS = ("visible", "invisible_retained", "placeholder_partly", "placeholder_partner", "placeholder_centre")
COLOURS = {"C1": "#2a78d6", "C2": "#eb6834", "C3": "#1baf7a", "test": "#2a78d6", "validation": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


# --------------------------------------------------------------------------------------------
# Per-video measurements


def video_measures(video: labels.PennVideo, pose_dir: Path) -> dict:
    gt = gt_preprocess.prepare_gt(video)
    arrays, _ = pose_io.load_video_output(pose_dir, video.video_id)
    est = test_inputs.prepare_estimated_test(video, arrays)          # frozen steps, no partition lock
    raw = gt.joints_raw                                              # (F, 12, 2) pixels
    vis = gt.visibility                                              # (F, 12) bool
    ph = gt_preprocess.placeholder_mask(raw)
    cat = np.full(vis.shape, "", dtype=object)
    cat[vis & ~ph] = "visible"
    cat[~vis & ~ph] = "invisible_retained"
    rep = gt.report
    for j in range(len(JOINTS)):
        m = ph[:, j]
        if not m.any():
            continue
        if j in rep.partner_copied:
            cat[m, j] = "placeholder_partner"
        elif j in rep.centre_fallback:
            cat[m, j] = "placeholder_centre"
        else:
            cat[m, j] = "placeholder_partly"
    visible_placeholder = int((vis & ph).sum())
    eligible = vis & ~ph
    valid = np.asarray(arrays["valid12"], dtype=bool)
    s_v = est.frame.scale
    err_px = np.linalg.norm(np.asarray(arrays["keypoints12"], dtype=np.float64) - raw, axis=-1)
    err_s = err_px / s_v
    # Discrepancy between the two recogniser inputs (both normalised by the same c_v, s_v; in s_v units)
    disc = np.linalg.norm(gt.joints_normalised - est.keypoints_normalised, axis=-1)
    return {"video": video, "cat": cat, "eligible": eligible, "valid": valid, "err_s": err_s, "err_px": err_px,
            "disc": disc, "s_v": s_v, "box_fallback": est.frame.used_fallback, "visible_placeholder": visible_placeholder,
            "report": rep, "unscorable_frames": int((~eligible.any(axis=1)).sum())}


# --------------------------------------------------------------------------------------------
# Predictions


def test_predictions():
    z = np.load(EXP / "final_evaluation" / "predictions.npz", allow_pickle=False)
    ids, y = z["ids"].tolist(), z["y_true"]
    preds = {c: {s: z[f"{c}_seed{s}"] for s in SEEDS} for c in ("C1", "C2", "C3")}
    return ids, y, preds


def validation_predictions():
    ids = y = None
    preds = {"C1": {}, "C2": {}, "C3": {}}
    for s in SEEDS:
        z = np.load(EXP / "stage_a_c2" / f"lr0.001_wd0.0001_p0.1_E130_seed{s}" / "predictions.npz", allow_pickle=False)
        z3 = np.load(EXP / "stage_a_c3" / f"lr0.001_wd0.0001_p0.1_E130_seed{s}" / "predictions.npz", allow_pickle=False)
        if ids is None:
            ids, y = z["ids"].tolist(), z["y_true"]
        assert z["ids"].tolist() == ids == z3["ids"].tolist() and np.array_equal(z3["y_true"], y)
        preds["C1"][s], preds["C2"][s], preds["C3"][s] = z["y_pred_gt_rerun"], z["y_pred"], z3["y_pred"]
    return ids, y, preds


# --------------------------------------------------------------------------------------------
# Aggregation helpers


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def pck_curve(eligible_valid_err: np.ndarray, n_eligible: int) -> np.ndarray:
    """PCK at ALPHAS: valid errors strictly below alpha*s_v, over all eligible instances."""
    return np.array([(eligible_valid_err < a).sum() / n_eligible if n_eligible else np.nan for a in ALPHAS])


def auc(curve: np.ndarray) -> float:
    return float(np.sum(0.01 * (curve[1:] + curve[:-1]) / 2) / 0.20)


def error_row(errs_valid, n_eligible, n_invalid, px_valid):
    curve = pck_curve(errs_valid, n_eligible)
    return {"eligible": n_eligible, "invalid": n_invalid, "invalid_rate": n_invalid / n_eligible if n_eligible else np.nan,
            "n_valid_error": len(errs_valid), "mean_sv": float(np.mean(errs_valid)) if len(errs_valid) else np.nan,
            "median_sv": q(errs_valid, 50), "p25_sv": q(errs_valid, 25), "p75_sv": q(errs_valid, 75),
            "p90_sv": q(errs_valid, 90), "median_px": q(px_valid, 50),
            "pck_0.05": float(curve[5]), "pck_0.10": float(curve[10]), "auc_0_0.20": auc(curve)}


def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def per_class_f1(y, preds):
    return {c: np.array([metrics.per_class_f1(y, preds[c][s]) for s in SEEDS]) for c in preds}


# --------------------------------------------------------------------------------------------


def analyse_split(name, ids, y, preds, pose_dir, allow_test):
    vids = [labels.load_video(v, allow_test=allow_test) for v in ids]
    meas = [video_measures(v, pose_dir) for v in vids]
    correct = {c: np.array([preds[c][s] == y for s in SEEDS]) for c in preds}      # (3, n) bool
    return vids, meas, correct


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    if not args.allow_test:
        ap.error("this post-hoc analysis reads the official test partition; it needs --allow-test")
    for p in (OUT_EXT, SUMMARY):
        if p.exists():
            sys.exit(f"Refusing to overwrite {p}")
    existing = sorted(TABLES.glob("posthoc_*")) + sorted(FIGURES.glob("posthoc_*"))
    if existing:
        sys.exit(f"Refusing to overwrite existing post-hoc outputs: {existing[:3]}")

    t_ids, t_y, t_pred = test_predictions()
    membership, _ = test_inputs.load_membership()
    assert tuple(t_ids) == membership, "Batch E predictions are not in membership order"
    v_ids, v_y, v_pred = validation_predictions()
    assert set(v_ids) == {k for k, s in dataset.training_split().items() if s == "validation"}
    splits_data = {
        "test": (t_ids, t_y, t_pred) + analyse_split("test", t_ids, t_y, t_pred, TEST_POSES, True)[0:3],
        "validation": (v_ids, v_y, v_pred) + analyse_split("validation", v_ids, v_y, v_pred, TRAIN_POSES, False)[0:3],
    }
    summary = {"note": "Exploratory, post-hoc and descriptive (protocol v0.16, Sections 5.4, 10.6). No model was "
                       "retrained or re-evaluated; predictions are the saved Batch E and Stage A outputs."}
    per_video_rows = []

    # ---------- A. Ground-truth input composition (what the C1 test inputs are made of) ----------
    comp_rows, comp_action_rows, comp_joint_rows = [], [], []
    for split, (ids, y, preds, vids, meas, correct) in splits_data.items():
        counts = defaultdict(int)
        by_action = defaultdict(lambda: defaultdict(int))
        by_joint = defaultdict(lambda: defaultdict(int))
        tracks = defaultdict(int)
        for v, m in zip(vids, meas):
            for c in CATS:
                n = int((m["cat"] == c).sum())
                counts[c] += n
                by_action[v.action][c] += n
                for j in range(len(JOINTS)):
                    by_joint[JOINTS[j]][c] += int((m["cat"][:, j] == c).sum())
            r = m["report"]
            tracks["partly"] += len(r.partly_tracks)
            tracks["partner"] += len(r.partner_copied)
            tracks["centre"] += len(r.centre_fallback)
            tracks["visible_placeholder_obs"] += m["visible_placeholder"]
        total = sum(counts.values())
        comp_rows.append({"split": split, "videos": len(vids), "joint_observations": total,
                          **{f"{c}_share": counts[c] / total for c in CATS},
                          "tracks_partly": tracks["partly"], "tracks_partner_copied": tracks["partner"],
                          "tracks_centre_fallback": tracks["centre"],
                          "visible_placeholder_observations": tracks["visible_placeholder_obs"],
                          "videos_with_centre_fallback": sum(1 for m in meas if m["report"].centre_fallback),
                          "videos_with_any_placeholder_repair": sum(1 for m in meas if m["report"].n_placeholder_points)})
        if split == "test":
            for a in CLASSES:
                tot = sum(by_action[a].values())
                comp_action_rows.append({"action": a, "videos": sum(1 for v in vids if v.action == a),
                                         **{f"{c}_share": by_action[a][c] / tot for c in CATS}})
            for j in JOINTS:
                tot = sum(by_joint[j].values())
                comp_joint_rows.append({"joint": j, **{f"{c}_share": by_joint[j][c] / tot for c in CATS}})
    summary["gt_composition"] = comp_rows

    # ---------- B. Per-class F1 and the C1 - C2 difference (test and validation) ----------
    cls_rows = []
    f1 = {split: per_class_f1(d[1], d[2]) for split, d in splits_data.items()}
    for split, d in splits_data.items():
        y = d[1]
        for k, a in enumerate(CLASSES):
            row = {"split": split, "action": a, "n_videos": int((y == k).sum())}
            for c in ("C1", "C2", "C3"):
                row[f"{c}_f1_mean"] = float(f1[split][c][:, k].mean())
                for s in SEEDS:
                    row[f"{c}_f1_seed{s}"] = float(f1[split][c][s, k])
            row["C1_minus_C2_mean"] = row["C1_f1_mean"] - row["C2_f1_mean"]
            row["C3_minus_C2_mean"] = row["C3_f1_mean"] - row["C2_f1_mean"]
            cls_rows.append(row)
    summary["macro_f1_mean_over_seeds"] = {split: {c: float(f1[split][c].mean(axis=1).mean()) for c in f1[split]}
                                          for split in f1}

    # ---------- C. Video-level flips between C1 and C2, by ground-truth composition stratum ----------
    flip_rows = []
    for split, (ids, y, preds, vids, meas, correct) in splits_data.items():
        c1 = correct["C1"].mean(axis=0)
        c2 = correct["C2"].mean(axis=0)
        c3 = correct["C3"].mean(axis=0)
        placeholder_share = np.array([np.isin(m["cat"], CATS[2:]).mean() for m in meas])
        invisible_share = np.array([(m["cat"] == "invisible_retained").mean() for m in meas])
        has_centre = np.array([bool(m["report"].centre_fallback) for m in meas])
        has_partner = np.array([bool(m["report"].partner_copied) for m in meas])
        strata = {
            "all": np.ones(len(ids), bool),
            "has_centre_fallback_track": has_centre,
            "has_partner_copy_track_no_centre": has_partner & ~has_centre,
            "no_placeholder_repair": placeholder_share == 0,
            "invisible_retained_share>=0.25": invisible_share >= 0.25,
            "invisible_retained_share<0.25": invisible_share < 0.25,
        }
        for sname, mask in strata.items():
            n = int(mask.sum())
            flip_rows.append({
                "split": split, "stratum": sname, "videos": n,
                "C1_accuracy": float(c1[mask].mean()) if n else np.nan, "C2_accuracy": float(c2[mask].mean()) if n else np.nan,
                "C3_accuracy": float(c3[mask].mean()) if n else np.nan,
                "C1_minus_C2_accuracy": float((c1 - c2)[mask].mean()) if n else np.nan,
                "seed_video_pairs_C1_right_C2_wrong": int((correct["C1"] & ~correct["C2"])[:, mask].sum()),
                "seed_video_pairs_C1_wrong_C2_right": int((~correct["C1"] & correct["C2"])[:, mask].sum()),
                "share_of_all_C1_wrong_C2_right": float((~correct["C1"] & correct["C2"])[:, mask].sum()
                                                         / max(1, (~correct["C1"] & correct["C2"]).sum())),
            })
        for v, m, a, b, cc, ps, iv in zip(vids, meas, c1, c2, c3, placeholder_share, invisible_share):
            el, va = m["eligible"], m["valid"]
            ev = m["err_s"][el & va]
            per_video_rows.append({"split": split, "video_id": v.video_id, "action": v.action, "pose": v.pose,
                                   "n_frames": v.n_frames, "s_v": m["s_v"], "box_fallback": m["box_fallback"],
                                   "eligible": int(el.sum()), "invalid": int((el & ~va).sum()),
                                   "mean_err_sv": float(ev.mean()) if len(ev) else np.nan,
                                   "median_err_sv": q(ev, 50), "unscorable_frames": m["unscorable_frames"],
                                   "placeholder_share": float(ps), "invisible_retained_share": float(iv),
                                   "centre_fallback_tracks": len(m["report"].centre_fallback),
                                   "partner_copy_tracks": len(m["report"].partner_copied),
                                   "mean_input_discrepancy_sv": float(m["disc"].mean()),
                                   "C1_acc": float(a), "C2_acc": float(b), "C3_acc": float(cc)})

    # ---------- D. Pose-estimation error (Section 5.4) ----------
    err_rows, curve_rows, action_rows, lr_rows, disc_rows = [], [], [], [], []
    for split, (ids, y, preds, vids, meas, correct) in splits_data.items():
        E = np.concatenate([m["err_s"].ravel() for m in meas])
        P = np.concatenate([m["err_px"].ravel() for m in meas])
        EL = np.concatenate([m["eligible"].ravel() for m in meas])
        VA = np.concatenate([m["valid"].ravel() for m in meas])
        J = np.concatenate([np.tile(np.arange(len(JOINTS)), m["err_s"].shape[0]) for m in meas])
        A = np.concatenate([np.full(m["err_s"].size, m["video"].action, dtype=object) for m in meas])
        ev = EL & VA
        err_rows.append({"split": split, "joint": "all", **error_row(E[ev], int(EL.sum()), int((EL & ~VA).sum()), P[ev]),
                         "unscorable_frames": sum(m["unscorable_frames"] for m in meas),
                         "total_frames": sum(m["err_s"].shape[0] for m in meas)})
        curve = pck_curve(E[ev], int(EL.sum()))
        for a_, pv in zip(ALPHAS, curve):
            curve_rows.append({"split": split, "alpha": float(a_), "pck": float(pv)})
        for j, name in enumerate(JOINTS):
            mj = J == j
            err_rows.append({"split": split, "joint": name,
                             **error_row(E[ev & mj], int((EL & mj).sum()), int((EL & ~VA & mj).sum()), P[ev & mj]),
                             "unscorable_frames": "", "total_frames": ""})
        if split == "test":
            for a in CLASSES:
                ma = A == a
                row = {"action": a, **{k: v for k, v in error_row(E[ev & ma], int((EL & ma).sum()),
                                                                     int((EL & ~VA & ma).sum()), P[ev & ma]).items()
                                         if k in ("eligible", "median_sv", "p90_sv", "pck_0.05", "pck_0.10")}}
                for j, name in enumerate(JOINTS):
                    sel = ev & ma & (J == j)
                    row[f"median_sv_{name}"] = q(E[sel], 50)
                action_rows.append(row)
            # Left/right: per video, median error of left minus right for each partner pair (eligible, valid)
            for j, name in enumerate(JOINTS):
                if not name.startswith("left_"):
                    continue
                pj = mapping.PARTNER[j]
                diffs = []
                for m in meas:
                    a1 = m["err_s"][:, j][m["eligible"][:, j] & m["valid"][:, j]]
                    a2 = m["err_s"][:, pj][m["eligible"][:, pj] & m["valid"][:, pj]]
                    if len(a1) and len(a2):
                        diffs.append(np.median(a1) - np.median(a2))
                diffs = np.array(diffs)
                lr_rows.append({"pair": name.replace("left_", ""), "videos_with_both": len(diffs),
                                "median_left_minus_right_sv": q(diffs, 50), "p25": q(diffs, 25), "p75": q(diffs, 75),
                                "share_left_worse": float((diffs > 0).mean()) if len(diffs) else np.nan,
                                "left_median_sv": q(E[ev & (J == j)], 50), "right_median_sv": q(E[ev & (J == pj)], 50),
                                "left_eligible_share": float(EL[J == j].mean()), "right_eligible_share": float(EL[J == pj].mean())})
        # GT-versus-estimated input discrepancy by ground-truth category
        D_ = np.concatenate([m["disc"].ravel() for m in meas])
        C_ = np.concatenate([m["cat"].ravel() for m in meas])
        for c in CATS:
            sel = C_ == c
            disc_rows.append({"split": split, "gt_category": c, "joint_frames": int(sel.sum()),
                              "share": float(sel.mean()), "median_discrepancy_sv": q(D_[sel], 50),
                              "p75_discrepancy_sv": q(D_[sel], 75), "p90_discrepancy_sv": q(D_[sel], 90)})

    # ---------- E. Pose quality versus recognition outcome (test; per-video error quartiles) ----------
    qual_rows = []
    tv = [r for r in per_video_rows if r["split"] == "test" and np.isfinite(r["mean_err_sv"])]
    edges = np.percentile([r["mean_err_sv"] for r in tv], [25, 50, 75])
    for k, (lo, hi) in enumerate(zip([-np.inf, *edges], [*edges, np.inf])):
        sel = [r for r in tv if lo < r["mean_err_sv"] <= hi]
        qual_rows.append({"quartile_of_video_mean_error": k + 1, "videos": len(sel),
                          "mean_err_sv_range": f"{max(lo, 0):.4f}-{hi:.4f}" if np.isfinite(hi) else f">{lo:.4f}",
                          "C1_accuracy": float(np.mean([r["C1_acc"] for r in sel])),
                          "C2_accuracy": float(np.mean([r["C2_acc"] for r in sel])),
                          "C3_accuracy": float(np.mean([r["C3_acc"] for r in sel])),
                          "mean_placeholder_share": float(np.mean([r["placeholder_share"] for r in sel]))})
    summary["unscored_test_videos_no_eligible_joint"] = sum(1 for r in per_video_rows if r["split"] == "test"
                                                           and not np.isfinite(r["mean_err_sv"]))

    # ---------- F. H6 exploratory: class-level joint error versus class-level performance change ----------
    from scipy.stats import spearmanr
    h6_rows = []
    test_cls = {r["action"]: r for r in cls_rows if r["split"] == "test"}
    act = {r["action"]: r for r in action_rows}
    for name in JOINTS:
        xs = [act[a][f"median_sv_{name}"] for a in CLASSES]
        ok = [i for i, x in enumerate(xs) if np.isfinite(x)]
        for change in ("C2_minus_C1", "C3_minus_C1"):
            ys = [(test_cls[a]["C2_f1_mean"] if change == "C2_minus_C1" else test_cls[a]["C3_f1_mean"])
                  - test_cls[a]["C1_f1_mean"] for a in CLASSES]
            rho, _ = spearmanr([xs[i] for i in ok], [ys[i] for i in ok])
            h6_rows.append({"joint": name, "performance_change": change, "classes": len(ok), "spearman_rho": float(rho)})

    # ---------- write ----------
    OUT_EXT.mkdir(parents=True)
    write_csv(OUT_EXT / "per_video.csv", per_video_rows, list(per_video_rows[0]))
    write_csv(TABLES / "posthoc_gt_composition_by_split.csv", comp_rows, list(comp_rows[0]))
    write_csv(TABLES / "posthoc_gt_composition_by_action_test.csv", comp_action_rows, list(comp_action_rows[0]))
    write_csv(TABLES / "posthoc_gt_composition_by_joint_test.csv", comp_joint_rows, list(comp_joint_rows[0]))
    write_csv(TABLES / "posthoc_per_class_f1.csv", cls_rows, list(cls_rows[0]))
    write_csv(TABLES / "posthoc_c1_c2_by_gt_stratum.csv", flip_rows, list(flip_rows[0]))
    write_csv(TABLES / "posthoc_pose_error_per_joint.csv", err_rows, list(err_rows[0]))
    write_csv(TABLES / "posthoc_pck_curve.csv", curve_rows, list(curve_rows[0]))
    write_csv(TABLES / "posthoc_pose_error_by_action_test.csv", action_rows, list(action_rows[0]))
    write_csv(TABLES / "posthoc_left_right_test.csv", lr_rows, list(lr_rows[0]))
    write_csv(TABLES / "posthoc_input_discrepancy_by_gt_category.csv", disc_rows, list(disc_rows[0]))
    write_csv(TABLES / "posthoc_quality_vs_accuracy_test.csv", qual_rows, list(qual_rows[0]))
    write_csv(TABLES / "posthoc_h6_exploratory_test.csv", h6_rows, list(h6_rows[0]))
    figures(curve_rows, err_rows, cls_rows, comp_action_rows)
    summary.update({"pose_error_overall": [r for r in err_rows if r["joint"] == "all"],
                    "outputs": sorted(p.name for p in list(TABLES.glob("posthoc_*")) + list(FIGURES.glob("posthoc_*")))})
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, default=float)
        fh.write("\n")
    print(json.dumps({k: summary[k] for k in ("macro_f1_mean_over_seeds", "unscored_test_videos_no_eligible_joint")}, indent=2))


def figures(curve_rows, err_rows, cls_rows, comp_action_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. PCK curve, test and validation
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for split in ("test", "validation"):
        r = [x for x in curve_rows if x["split"] == split]
        ax.plot([x["alpha"] for x in r], [x["pck"] for x in r], color=COLOURS[split], lw=2, label=split)
    for a in (0.05, 0.10):
        ax.axvline(a, color=GRID, lw=1, zorder=0)
    ax.set_xlabel("threshold α (fraction of s_v)")
    ax.set_ylabel("PCK (12 primary joints)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False)
    ax.set_title("RTMPose-M PCK curve (eligible ground-truth joints)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "posthoc_pck_curve.png", dpi=200)
    plt.close(fig)

    # 2. Per-joint error, test: median with IQR
    rows = [r for r in err_rows if r["split"] == "test" and r["joint"] != "all"]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    yy = np.arange(len(rows))
    ax.hlines(yy, [r["p25_sv"] for r in rows], [r["p75_sv"] for r in rows], color="#86b6ef", lw=4)
    ax.plot([r["median_sv"] for r in rows], yy, "o", color="#1c5cab", ms=6)
    ax.set_yticks(yy, [r["joint"].replace("_", " ") for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("error / s_v (median and interquartile range; valid estimates)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_title("Test per-joint RTMPose-M error", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "posthoc_per_joint_error_test.png", dpi=200)
    plt.close(fig)

    # 3. Per-class C1 - C2 F1, test versus validation
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    yy = np.arange(len(CLASSES))
    for off, split in ((-0.2, "test"), (0.2, "validation")):
        vals = [next(r for r in cls_rows if r["split"] == split and r["action"] == a)["C1_minus_C2_mean"] for a in CLASSES]
        ax.barh(yy + off, vals, height=0.36, color=COLOURS[split], label=split)
    ax.axvline(0, color="#c3c2b7", lw=1)
    ax.set_yticks(yy, [a.replace("_", " ") for a in CLASSES])
    ax.invert_yaxis()
    ax.set_xlabel("F1(C1) − F1(C2), mean over seeds (negative: estimated test poses better)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Per-class C1 − C2 difference", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "posthoc_per_class_c1_minus_c2.png", dpi=200)
    plt.close(fig)

    # 4. Ground-truth input composition by action (test)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    yy = np.arange(len(CLASSES))
    left = np.zeros(len(CLASSES))
    shades = {"visible": "#1c5cab", "invisible_retained": "#86b6ef", "placeholder_partly": "#eda100",
              "placeholder_partner": "#eb6834", "placeholder_centre": "#e34948"}
    for c in CATS:
        vals = np.array([next(r for r in comp_action_rows if r["action"] == a)[f"{c}_share"] for a in CLASSES])
        ax.barh(yy, vals, left=left, color=shades[c], label=c.replace("_", " "), edgecolor="#fcfcfb", linewidth=0.8)
        left += vals
    ax.set_yticks(yy, [a.replace("_", " ") for a in CLASSES])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of ground-truth joint observations (12 primary joints)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.set_title("Test ground-truth input composition by action", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIGURES / "posthoc_gt_composition_by_action_test.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
