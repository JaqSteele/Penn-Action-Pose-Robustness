"""D-01: RTMPose-M inference on the official Penn Action TEST videos (protocol D-03, D-04, D-05, D-34a).

The model loading, determinism settings and per-video procedure are imported unchanged from
``scripts/run_rtmpose.py`` (``load_model``, ``infer_video``, ``git_state``): the same config and
checkpoint (SHA-256 verified before loading), flip test, FP32, one D-05 box per call, every frame.
The per-video output arrays are built exactly as in that script; only the partition lock differs
(test videos are loaded with ``allow_test=True``) and the metadata records ``"partition": "test"``.

Resumable and safe: each video is written to ``<out>.incomplete`` and then moved into ``<out>``
(``.npz`` first, ``.json`` last). On restart, complete videos (both files present and valid) are
skipped; leftover staging files are discarded and recomputed; a final folder holding only one of a
video's two files stops the run for inspection. A failed video is retried once; a second failure
stops the run (nothing partial is accepted).

Usage (RTMPose environment, repository root; separately authorised D-01 step):
    C:\\venvs\\penn-action-rtmpose\\Scripts\\python.exe -B scripts\\run_rtmpose_test.py --allow-test
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

import run_rtmpose as base  # noqa: E402  (training inference script, unchanged)
from penn_pose import boxes, inference_config as ic, labels, mapping, pose_io  # noqa: E402

MEMBERSHIP = REPO / "configs" / "inputs" / "release1-test-membership.json"
DEFAULT_OUT = labels.DEFAULT_DATA_ROOT / "poses" / "rtmpose_m" / "test"
EXPECTED = 1068


def membership_ids():
    m = json.loads(MEMBERSHIP.read_text(encoding="utf-8"))
    ids = m["ids"]
    digest = hashlib.sha256("".join(f"{i}\n" for i in ids).encode("utf-8")).hexdigest()
    if m.get("partition") != "test" or len(ids) != EXPECTED or m.get("n_videos") != EXPECTED \
            or ids != sorted(set(ids)) or digest != m.get("ids_sha256"):
        sys.exit("The test-membership manifest is invalid; stopping.")
    return ids


def complete(out_dir, vid, n_frames):
    npz, js = pose_io.output_paths(out_dir, vid)
    if npz.exists() and js.exists():
        arrays, meta = pose_io.load_video_output(out_dir, vid)
        if pose_io.validate_arrays(arrays) != n_frames or meta.get("partition") != "test" \
                or meta.get("config_sha256") != ic.CONFIG_SHA256 or meta.get("checkpoint_sha256") != ic.CHECKPOINT_SHA256:
            sys.exit(f"{vid}: existing output is inconsistent; stopping for inspection.")
        return True
    if npz.exists() or js.exists():
        sys.exit(f"{vid}: only one of the two output files exists in {out_dir}; stopping for inspection.")
    return False


def arrays_and_meta(v, kps, scs, used, aligned, valid_box, secs, flags, env, commit, dirty):
    """Exactly as scripts/run_rtmpose.py (full outputs), with partition "test" and no subset."""
    W, H = v.image_width, v.image_height
    valid17 = pose_io.keypoint_validity(kps, scs)
    arrays = {
        "frame_index": np.arange(1, v.n_frames + 1, dtype=np.int32),
        "image_size": np.array([W, H], dtype=np.int32),
        "bbox_annotation": aligned, "bbox_used": used, "bbox_replaced": ~valid_box,
        "keypoints17": kps, "scores17": scs, "valid17": valid17,
        "keypoints12": mapping.coco_to_primary(kps), "scores12": scs[:, list(mapping.COCO_INDEX_FOR_PRIMARY)],
        "valid12": valid17[:, list(mapping.COCO_INDEX_FOR_PRIMARY)],
    }
    meta = {"video_id": v.video_id, "partition": "test",
            "action": v.action, "n_frames": v.n_frames,
            "image_width": W, "image_height": H, "dimensions_width": v.dims_width,
            "bbox_frames_replaced": int((~valid_box).sum()),
            "bbox_full_image_fallback": bool(not valid_box.any()),
            "n_invalid_keypoints17": int((~valid17).sum()),
            "seconds": round(secs, 2), "settings": ic.SETTINGS, "torch_flags": flags, "env": env,
            "config_sha256": ic.CONFIG_SHA256, "checkpoint_sha256": ic.CHECKPOINT_SHA256,
            "git_commit": commit, "git_dirty": dirty, "primary_joints": list(mapping.PRIMARY_JOINTS),
            "coco_keypoints": list(mapping.COCO_KEYPOINTS)}
    return arrays, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true", help="explicit D-01 authorisation")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if not args.allow_test:
        sys.exit("Inference on test videos is a D-01 step and requires --allow-test.")
    root, out_dir = labels.DEFAULT_DATA_ROOT, Path(args.out_dir)
    staging = out_dir.with_name(out_dir.name + ".incomplete")
    ids = membership_ids()
    for vid in ids:
        if labels.read_partition_flag(vid, root) != labels.TEST_FLAG:
            sys.exit(f"{vid} is not a test-partition video; stopping.")
    out_dir.mkdir(parents=True, exist_ok=True)
    if staging.exists():
        leftovers = [p for p in staging.iterdir()]
        if any(not (p.stem.isdigit() and p.suffix in (".json", ".npz")) for p in leftovers):
            sys.exit(f"{staging} holds unexpected files; stopping for inspection.")
        for p in leftovers:                                    # never accepted: recomputed below
            p.unlink()
        print(f"Discarded {len(leftovers)} incomplete staging file(s) from an interrupted run", flush=True)
    staging.mkdir(exist_ok=True)

    import torch
    import mmcv
    import mmpose
    model, flags = base.load_model(args.device)
    commit, dirty = base.git_state()
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "mmpose": mmpose.__version__,
           "mmcv": mmcv.__version__, "numpy": np.__version__, "platform": platform.platform(),
           "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None}
    run = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "partition": "test", "videos": len(ids),
           "out_dir": str(out_dir), "settings": ic.SETTINGS, "torch_flags": flags, "env": env, "git_commit": commit,
           "git_dirty": dirty, "config_sha256": ic.CONFIG_SHA256, "checkpoint_sha256": ic.CHECKPOINT_SHA256,
           "skipped_complete": 0, "processed": 0, "retries": [], "per_video": {}}
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t_run = time.time()
    status = "complete"
    try:
        for vid in ids:
            v = labels.load_video(vid, root, allow_test=True)
            if v.is_train:
                sys.exit(f"{vid}: not a test video; stopping.")
            if complete(out_dir, vid, v.n_frames):
                run["skipped_complete"] += 1
                continue
            W, H = v.image_width, v.image_height
            aligned = boxes.align_boxes(v.bbox, v.n_frames)
            valid_box = boxes.valid_box_mask(aligned, W, H)
            used = boxes.crop_boxes(v.bbox, v.n_frames, W, H)
            idx = list(range(1, v.n_frames + 1))
            for attempt in (1, 2):
                try:
                    t0 = time.time()
                    kps, scs = base.infer_video(model, v, idx, used, root)
                    secs = time.time() - t0
                    break
                except Exception as exc:                       # retried once, then the run stops
                    run["retries"].append({"video": vid, "attempt": attempt, "error": repr(exc)[:300]})
                    print(f"{vid}: attempt {attempt} failed: {exc!r}", flush=True)
                    if attempt == 2:
                        raise
            arrays, meta = arrays_and_meta(v, kps, scs, used, aligned, valid_box, secs, flags, env, commit, dirty)
            pose_io.save_video_output(staging, vid, arrays, meta)
            s_npz, s_json = pose_io.output_paths(staging, vid)
            f_npz, f_json = pose_io.output_paths(out_dir, vid)
            os.replace(s_npz, f_npz)
            os.replace(s_json, f_json)
            run["processed"] += 1
            run["per_video"][vid] = {"frames": len(idx), "seconds": round(secs, 2)}
            print(f"{vid}: {len(idx)} frames in {secs:.1f} s ({1000 * secs / len(idx):.1f} ms/frame)", flush=True)
    except BaseException:
        status = "stopped"
        raise
    finally:
        run["status"] = status
        run["seconds_total"] = round(time.time() - t_run, 1)
        if args.device.startswith("cuda"):
            run["peak_gpu_memory_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(out_dir / f"run_{time.strftime('%Y%m%d-%H%M%S')}.json", "x", encoding="utf-8") as fh:
            json.dump(run, fh, indent=2)
        print(json.dumps({k: run[k] for k in ("status", "processed", "skipped_complete", "seconds_total")}),
              f"retries={len(run['retries'])}", run.get("peak_gpu_memory_mib"), flush=True)
    if not any(staging.iterdir()):
        staging.rmdir()


if __name__ == "__main__":
    main()
