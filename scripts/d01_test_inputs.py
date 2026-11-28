"""D-01: official test membership, test-input cache, its committed record and verification.

Commands (main environment, repository root), all requiring --allow-test (authorised D-01 use):

    membership     derive the official test membership from the label files' partition flags and
                   write configs/inputs/release1-test-membership.json (never overwriting)
    pose-manifest  after complete test inference, write manifests/poses-rtmpose_m-test-sha256.txt
    build          build the test-input cache (C:\\datasets\\penn-action\\inputs\\release1-test)
    record         write configs/inputs/release1-test-cache.json from the built cache
    verify         check the cache against the record and the membership manifest, the label, pose
                   and (with --frames) frame manifests, and an exact rebuild

Frame extraction and frame checks use the existing scripts:
    scripts\\extract_frames.py --partition test --allow-test
    scripts\\verify_frames.py --partition test --allow-test
Test inference: scripts\\run_rtmpose_test.py --allow-test (RTMPose environment).

Nothing here computes a prediction or a metric. Usage:
    .venv\\Scripts\\python.exe -B scripts\\d01_test_inputs.py <command> --allow-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from penn_pose import integrity, test_inputs as ti  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["membership", "pose-manifest", "build", "record", "verify"])
    ap.add_argument("--allow-test", action="store_true", help="explicit D-01 authorisation")
    ap.add_argument("--frames", action="store_true", help="verify: also re-hash every test frame")
    args = ap.parse_args(argv)
    if not args.allow_test:
        ap.error("D-01 reads the official test partition; it needs --allow-test")

    if args.command == "membership":
        manifest = ti.derive_membership(allow_test=True)
        ti._write_json_x(ti.MEMBERSHIP_PATH, manifest)
        print(f"Wrote {ti.MEMBERSHIP_PATH.relative_to(REPO_ROOT)}: {manifest['n_videos']} videos, "
              f"ids_sha256 {manifest['ids_sha256']}")
    elif args.command == "pose-manifest":
        ids, _ = ti.load_membership()
        sha = ti.write_pose_manifest(ids=ids)
        print(f"Wrote {ti.POSE_MANIFEST} (sha256 {sha})")
    elif args.command == "build":
        report = ti.build_cache(allow_test=True)
        print(json.dumps({"n_videos": report["n_videos"], "elapsed_s": report["elapsed_s"],
                          "est_imputation": {k: report["est_imputation"][k] for k in
                                             ("videos", "frames", "invalid_observations", "step1_points",
                                              "step2_points", "step3_points", "step4_points")},
                          "gt_placeholder_repair": report["gt_placeholder_repair"]}, indent=2))
    elif args.command == "record":
        record = ti.make_record()
        ti._write_json_x(ti.CACHE_RECORD, record)
        print(f"Wrote {ti.CACHE_RECORD.relative_to(REPO_ROOT)} (sha256 {integrity.sha256_file(ti.CACHE_RECORD)})")
    elif args.command == "verify":
        arrays = ti.verify_cache(rebuild=True, allow_test=True)
        ids, _ = ti.load_membership()
        extra = ti.check_sources(ids, full=True) if args.frames else {}
        for name in (ti.GT_FILE, ti.EST_FILE):
            a = arrays[name]
            print(f"{name}: OK X {a['X'].shape} {a['X'].dtype}, y {a['y'].shape} {a['y'].dtype}, "
                  f"ids {a['ids'].shape} {a['ids'].dtype}")
        print("Verified the test-input cache: record, membership, file hashes, formats, alignment, "
              f"label and pose manifests and an exact rebuild all match{'; frames: ' + str(extra) if extra else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
