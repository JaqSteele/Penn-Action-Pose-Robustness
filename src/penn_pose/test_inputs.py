"""D-01: the official test membership, the held-out test recogniser inputs, their committed integrity
record, verification (including an exact rebuild) and the hash-verifying loader.

This module reads the official test partition. Every function that does so requires an explicit
``allow_test=True`` keyword; it is used only by the D-01 command (``scripts/d01_test_inputs.py``)
and, through ``final_eval.load_test_inputs``, by the final evaluation. Nothing here computes a
prediction or a metric.

Preprocessing is the frozen training pipeline, unchanged (protocol Sections 5-6, 9.4, 9.5.1):
ground truth through ``gt_preprocess.prepare_gt``; estimates through the frozen
``est_preprocess.check_consistency``, ``boxes.video_centre_scale``, ``est_preprocess.impute_estimates``
and ``normalise.normalise`` (the body of ``est_preprocess.prepare_estimated_from`` without its
training-partition lock); then ``dataset.video_input`` (D-20). Tests check bit-identity with the
training builder on training videos.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import (boxes, dataset, est_preprocess, gt_preprocess, inference_config, integrity, labels,
               normalise, pose_io, runs, splits, temporal)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = labels.DEFAULT_DATA_ROOT
MANIFESTS_DIR = DATA_ROOT / "manifests"
MEMBERSHIP_PATH = REPO_ROOT / "configs" / "inputs" / "release1-test-membership.json"
CACHE_RECORD = REPO_ROOT / "configs" / "inputs" / "release1-test-cache.json"
CACHE_DIR = DATA_ROOT / "inputs" / "release1-test"
POSE_DIR = DATA_ROOT / "poses" / "rtmpose_m" / "test"
LABELS_MANIFEST = MANIFESTS_DIR / "labels-sha256.txt"
FRAMES_MANIFEST = MANIFESTS_DIR / "frames-test-sha256.txt"
FRAME_REPORT = MANIFESTS_DIR / "d01-frames-test.json"
POSE_MANIFEST = MANIFESTS_DIR / "poses-rtmpose_m-test-sha256.txt"

EXPECTED_TEST_VIDEOS = 1068
MEMBERSHIP_NAME = "penn-action-test-membership"
MEMBERSHIP_KEYS = ("manifest", "schema", "partition", "n_videos", "ids", "ids_sha256", "source")
GT_FILE, EST_FILE = "gt_test.npz", "est_test.npz"
DATA_FILES = (GT_FILE, EST_FILE, "class_map.json", "build_report.json")
MANIFEST_NAME = "inputs-sha256.txt"
SET_ARRAYS = ("X", "y", "ids", "subset", "n_frames")
EST_COUNT_ARRAYS = ("step1_points", "step2_points", "step3_points", "step4_points")
NPZ_KEYS = {GT_FILE: set(SET_ARRAYS), EST_FILE: set(SET_ARRAYS) | set(EST_COUNT_ARRAYS)}
SOURCE_FILE = {"gt": GT_FILE, "est": EST_FILE}
RECORD_TITLE = "Release 1.0 D-01 test recogniser-input cache record"
RECORD_SCHEMA = 1
RECORD_KEYS = ("record", "schema", "cache_dir", "built", "build_git", "manifest", "manifest_sha256", "files",
               "n_videos", "ids_sha256", "labels_sha256", "membership_sha256", "sources", "inference",
               "input_source_sha256", "verification")
#: The code that determines the test inputs and the test pose outputs (repository-relative paths). The
#: build report and the record store their SHA-256 (LF line endings); verification refuses if any
#: differs from the current file, so the exact rebuild is always done with the recorded code.
INPUT_SOURCES = tuple(f"src/penn_pose/{m}.py" for m in (
    "test_inputs", "dataset", "gt_preprocess", "est_preprocess", "boxes", "normalise", "temporal", "mapping",
    "labels", "pose_io", "integrity", "splits", "inference_config")) + (
    "scripts/d01_test_inputs.py", "scripts/run_rtmpose_test.py", "scripts/run_rtmpose.py")


class D01Error(RuntimeError):
    """A D-01 integrity or consistency check failed."""


def _require(allow_test) -> None:
    if allow_test is not True:
        raise labels.TestPartitionAccessError("this D-01 step reads the official test partition and needs "
                                              "allow_test=True (authorised D-01 or final-evaluation use only)")


def ids_sha256(ids: Sequence[str]) -> str:
    """SHA-256 of the identifiers, one per line, each followed by a newline (UTF-8)."""
    return hashlib.sha256("".join(f"{i}\n" for i in ids).encode("utf-8")).hexdigest()


def labels_sha256(y: np.ndarray) -> str:
    """SHA-256 of the int64 label array in identifier order (little-endian, C order)."""
    y = np.asarray(y)
    if y.dtype != np.int64:
        raise D01Error(f"labels must be int64, got {y.dtype}")
    return hashlib.sha256(np.ascontiguousarray(y.astype("<i8")).tobytes()).hexdigest()


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    status = run("status", "--porcelain", "--untracked-files=all")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status), "changes": status.splitlines()}


def _write_json_x(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")


# --------------------------------------------------------------------------------------------
# Official test membership (from the dataset's own partition flags)


def derive_membership(root: Path = DATA_ROOT, *, allow_test) -> dict:
    """The membership manifest: identifiers whose label file has ``train`` = -1 (labels.TEST_FLAG),
    after verifying every label file against its manifest. Checks the official 1,258/1,068 split and
    that the training identifiers equal the stored D-02 lists."""
    _require(allow_test)
    check = integrity.verify_labels(root)
    if not check.ok:
        raise D01Error(f"label files differ from their manifest: {check}")
    flags = labels.partition_flags(root)
    bad = sorted(v for v, f in flags.items() if f not in (labels.TRAIN_FLAG, labels.TEST_FLAG))
    if bad:
        raise D01Error(f"unexpected partition flags for {bad[:5]}")
    test_ids = sorted(v for v, f in flags.items() if f == labels.TEST_FLAG)
    train_ids = sorted(v for v, f in flags.items() if f == labels.TRAIN_FLAG)
    if train_ids != sorted(dataset.training_split()):
        raise D01Error("training-partition identifiers differ from the stored D-02 split lists")
    if len(test_ids) != EXPECTED_TEST_VIDEOS or set(test_ids) & set(train_ids) or len(flags) != 2326:
        raise D01Error(f"official split is not 1,258/1,068 over 2,326 videos: {len(train_ids)}/{len(test_ids)}")
    return {
        "manifest": MEMBERSHIP_NAME, "schema": 1, "partition": "test", "n_videos": len(test_ids),
        "ids": test_ids, "ids_sha256": ids_sha256(test_ids),
        "source": {
            "method": "labels/<id>.mat field 'train' == -1 (penn_pose.labels.partition_flags), all 2,326 label files",
            "labels_manifest": "manifests/labels-sha256.txt",
            "labels_manifest_sha256": integrity.sha256_file(LABELS_MANIFEST),
            "label_files_verified": check.checked,
            "training_videos": len(train_ids),
            "training_ids_sha256": ids_sha256(train_ids),
            "split_lists_sha256": dict(splits.EXPECTED_SHA256),
        },
    }


def validate_membership(manifest: dict, *, training_ids) -> Tuple[str, ...]:
    """Format and consistency of a membership manifest (the same rules as final_eval.validate_manifest)."""
    if not isinstance(manifest, dict) or tuple(sorted(manifest)) != tuple(sorted(MEMBERSHIP_KEYS)):
        raise D01Error("membership manifest has the wrong keys")
    if manifest["manifest"] != MEMBERSHIP_NAME or type(manifest["schema"]) is not int or manifest["schema"] != 1 \
            or manifest["partition"] != "test":
        raise D01Error("membership manifest has the wrong name, schema or partition")
    ids = manifest["ids"]
    if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids) \
            or any(b <= a for a, b in zip(ids, ids[1:])):
        raise D01Error("membership identifiers must be unique, sorted, non-empty strings")
    n = manifest["n_videos"]
    if type(n) is not int or n != len(ids) or n != EXPECTED_TEST_VIDEOS:
        raise D01Error("membership count is not the official 1,068")
    if manifest["ids_sha256"] != ids_sha256(ids) or set(ids) & set(training_ids):
        raise D01Error("membership identifier hash differs, or identifiers overlap the training partition")
    if not isinstance(manifest["source"], dict) or not manifest["source"]:
        raise D01Error("membership manifest must describe its source")
    return tuple(ids)


def load_membership(path: Path = MEMBERSHIP_PATH) -> Tuple[Tuple[str, ...], str]:
    """(ids, SHA-256 of the file as committed text with LF line endings)."""
    data = Path(path).read_bytes()
    ids = validate_membership(json.loads(data.decode("utf-8")), training_ids=dataset.training_split())
    return ids, _sha_bytes(data.replace(b"\r\n", b"\n"))


# --------------------------------------------------------------------------------------------
# Test inputs: the frozen training preprocessing, applied to test videos


def prepare_estimated_test(video: labels.PennVideo, arrays: Dict[str, np.ndarray]) -> est_preprocess.PreparedEstimate:
    """``est_preprocess.prepare_estimated_from`` for a test video: the same frozen steps and order,
    without the training-partition lock (which is the only difference)."""
    size = est_preprocess.check_consistency(video, arrays)
    frame = boxes.video_centre_scale(video.bbox, video.n_frames, size[0], size[1])
    imputed, report = est_preprocess.impute_estimates(arrays["keypoints12"], arrays["valid12"], size)
    return est_preprocess.PreparedEstimate(
        video_id=video.video_id,
        keypoints_raw=np.asarray(arrays["keypoints12"], dtype=np.float64),
        valid=np.asarray(arrays["valid12"]),
        keypoints_imputed=imputed,
        keypoints_normalised=normalise.normalise(imputed, frame.centre, frame.scale),
        image_size=size,
        frame=frame,
        report=report,
    )


def video_inputs(source: str, video: labels.PennVideo, pose_dir: Path):
    """(X (24, 64) float32, preprocessing report) for one video, exactly as ``dataset.build_inputs``."""
    if source == "gt":
        prepared = gt_preprocess.prepare_gt(video)
        normalised = prepared.joints_normalised
    elif source == "est":
        arrays, _meta = pose_io.load_video_output(pose_dir, video.video_id)
        prepared = prepare_estimated_test(video, arrays)
        normalised = prepared.keypoints_normalised
    else:
        raise ValueError(f"source must be one of {dataset.SOURCES}")
    return dataset.video_input(normalised), prepared.report


def build_test_sets(ids: Sequence[str], root: Path = DATA_ROOT, pose_dir: Path = POSE_DIR, *, allow_test):
    """Ground-truth and estimated InputSets for the official test videos, in identifier order."""
    _require(allow_test)
    ids = list(ids)
    if ids != sorted(set(ids)):
        raise D01Error("test identifiers must be unique and sorted")
    videos = {}
    for vid in ids:
        v = labels.load_video(vid, root, allow_test=True)
        if v.is_train or v.video_id != vid:
            raise D01Error(f"{vid} is not an official test video")
        if v.action not in dataset.CLASS_INDEX:
            raise D01Error(f"{vid}: action {v.action!r} is not in the training class map")
        videos[vid] = v
    sets = {}
    for source in dataset.SOURCES:
        X = np.empty((len(ids), dataset.N_CHANNELS, temporal.T_FRAMES), dtype=np.float32)
        reports = {}
        for i, vid in enumerate(ids):
            X[i], reports[vid] = video_inputs(source, videos[vid], pose_dir)
        sets[source] = dataset.InputSet(
            source=source, ids=np.array(ids, dtype="<U4"), X=X,
            y=np.array([dataset.CLASS_INDEX[videos[v].action] for v in ids], dtype=np.int64),
            subset=np.array(["test"] * len(ids), dtype="<U10"),
            n_frames=np.array([videos[v].n_frames for v in ids], dtype=np.int64), reports=reports)
    dataset.check_alignment(sets["gt"], sets["est"])
    return sets["gt"], sets["est"]


def count_arrays(s: dataset.InputSet) -> Dict[str, np.ndarray]:
    return {name: np.array([getattr(s.reports[v], name) for v in s.ids.tolist()], dtype=np.int64)
            for name in EST_COUNT_ARRAYS}


def set_arrays(s: dataset.InputSet) -> Dict[str, np.ndarray]:
    out = {"X": s.X, "y": s.y, "ids": s.ids, "subset": s.subset, "n_frames": s.n_frames}
    if s.source == "est":
        out.update(count_arrays(s))
    return out


# --------------------------------------------------------------------------------------------
# Source manifests (frames, RTMPose outputs)


def write_pose_manifest(pose_dir: Path = POSE_DIR, manifest: Path = POSE_MANIFEST, *, ids: Sequence[str]) -> str:
    """After complete inference: every identifier has exactly one .json and one .npz; write the
    SHA-256 manifest of every file in the pose directory (never overwriting)."""
    check_pose_completeness(pose_dir, ids)
    files = sorted(p.name for p in Path(pose_dir).iterdir() if p.is_file())
    lines = "".join(f"{integrity.sha256_file(Path(pose_dir) / n)} *{n}\n" for n in files)
    with open(manifest, "x", encoding="ascii", newline="\n") as fh:
        fh.write(lines)
    return integrity.sha256_file(manifest)


def check_pose_completeness(pose_dir: Path, ids: Sequence[str]) -> None:
    pose_dir = Path(pose_dir)
    staging = pose_dir.with_name(pose_dir.name + runs.INCOMPLETE)
    if staging.exists() and any(staging.iterdir()):
        raise D01Error(f"{staging} holds incomplete inference outputs")
    names = {p.name for p in pose_dir.iterdir() if p.is_file()}
    expected = {f"{v}.{ext}" for v in ids for ext in ("json", "npz")}
    missing = sorted(expected - names)
    extra = sorted(n for n in names - expected if not (n.startswith("run_") and n.endswith(".json")))
    if missing or extra:
        raise D01Error(f"pose outputs incomplete or unexpected: missing {missing[:5]} ({len(missing)}), "
                       f"extra {extra[:5]}")


def check_manifest_dir(directory: Path, manifest: Path, *, recursive: bool = False,
                       subdirs: Optional[Sequence[str]] = None) -> int:
    """Every file under ``directory`` (or only under its ``subdirs``) matches the SHA-256 manifest
    exactly (file set and hashes)."""
    expected = integrity.read_manifest(manifest)
    directory = Path(directory)
    if subdirs is not None:
        present = {p.relative_to(directory).as_posix() for s in subdirs for p in (directory / s).rglob("*")
                   if p.is_file()}
        if {n.split("/")[0] for n in expected} != set(subdirs):
            raise D01Error(f"{Path(manifest).name} does not cover exactly the expected folders")
    elif recursive:
        present = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    else:
        present = {p.name for p in directory.iterdir() if p.is_file()}
    if present != set(expected):
        raise D01Error(f"{directory}: files differ from {Path(manifest).name} "
                       f"(missing {sorted(set(expected) - present)[:3]}, extra {sorted(present - set(expected))[:3]})")
    bad = [n for n, h in expected.items() if integrity.sha256_file(directory / n) != h]
    if bad:
        raise D01Error(f"{directory}: hash mismatch for {bad[:5]}")
    return len(expected)


# --------------------------------------------------------------------------------------------
# Build the cache and its record


def input_source_hashes(repo_root: Path = REPO_ROOT) -> dict:
    """SHA-256 (LF line endings) of every ``INPUT_SOURCES`` file as it is now."""
    return {rel: _sha_bytes((Path(repo_root) / rel).read_bytes().replace(b"\r\n", b"\n")) for rel in INPUT_SOURCES}


def _inference_summary(pose_dir: Path, ids: Sequence[str]) -> dict:
    """Config/checkpoint hashes and settings recorded in every test pose output (all must agree with
    the fixed RTMPose-M configuration)."""
    problems = []
    for vid in ids:
        meta = json.loads((Path(pose_dir) / f"{vid}.json").read_text(encoding="utf-8"))
        if meta.get("config_sha256") != inference_config.CONFIG_SHA256 \
                or meta.get("checkpoint_sha256") != inference_config.CHECKPOINT_SHA256 \
                or meta.get("settings") != inference_config.SETTINGS or meta.get("partition") != "test" \
                or meta.get("video_id") != vid:
            problems.append(vid)
    if problems:
        raise D01Error(f"pose outputs not produced with the fixed RTMPose-M configuration: {problems[:5]}")
    return {"config_sha256": inference_config.CONFIG_SHA256, "checkpoint_sha256": inference_config.CHECKPOINT_SHA256,
            "settings": inference_config.SETTINGS, "videos": len(ids)}


def _sources(ids, pose_dir) -> dict:
    frame_report = json.loads(FRAME_REPORT.read_text(encoding="utf-8"))
    if frame_report.get("partition") != "test" or frame_report.get("videos_checked") != EXPECTED_TEST_VIDEOS \
            or frame_report.get("videos_failing") != 0 or frame_report.get("label_manifest_ok") is not True \
            or frame_report.get("frame_manifest_sha256") != integrity.sha256_file(FRAMES_MANIFEST):
        raise D01Error("the D-01 test frame report does not show a complete, passing check of the current frames")
    return {
        "labels_manifest_sha256": integrity.sha256_file(LABELS_MANIFEST),
        "frames_manifest_sha256": integrity.sha256_file(FRAMES_MANIFEST),
        "frame_report_sha256": integrity.sha256_file(FRAME_REPORT),
        "frames_checked": {k: frame_report[k] for k in ("videos_checked", "videos_passing", "videos_failing",
                                                         "total_jpegs", "width_corrected_videos")},
        "poses_manifest_sha256": integrity.sha256_file(POSE_MANIFEST),
    }


def check_sources(ids, root: Path = DATA_ROOT, pose_dir: Path = POSE_DIR, *, full: bool = True) -> dict:
    """Label files and pose outputs against their manifests (and, if ``full``, every test frame)."""
    lab = integrity.verify_labels(root)
    if not lab.ok:
        raise D01Error(f"label files differ from their manifest: {lab}")
    check_pose_completeness(pose_dir, ids)
    n_pose = check_manifest_dir(pose_dir, POSE_MANIFEST)
    n_frames = check_manifest_dir(Path(root) / "frames", FRAMES_MANIFEST, subdirs=list(ids)) if full else None
    return {"labels_checked": lab.checked, "pose_files": n_pose, "frame_files": n_frames}


def build_cache(out_dir: Path = CACHE_DIR, root: Path = DATA_ROOT, pose_dir: Path = POSE_DIR,
                membership_path: Path = MEMBERSHIP_PATH, *, allow_test) -> dict:
    """Build gt_test.npz, est_test.npz, class_map.json, build_report.json and inputs-sha256.txt
    (written to ``<out>.incomplete`` and renamed only after every check). Never overwrites."""
    _require(allow_test)
    out_dir = Path(out_dir)
    staging = out_dir.with_name(out_dir.name + runs.INCOMPLETE)
    for p in (out_dir, staging):
        if p.exists():
            raise D01Error(f"Refusing to overwrite: {p} already exists")
    t0 = time.time()
    ids, membership_sha = load_membership(membership_path)
    checks = check_sources(ids, root, pose_dir, full=False)
    inference = _inference_summary(pose_dir, ids)
    gt, est = build_test_sets(ids, root, pose_dir, allow_test=True)
    report = {
        "batch": "D-01 (test recogniser inputs)",
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "protocol": "docs/RESEARCH_PROTOCOL.md v0.15",
        "git": _git_state(), "input_source_sha256": input_source_hashes(),
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "membership_sha256": membership_sha, "n_videos": len(ids), "ids_sha256": ids_sha256(ids),
        "sources": _sources(ids, pose_dir), "source_checks": checks, "inference": inference,
        "settings": {"T": temporal.T_FRAMES, "channels": list(dataset.CHANNEL_NAMES), "dtype": "float32",
                     "order": "ids ascending (all 1,068 official test videos)",
                     "gt_pipeline": "mapping D-09/D-11 -> D-07b -> D-12 -> D-20 (frozen training code)",
                     "est_pipeline": "COCO 5-16 -> D-34a step 1 + D-34b steps 2-4 -> D-12 -> D-20 (frozen training code)",
                     "class_map": "training class map (dataset.CLASS_NAMES)"},
        "gt_placeholder_repair": gt_preprocess.summarise_reports(gt.reports),
        "est_imputation": est_preprocess.summarise_reports(est.reports),
    }
    staging.mkdir(parents=True)
    for name, s in ((GT_FILE, gt), (EST_FILE, est)):
        with open(staging / name, "xb") as fh:
            np.savez(fh, **set_arrays(s))
    _write_json_x(staging / "class_map.json", {
        "class_names": list(dataset.CLASS_NAMES), "class_index": {n: i for i, n in enumerate(dataset.CLASS_NAMES)},
        "rule": "the training class map: the dataset's action strings, sorted with Python sorted()"})
    report["elapsed_s"] = round(time.time() - t0, 1)
    _write_json_x(staging / "build_report.json", report)
    with open(staging / MANIFEST_NAME, "x", encoding="ascii", newline="\n") as fh:
        fh.writelines(f"{integrity.sha256_file(staging / n)} *{n}\n" for n in DATA_FILES)
    staging.rename(out_dir)
    return report


def make_record(out_dir: Path = CACHE_DIR, membership_path: Path = MEMBERSHIP_PATH) -> dict:
    """The committed integrity record of a built cache (no identifiers or data)."""
    manifest = integrity.read_manifest(Path(out_dir) / MANIFEST_NAME)
    report = json.loads((Path(out_dir) / "build_report.json").read_text(encoding="utf-8"))
    with np.load(Path(out_dir) / GT_FILE, allow_pickle=False) as data:
        ids, y = data["ids"].tolist(), data["y"]
    _, membership_sha = load_membership(membership_path)
    sources = json.loads(json.dumps(report["sources"]))
    checked = sources.get("frames_checked", {})
    if isinstance(checked.get("width_corrected_videos"), list):    # keep identifiers out of the record
        checked["width_corrected_videos"] = len(checked["width_corrected_videos"])
    return {
        "record": RECORD_TITLE, "schema": RECORD_SCHEMA, "cache_dir": str(Path(out_dir)),
        "built": report["created"], "build_git": {k: report["git"][k] for k in ("commit", "dirty")},
        "manifest": MANIFEST_NAME, "manifest_sha256": integrity.sha256_file(Path(out_dir) / MANIFEST_NAME),
        "files": manifest, "n_videos": len(ids), "ids_sha256": ids_sha256(ids), "labels_sha256": labels_sha256(y),
        "membership_sha256": membership_sha, "sources": sources, "inference": report["inference"],
        "input_source_sha256": report["input_source_sha256"],
        "verification": "scripts/d01_test_inputs.py verify: hashes, record, membership, label/pose/frame "
                        "manifests and an exact rebuild with the frozen preprocessing",
    }


def validate_record(record) -> dict:
    if not isinstance(record, dict) or tuple(sorted(record)) != tuple(sorted(RECORD_KEYS)) \
            or record["record"] != RECORD_TITLE or type(record["schema"]) is not int or record["schema"] != RECORD_SCHEMA:
        raise D01Error("the test-cache record is malformed")
    if set(record["files"]) != set(DATA_FILES) or type(record["n_videos"]) is not int \
            or record["n_videos"] != EXPECTED_TEST_VIDEOS:
        raise D01Error("the test-cache record lists the wrong files or count")
    hexes = [record[k] for k in ("manifest_sha256", "ids_sha256", "labels_sha256", "membership_sha256")]
    if not isinstance(record["input_source_sha256"], dict) or set(record["input_source_sha256"]) != set(INPUT_SOURCES):
        raise D01Error("the test-cache record must list the SHA-256 of exactly the input-source files")
    hexes += list(record["input_source_sha256"].values()) + list(record["files"].values())
    if not all(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v) for v in hexes):
        raise D01Error("a test-cache record hash is not a SHA-256")
    return record


# --------------------------------------------------------------------------------------------
# Verification and the hash-verifying loader


def _read_verified(path: Path, expected_sha: str) -> bytes:
    data = Path(path).read_bytes()
    if _sha_bytes(data) != expected_sha:
        raise D01Error(f"{Path(path).name}: SHA-256 differs from the recorded value")
    return data


def _load_npz(data: bytes, name: str) -> Dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    if set(arrays) != NPZ_KEYS[name]:
        raise D01Error(f"{name}: arrays {sorted(arrays)}, expected {sorted(NPZ_KEYS[name])}")
    return arrays


def verify_cache(record_path: Path = CACHE_RECORD, membership_path: Path = MEMBERSHIP_PATH,
                 cache_dir: Path = CACHE_DIR, root: Path = DATA_ROOT, pose_dir: Path = POSE_DIR, *,
                 rebuild: bool, allow_test) -> Dict[str, Dict[str, np.ndarray]]:
    """Full check of the cache against the record and the membership manifest; with ``rebuild``,
    also the label and pose manifests and an exact rebuild. Returns the verified arrays per file
    (each loaded from the same bytes that were hashed)."""
    _require(allow_test)
    record = validate_record(json.loads(Path(record_path).read_text(encoding="utf-8")))
    ids, membership_sha = load_membership(membership_path)
    if membership_sha != record["membership_sha256"] or ids_sha256(ids) != record["ids_sha256"]:
        raise D01Error("the membership manifest differs from the test-cache record")
    cache_dir = Path(cache_dir)
    present = {p.name for p in cache_dir.iterdir()}
    if present != set(DATA_FILES) | {MANIFEST_NAME}:
        raise D01Error(f"unexpected test-cache contents: {sorted(present)}")
    manifest_bytes = _read_verified(cache_dir / MANIFEST_NAME, record["manifest_sha256"])
    manifest = integrity.read_manifest(cache_dir / MANIFEST_NAME)
    if manifest != record["files"] or _sha_bytes(manifest_bytes) != record["manifest_sha256"]:
        raise D01Error("the cache manifest differs from the test-cache record")
    files = {n: _read_verified(cache_dir / n, record["files"][n]) for n in DATA_FILES}
    class_map = json.loads(files["class_map.json"].decode("utf-8"))
    if tuple(class_map["class_names"]) != dataset.CLASS_NAMES:
        raise D01Error("class_map.json differs from the training class map")
    report = json.loads(files["build_report.json"].decode("utf-8"))
    current_sources = input_source_hashes()
    if report.get("input_source_sha256") != record["input_source_sha256"] or record["input_source_sha256"] != current_sources:
        stale = sorted(k for k in current_sources if record["input_source_sha256"].get(k) != current_sources[k])
        raise D01Error(f"the input-producing code differs from the code recorded for this cache: {stale}")
    if report.get("sources") is None or report.get("membership_sha256") != record["membership_sha256"]:
        raise D01Error("build_report.json does not match the test-cache record")
    arrays = {n: _load_npz(files[n], n) for n in (GT_FILE, EST_FILE)}
    sets = {}
    for name, source in ((GT_FILE, "gt"), (EST_FILE, "est")):
        a = arrays[name]
        s = dataset.InputSet(source=source, ids=a["ids"], X=a["X"], y=a["y"], subset=a["subset"], n_frames=a["n_frames"])
        dataset.check_input_set(s)
        if a["ids"].dtype != np.dtype("<U4") or tuple(a["ids"].tolist()) != ids:
            raise D01Error(f"{name}: identifiers are not the membership identifiers in order")
        if set(a["subset"].tolist()) != {"test"} or labels_sha256(a["y"]) != record["labels_sha256"]:
            raise D01Error(f"{name}: subset or labels differ from the record")
        sets[source] = s
    dataset.check_alignment(sets["gt"], sets["est"])
    if rebuild:
        current = {"poses_manifest_sha256": POSE_MANIFEST, "labels_manifest_sha256": LABELS_MANIFEST,
                   "frames_manifest_sha256": FRAMES_MANIFEST, "frame_report_sha256": FRAME_REPORT}
        changed = [k for k, path in current.items() if integrity.sha256_file(path) != record["sources"][k]]
        if changed:
            raise D01Error(f"source manifests differ from the test-cache record: {changed}")
        check_sources(ids, root, pose_dir, full=False)
        if _inference_summary(pose_dir, ids) != record["inference"]:
            raise D01Error("the pose outputs' inference metadata differs from the test-cache record")
        gt_new, est_new = build_test_sets(ids, root, pose_dir, allow_test=True)
        for name, rebuilt in ((GT_FILE, gt_new), (EST_FILE, est_new)):
            expected = set_arrays(rebuilt)
            for key, value in expected.items():
                if not np.array_equal(arrays[name][key], value) or arrays[name][key].dtype != value.dtype:
                    raise D01Error(f"{name}: {key} differs from an exact rebuild")
    return arrays


def record_summary(record_path: Path, repo_root: Path) -> dict:
    """The test-input identity bound into the Batch E freeze record: the committed record's SHA-256 and
    its manifest, file, identifier and label hashes (reads only the committed record)."""
    runs.require_committed(record_path, repo_root)
    data = Path(record_path).read_bytes().replace(b"\r\n", b"\n")
    record = validate_record(json.loads(data.decode("utf-8")))
    return {"record_path": Path(record_path).resolve().relative_to(Path(repo_root).resolve()).as_posix(),
            "record_sha256": _sha_bytes(data), "manifest_sha256": record["manifest_sha256"],
            "files": dict(record["files"]), "ids_sha256": record["ids_sha256"],
            "labels_sha256": record["labels_sha256"], "membership_sha256": record["membership_sha256"],
            "n_videos": record["n_videos"]}


def verify_for_freeze(*, record_path: Path, membership_path: Path, cache_dir: Path, root: Path, pose_dir: Path) -> None:
    """Freeze-record creation (final evaluation, lifecycle step 2): full verification with an exact
    rebuild. Reads test inputs for verification only; returns nothing."""
    verify_cache(record_path, membership_path, cache_dir, root, pose_dir, rebuild=True, allow_test=True)


def load_for_final_evaluation(source: str, *, repo_root: Path, record_path: Path, membership_path: Path,
                              cache_dir: Path, root: Path, pose_dir: Path):
    """The final evaluation's built-in loader (called by ``final_eval.load_test_inputs`` only after
    every gate has passed): ``load_verified`` with the fixed paths the evaluator passes."""
    return load_verified(source, repo_root=repo_root, record_path=record_path, membership_path=membership_path,
                         cache_dir=cache_dir, root=root, pose_dir=pose_dir, allow_test=True)


def load_verified(source: str, *, repo_root: Path = REPO_ROOT, record_path: Path = CACHE_RECORD,
                  membership_path: Path = MEMBERSHIP_PATH, cache_dir: Path = CACHE_DIR, root: Path = DATA_ROOT,
                  pose_dir: Path = POSE_DIR, allow_test) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, y, ids) for ``source`` in ("gt", "est"), only after: the record and the membership manifest
    are committed and unmodified; every cache file matches the record; and an exact rebuild with the
    frozen preprocessing reproduces the cache. Loaded without pickle from the hashed bytes."""
    _require(allow_test)
    if source not in SOURCE_FILE:
        raise ValueError(f"source must be one of {sorted(SOURCE_FILE)}")
    for path in (record_path, membership_path):
        runs.require_committed(path, repo_root)
    arrays = verify_cache(record_path, membership_path, cache_dir, root, pose_dir, rebuild=True, allow_test=True)
    a = arrays[SOURCE_FILE[source]]
    return np.array(a["X"]), np.array(a["y"]), np.array(a["ids"])
