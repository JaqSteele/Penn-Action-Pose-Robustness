"""D-01 test-input pipeline (src/penn_pose/test_inputs.py): explicit authorisation, bit-identity of the
test preprocessing with the frozen training builder (training videos only), membership validation,
the cache record, verification, the hash-verifying loader and pose-output completeness.

Unit tests use synthetic fixtures and training-partition data only; no test-partition file is read."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import _common
import _synthetic
from penn_pose import dataset, est_preprocess, integrity, labels, runs, test_inputs as ti

N = 30
IDS = [f"T{i:03d}" for i in range(1, N + 1)]                  # four characters, like Penn Action identifiers
Y = (np.arange(N) % 15).astype(np.int64)


def membership(ids=IDS, **changes):
    m = {"manifest": ti.MEMBERSHIP_NAME, "schema": 1, "partition": "test", "n_videos": len(ids), "ids": list(ids),
         "ids_sha256": ti.ids_sha256(ids), "source": {"method": "synthetic"}}
    m.update(changes)
    return m


def synthetic_sets(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for source in ("gt", "est"):
        reports = {v: est_preprocess.ImputationReport(n_frames=40) for v in IDS}
        out.append(dataset.InputSet(source=source, ids=np.array(IDS, dtype="<U4"),
                                    X=rng.normal(size=(N, 24, 64)).astype(np.float32), y=Y.copy(),
                                    subset=np.array(["test"] * N, dtype="<U10"),
                                    n_frames=np.full(N, 40, dtype=np.int64), reports=reports))
    return tuple(out)


class _Patched(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(ti, "EXPECTED_TEST_VIDEOS", N)
        p.start()
        self.addCleanup(p.stop)


# --------------------------------------------------------------------------------------------
# Authorisation


class TestExplicitAuthorisation(unittest.TestCase):
    def test_test_partition_functions_need_allow_test(self):
        calls = [lambda **k: ti.derive_membership(**k), lambda **k: ti.build_test_sets(IDS, **k),
                 lambda **k: ti.build_cache(Path("unused"), **k), lambda **k: ti.verify_cache(rebuild=False, **k),
                 lambda **k: ti.load_verified("gt", **k)]
        with mock.patch.object(labels, "load_video", side_effect=AssertionError("read")), \
                mock.patch.object(labels, "partition_flags", side_effect=AssertionError("read")):
            for call in calls:
                for value in (False, None, 1, "yes"):
                    with self.assertRaises(labels.TestPartitionAccessError):
                        call(allow_test=value)
                with self.assertRaises(TypeError):
                    call()

    def test_literal_allow_test_true_only_in_d01_files(self):
        """The literal opt-in appears only where test access is authorised (D-01 code; the labels
        module documents it); never in training, selection, experiment or final-evaluation code."""
        allowed = {"src/penn_pose/labels.py", "src/penn_pose/test_inputs.py", "scripts/d01_test_inputs.py",
                   "scripts/run_rtmpose_test.py"}
        found = set()
        for folder in ("src", "scripts"):
            for path in (_common.REPO_ROOT / folder).rglob("*.py"):
                if re.search(r"allow_test\s*=\s*True", path.read_text(encoding="utf-8")):
                    found.add(path.relative_to(_common.REPO_ROOT).as_posix())
        self.assertTrue(found <= allowed, sorted(found - allowed))
        self.assertIn("src/penn_pose/test_inputs.py", found)


# --------------------------------------------------------------------------------------------
# The test preprocessing is the frozen training preprocessing (training videos only)


@_common.requires_poses
class TestBitIdentityWithTrainingBuilder(unittest.TestCase):
    VIDEOS = ["0002", "0359", "0462", "1516", "1905", "2325"]          # incl. imputation and no-visible-joint cases

    def test_video_inputs_equal_dataset_build_inputs(self):
        videos = {v: labels.load_video(v) for v in self.VIDEOS}
        for source in ("gt", "est"):
            ref = dataset.build_inputs(source, self.VIDEOS, videos=videos)
            for i, vid in enumerate(self.VIDEOS):
                with self.subTest(source=source, video=vid):
                    X, report = ti.video_inputs(source, videos[vid], est_preprocess.DEFAULT_POSE_DIR)
                    np.testing.assert_array_equal(X, ref.X[i])
                    self.assertEqual(X.dtype, np.float32)
                    self.assertEqual(report, ref.reports[vid])

    def test_prepare_estimated_test_equals_frozen_function(self):
        from penn_pose import pose_io
        for vid in self.VIDEOS:
            video = labels.load_video(vid)
            arrays, _ = pose_io.load_video_output(est_preprocess.DEFAULT_POSE_DIR, vid)
            a, b = ti.prepare_estimated_test(video, arrays), est_preprocess.prepare_estimated_from(video, arrays)
            for field in ("keypoints_raw", "valid", "keypoints_imputed", "keypoints_normalised"):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
            self.assertEqual((a.video_id, a.image_size, a.report), (b.video_id, b.image_size, b.report))
            np.testing.assert_array_equal(a.frame.centre, b.frame.centre)
            self.assertEqual(a.frame.scale, b.frame.scale)

    def test_build_test_sets_refuses_training_videos(self):
        with self.assertRaises(ti.D01Error):
            ti.build_test_sets(["0002"], allow_test=True)


# --------------------------------------------------------------------------------------------
# Membership


class TestMembership(_Patched):
    def test_valid_and_rejections(self):
        self.assertEqual(ti.validate_membership(membership(), training_ids={"0001"}), tuple(IDS))
        bad = [membership(extra=1), membership(schema=True), membership(partition="train"),
               membership(ids=IDS[::-1], ids_sha256=ti.ids_sha256(IDS[::-1])), membership(n_videos=N - 1),
               membership(ids_sha256="0" * 64), membership(source={}), membership(ids=[1] + IDS[1:])]
        for m in bad:
            with self.assertRaises(ti.D01Error):
                ti.validate_membership(m, training_ids={"0001"})
        with self.assertRaises(ti.D01Error):
            ti.validate_membership(membership(), training_ids={IDS[0]})

    def test_hash_helpers(self):
        self.assertEqual(ti.ids_sha256(["a", "b"]), hashlib.sha256(b"a\nb\n").hexdigest())
        self.assertEqual(ti.labels_sha256(np.array([1, 2], dtype=np.int64)),
                         hashlib.sha256(np.array([1, 2], dtype="<i8").tobytes()).hexdigest())
        with self.assertRaises(ti.D01Error):
            ti.labels_sha256(np.array([1, 2], dtype=np.int32))


# --------------------------------------------------------------------------------------------
# Cache, record, verification and loader (synthetic)


class TestCacheRecordAndLoader(_Patched):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.repo = base / "repo"
        self.repo.mkdir()
        _synthetic.init_repo(self.repo)
        self.cache = base / "cache"
        self.membership = self.repo / "configs" / "inputs" / "release1-test-membership.json"
        self.record_path = self.repo / "configs" / "inputs" / "release1-test-cache.json"
        self.membership.write_text(json.dumps(membership(), indent=2) + "\n", encoding="utf-8", newline="\n")
        self.pose_manifest = base / "poses.txt"
        self.labels_manifest = base / "labels.txt"
        self.frames_manifest = base / "frames.txt"
        self.frame_report = base / "frame-report.json"
        for path in (self.pose_manifest, self.labels_manifest, self.frames_manifest, self.frame_report):
            path.write_text(f"{path.name}\n", encoding="utf-8")
        for name, value in (("POSE_MANIFEST", self.pose_manifest), ("LABELS_MANIFEST", self.labels_manifest),
                            ("FRAMES_MANIFEST", self.frames_manifest), ("FRAME_REPORT", self.frame_report)):
            p = mock.patch.object(ti, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.gt, self.est = synthetic_sets()
        self.write_cache(self.gt, self.est)
        record = ti.make_record(self.cache, self.membership)
        self.record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
        _synthetic.git(self.repo, "add", "-A")
        _synthetic.git(self.repo, "commit", "-q", "-m", "records")

    def write_cache(self, gt, est):
        self.cache.mkdir()
        for name, s in ((ti.GT_FILE, gt), (ti.EST_FILE, est)):
            with open(self.cache / name, "xb") as fh:
                np.savez(fh, **ti.set_arrays(s))
        (self.cache / "class_map.json").write_text(json.dumps({"class_names": list(dataset.CLASS_NAMES)}), encoding="utf-8")
        report = {"created": "2026-11-28T00:00:00+00:00", "git": {"commit": "a" * 40, "dirty": True},
                  "sources": {"poses_manifest_sha256": integrity.sha256_file(self.pose_manifest),
                              "labels_manifest_sha256": integrity.sha256_file(self.labels_manifest),
                              "frames_manifest_sha256": integrity.sha256_file(self.frames_manifest),
                              "frame_report_sha256": integrity.sha256_file(self.frame_report)},
                  "inference": {"config_sha256": "c" * 64},
                  "input_source_sha256": ti.input_source_hashes(),
                  "membership_sha256": ti.load_membership(self.membership)[1]}
        (self.cache / "build_report.json").write_text(json.dumps(report), encoding="utf-8")
        (self.cache / ti.MANIFEST_NAME).write_text(
            "".join(f"{integrity.sha256_file(self.cache / n)} *{n}\n" for n in ti.DATA_FILES), encoding="ascii", newline="\n")

    def verify(self, rebuild=False):
        return ti.verify_cache(self.record_path, self.membership, self.cache, rebuild=rebuild, allow_test=True)

    def test_record_has_no_identifiers_or_data(self):
        text = self.record_path.read_text(encoding="utf-8")
        self.assertNotIn(IDS[0], text)
        record = ti.validate_record(json.loads(text))
        self.assertEqual((record["n_videos"], record["ids_sha256"], record["labels_sha256"]),
                         (N, ti.ids_sha256(IDS), ti.labels_sha256(Y)))

    def test_verify_passes(self):
        arrays = self.verify()
        np.testing.assert_array_equal(arrays[ti.GT_FILE]["X"], self.gt.X)

    def test_tampered_or_extra_files_rejected(self):
        for mutate in (lambda: (self.cache / ti.GT_FILE).write_bytes((self.cache / ti.GT_FILE).read_bytes() + b"x"),
                       lambda: (self.cache / "extra.txt").write_text("x"),
                       lambda: (self.cache / "class_map.json").unlink()):
            with self.subTest():
                backup = {p.name: p.read_bytes() for p in self.cache.iterdir()}
                mutate()
                with self.assertRaises((ti.D01Error, FileNotFoundError)):
                    self.verify()
                for p in list(self.cache.iterdir()):
                    p.unlink()
                for name, data in backup.items():
                    (self.cache / name).write_bytes(data)
        self.verify()

    def test_consistently_rebuilt_but_wrong_cache_rejected(self):
        """A cache rebuilt with its own manifest (e.g. reordered or relabelled) no longer matches the
        record or the membership."""
        for change in ("order", "labels"):
            with self.subTest(change=change):
                gt, est = synthetic_sets()
                if change == "order":
                    for s in (gt, est):
                        s.ids = s.ids[::-1].copy()
                else:
                    for s in (gt, est):
                        s.y = np.roll(s.y, 1)
                for p in self.cache.iterdir():
                    p.unlink()
                self.cache.rmdir()
                self.write_cache(gt, est)
                with self.assertRaises(ti.D01Error):
                    self.verify()

    def test_membership_or_record_changes_rejected(self):
        original = self.membership.read_bytes()
        self.membership.write_text(json.dumps(membership(source={"method": "other"}), indent=2) + "\n",
                                   encoding="utf-8", newline="\n")
        with self.assertRaises(ti.D01Error):
            self.verify()
        self.membership.write_bytes(original)
        record = json.loads(self.record_path.read_text(encoding="utf-8"))
        for key, value in (("labels_sha256", "0" * 64), ("manifest_sha256", "0" * 64), ("n_videos", N - 1),
                           ("schema", True)):
            with self.subTest(key=key):
                bad = dict(record, **{key: value})
                path = Path(self.tmp.name) / "bad-record.json"
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ti.D01Error):
                    ti.verify_cache(path, self.membership, self.cache, rebuild=False, allow_test=True)

    def test_stale_input_code_rejected(self):
        """If any input-producing source file differs from the hash recorded at build time, the cache
        is refused (the exact rebuild must use the recorded code)."""
        stale = dict(ti.input_source_hashes())
        stale["src/penn_pose/gt_preprocess.py"] = "0" * 64
        with mock.patch.object(ti, "input_source_hashes", return_value=stale):
            with self.assertRaises(ti.D01Error) as ctx:
                self.verify()
        self.assertIn("gt_preprocess", str(ctx.exception))
        record = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertEqual(set(record["input_source_sha256"]), set(ti.INPUT_SOURCES))

    def test_frame_and_inference_provenance_rechecked(self):
        with mock.patch.object(ti, "check_sources"), mock.patch.object(ti, "build_test_sets", return_value=synthetic_sets()), \
                mock.patch.object(ti, "_inference_summary", return_value={"config_sha256": "c" * 64}):
            self.verify(rebuild=True)
            self.frame_report.write_text("changed\n", encoding="utf-8")
            with self.assertRaises(ti.D01Error):
                self.verify(rebuild=True)
        with mock.patch.object(ti, "check_sources"), mock.patch.object(ti, "build_test_sets", return_value=synthetic_sets()), \
                mock.patch.object(ti, "_inference_summary", return_value={"config_sha256": "d" * 64}):
            self.frame_report.write_text(f"{self.frame_report.name}\n", encoding="utf-8")
            with self.assertRaises(ti.D01Error):
                self.verify(rebuild=True)

    def test_exact_rebuild_required(self):
        with mock.patch.object(ti, "check_sources"), mock.patch.object(ti, "_inference_summary", return_value={"config_sha256": "c" * 64}), \
                mock.patch.object(ti, "build_test_sets", return_value=synthetic_sets()) as build:
            self.verify(rebuild=True)
            self.assertTrue(build.called)
        gt, est = synthetic_sets()
        est.X[0, 0, 0] += 1e-6                                             # one differing value
        with mock.patch.object(ti, "check_sources"), mock.patch.object(ti, "build_test_sets", return_value=(gt, est)), \
                mock.patch.object(ti, "_inference_summary", return_value={"config_sha256": "c" * 64}):
            with self.assertRaises(ti.D01Error):
                self.verify(rebuild=True)
        self.pose_manifest.write_text("changed\n", encoding="utf-8")       # source manifest changed
        with mock.patch.object(ti, "check_sources"), mock.patch.object(ti, "build_test_sets", return_value=synthetic_sets()), \
                mock.patch.object(ti, "_inference_summary", return_value={"config_sha256": "c" * 64}):
            with self.assertRaises(ti.D01Error):
                self.verify(rebuild=True)

    def test_loader_requires_committed_records_and_returns_verified_copies(self):
        kwargs = dict(repo_root=self.repo, record_path=self.record_path, membership_path=self.membership,
                      cache_dir=self.cache, allow_test=True)
        with mock.patch.object(ti, "check_sources"), mock.patch.object(ti, "build_test_sets", return_value=synthetic_sets()), \
                mock.patch.object(ti, "_inference_summary", return_value={"config_sha256": "c" * 64}):
            X, y, ids = ti.load_verified("est", **kwargs)
            np.testing.assert_array_equal(X, self.est.X)
            self.assertEqual(ids.tolist(), IDS)
            self.assertTrue(X.flags.writeable and X.base is None or X.flags.owndata)
            with self.assertRaises(ValueError):
                ti.load_verified("other", **kwargs)
            self.record_path.write_text(self.record_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(runs.CommitGateError):
                ti.load_verified("gt", **kwargs)

    def test_npz_loading_never_allows_pickle(self):
        import ast
        tree = ast.parse((_common.REPO_ROOT / "src" / "penn_pose" / "test_inputs.py").read_text(encoding="utf-8"))
        loads = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "load" and isinstance(n.func.value, ast.Name) and n.func.value.id == "np"]
        self.assertTrue(loads)
        for call in loads:
            kw = {k.arg: k.value for k in call.keywords}
            self.assertIsInstance(kw.get("allow_pickle"), ast.Constant)
            self.assertIs(kw["allow_pickle"].value, False)


# --------------------------------------------------------------------------------------------
# Pose-output completeness and the command lines


class TestPoseCompletenessAndCommands(unittest.TestCase):
    def test_completeness(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "test"
            d.mkdir()
            for v in IDS[:3]:
                (d / f"{v}.json").write_text("{}")
                (d / f"{v}.npz").write_bytes(b"x")
            (d / "run_20261128-000000.json").write_text("{}")
            ti.check_pose_completeness(d, IDS[:3])
            (d / f"{IDS[2]}.npz").unlink()
            with self.assertRaises(ti.D01Error):
                ti.check_pose_completeness(d, IDS[:3])
            (d / f"{IDS[2]}.npz").write_bytes(b"x")
            (d / "stray.txt").write_text("x")
            with self.assertRaises(ti.D01Error):
                ti.check_pose_completeness(d, IDS[:3])
            (d / "stray.txt").unlink()
            staging = Path(tmp) / "test.incomplete"
            staging.mkdir()
            (staging / f"{IDS[0]}.npz").write_bytes(b"x")
            with self.assertRaises(ti.D01Error):
                ti.check_pose_completeness(d, IDS[:3])

    def test_commands_refuse_without_allow_test(self):
        for script, args in (("d01_test_inputs.py", ["verify"]), ("run_rtmpose_test.py", [])):
            proc = subprocess.run([sys.executable, "-B", str(_common.REPO_ROOT / "scripts" / script), *args],
                                  cwd=_common.REPO_ROOT, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0, script)
            self.assertIn("allow-test", proc.stderr, script)


if __name__ == "__main__":
    unittest.main()
