"""Batch E final-evaluation infrastructure (protocol v0.15, Section 9.5.9): the fail-closed evaluator,
the freeze-record lifecycle, the mandatory test-membership manifest and the hardened VerifiedTestSet.

Synthetic data, mocks and temporary Git repositories only. No Penn Action test-partition file,
metadata or identifier is read; the real repository's evaluator is never invoked with --allow-test.
Fixed project paths are redirected to temporary repositories by patching module constants."""

import ast
import copy
import dataclasses
import importlib.util
import inspect
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import _common
import _synthetic
from penn_pose import batch_e, bootstrap, determinism, experiment, final_eval, metrics, runs, training
from penn_pose.model import build_model

N = 45                                                    # synthetic "official" test size
IDS = tuple(f"T{i:04d}" for i in range(1, N + 1))         # synthetic identifiers (never real ones)
Y = (np.arange(N) % 15).astype(np.int64)
HEX40, HEX64 = "a" * 40, "b" * 64


def manifest(ids=IDS, **changes):
    m = {"manifest": final_eval.MANIFEST_NAME, "schema": 1, "partition": "test", "n_videos": len(ids),
         "ids": list(ids), "ids_sha256": final_eval.ids_sha256(ids), "source": {"d01": "synthetic fixture"}}
    m.update(changes)
    return m


def synthetic_inputs(ids=IDS, y=Y, seed=0):
    X = np.random.default_rng(seed).normal(size=(len(ids), 24, 64)).astype(np.float32)
    return X, np.asarray(y, dtype=np.int64).copy(), np.asarray(ids)


def tiny_models():
    _synthetic.configure_cpu()
    return {"C1": {s: build_model(0.1, s).eval() for s in (0, 1, 2)},
            "C3": {s: build_model(0.1, 10 + s).eval() for s in (0, 1, 2)}}


def git(repo, *args):
    return _synthetic.git(repo, *args)


def patch_constant(case, name, value):
    p = mock.patch.object(final_eval, name, value)
    p.start()
    case.addCleanup(p.stop)


# --------------------------------------------------------------------------------------------
# Manifest


class TestManifest(unittest.TestCase):
    def setUp(self):
        patch_constant(self, "EXPECTED_TEST_VIDEOS", N)
        self.train = {"0001", "0002"}

    def test_valid(self):
        self.assertEqual(final_eval.validate_manifest(manifest(), training_ids=self.train), IDS)

    def test_rejections(self):
        bad = {
            "extra key": manifest(extra=1),
            "missing source": {k: v for k, v in manifest().items() if k != "source"},
            "empty source": manifest(source={}),
            "name": manifest(manifest="other"),
            "schema": manifest(schema=2),
            "schema bool": manifest(schema=True),
            "schema float": manifest(schema=1.0),
            "partition": manifest(partition="train"),
            "unsorted": manifest(ids=list(IDS[::-1]), ids_sha256=final_eval.ids_sha256(IDS[::-1])),
            "duplicate": manifest(ids=[IDS[0]] + list(IDS[:-1]), ids_sha256=final_eval.ids_sha256([IDS[0]] + list(IDS[:-1]))),
            "non-string": manifest(ids=[1] + list(IDS[1:])),
            "empty string": manifest(ids=[""] + list(IDS[1:])),
            "count field": manifest(n_videos=N - 1),
            "bool count": manifest(n_videos=True),
            "hash": manifest(ids_sha256="0" * 64),
            "not a list": manifest(ids="T0001"),
        }
        for name, m in bad.items():
            with self.subTest(name=name):
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.validate_manifest(m, training_ids=self.train)

    def test_official_count_enforced(self):
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.validate_manifest(manifest(IDS[:-1]), training_ids=self.train)
        with mock.patch.object(final_eval, "EXPECTED_TEST_VIDEOS", 1068):
            with self.assertRaises(final_eval.FinalEvaluationError):
                final_eval.validate_manifest(manifest(), training_ids=self.train)

    def test_overlap_with_training_partition_rejected(self):
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.validate_manifest(manifest(), training_ids={IDS[3]})

    def test_real_training_ids_are_used(self):
        ids = final_eval.training_ids()
        self.assertEqual(len(ids), 1258)                                    # D-02 split lists only
        self.assertTrue(all(isinstance(i, str) for i in ids))

    def test_load_uses_only_the_fixed_manifest_path_and_requires_it_committed(self):
        self.assertNotIn("path", inspect.signature(final_eval.load_manifest).parameters)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _synthetic.init_repo(repo)
            path = repo / "configs" / "inputs" / "release1-test-membership.json"
            patch_constant(self, "MEMBERSHIP_MANIFEST", path)
            with self.assertRaises(final_eval.FinalEvaluationError):        # missing
                final_eval.load_manifest(repo, training_ids=self.train)
            path.write_text(json.dumps(manifest()), encoding="utf-8")
            with self.assertRaises(runs.CommitGateError):                   # untracked
                final_eval.load_manifest(repo, training_ids=self.train)
            _synthetic.commit(repo, path)
            ids, sha = final_eval.load_manifest(repo, training_ids=self.train)
            self.assertEqual((ids, len(sha)), (IDS, 64))
            path.write_text(json.dumps(manifest(source={"d01": "edited"})), encoding="utf-8")
            with self.assertRaises(runs.CommitGateError):                   # modified after commit
                final_eval.load_manifest(repo, training_ids=self.train)
            path.write_text("{not json", encoding="utf-8")
            _synthetic.commit(repo, path, "broken manifest")
            with self.assertRaises(final_eval.FinalEvaluationError):        # invalid JSON, clear error
                final_eval.load_manifest(repo, training_ids=self.train)


# --------------------------------------------------------------------------------------------
# Public entry points: no path, loader or data injection


class TestPublicInterface(unittest.TestCase):
    def test_entry_points_take_no_paths_or_loaders(self):
        self.assertEqual(list(inspect.signature(final_eval.evaluate).parameters), ["allow_test"])
        self.assertEqual(list(inspect.signature(final_eval.create_freeze_record).parameters), [])
        self.assertEqual(list(inspect.signature(final_eval.build_freeze_record).parameters), [])
        with self.assertRaises(TypeError):
            final_eval.evaluate(allow_test=True, loader=lambda s: None)
        with self.assertRaises(TypeError):
            final_eval.create_freeze_record(manifest_path="elsewhere.json")

    def test_builtin_loader_refuses_without_committed_records(self):
        """The built-in loader goes only through test_inputs.load_for_final_evaluation with the fixed
        paths; with no committed record it refuses before reading any test input."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _synthetic.init_repo(repo)
            patch_constant(self, "REPO_ROOT", repo)
            patch_constant(self, "TEST_CACHE_RECORD", repo / "configs" / "inputs" / "release1-test-cache.json")
            patch_constant(self, "MEMBERSHIP_MANIFEST", repo / "configs" / "inputs" / "release1-test-membership.json")
            patch_constant(self, "TEST_CACHE_DIR", repo / "no-cache")
            with mock.patch.object(final_eval.test_inputs, "verify_cache") as verify:
                for source in ("gt", "est"):
                    with self.assertRaises(runs.CommitGateError):
                        final_eval.load_test_inputs(source)
                self.assertFalse(verify.called)

    def test_builtin_loader_passes_only_fixed_paths(self):
        with mock.patch.object(final_eval.test_inputs, "load_for_final_evaluation", return_value="ok") as loader:
            self.assertEqual(final_eval.load_test_inputs("gt"), "ok")
        self.assertEqual(loader.call_args.args, ("gt",))
        self.assertEqual(loader.call_args.kwargs, {
            "repo_root": Path(final_eval.REPO_ROOT), "record_path": Path(final_eval.TEST_CACHE_RECORD),
            "membership_path": Path(final_eval.MEMBERSHIP_MANIFEST), "cache_dir": Path(final_eval.TEST_CACHE_DIR),
            "root": Path(final_eval.DATA_ROOT), "pose_dir": Path(final_eval.TEST_POSE_DIR)})


# --------------------------------------------------------------------------------------------
# Gate order and fail-closed behaviour (mocks)


GATES = ["gate_authorisation", "gate_clean_repository", "gate_freeze_record", "gate_code_matches_record",
         "gate_training_anchors", "gate_batch_e_identity", "gate_stage_b", "gate_membership", "gate_test_inputs",
         "gate_outputs_absent"]
AFTER = ["load_test_inputs", "verify_test_set", "compute_results", "write_outputs"]
_REAL_GATE_AUTHORISATION = final_eval.gate_authorisation


class TestEvaluateOrder(unittest.TestCase):
    def setUp(self):
        self.m = mock.Mock()
        returns = {"gate_freeze_record": {"r": 1}, "gate_code_matches_record": "head",
                   "gate_batch_e_identity": {"seed": 20261128, "n_resamples": 10},
                   "gate_stage_b": ("cpu", {"C1": {}, "C3": {}}, 3), "gate_membership": IDS,
                   "verify_test_set": "verified", "compute_results": ({"r": 1}, {}), "write_outputs": "sha",
                   "_committed_sha256": "f" * 64}
        for name in GATES + AFTER + ["_committed_sha256"]:
            getattr(self.m, name).return_value = returns.get(name)
            p = mock.patch.object(final_eval, name, getattr(self.m, name))
            p.start()
            self.addCleanup(p.stop)
        self.m.load_test_inputs.side_effect = lambda source: synthetic_inputs()
        p = mock.patch.object(final_eval.experiment, "provenance", self.m.provenance)
        p.start()
        self.addCleanup(p.stop)
        self.spies = {}
        for target in ("batch_e.check_test_pairing", "batch_e.checked_paired_comparison",
                       "batch_e.checked_condition_summary", "bootstrap.paired_comparison",
                       "bootstrap.condition_summary", "metrics.summary", "training.predict"):
            mod, attr = target.split(".")
            p = mock.patch.object({"batch_e": batch_e, "bootstrap": bootstrap, "metrics": metrics,
                                   "training": training}[mod], attr)
            self.spies[target] = p.start()
            self.addCleanup(p.stop)

    def order(self):
        return [c[0] for c in self.m.mock_calls if c[0] and "." not in c[0]]

    def test_full_order_with_fixed_paths(self):
        self.assertEqual(final_eval.evaluate(allow_test=True), "sha")
        self.assertEqual(self.order(), GATES + ["load_test_inputs", "load_test_inputs", "verify_test_set",
                                                "compute_results", "_committed_sha256", "provenance", "write_outputs"])
        self.assertEqual([c.args for c in self.m.load_test_inputs.call_args_list], [("gt",), ("est",)])
        self.assertEqual(self.m.verify_test_set.call_args.kwargs, {"expected_ids": IDS})
        self.assertEqual(self.m.gate_freeze_record.call_args.args, (final_eval.FREEZE_RECORD, final_eval.REPO_ROOT))
        self.assertEqual(self.m.gate_outputs_absent.call_args.args, (final_eval.OUT_ROOT, final_eval.RESULTS_RECORD))

    def test_each_gate_failure_stops_everything_after_it(self):
        for i, name in enumerate(GATES):
            with self.subTest(gate=name):
                self.m.reset_mock()
                getattr(self.m, name).side_effect = final_eval.FinalEvaluationError(name)
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.evaluate(allow_test=True)
                getattr(self.m, name).side_effect = None
                self.assertEqual(self.order(), GATES[: i + 1])
                for later in GATES[i + 1:] + AFTER:
                    self.assertFalse(getattr(self.m, later).called, later)
                for target, spy in self.spies.items():
                    self.assertFalse(spy.called, target)

    def test_failures_after_loading_stop_before_results(self):
        self.m.verify_test_set.side_effect = ValueError("IDs differ")
        with self.assertRaises(ValueError):
            final_eval.evaluate(allow_test=True)
        self.assertFalse(self.m.compute_results.called)
        self.assertFalse(self.m.write_outputs.called)

    def test_authorisation_flag_must_be_exactly_true(self):
        for allow in (False, None, 1, "yes", "True", [True]):
            with self.subTest(allow=allow):
                with mock.patch.object(final_eval, "gate_authorisation", _REAL_GATE_AUTHORISATION):
                    self.m.reset_mock()
                    with self.assertRaises(final_eval.FinalEvaluationError):
                        final_eval.evaluate(allow_test=allow)
                    self.assertEqual(self.order(), [])
                    for spy in self.spies.values():
                        self.assertFalse(spy.called)


# --------------------------------------------------------------------------------------------
# VerifiedTestSet hardening


class TestVerifyTestSet(unittest.TestCase):
    def setUp(self):
        self.gt, self.est = synthetic_inputs(seed=1), synthetic_inputs(seed=2)

    def test_valid_and_copied(self):
        v = final_eval.verify_test_set(self.gt, self.est, expected_ids=IDS)
        self.assertEqual(v.ids.tolist(), list(IDS))
        self.assertEqual(v.expected_ids, IDS)
        for stored, original in ((v.X_gt, self.gt[0]), (v.X_est, self.est[0]), (v.gt_y, self.gt[1]), (v.gt_ids, self.gt[2])):
            self.assertFalse(np.shares_memory(stored, original))
            self.assertFalse(stored.flags.writeable)
        self.assertTrue(v.intact())

    def test_mutating_original_arrays_after_verification_has_no_effect(self):
        v = final_eval.verify_test_set(self.gt, self.est, expected_ids=IDS)
        before = v.X_gt.copy()
        self.gt[0][:] = 0.0
        self.gt[1][:] = 0
        self.est[2][0] = "T9999"
        np.testing.assert_array_equal(v.X_gt, before)
        self.assertEqual(v.y.tolist(), Y.tolist())
        self.assertEqual(v.est_ids[0], IDS[0])
        self.assertTrue(v.intact())

    def test_stored_arrays_cannot_be_mutated_or_reenabled(self):
        v = final_eval.verify_test_set(self.gt, self.est, expected_ids=IDS)
        for arr in (v.X_gt, v.X_est, v.y, v.ids, v.gt_ids, v.gt_y, v.est_ids, v.est_y):
            with self.assertRaises(ValueError):
                arr[0] = arr[1]
            with self.assertRaises(ValueError):
                arr.setflags(write=True)
        with self.assertRaises(final_eval.FinalEvaluationError):
            v.X_gt = np.zeros_like(v.X_gt)
        with self.assertRaises(final_eval.FinalEvaluationError):
            del v._digest

    def test_official_ids_are_mandatory_and_reach_pairing(self):
        with self.assertRaises(TypeError):
            final_eval.verify_test_set(self.gt, self.est)
        with mock.patch.object(batch_e, "check_test_pairing", wraps=batch_e.check_test_pairing) as spy:
            for bad in (None, (), list(IDS), "T0001", (1, 2)):
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.verify_test_set(self.gt, self.est, expected_ids=bad)
            self.assertFalse(spy.called)
            final_eval.verify_test_set(self.gt, self.est, expected_ids=IDS)
            self.assertEqual(spy.call_args.kwargs, {"expected_ids": IDS})

    def test_ids_from_inputs_are_never_substituted(self):
        other = tuple(f"U{i:04d}" for i in range(1, N + 1))
        with self.assertRaises(ValueError):
            final_eval.verify_test_set(self.gt, self.est, expected_ids=other)
        with self.assertRaises(ValueError):
            final_eval.verify_test_set(self.gt, self.est, expected_ids=IDS[:-1])

    def test_gt_est_mismatches(self):
        X, y, ids = self.est
        swapped = ids.copy()
        swapped[[0, 1]] = swapped[[1, 0]]
        for est in ((X, y, swapped), (X, np.roll(y, 1), ids), (X, y, np.array(list(IDS[:-1]) + ["T9999"])),
                    (X, y, np.array(list(IDS), dtype=object)[::-1])):
            with self.subTest():
                with self.assertRaises(ValueError):
                    final_eval.verify_test_set(self.gt, est, expected_ids=IDS)
        with self.assertRaises(ValueError):
            final_eval.verify_test_set((X.astype(np.float64), y, ids), self.est, expected_ids=IDS)
        bad = X.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            final_eval.verify_test_set((bad, y, ids), self.est, expected_ids=IDS)

    def test_non_string_ids_rejected(self):
        X, y, _ = self.gt
        with self.assertRaises(ValueError):
            final_eval.verify_test_set((X, y, np.arange(N)), (X, y, np.arange(N)), expected_ids=IDS)

    def test_numpy_subclasses_and_non_arrays_rejected(self):
        X, y, ids = self.gt

        class Sub(np.ndarray):
            pass
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:      # Windows keeps memmaps locked
            mm = np.memmap(Path(tmp) / "x.dat", dtype=np.float32, mode="w+", shape=X.shape)
            mm[:] = X
            cases = {"subclass X": (X.view(Sub), y, ids), "memmap X": (mm, y, ids),
                     "masked y": (X, np.ma.array(y), ids), "subclass ids": (X, y, ids.view(Sub)),
                     "list y": (X, list(y), ids), "list ids": (X, y, list(ids))}
            for name, gt in cases.items():
                with self.subTest(name=name):
                    with self.assertRaises(final_eval.FinalEvaluationError):
                        final_eval.verify_test_set(gt, self.est, expected_ids=IDS)
            del mm
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.verify_test_set((X, y), self.est, expected_ids=IDS)


class TestComputeAndWrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = tiny_models()
        cls.block = {"seed": 20261128, "n_resamples": 20, "sd_ddof": 1, "percentile_method": "linear"}

    def setUp(self):
        self.verified = final_eval.verify_test_set(synthetic_inputs(seed=1), synthetic_inputs(seed=2), expected_ids=IDS)

    def compute(self, v):
        return final_eval.compute_results(v, self.models, device="cpu", bootstrap_block=self.block, majority_index=3)

    def test_direct_construction_replace_copy_and_pickle_refused(self):
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.VerifiedTestSet(ids=self.verified.ids)
        with self.assertRaises(TypeError):                                     # not a dataclass
            dataclasses.replace(self.verified, X_gt=np.ones_like(self.verified.X_est))
        for fn in (copy.copy, copy.deepcopy, pickle.dumps):
            with self.assertRaises(final_eval.FinalEvaluationError):
                fn(self.verified)

    def test_forged_objects_rejected(self):
        fields = {k: getattr(self.verified, k) for k in ("ids", "y", "X_gt", "X_est", "gt_ids", "gt_y", "est_ids",
                                                        "est_y", "expected_ids")}
        forged = object.__new__(final_eval.VerifiedTestSet)                    # no seal or digest
        for k, v in fields.items():
            object.__setattr__(forged, f"_{k}", v)
        object.__setattr__(forged, "_digest", "0" * 64)
        object.__setattr__(forged, "_seal", "0" * 64)
        lookalike = type("VerifiedTestSet", (), {k: v for k, v in fields.items()})()
        for bad in (forged, lookalike, None):
            with self.assertRaises(final_eval.FinalEvaluationError):
                self.compute(bad)

    def test_substituted_poses_with_copied_seal_rejected(self):
        swapped = object.__new__(final_eval.VerifiedTestSet)
        for slot in final_eval.VerifiedTestSet.__slots__:
            object.__setattr__(swapped, slot, object.__getattribute__(self.verified, slot))
        object.__setattr__(swapped, "_X_gt", np.ones_like(self.verified.X_gt))   # substitute, keep seal
        self.assertFalse(swapped.intact())
        with self.assertRaises(final_eval.FinalEvaluationError):
            self.compute(swapped)

    def test_altered_content_before_computation_rejected(self):
        owner = self.verified.X_est.base                                      # the private owned copy
        owner.setflags(write=True)                                            # an accidental re-enable
        owner[0, 0, 0] += 1.0
        self.assertFalse(self.verified.intact())
        with self.assertRaises(final_eval.FinalEvaluationError):
            self.compute(self.verified)
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.write_outputs({}, {}, self.verified, out_root=Path("unused"), results_record=Path("unused.json"),
                                     freeze_record_sha256=HEX64, evaluation_commit=HEX40, provenance={})

    def test_results_use_checked_wrappers_with_official_ids(self):
        with mock.patch.object(batch_e, "checked_condition_summary", wraps=batch_e.checked_condition_summary) as cs, \
                mock.patch.object(batch_e, "checked_paired_comparison", wraps=batch_e.checked_paired_comparison) as pc:
            results, preds = self.compute(self.verified)
        self.assertEqual((cs.call_count, pc.call_count), (3, 2))
        for call in cs.call_args_list + pc.call_args_list:
            self.assertEqual(call.kwargs["expected_ids"], IDS)
            self.assertEqual((call.kwargs["seed"], call.kwargs["n_resamples"]), (20261128, 20))
        self.assertEqual(set(results["conditions"]), {"C1", "C2", "C3"})
        self.assertEqual({k: (v["a"], v["b"]) for k, v in results["comparisons"].items()},
                         {"H1": ("C1", "C2"), "H2": ("C3", "C2")})
        for s in (0, 1, 2):                                                    # C2 = C1 models on estimated inputs
            np.testing.assert_array_equal(preds["C2"][s], training.predict(self.models["C1"][s], self.verified.X_est, "cpu"))
            np.testing.assert_array_equal(preds["C1"][s], training.predict(self.models["C1"][s], self.verified.X_gt, "cpu"))
            np.testing.assert_array_equal(preds["C3"][s], training.predict(self.models["C3"][s], self.verified.X_est, "cpu"))
        self.assertEqual(results["majority_baseline"]["class_index"], 3)
        self.assertEqual(results["comparisons"]["H1"]["percentile_method"], "linear")
        self.assertTrue(self.verified.intact())

    def test_write_outputs_never_overwrites_and_keeps_ids_out_of_the_record(self):
        results, preds = self.compute(self.verified)
        with tempfile.TemporaryDirectory() as tmp:
            out, rec = Path(tmp) / "out", Path(tmp) / "records" / "final.json"
            args = dict(out_root=out, results_record=rec, freeze_record_sha256=HEX64, evaluation_commit=HEX40,
                        provenance={"p": 1})
            self.assertEqual(len(final_eval.write_outputs(results, preds, self.verified, **args)), 64)
            runs.verify_run(out / final_eval.OUTPUT_DIR_NAME)
            text = rec.read_text(encoding="utf-8")
            self.assertNotIn(IDS[0], text)
            self.assertNotIn("y_pred", text)
            with self.assertRaises(runs.OutputExistsError):
                final_eval.write_outputs(results, preds, self.verified, **args)
            with self.assertRaises(runs.OutputExistsError):
                final_eval.gate_outputs_absent(out, Path(tmp) / "none.json")


# --------------------------------------------------------------------------------------------
# Freeze-record lifecycle (temporary repository; fixed paths redirected by patching constants)


class TestFreezeLifecycle(unittest.TestCase):
    """E (code + manifest) -> freeze record -> F (record only) -> verification gates."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.repo, self.out = base / "repo", base / "out"
        self.repo.mkdir()
        _synthetic.init_repo(self.repo)
        self.records = self.repo / "configs" / "recognition"
        self.config = self.records / "release1.json"
        self.config.write_bytes(experiment.CONFIG_PATH.read_bytes().replace(b"\r\n", b"\n"))
        self.models = tiny_models()
        finals = {c: {str(s): determinism.state_hash(m) for s, m in ms.items()} for c, ms in self.models.items()}
        (self.records / "release1-stage-b.json").write_text(json.dumps({
            "stage": "B", "majority_class": {"index": 3, "name": "bowl"},
            "conditions": {c: {"final_state_sha256": f, "stage_manifest_sha256": "0" * 64} for c, f in finals.items()}}),
            encoding="utf-8")
        (self.records / "release1-device.json").write_text('{"qualified_device": "cpu"}\n', encoding="utf-8")
        self.manifest = self.repo / "configs" / "inputs" / "release1-test-membership.json"
        self.manifest.write_text(json.dumps(manifest()), encoding="utf-8")
        self.test_record = self.repo / "configs" / "inputs" / "release1-test-cache.json"
        self.test_record.write_text(json.dumps(self.synthetic_test_record()), encoding="utf-8")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "E: evaluation code, manifest and test-input record")
        self.E = git(self.repo, "rev-parse", "HEAD").stdout.strip()
        self.freeze = self.records / "release1-final-freeze.json"
        for name, value in (("EXPECTED_TEST_VIDEOS", N), ("REPO_ROOT", self.repo), ("RECORDS_DIR", self.records),
                            ("OUT_ROOT", self.out), ("CONFIG_PATH", self.config), ("FREEZE_RECORD", self.freeze),
                            ("MEMBERSHIP_MANIFEST", self.manifest), ("TEST_CACHE_RECORD", self.test_record),
                            ("TEST_CACHE_DIR", base / "test-cache"), ("TEST_POSE_DIR", base / "test-poses"),
                            ("DATA_ROOT", base / "data"),
                            ("RESULTS_RECORD", self.records / "release1-final-evaluation.json")):
            patch_constant(self, name, value)
        p = mock.patch.object(final_eval.test_inputs, "EXPECTED_TEST_VIDEOS", N)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(final_eval.test_inputs, "verify_for_freeze")       # no real test data here
        self.verify_for_freeze = p.start()
        self.addCleanup(p.stop)
        for name, kwargs in (("check_code", dict(side_effect=self.identity)),
                             ("verify_stage_b", dict(return_value=self.models))):
            p = mock.patch.object(batch_e, name, **kwargs)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(experiment, "prepare_device", return_value="cpu")
        p.start()
        self.addCleanup(p.stop)

    def synthetic_test_record(self, **changes):
        import hashlib
        rec = {"record": final_eval.test_inputs.RECORD_TITLE, "schema": 1, "cache_dir": "synthetic",
               "built": "2026-11-28T00:00:00+00:00", "build_git": {"commit": HEX40, "dirty": False},
               "manifest": "inputs-sha256.txt", "manifest_sha256": "1" * 64,
               "files": {n: "2" * 64 for n in final_eval.test_inputs.DATA_FILES}, "n_videos": N,
               "ids_sha256": final_eval.ids_sha256(IDS), "labels_sha256": "3" * 64,
               "membership_sha256": hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
               "sources": {}, "inference": {}, "verification": "synthetic",
               "input_source_sha256": {rel: "4" * 64 for rel in final_eval.test_inputs.INPUT_SOURCES}}
        rec.update(changes)
        return rec

    def identity(self, repo_root):
        return {"rule": "test", "batch_e_code": runs.code_identity(repo_root), "training_commit": HEX40,
                "training_protected_tree_sha256": HEX64, "stage_b_commit": "c" * 40,
                "changed_protected_paths": [], "frozen_records_sha256": {}, "controlled_documents_sha256": {},
                "protocol": experiment.PROTOCOL_VERSION}

    def commit_freeze(self):
        final_eval.create_freeze_record()
        _synthetic.commit(self.repo, self.freeze, "F: freeze record")

    def record(self):
        return json.loads(self.freeze.read_text(encoding="utf-8"))

    def write_record(self, rec, message="edit record"):
        self.freeze.write_text(json.dumps(rec), encoding="utf-8")
        _synthetic.commit(self.repo, self.freeze, message)

    def verify(self):
        final_eval.gate_clean_repository(self.repo)
        record = final_eval.gate_freeze_record(self.freeze, self.repo)
        final_eval.gate_code_matches_record(record, self.repo, self.freeze)
        block = final_eval.gate_batch_e_identity(record, self.repo)
        final_eval.gate_stage_b(record, self.repo, self.records, self.out)
        ids = final_eval.gate_membership(record, self.repo)
        final_eval.gate_test_inputs(record, self.repo, ids)
        return record, block, ids

    def test_lifecycle_passes(self):
        self.commit_freeze()
        record, block, ids = self.verify()
        self.assertEqual(record["schema"], 2)
        self.assertEqual(record["test_inputs"]["record_path"], "configs/inputs/release1-test-cache.json")
        self.assertEqual(record["test_inputs"]["ids_sha256"], final_eval.ids_sha256(IDS))
        self.verify_for_freeze.assert_called_once_with(
            record_path=self.test_record, membership_path=self.manifest, cache_dir=final_eval.TEST_CACHE_DIR,
            root=final_eval.DATA_ROOT, pose_dir=final_eval.TEST_POSE_DIR)
        self.assertEqual(record["batch_e_identity"]["batch_e_code"]["commit"], self.E)
        self.assertNotEqual(git(self.repo, "rev-parse", "HEAD").stdout.strip(), self.E)
        self.assertEqual((block["seed"], ids, record["test_membership"]["n_videos"]), (20261128, IDS, N))
        self.assertEqual(record["test_membership"]["path"], "configs/inputs/release1-test-membership.json")
        self.assertEqual(record["record"], final_eval.FREEZE_TITLE)

    def test_create_refuses_overwrite_and_dirty_tree(self):
        (self.repo / "scratch.txt").write_text("x", encoding="utf-8")
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.create_freeze_record()
        self.assertFalse(self.freeze.exists())
        (self.repo / "scratch.txt").unlink()
        final_eval.create_freeze_record()
        with self.assertRaises(runs.OutputExistsError):
            final_eval.create_freeze_record()

    def test_repository_change_during_build_aborts_without_writing(self):
        def commit_meanwhile(*args, **kwargs):
            (self.repo / "late.txt").write_text("late\n", encoding="utf-8")
            git(self.repo, "add", "late.txt")
            git(self.repo, "commit", "-q", "-m", "concurrent commit")
            return self.models
        with mock.patch.object(batch_e, "verify_stage_b", side_effect=commit_meanwhile):
            with self.assertRaises(final_eval.FinalEvaluationError):
                final_eval.create_freeze_record()
        self.assertFalse(self.freeze.exists())

        def dirty_meanwhile(*args, **kwargs):
            (self.repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
            return self.models
        with mock.patch.object(batch_e, "verify_stage_b", side_effect=dirty_meanwhile):
            with self.assertRaises(final_eval.FinalEvaluationError):
                final_eval.create_freeze_record()
        self.assertFalse(self.freeze.exists())

    def test_missing_uncommitted_or_invalid_json_record(self):
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.gate_freeze_record(self.freeze, self.repo)
        final_eval.create_freeze_record()
        with self.assertRaises(runs.CommitGateError):
            final_eval.gate_freeze_record(self.freeze, self.repo)
        self.freeze.write_text("{broken", encoding="utf-8")
        _synthetic.commit(self.repo, self.freeze, "broken")
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.gate_freeze_record(self.freeze, self.repo)

    def test_modified_record_rejected(self):
        self.commit_freeze()
        rec = self.record()
        rec["bootstrap"]["seed"] = 1
        self.freeze.write_text(json.dumps(rec), encoding="utf-8")
        with self.assertRaises((runs.CommitGateError, final_eval.FinalEvaluationError)):   # uncommitted edit
            self.verify()
        with self.assertRaises(runs.CommitGateError):
            final_eval.gate_freeze_record(self.freeze, self.repo)
        _synthetic.commit(self.repo, self.freeze, "tamper")
        with self.assertRaises(final_eval.FinalEvaluationError):              # committed tamper
            self.verify()

    def test_malformed_fields_raise_clear_errors(self):
        self.commit_freeze()
        good = self.record()
        edits = {
            "schema bool": lambda r: r.update(schema=True),
            "schema 1 (superseded)": lambda r: r.update(schema=1),
            "schema 3": lambda r: r.update(schema=3),
            "missing test_inputs": lambda r: r.pop("test_inputs"),
            "test_inputs file set": lambda r: r["test_inputs"]["files"].pop("gt_test.npz"),
            "title": lambda r: r.update(record="Another record"),
            "created naive": lambda r: r.update(created_utc="2026-11-28T10:00:00"),
            "created offset": lambda r: r.update(created_utc="2026-11-28T10:00:00+01:00"),
            "created garbage": lambda r: r.update(created_utc="yesterday"),
            "extra key": lambda r: r.update(extra=1),
            "missing provenance": lambda r: r.pop("provenance"),
            "missing nested": lambda r: r["stage_b"].pop("majority_class"),
            "missing code commit": lambda r: r["batch_e_identity"]["batch_e_code"].pop("commit"),
            "bool seed": lambda r: r["bootstrap"].update(seed=True),
            "bad hash": lambda r: r["test_membership"].update(sha256="xyz"),
            "seed set": lambda r: r["stage_b"]["final_state_sha256"]["C1"].pop("2"),
            "majority bool": lambda r: r["stage_b"]["majority_class"].update(index=True),
            "n bool": lambda r: r["test_membership"].update(n_videos=True),
            "provenance fields": lambda r: r["provenance"].update(device_record_sha256=None),
        }
        for name, edit in edits.items():
            with self.subTest(name=name):
                rec = json.loads(json.dumps(good))
                edit(rec)
                with self.assertRaises(final_eval.FinalEvaluationError):     # never KeyError or TypeError
                    final_eval.validate_freeze_record(rec)
        rec = json.loads(json.dumps(good))
        rec["schema"] = True
        self.write_record(rec)
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.gate_freeze_record(self.freeze, self.repo)

    def test_any_other_change_after_freeze_rejected(self):
        self.commit_freeze()
        for rel, text in (("README", "changed\n"), ("tests_note.txt", "new\n"),
                          ("configs/inputs/release1-test-membership.json", json.dumps(manifest(source={"d01": "x"}))),
                          ("src/penn_pose/code.py", "VALUE = 9\n")):
            with self.subTest(rel=rel):
                (self.repo / rel).write_text(text, encoding="utf-8")
                git(self.repo, "add", "-A")
                git(self.repo, "commit", "-q", "-m", f"change {rel}")
                record = final_eval.gate_freeze_record(self.freeze, self.repo)
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.gate_code_matches_record(record, self.repo, self.freeze)
                git(self.repo, "reset", "-q", "--hard", "HEAD~1")

    def test_deletion_cannot_hide_behind_rename_detection(self):
        (self.repo / "keep.txt").write_text("".join(f"line {i}\n" for i in range(200)), encoding="utf-8")
        _synthetic.commit(self.repo, self.repo / "keep.txt", "E2 with keep.txt")
        E2 = git(self.repo, "rev-parse", "HEAD").stdout.strip()
        git(self.repo, "mv", "keep.txt", "configs/recognition/release1-final-freeze.json")
        git(self.repo, "commit", "-q", "-m", "rename onto the freeze path")
        renamed = git(self.repo, "diff", "--name-only", "-M", E2, "HEAD").stdout.split()
        self.assertEqual(renamed, ["configs/recognition/release1-final-freeze.json"])   # what -M would hide
        record = {"batch_e_identity": {"batch_e_code": {"commit": E2,
                                                        "protected_tree_sha256": runs.protected_tree_sha256(self.repo, E2)}}}
        with self.assertRaises(final_eval.FinalEvaluationError) as ctx:
            final_eval.gate_code_matches_record(record, self.repo, self.freeze)
        self.assertIn("keep.txt", str(ctx.exception))

    def test_record_for_other_code_rejected(self):
        self.commit_freeze()
        rec = self.record()
        unrelated = git(self.repo, "commit-tree", "HEAD^{tree}", "-m", "unrelated history").stdout.strip()
        for commit in ("0" * 40, unrelated):
            rec["batch_e_identity"]["batch_e_code"]["commit"] = commit
            with self.assertRaises(final_eval.FinalEvaluationError):
                final_eval.gate_code_matches_record(rec, self.repo, self.freeze)

    def test_uncommitted_protected_change_rejected(self):
        self.commit_freeze()
        (self.repo / "src" / "penn_pose" / "code.py").write_text("VALUE = 7\n", encoding="utf-8")
        with self.assertRaises(runs.CodeIdentityError):
            final_eval.gate_clean_repository(self.repo)

    def test_identity_configuration_and_bootstrap_mismatch_rejected(self):
        self.commit_freeze()
        record = final_eval.gate_freeze_record(self.freeze, self.repo)
        for path, value in ((("batch_e_identity", "batch_e_code", "protected_tree_sha256"), "9" * 64),
                            (("batch_e_identity", "stage_b_commit"), "d" * 40),
                            (("configuration", "sha256"), "8" * 64),
                            (("configuration", "path"), "configs/other.json"),
                            (("bootstrap", "seed"), 7), (("protocol",), "v0.14")):
            with self.subTest(path=path):
                rec = json.loads(json.dumps(record))
                target = rec
                for k in path[:-1]:
                    target = target[k]
                target[path[-1]] = value
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.gate_batch_e_identity(rec, self.repo)

    def test_different_stage_b_rejected(self):
        self.commit_freeze()
        record = final_eval.gate_freeze_record(self.freeze, self.repo)
        other = tiny_models()
        other["C3"][2] = build_model(0.1, 99).eval()
        with mock.patch.object(batch_e, "verify_stage_b", return_value=other):
            with self.assertRaises(final_eval.FinalEvaluationError):
                final_eval.gate_stage_b(record, self.repo, self.records, self.out)
        with mock.patch.object(batch_e, "verify_stage_b", return_value={"C1": self.models["C1"]}):
            with self.assertRaises(final_eval.FinalEvaluationError):
                final_eval.gate_stage_b(record, self.repo, self.records, self.out)
        rec = json.loads(json.dumps(record))
        rec["stage_b"]["record_sha256"] = "7" * 64
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.gate_stage_b(rec, self.repo, self.records, self.out)
        rec = json.loads(json.dumps(record))
        rec["provenance"]["device_record_sha256"] = "6" * 64
        with self.assertRaises(experiment.ProvenanceError):
            final_eval.gate_stage_b(rec, self.repo, self.records, self.out)

    def test_test_input_record_bound_and_checked(self):
        self.commit_freeze()
        record = final_eval.gate_freeze_record(self.freeze, self.repo)
        for key, value in (("record_path", "configs/inputs/other.json"), ("record_sha256", "4" * 64),
                           ("labels_sha256", "5" * 64), ("manifest_sha256", "6" * 64), ("n_videos", N - 1)):
            with self.subTest(key=key):
                rec = json.loads(json.dumps(record))
                rec["test_inputs"][key] = value
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.gate_test_inputs(rec, self.repo, IDS)
        self.test_record.write_text(json.dumps(self.synthetic_test_record(labels_sha256="7" * 64)), encoding="utf-8")
        with self.assertRaises(runs.CommitGateError):                         # uncommitted change
            final_eval.gate_test_inputs(record, self.repo, IDS)
        _synthetic.commit(self.repo, self.test_record, "replace the test-input record")
        with self.assertRaises(final_eval.FinalEvaluationError):              # committed replacement
            final_eval.gate_code_matches_record(record, self.repo, self.freeze)
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.gate_test_inputs(record, self.repo, IDS)

    def test_freeze_requires_a_consistent_test_input_record(self):
        for change in ({"ids_sha256": "8" * 64}, {"membership_sha256": "9" * 64}, {"n_videos": N + 1},
                       {"files": {"gt_test.npz": "2" * 64}}, {"schema": True}):
            with self.subTest(change=change):
                self.test_record.write_text(json.dumps(self.synthetic_test_record(**change)), encoding="utf-8")
                _synthetic.commit(self.repo, self.test_record, "inconsistent test-input record")
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.create_freeze_record()
                self.assertFalse(self.freeze.exists())
                git(self.repo, "reset", "-q", "--hard", "HEAD~1")
        git(self.repo, "rm", "-q", "configs/inputs/release1-test-cache.json")
        git(self.repo, "commit", "-q", "-m", "no test-input record")
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.create_freeze_record()
        self.verify_for_freeze.side_effect = final_eval.test_inputs.D01Error("rebuild differs")
        git(self.repo, "reset", "-q", "--hard", "HEAD~1")
        with self.assertRaises(final_eval.test_inputs.D01Error):              # verification failure: no record
            final_eval.create_freeze_record()
        self.assertFalse(self.freeze.exists())

    def test_manifest_path_and_content_fixed(self):
        self.commit_freeze()
        record = final_eval.gate_freeze_record(self.freeze, self.repo)
        for key, value in (("path", "configs/inputs/other-membership.json"), ("sha256", "5" * 64),
                           ("ids_sha256", "4" * 64), ("n_videos", N - 1)):
            with self.subTest(key=key):
                rec = json.loads(json.dumps(record))
                rec["test_membership"][key] = value
                with self.assertRaises(final_eval.FinalEvaluationError):
                    final_eval.gate_membership(rec, self.repo)
        other = self.repo / "configs" / "inputs" / "other-membership.json"     # a second, committed manifest
        other.write_text(json.dumps(manifest()), encoding="utf-8")
        _synthetic.commit(self.repo, other, "another manifest")
        rec = json.loads(json.dumps(record))
        rec["test_membership"]["path"] = "configs/inputs/other-membership.json"
        with self.assertRaises(final_eval.FinalEvaluationError):               # a record cannot redirect
            final_eval.gate_membership(rec, self.repo)
        self.manifest.write_text(json.dumps(manifest(source={"d01": "changed"})), encoding="utf-8")
        with self.assertRaises(runs.CommitGateError):
            final_eval.gate_membership(record, self.repo)

    def test_training_anchor_gate(self):
        self.commit_freeze()
        record = final_eval.gate_freeze_record(self.freeze, self.repo)
        first = git(self.repo, "rev-list", "--max-parents=0", "HEAD").stdout.strip()
        tree = runs.protected_tree_sha256(self.repo, first)
        rec = json.loads(json.dumps(record))
        rec["batch_e_identity"].update(training_commit=first, training_protected_tree_sha256=tree, stage_b_commit=self.E)
        final_eval.gate_training_anchors(rec, self.repo, training_commit=first, training_tree=tree, stage_b_commit=self.E)
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.gate_training_anchors(rec, self.repo)
        with self.assertRaises(final_eval.FinalEvaluationError):
            final_eval.gate_training_anchors(rec, self.repo, training_commit=first, training_tree="0" * 64,
                                             stage_b_commit=self.E)


# --------------------------------------------------------------------------------------------
# Command line and static bypass checks


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_test_script", _common.REPO_ROOT / "scripts" / "evaluate_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestCommandLine(unittest.TestCase):
    def test_evaluate_without_flag_stops(self):
        script = _common.REPO_ROOT / "scripts" / "evaluate_test.py"
        proc = subprocess.run([sys.executable, "-B", str(script), "evaluate"], cwd=_common.REPO_ROOT,
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--allow-test", proc.stderr)
        proc = subprocess.run([sys.executable, "-B", str(script)], cwd=_common.REPO_ROOT, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)

    def test_main_routes_only_through_evaluate(self):
        module = _load_script()
        with mock.patch.object(module.final_eval, "evaluate", return_value="s" * 64) as ev:
            with self.assertRaises(SystemExit):
                module.main(["evaluate"])
            self.assertFalse(ev.called)
            self.assertEqual(module.main(["evaluate", "--allow-test"]), 0)
            ev.assert_called_once_with(allow_test=True)

    def test_freeze_record_command_never_evaluates(self):
        module = _load_script()
        with mock.patch.object(module.final_eval, "create_freeze_record", return_value="s" * 64) as fr, \
                mock.patch.object(module.final_eval, "evaluate") as ev:
            self.assertEqual(module.main(["freeze-record"]), 0)
            fr.assert_called_once_with()
            self.assertFalse(ev.called)


def _calls(tree):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                out.append((f"{f.value.id}.{f.attr}", node))
            elif isinstance(f, ast.Name):
                out.append((f.id, node))
    return sorted(out, key=lambda item: (item[1].lineno, item[1].col_offset))     # source order


class TestNoBypassStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((_common.REPO_ROOT / "src" / "penn_pose" / "final_eval.py").read_text(encoding="utf-8"))
        cls.funcs = {n.name: n for n in cls.tree.body if isinstance(n, ast.FunctionDef)}

    def where(self, name):
        return sorted(f for f, node in self.funcs.items() if any(c == name for c, _ in _calls(node)))

    def test_bootstrap_never_called_directly(self):
        imported = {a.name for n in ast.walk(self.tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        self.assertNotIn("bootstrap", imported)
        for name, _ in _calls(self.tree):
            self.assertFalse(name.startswith("bootstrap."), name)

    def test_results_only_from_verified_sets(self):
        self.assertEqual(self.where("batch_e.checked_condition_summary"), ["compute_results"])
        self.assertEqual(self.where("batch_e.checked_paired_comparison"), ["compute_results"])
        self.assertEqual(self.where("training.predict"), ["compute_results"])
        self.assertEqual(sorted({f for f, node in self.funcs.items()
                                 for c, _ in _calls(node) if c.startswith("metrics.")}), ["compute_results"])
        self.assertEqual(self.where("batch_e.check_test_pairing"), ["verify_test_set"])
        self.assertEqual(self.where("load_test_inputs"), ["evaluate"])
        self.assertIn("expected_ids=verified.expected_ids", ast.unparse(self.funcs["compute_results"]))
        pairing = [n for c, n in _calls(self.funcs["verify_test_set"]) if c == "batch_e.check_test_pairing"]
        self.assertEqual([k.arg for k in pairing[0].keywords], ["expected_ids"])

    def test_evaluate_calls_gates_in_order(self):
        names = [c for c, _ in _calls(self.funcs["evaluate"])]
        order = [n for n in names if n in GATES + AFTER]
        self.assertEqual(order, GATES + ["load_test_inputs", "load_test_inputs", "verify_test_set",
                                         "compute_results", "write_outputs"])

    def test_script_uses_only_the_two_entry_points(self):
        tree = ast.parse((_common.REPO_ROOT / "scripts" / "evaluate_test.py").read_text(encoding="utf-8"))
        used = sorted({c for c, _ in _calls(tree) if c.startswith("final_eval.")})
        self.assertEqual(used, ["final_eval.create_freeze_record", "final_eval.evaluate"])


if __name__ == "__main__":
    unittest.main()
