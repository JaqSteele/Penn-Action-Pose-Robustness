"""Batch E final evaluation: freeze record, test-membership manifest and the fail-closed evaluator
(protocol v0.15, Section 9.5.9).

**Not an authorised evaluation: the final evaluation needs separate approval.** The test inputs are
bound to committed provenance through the D-01 records (``configs/inputs/release1-test-membership.json``
and ``configs/inputs/release1-test-cache.json``): the built-in loader (``load_test_inputs``, through
``test_inputs.load_for_final_evaluation``) refuses unless both records are committed and unmodified,
every cache file matches the record's SHA-256, and an exact rebuild with the frozen preprocessing
reproduces the cache; it loads without pickle from the hashed bytes. The freeze record (schema 2)
binds the test-input record's identity. The safeguards here guard against ordinary mistakes
(wrong files, wrong identifiers, accidental mutation or substitution); they do not and cannot prevent
deliberate arbitrary Python execution or memory-level tampering.

Scope of the implemented evaluator: the planned H1 (C1 vs C2) and H2 (C3 vs C2) comparisons, the
per-condition summaries, per-seed per-class results and the majority baseline. **Not implemented and
outstanding, pending a separate methodological decision:** the pose-estimation error analysis of
protocol Section 5.4, the per-joint pose-error analysis, and H6. They are neither abandoned nor
included here.

All paths are the fixed module constants below. The public entry points take no path, loader or
data arguments: ``evaluate(allow_test=...)`` and ``create_freeze_record()``.

Freeze-record lifecycle (no circular commit identity; the record is outside the protected scope):

1. Commit the final evaluation code and the D-01 test-membership manifest (commit E).
2. ``create_freeze_record()`` at HEAD = E, with a clean working tree. It reads committed records, the
   Stage B models, the training split lists and the manifest, verifies the test-input cache against its
   committed record with an exact rebuild (verification only: no prediction or metric), and writes
   ``FREEZE_RECORD`` naming E. It re-checks HEAD and the clean tree immediately before writing.
3. Commit the freeze record alone (commit F, a child of E).
4. ``evaluate`` with the explicit authorisation flag, at HEAD = F: the record must be committed, unmodified and well
   formed; E must be an ancestor of HEAD; the **only** file changed since E (without rename detection)
   may be the freeze record. Everything recorded is recomputed and compared.

Gate order (each gate raises before the next starts):

 1. ``gate_authorisation``        ``allow_test is True`` (``--allow-test``)
 2. ``gate_clean_repository``     whole working tree clean; protected scope committed
 3. ``gate_freeze_record``        record committed, unmodified, every field validated
 4. ``gate_code_matches_record``  E ancestor of HEAD; only the record changed since E; same protected tree
 5. ``gate_training_anchors``     training and Stage B anchors and the training protected tree
 6. ``gate_batch_e_identity``     ``batch_e.check_code()`` equals the record; configuration and bootstrap
 7. ``gate_stage_b``              D-36 device; ``batch_e.verify_stage_b()``; six models; provenance
 8. ``gate_membership``           ``MEMBERSHIP_MANIFEST`` committed, valid, hash as recorded; official IDs
 8b. ``gate_test_inputs``         ``TEST_CACHE_RECORD`` committed, as recorded, consistent with the manifest
 9. ``gate_outputs_absent``       no earlier final-evaluation output or record
10. ``load_test_inputs``          built-in loader: committed records, file hashes, exact rebuild, no pickle
11. ``verify_test_set``           own read-only copies; ``check_test_pairing(..., expected_ids=<manifest>)``
12. ``compute_results``           only from an intact ``VerifiedTestSet`` (seal and content hash re-checked)
13. ``write_outputs``             external run folder and the compact record
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import string
import subprocess
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from . import batch_e, dataset, determinism, experiment, metrics, runs, test_inputs, training

# Fixed project paths (read at call time; never supplied by a caller or taken from a record).
REPO_ROOT = experiment.REPO_ROOT
RECORDS_DIR = experiment.RECORDS_DIR
OUT_ROOT = runs.EXPERIMENT_ROOT
CONFIG_PATH = experiment.CONFIG_PATH
FREEZE_RECORD = RECORDS_DIR / "release1-final-freeze.json"
RESULTS_RECORD = RECORDS_DIR / "release1-final-evaluation.json"
#: Proposed location of the D-01 test-membership manifest (not created here).
MEMBERSHIP_MANIFEST = REPO_ROOT / "configs" / "inputs" / "release1-test-membership.json"
#: D-01 test-input cache: committed record (repository) and the cache and its sources (outside Git).
TEST_CACHE_RECORD = REPO_ROOT / "configs" / "inputs" / "release1-test-cache.json"
TEST_CACHE_DIR = test_inputs.CACHE_DIR
TEST_POSE_DIR = test_inputs.POSE_DIR
DATA_ROOT = test_inputs.DATA_ROOT
OUTPUT_DIR_NAME = "final_evaluation"

FREEZE_TITLE = "Release 1.0 Batch E freeze record (protocol v0.15, Section 9.5.9)"
FREEZE_SCHEMA = 2                     # 2: binds the D-01 test-input record
MANIFEST_NAME = "penn-action-test-membership"
MANIFEST_SCHEMA = 1
MANIFEST_KEYS = ("manifest", "schema", "partition", "n_videos", "ids", "ids_sha256", "source")
#: The official test partition size (protocol Section 3; D-01 label-level audit, v0.9).
EXPECTED_TEST_VIDEOS = 1068
FREEZE_KEYS = ("record", "schema", "created_utc", "protocol", "batch_e_identity", "configuration",
               "bootstrap", "stage_b", "test_membership", "test_inputs", "provenance")

#: (condition, Stage B model set, test input source); C2 uses the C1 models (Section 4.4 item 6).
CONDITIONS = (("C1", "C1", "gt"), ("C2", "C1", "est"), ("C3", "C3", "est"))
#: Planned comparisons (D-28): (name, condition A, condition B), difference A - B.
COMPARISONS = (("H1", "C1", "C2"), ("H2", "C3", "C2"))


class FinalEvaluationError(RuntimeError):
    """A Batch E gate failed; nothing after it was run."""


# --------------------------------------------------------------------------------------------
# Small helpers


def _rel(path: Path, repo_root: Path) -> str:
    return Path(path).resolve().relative_to(Path(repo_root).resolve()).as_posix()


def _git_out(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=Path(repo_root), capture_output=True, text=True)
    if proc.returncode != 0:
        raise FinalEvaluationError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _head(repo_root: Path) -> str:
    return _git_out(repo_root, "rev-parse", "HEAD").strip()


def _committed_sha256(repo_root: Path, path: Path) -> str:
    """SHA-256 of the committed (HEAD) content of a file that must be committed and unmodified."""
    runs.require_committed(path, repo_root)
    blob = batch_e._blob(Path(repo_root), "HEAD", _rel(path, repo_root))
    if blob is None:
        raise FinalEvaluationError(f"{path} is not in HEAD")
    return hashlib.sha256(blob).hexdigest()


def ids_sha256(ids: Sequence[str]) -> str:
    """SHA-256 of the identifiers, one per line, each followed by a newline (UTF-8)."""
    return hashlib.sha256("".join(f"{i}\n" for i in ids).encode("utf-8")).hexdigest()


def _without_commit(identity: dict) -> dict:
    out = json.loads(json.dumps(identity))
    out["batch_e_code"].pop("commit")
    return out


def _exact_int(value, expected=None) -> bool:
    """A real ``int`` (never ``bool``), optionally equal to ``expected``."""
    return type(value) is int and (expected is None or value == expected)


def _hex(value, length: int) -> bool:
    return isinstance(value, str) and len(value) == length and all(c in string.hexdigits for c in value)


# --------------------------------------------------------------------------------------------
# Test-membership manifest (produced by D-01; validated here, never created here)


def validate_manifest(manifest: dict, *, training_ids) -> Tuple[str, ...]:
    """Check the manifest format and return the official test identifiers. Required format (JSON):

    ``manifest`` = "penn-action-test-membership"; ``schema`` = 1 (an integer); ``partition`` = "test";
    ``n_videos`` = the official count; ``ids``: the identifiers as JSON strings, unique, in strictly
    increasing order; ``ids_sha256``: ``ids_sha256(ids)``; ``source``: a non-empty object describing
    how D-01 derived the list (its content is for D-01 to define). No other keys."""
    if not isinstance(manifest, dict) or tuple(sorted(manifest)) != tuple(sorted(MANIFEST_KEYS)):
        raise FinalEvaluationError(f"test-membership manifest must have exactly the keys {sorted(MANIFEST_KEYS)}")
    if manifest["manifest"] != MANIFEST_NAME or not _exact_int(manifest["schema"], MANIFEST_SCHEMA) \
            or manifest["partition"] != "test":
        raise FinalEvaluationError("test-membership manifest has the wrong name, schema or partition")
    ids = manifest["ids"]
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids):
        raise FinalEvaluationError("test-membership identifiers must be a non-empty list of non-empty strings")
    if any(b <= a for a, b in zip(ids, ids[1:])):
        raise FinalEvaluationError("test-membership identifiers must be unique and in strictly increasing order")
    n = manifest["n_videos"]
    if not _exact_int(n) or n != len(ids) or n != EXPECTED_TEST_VIDEOS:
        raise FinalEvaluationError(f"test-membership count must be {EXPECTED_TEST_VIDEOS} and match the identifiers")
    if manifest["ids_sha256"] != ids_sha256(ids):
        raise FinalEvaluationError("test-membership ids_sha256 does not match the identifiers")
    if not isinstance(manifest["source"], dict) or not manifest["source"]:
        raise FinalEvaluationError("test-membership manifest must describe its D-01 source")
    overlap = set(ids) & set(training_ids)
    if overlap:
        raise FinalEvaluationError(f"test-membership identifiers overlap the training partition ({len(overlap)})")
    return tuple(ids)


def load_manifest(repo_root: Path, *, training_ids):
    """(ids, committed SHA-256) of the committed, unmodified, valid ``MEMBERSHIP_MANIFEST``."""
    path = MEMBERSHIP_MANIFEST
    if not Path(path).is_file():
        raise FinalEvaluationError(f"test-membership manifest {path} does not exist (it is produced by D-01)")
    sha = _committed_sha256(repo_root, path)
    try:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise FinalEvaluationError(f"test-membership manifest is not valid JSON: {exc}") from None
    return validate_manifest(content, training_ids=training_ids), sha


def training_ids() -> set:
    """The 1,258 training-partition identifiers from the committed D-02 split files (no test data)."""
    return set(dataset.training_split())


# --------------------------------------------------------------------------------------------
# Freeze record: structure validation


def _problems(value, spec, where="record") -> list:
    """Check ``value`` against ``spec``: a dict spec requires exactly those keys; a callable spec is a
    predicate on the leaf value."""
    if isinstance(spec, dict):
        if not isinstance(value, dict) or set(value) != set(spec):
            return [f"{where} must have exactly the keys {sorted(spec)}"]
        out = []
        for key, sub in spec.items():
            out += _problems(value[key], sub, f"{where}.{key}")
        return out
    return [] if spec(value) else [f"{where} is missing or malformed"]


def _utc_timestamp(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        ts = datetime.datetime.fromisoformat(value)
    except ValueError:
        return False
    return ts.tzinfo is not None and ts.utcoffset() == datetime.timedelta(0)


def _state_hashes(value) -> bool:
    return isinstance(value, dict) and set(value) == {"0", "1", "2"} and all(_hex(v, 64) for v in value.values())


def _sha_map(value) -> bool:
    return isinstance(value, dict) and all(isinstance(k, str) and _hex(v, 64) for k, v in value.items())


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value)


FREEZE_SPEC = {
    "record": lambda v: v == FREEZE_TITLE,
    "schema": lambda v: _exact_int(v, FREEZE_SCHEMA),
    "created_utc": _utc_timestamp,
    "protocol": _nonempty_str,
    "batch_e_identity": {
        "rule": _nonempty_str,
        "batch_e_code": {"commit": lambda v: _hex(v, 40), "protected_paths": lambda v: v == list(runs.PROTECTED_PATHS),
                         "protected_tree_sha256": lambda v: _hex(v, 64)},
        "training_commit": lambda v: _hex(v, 40),
        "training_protected_tree_sha256": lambda v: _hex(v, 64),
        "stage_b_commit": lambda v: _hex(v, 40),
        "changed_protected_paths": lambda v: isinstance(v, list) and all(isinstance(p, str) for p in v),
        "frozen_records_sha256": _sha_map,
        "controlled_documents_sha256": _sha_map,
        "protocol": _nonempty_str,
    },
    "configuration": {"path": _nonempty_str, "sha256": lambda v: _hex(v, 64)},
    "bootstrap": {"seed": lambda v: _exact_int(v) and v >= 0, "n_resamples": lambda v: _exact_int(v) and v > 0,
                  "sd_ddof": lambda v: _exact_int(v), "percentile_method": _nonempty_str},
    "stage_b": {"record_path": _nonempty_str, "record_sha256": lambda v: _hex(v, 64),
                "final_state_sha256": {"C1": _state_hashes, "C3": _state_hashes},
                "majority_class": {"index": lambda v: _exact_int(v) and 0 <= v < metrics.N_CLASSES,
                                   "name": _nonempty_str}},
    "test_membership": {"path": _nonempty_str, "sha256": lambda v: _hex(v, 64), "ids_sha256": lambda v: _hex(v, 64),
                        "n_videos": lambda v: _exact_int(v) and v > 0},
    "test_inputs": {"record_path": _nonempty_str, "record_sha256": lambda v: _hex(v, 64),
                    "manifest_sha256": lambda v: _hex(v, 64),
                    "files": {name: (lambda v: _hex(v, 64)) for name in test_inputs.DATA_FILES},
                    "ids_sha256": lambda v: _hex(v, 64), "labels_sha256": lambda v: _hex(v, 64),
                    "membership_sha256": lambda v: _hex(v, 64), "n_videos": lambda v: _exact_int(v) and v > 0},
    "provenance": lambda v: isinstance(v, dict) and not [k for k in experiment.REQUIRED_PROVENANCE if k not in v]
                            and not experiment.provenance_field_problems(v),
}


def validate_freeze_record(record) -> dict:
    """Every field of the freeze record, recursively; raises ``FinalEvaluationError``."""
    problems = _problems(record, FREEZE_SPEC)
    if problems:
        raise FinalEvaluationError(f"the freeze record is malformed: {problems[:5]}")
    return record


# --------------------------------------------------------------------------------------------
# Freeze record: creation (reads no test inputs)


def _stage_b_summary(repo_root: Path, records_dir: Path, models: dict) -> dict:
    path = Path(records_dir) / "release1-stage-b.json"
    record = runs.read_json(path)
    finals = {c: {str(s): h for s, h in sorted(v["final_state_sha256"].items())}
              for c, v in sorted(record["conditions"].items())}
    loaded = {c: {str(s): determinism.state_hash(m) for s, m in sorted(ms.items())} for c, ms in sorted(models.items())}
    if loaded != finals:
        raise FinalEvaluationError("loaded Stage B models differ from the Stage B record")
    return {"record_path": _rel(path, repo_root), "record_sha256": _committed_sha256(repo_root, path),
            "final_state_sha256": finals, "majority_class": record["majority_class"]}


def _test_inputs_block(repo_root: Path, ids: Tuple[str, ...], manifest_sha: str) -> dict:
    """The committed D-01 test-input record's identity, consistent with the membership manifest."""
    if not Path(TEST_CACHE_RECORD).is_file():
        raise FinalEvaluationError(f"the D-01 test-input record {TEST_CACHE_RECORD} does not exist")
    try:
        block = test_inputs.record_summary(TEST_CACHE_RECORD, repo_root)
    except test_inputs.D01Error as exc:
        raise FinalEvaluationError(f"the D-01 test-input record is invalid: {exc}") from None
    if (block["ids_sha256"], block["n_videos"], block["membership_sha256"]) != (ids_sha256(ids), len(ids), manifest_sha):
        raise FinalEvaluationError("the D-01 test-input record does not match the test-membership manifest")
    return block


def _bootstrap_block(config: dict) -> dict:
    seed = batch_e.bootstrap_seed(config)
    b = config["bootstrap"]
    return {"seed": seed, "n_resamples": b["n_resamples"], "sd_ddof": b["sd_ddof"],
            "percentile_method": b["percentile_method"]}


def build_freeze_record() -> Tuple[dict, str]:
    """(freeze record, HEAD at the start) for the current, committed and clean evaluation code, from
    the fixed project paths. Reads committed records, Stage B outputs, the training split lists and the
    manifest; never test inputs."""
    repo_root, records_dir = Path(REPO_ROOT), Path(RECORDS_DIR)
    gate_clean_repository(repo_root)
    start = _head(repo_root)
    identity = batch_e.check_code(repo_root)
    config = experiment.load_config(CONFIG_PATH)
    device_record = experiment.device_record_path(records_dir)
    device = experiment.prepare_device(device_record, repo_root)
    models = batch_e.verify_stage_b(OUT_ROOT, repo_root, device, records_dir=records_dir)
    ids, manifest_sha = load_manifest(repo_root, training_ids=training_ids())
    test_block = _test_inputs_block(repo_root, ids, manifest_sha)
    test_inputs.verify_for_freeze(record_path=TEST_CACHE_RECORD, membership_path=MEMBERSHIP_MANIFEST,
                                  cache_dir=TEST_CACHE_DIR, root=DATA_ROOT, pose_dir=TEST_POSE_DIR)
    record = {
        "record": FREEZE_TITLE,
        "schema": FREEZE_SCHEMA,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "protocol": experiment.PROTOCOL_VERSION,
        "batch_e_identity": identity,
        "configuration": {"path": _rel(CONFIG_PATH, repo_root), "sha256": _committed_sha256(repo_root, CONFIG_PATH)},
        "bootstrap": _bootstrap_block(config),
        "stage_b": _stage_b_summary(repo_root, records_dir, models),
        "test_membership": {"path": _rel(MEMBERSHIP_MANIFEST, repo_root), "sha256": manifest_sha,
                            "ids_sha256": ids_sha256(ids), "n_videos": len(ids)},
        "test_inputs": test_block,
        "provenance": experiment.provenance(device, device_record, repo_root),
    }
    return validate_freeze_record(record), start


def create_freeze_record() -> str:
    """Write ``FREEZE_RECORD`` (never overwriting). HEAD and the clean tree are re-checked against the
    starting snapshot immediately before writing; any change aborts without writing. Commit the record
    alone afterwards (lifecycle step 3)."""
    path, repo_root = Path(FREEZE_RECORD), Path(REPO_ROOT)
    if path.exists():
        raise runs.OutputExistsError(f"Refusing to overwrite the freeze record {path}")
    record, start = build_freeze_record()
    gate_clean_repository(repo_root)
    if _head(repo_root) != start or record["batch_e_identity"]["batch_e_code"]["commit"] != start:
        raise FinalEvaluationError("the repository changed while the freeze record was being built; nothing written")
    return runs.write_record(path, record)


# --------------------------------------------------------------------------------------------
# Gates (each raises; none reads test data)


def gate_authorisation(allow_test) -> None:
    if allow_test is not True:
        raise FinalEvaluationError("the final evaluation reads the test partition and needs the explicit "
                                   "--allow-test flag (separately approved)")


def gate_clean_repository(repo_root: Path) -> None:
    runs.code_identity(repo_root)                                       # protected scope committed and clean
    status = _git_out(repo_root, "status", "--porcelain", "--untracked-files=all")
    if status.strip():
        raise FinalEvaluationError(f"the working tree must be clean: {status.splitlines()[:10]}")


def gate_freeze_record(path: Path, repo_root: Path) -> dict:
    if not Path(path).is_file():
        raise FinalEvaluationError(f"the freeze record {path} does not exist")
    runs.require_committed(path, repo_root)
    try:
        record = runs.read_json(path)
    except ValueError as exc:
        raise FinalEvaluationError(f"the freeze record is not valid JSON: {exc}") from None
    return validate_freeze_record(record)


def gate_code_matches_record(record: dict, repo_root: Path, record_path: Path) -> str:
    """E (the recorded evaluation code commit) must be an ancestor of HEAD, and only the freeze record
    may have changed since E (rename detection off, so a deletion cannot hide). Returns HEAD."""
    code = record["batch_e_identity"]["batch_e_code"]
    E, head = code["commit"], _head(repo_root)
    if not runs.is_ancestor(repo_root, E, head):
        raise FinalEvaluationError(f"the recorded evaluation commit {E} is not an ancestor of HEAD {head}")
    changed = set(_git_out(repo_root, "diff", "--no-renames", "--name-only", E, head).splitlines())
    allowed = {_rel(record_path, repo_root)}
    if not changed <= allowed:
        raise FinalEvaluationError(f"files changed since the frozen evaluation commit: {sorted(changed - allowed)}")
    tree = runs.protected_tree_sha256(repo_root, head)
    if tree != code["protected_tree_sha256"] or tree != runs.protected_tree_sha256(repo_root, E):
        raise FinalEvaluationError("the protected tree differs from the frozen evaluation code")
    return head


def gate_training_anchors(record: dict, repo_root: Path, *, training_commit: str = batch_e.TRAINING_COMMIT,
                          training_tree: str = batch_e.TRAINING_PROTECTED_TREE,
                          stage_b_commit: str = batch_e.STAGE_B_COMMIT) -> None:
    ident = record["batch_e_identity"]
    if (ident["training_commit"], ident["training_protected_tree_sha256"], ident["stage_b_commit"]) \
            != (training_commit, training_tree, stage_b_commit):
        raise FinalEvaluationError("the freeze record's training and Stage B anchors differ from the approved ones")
    for commit in (training_commit, stage_b_commit):
        if not runs.is_ancestor(repo_root, commit, "HEAD"):
            raise FinalEvaluationError(f"{commit} is not an ancestor of HEAD")
    if runs.protected_tree_sha256(repo_root, training_commit) != training_tree:
        raise FinalEvaluationError("the protected tree at the training commit differs from the recorded one")


def gate_batch_e_identity(record: dict, repo_root: Path) -> dict:
    """``batch_e.check_code()`` must equal the recorded identity (apart from HEAD, which is the
    record's child), and the configuration (fixed ``CONFIG_PATH``) and bootstrap conventions must be as
    recorded. Returns the bootstrap block (seed and conventions)."""
    identity = batch_e.check_code(repo_root)
    if _without_commit(identity) != _without_commit(record["batch_e_identity"]):
        raise FinalEvaluationError("the Batch E code identity differs from the freeze record")
    if record["protocol"] != experiment.PROTOCOL_VERSION:
        raise FinalEvaluationError("the protocol version differs from the freeze record")
    if record["configuration"]["path"] != _rel(CONFIG_PATH, repo_root) \
            or record["configuration"]["sha256"] != _committed_sha256(repo_root, CONFIG_PATH):
        raise FinalEvaluationError("the experiment configuration differs from the freeze record")
    block = _bootstrap_block(experiment.load_config(CONFIG_PATH))
    if block != record["bootstrap"]:
        raise FinalEvaluationError("the bootstrap seed or conventions differ from the freeze record")
    return block


def gate_stage_b(record: dict, repo_root: Path, records_dir: Path, out_root: Path):
    """D-36 device, then all six Stage B models through the hardened loader, compared with the record.
    Returns (device, models, majority class index)."""
    device_record = experiment.device_record_path(records_dir)
    device = experiment.prepare_device(device_record, repo_root)
    models = batch_e.verify_stage_b(out_root, repo_root, device, records_dir=records_dir)
    if {k: sorted(v) for k, v in models.items()} != {"C1": [0, 1, 2], "C3": [0, 1, 2]}:
        raise FinalEvaluationError("expected C1 and C3 Stage B models for seeds 0, 1 and 2")
    if _stage_b_summary(repo_root, records_dir, models) != record["stage_b"]:
        raise FinalEvaluationError("the Stage B record or models differ from the freeze record")
    experiment.check_provenance(record["provenance"], experiment.provenance(device, device_record, repo_root),
                                repo_root, same_commit=False)
    return device, models, record["stage_b"]["majority_class"]["index"]


def gate_membership(record: dict, repo_root: Path) -> Tuple[str, ...]:
    """The official test identifiers, only from the fixed ``MEMBERSHIP_MANIFEST``; the record must name
    that same path and its hash, identifier hash and count."""
    tm = record["test_membership"]
    if tm["path"] != _rel(MEMBERSHIP_MANIFEST, repo_root):
        raise FinalEvaluationError("the freeze record names a different test-membership manifest path")
    ids, sha = load_manifest(repo_root, training_ids=training_ids())
    if (sha, ids_sha256(ids), len(ids)) != (tm["sha256"], tm["ids_sha256"], tm["n_videos"]):
        raise FinalEvaluationError("the test-membership manifest differs from the freeze record")
    return ids


def gate_test_inputs(record: dict, repo_root: Path, ids: Tuple[str, ...]) -> None:
    """The committed D-01 test-input record (fixed ``TEST_CACHE_RECORD``) must be exactly the one the
    freeze record binds, and consistent with the membership manifest."""
    if record["test_inputs"]["record_path"] != _rel(TEST_CACHE_RECORD, repo_root):
        raise FinalEvaluationError("the freeze record names a different test-input record path")
    if _test_inputs_block(repo_root, ids, record["test_membership"]["sha256"]) != record["test_inputs"]:
        raise FinalEvaluationError("the D-01 test-input record differs from the freeze record")


def gate_outputs_absent(out_root: Path, results_record: Path) -> None:
    out = Path(out_root) / OUTPUT_DIR_NAME
    for p in (out, out.with_name(out.name + runs.INCOMPLETE), Path(results_record)):
        if p.exists():
            raise runs.OutputExistsError(f"Refusing to overwrite: {p} already exists")


# --------------------------------------------------------------------------------------------
# Test inputs (loaded only after every gate)


def load_test_inputs(source: str):
    """The built-in test-input loader: ``(X, y, ids)`` for ``source`` in ("gt", "est"), from the fixed
    D-01 paths only, after the committed records, every file hash and an exact rebuild are verified
    (``test_inputs.load_verified``; no pickle). Any failure raises; nothing unverified is returned."""
    return test_inputs.load_for_final_evaluation(
        source, repo_root=Path(REPO_ROOT), record_path=Path(TEST_CACHE_RECORD), membership_path=Path(MEMBERSHIP_MANIFEST),
        cache_dir=Path(TEST_CACHE_DIR), root=Path(DATA_ROOT), pose_dir=Path(TEST_POSE_DIR))


_SEAL_KEY = os.urandom(32)            # per process; sealing guards against ordinary substitution only


def _owned_readonly(value, name: str) -> np.ndarray:
    """A private, read-only copy of a plain ``numpy.ndarray`` (subclasses such as memmaps rejected)."""
    if not isinstance(value, np.ndarray) or type(value) is not np.ndarray:
        raise FinalEvaluationError(f"{name} must be a plain numpy.ndarray, got {type(value).__name__}")
    owned = np.array(value, copy=True, order="C")
    owned.setflags(write=False)
    # The exposed view is read-only under ordinary direct use: writes, setflags(write=True) on the
    # view, as_strided(writeable=True) and similar raise. A caller who deliberately reaches the private
    # base (view.base) may be able to re-enable writing and modify it; such a change is detected by
    # the stored content-integrity check (VerifiedTestSet.intact), and compute_results() and
    # write_outputs() reject the modified set when they re-check integrity.
    view = owned.view()
    view.setflags(write=False)
    return view


def _content_digest(ids, y, X_gt, X_est, gt_ids, gt_y, est_ids, est_y, expected_ids) -> str:
    h = hashlib.sha256()
    for name, a in (("ids", ids), ("y", y), ("X_gt", X_gt), ("X_est", X_est), ("gt_ids", gt_ids), ("gt_y", gt_y),
                    ("est_ids", est_ids), ("est_y", est_y)):
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode("utf-8"))
        h.update("\n".join(map(str, a.tolist())).encode("utf-8") if a.dtype.kind == "O"
                 else np.ascontiguousarray(a).tobytes())
    h.update(("expected|" + "\n".join(expected_ids)).encode("utf-8"))
    return h.hexdigest()


class VerifiedTestSet:
    """Test inputs that passed ``check_test_pairing`` against the manifest's official identifiers.

    Holds private, read-only copies (mutating the loader's arrays later has no effect). It cannot be
    constructed directly, copied, pickled or modified, and ``dataclasses.replace`` does not apply.
    ``compute_results`` re-checks its seal and recomputes its content hash. This guards against
    accidental mutation or substitution, not deliberate tampering."""

    __slots__ = ("_ids", "_y", "_X_gt", "_X_est", "_gt_ids", "_gt_y", "_est_ids", "_est_y", "_expected_ids",
                 "_digest", "_seal")

    def __init__(self, *args, **kwargs):
        raise FinalEvaluationError("a VerifiedTestSet is created only by verify_test_set")

    @classmethod
    def _create(cls, **fields) -> "VerifiedTestSet":
        obj = object.__new__(cls)
        for k, v in fields.items():
            object.__setattr__(obj, f"_{k}", v)
        digest = _content_digest(**fields)
        object.__setattr__(obj, "_digest", digest)
        object.__setattr__(obj, "_seal", hmac.new(_SEAL_KEY, digest.encode("ascii"), "sha256").hexdigest())
        return obj

    def __setattr__(self, name, value):
        raise FinalEvaluationError("a VerifiedTestSet cannot be modified")

    def __delattr__(self, name):
        raise FinalEvaluationError("a VerifiedTestSet cannot be modified")

    def __reduce_ex__(self, protocol):
        raise FinalEvaluationError("a VerifiedTestSet cannot be copied or pickled")

    ids = property(lambda self: self._ids)
    y = property(lambda self: self._y)
    X_gt = property(lambda self: self._X_gt)
    X_est = property(lambda self: self._X_est)
    gt_ids = property(lambda self: self._gt_ids)
    gt_y = property(lambda self: self._gt_y)
    est_ids = property(lambda self: self._est_ids)
    est_y = property(lambda self: self._est_y)
    expected_ids = property(lambda self: self._expected_ids)

    def intact(self) -> bool:
        """The seal matches the stored digest and the digest matches the current content."""
        fields = {k: getattr(self, f"_{k}") for k in ("ids", "y", "X_gt", "X_est", "gt_ids", "gt_y", "est_ids",
                                                     "est_y", "expected_ids")}
        seal = hmac.new(_SEAL_KEY, self._digest.encode("ascii"), "sha256").hexdigest()
        return hmac.compare_digest(seal, self._seal) and _content_digest(**fields) == self._digest


def verify_test_set(gt, est, *, expected_ids: Tuple[str, ...]) -> VerifiedTestSet:
    """``gt`` and ``est`` are (X, y, ids) plain NumPy arrays. They are copied first; the copies are
    verified (pairing against the manifest's official identifiers, which are mandatory and never taken
    from the inputs; input shape, dtype and finiteness) and stored read-only."""
    if not isinstance(expected_ids, tuple) or not expected_ids or not all(isinstance(i, str) for i in expected_ids):
        raise FinalEvaluationError("the official test identifiers from the manifest are required")
    try:
        (Xg, yg, ig), (Xe, ye, ie) = gt, est
    except (TypeError, ValueError):
        raise FinalEvaluationError("test inputs must be (X, y, ids) for each source") from None
    Xg, yg, ig = (_owned_readonly(a, f"ground-truth {n}") for a, n in ((Xg, "X"), (yg, "y"), (ig, "ids")))
    Xe, ye, ie = (_owned_readonly(a, f"estimated {n}") for a, n in ((Xe, "X"), (ye, "y"), (ie, "ids")))
    ids, y = batch_e.check_test_pairing(ig, yg, ie, ye, expected_ids=expected_ids)
    for X in (Xg, Xe):
        training.check_inputs(X, y)
    return VerifiedTestSet._create(ids=_owned_readonly(ids, "ids"), y=_owned_readonly(y, "y"), X_gt=Xg, X_est=Xe,
                                   gt_ids=ig, gt_y=yg, est_ids=ie, est_y=ye, expected_ids=expected_ids)


def compute_results(verified: VerifiedTestSet, models: dict, *, device: str, bootstrap_block: dict,
                    majority_index: int):
    """Predictions, per-condition summaries (bootstrap), H1 and H2 (bootstrap), per-seed per-class
    results and the majority baseline, only from an intact ``VerifiedTestSet``. Bootstrap calls go only
    through the checked wrappers, with the manifest's identifiers. Returns (results, predictions)."""
    if type(verified) is not VerifiedTestSet or not verified.intact():
        raise FinalEvaluationError("results can only be computed from an intact VerifiedTestSet")
    X = {"gt": verified.X_gt, "est": verified.X_est}
    preds = {cond: {s: training.predict(models[model_set][s], X[source], device) for s in sorted(models[model_set])}
             for cond, model_set, source in CONDITIONS}
    seed, n = bootstrap_block["seed"], bootstrap_block["n_resamples"]
    pair = (verified.gt_ids, verified.gt_y, verified.est_ids, verified.est_y)
    kw = dict(seed=seed, n_resamples=n, expected_ids=verified.expected_ids)
    results = {
        "n_test_videos": int(verified.y.size),
        "bootstrap": dict(bootstrap_block),
        "conditions": {cond: batch_e.checked_condition_summary(*pair, preds[cond], **kw) for cond, _, _ in CONDITIONS},
        "comparisons": {name: {"a": a, "b": b, **batch_e.checked_paired_comparison(*pair, preds[a], preds[b], **kw)}
                        for name, a, b in COMPARISONS},
        "per_seed": {cond: {str(s): metrics.summary(verified.y, p) for s, p in sorted(preds[cond].items())}
                     for cond in preds},
        "majority_baseline": {"class_index": majority_index,
                              **metrics.summary(verified.y, np.full(verified.y.size, majority_index, dtype=np.int64))},
    }
    if not verified.intact():                                           # unchanged during the computation
        raise FinalEvaluationError("the verified test set changed during the computation")
    return results, preds


def write_outputs(results: dict, preds: dict, verified: VerifiedTestSet, *, out_root: Path, results_record: Path,
                  freeze_record_sha256: str, evaluation_commit: str, provenance: dict) -> str:
    """External run folder (results, per-video predictions, provenance) and the compact record.
    Called by ``evaluate`` with the fixed project paths."""
    if type(verified) is not VerifiedTestSet or not verified.intact():
        raise FinalEvaluationError("outputs can only be written for an intact VerifiedTestSet")
    w = runs.RunWriter(Path(out_root) / OUTPUT_DIR_NAME)
    w.write_json("results.json", {"stage": "Batch E", "results": results, "freeze_record_sha256": freeze_record_sha256,
                                  "evaluation_commit": evaluation_commit, "provenance": provenance})
    w.write_npz("predictions.npz", ids=verified.ids, y_true=verified.y,
                **{f"{c}_seed{s}": p for c, ps in preds.items() for s, p in ps.items()})
    manifest_sha = w.finalise()
    compact = {k: results[k] for k in ("n_test_videos", "bootstrap", "conditions", "comparisons", "majority_baseline")}
    return runs.write_record(results_record, {
        "record": "Release 1.0 final evaluation (Batch E)", "protocol": experiment.PROTOCOL_VERSION,
        "freeze_record_sha256": freeze_record_sha256, "evaluation_commit": evaluation_commit,
        "run_manifest_sha256": manifest_sha, "results": compact})


# --------------------------------------------------------------------------------------------
# The only evaluation route


def evaluate(*, allow_test) -> str:
    """The final evaluation, from the fixed project paths and the built-in loader only. Runs every gate
    in order, then (only then) loads the test inputs, verifies them against the manifest, computes the
    results and writes them. Any failure stops before the next step."""
    gate_authorisation(allow_test)                                                        # 1
    repo_root, records_dir, out_root = Path(REPO_ROOT), Path(RECORDS_DIR), Path(OUT_ROOT)
    freeze_record, results_record = Path(FREEZE_RECORD), Path(RESULTS_RECORD)
    gate_clean_repository(repo_root)                                                      # 2
    record = gate_freeze_record(freeze_record, repo_root)                                 # 3
    head = gate_code_matches_record(record, repo_root, freeze_record)                     # 4
    gate_training_anchors(record, repo_root)                                              # 5
    bootstrap_block = gate_batch_e_identity(record, repo_root)                            # 6
    device, models, majority = gate_stage_b(record, repo_root, records_dir, out_root)     # 7
    expected_ids = gate_membership(record, repo_root)                                     # 8, 9
    gate_test_inputs(record, repo_root, expected_ids)                                     # 8b
    gate_outputs_absent(out_root, results_record)
    gt, est = load_test_inputs("gt"), load_test_inputs("est")                             # 10
    verified = verify_test_set(gt, est, expected_ids=expected_ids)                        # 11
    results, preds = compute_results(verified, models, device=device, bootstrap_block=bootstrap_block,
                                     majority_index=majority)                             # 12
    return write_outputs(results, preds, verified, out_root=out_root, results_record=results_record,  # 13
                         freeze_record_sha256=_committed_sha256(repo_root, freeze_record),
                         evaluation_commit=head,
                         provenance=experiment.provenance(device, experiment.device_record_path(records_dir), repo_root))
