"""Release 1.0 final evaluation (Batch E; protocol v0.15, Section 9.5.9). The only evaluation route.

Commands (main environment, repository root), each needing separate approval:

    freeze-record          Write configs/recognition/release1-final-freeze.json from the committed,
                           clean evaluation code (commit E). Reads committed records, the Stage B
                           models and the D-01 test-membership manifest; never test inputs. Commit
                           the record alone afterwards (commit F).
    evaluate --allow-test  At HEAD = F: run every gate (src/penn_pose/final_eval.py), then load the
                           test inputs, check them against the manifest's official identifiers, and
                           compute the results. Without --allow-test it stops immediately.

Status: preparation only. **Evaluation is not currently authorised.** Test-input contents and labels
are not yet bound to committed provenance. The built-in loader refuses until the required D-01
provenance (a committed test input-cache record) and a hash-verifying loader are implemented; the D-01
test-membership manifest does not exist either, so ``freeze-record`` stops at the manifest gate and
``evaluate`` cannot load test inputs.

Scope: the evaluator implements the planned H1 and H2 comparisons, per-condition summaries, per-seed
per-class results and the majority baseline. Not implemented and outstanding, pending a separate
methodological decision: the pose-estimation error analysis of protocol Section 5.4, the per-joint
pose-error analysis, and H6.

Usage:
    .venv\\Scripts\\python.exe -B scripts\\evaluate_test.py freeze-record
    .venv\\Scripts\\python.exe -B scripts\\evaluate_test.py evaluate --allow-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from penn_pose import determinism  # noqa: E402,F401  (sets CUBLAS_WORKSPACE_CONFIG before torch)
from penn_pose import final_eval  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze-record", help="write the Batch E freeze record (no test data)")
    ev = sub.add_parser("evaluate", help="the final test evaluation (needs --allow-test)")
    ev.add_argument("--allow-test", action="store_true", help="explicit, separately approved authorisation")
    args = ap.parse_args(argv)

    if args.command == "freeze-record":
        sha = final_eval.create_freeze_record()
        print(f"Wrote {final_eval.FREEZE_RECORD.relative_to(REPO_ROOT)} (sha256 {sha}). Commit it alone "
              "before any evaluation.")
        return 0
    if not args.allow_test:
        ap.error("'evaluate' reads the test partition; it needs --allow-test once separately approved")
    sha = final_eval.evaluate(allow_test=bool(args.allow_test))
    print(f"Wrote {final_eval.RESULTS_RECORD.relative_to(REPO_ROOT)} (sha256 {sha}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
