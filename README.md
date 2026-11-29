# Penn Action: Pose Estimation Robustness in Human Action Recognition

A controlled empirical study of how pose-estimation error affects downstream skeleton-based human action recognition, using the Penn Action dataset and RTMPose-M. It proposes no new architecture.

**Status: Release 1.0.2** (documentation update; code, data processing and results are unchanged from Release 1.0). The protocol (v0.16) was pre-specified and committed before the test evaluation, then followed through model selection, final training, a single frozen held-out evaluation and exploratory post-hoc analyses. Full write-up: [`docs/RESULTS.md`](docs/RESULTS.md). Protocol status and departures: [`docs/PROTOCOL_STATUS.md`](docs/PROTOCOL_STATUS.md).

## Research question

How does pose-estimation error affect the performance of downstream human action recognition models?

## Design (Release 1.0)

| Condition | Training poses | Test poses |
|---|---|---|
| C1 | ground truth | ground truth |
| C2 | ground truth | estimated (RTMPose-M) |
| C3 | estimated | estimated |

C4 and C5 (controlled corruption) are deferred to a later release.

- **Data:** Penn Action, 15 actions and 2,326 videos, using the official 1,258/1,068 train/test split. A class-stratified 15% validation subset of the training partition is used for model selection.
- **Poses:** 12 primary joints. Ground truth uses left/right correction and placeholder repair. Estimates come from RTMPose-M (MMPose 1.3.2, fixed configuration and checkpoint) with one ground-truth box per frame. Both are normalised per video and resampled to 64 frames.
- **Recogniser:** a small temporal CNN. Hyperparameters and epoch count were selected once on C1 validation data and frozen for every condition. The final models use seeds 0, 1 and 2.
- **Evaluation:** macro-F1 (primary) and accuracy, with a paired, class-stratified video-level bootstrap (B = 10,000, seed 20261128). Intervals are 95%, plus Bonferroni-adjusted 97.5% for the two planned comparisons.
- **Integrity:** the test partition stayed untouched until the code, the statistical conventions, the test inputs and the final models were committed and bound in a freeze record. The final evaluation ran once.

The protocol, with every decision and its rationale, is [`docs/RESEARCH_PROTOCOL.md`](docs/RESEARCH_PROTOCOL.md).

## Main findings

The confirmatory results come from the held-out test set (1,068 videos), with macro-F1 averaged over 3 seeds:

| | C1 | C2 | C3 |
|---|---|---|---|
| Macro-F1 (95% CI) | 0.9254 [0.9105, 0.9399] | 0.9449 [0.9330, 0.9560] | 0.9714 [0.9623, 0.9797] |
| Accuracy | 0.9307 | 0.9473 | 0.9719 |

The intervals cover the sampling of test videos with the three trained models held fixed. They do not include variation between training seeds, which three seeds cannot estimate reliably.

- **H2 (C3 vs C2): supported.** Training on estimated poses improved recognition on estimated test poses: macro-F1 difference **+0.0264**, 95% CI [0.0170, 0.0364]. It was positive for every seed, and each seed's own interval excludes zero.
- **H1 (C1 vs C2): not supported; the difference was reversed.** Ground-truth-trained models scored *lower* on ground-truth than on estimated test poses: **−0.0196**, 95% CI [−0.0343, −0.0051]. All three seeds were negative, but seed 1's own interval includes zero.
- **Exploratory (post hoc):** the reversal is concentrated in 95 test videos (8.9%) where many invisible-joint annotations lie far from the estimated poses. There, C1 accuracy is 0.611 against C2's 0.912. In the other test videos C1 is level with or ahead of C2, as it also was on the validation subset. Distant invisible-joint annotations are more than twice as common in the test split as in the training data, and the rule that keeps them was fixed before any model was trained. This suggests an annotation artefact rather than more accurate estimates, but it is not established. Correctness at invisible joints cannot be measured, and because these videos were selected by disagreement between ground truth and estimates, only the direction of the difference there is informative ([`docs/RESULTS.md`](docs/RESULTS.md), Section 4).
- **Pose error (descriptive):** RTMPose-M on the test set gives PCK@0.05 = 0.896 and PCK@0.10 = 0.975 (thresholds as fractions of the per-video box diagonal), with 3 invalid estimates among 700,772 eligible joint instances. Hips have the largest error, possibly partly due to differences in landmark definition.
- **H6 (exploratory):** error is not uniform across joints (descriptively supported). An association between particular joint errors and class-level recognition changes is inconclusive.

All limitations (single dataset and estimator, oracle boxes, three seeds, annotation uncertainty, post-hoc analyses, small validation subset) are discussed in [`docs/RESULTS.md`](docs/RESULTS.md).

## Relation to prior work

Earlier studies found recognition from annotated joints ahead of recognition from estimated joints (Jhuang et al., 2013), including on Penn Action (Liu et al., 2024). Training on estimated poses, as in H2, is standard practice (Yan et al., 2018; Duan et al., 2022). The H1 reversal here, obtained with a strong top-down estimator and oracle boxes, differs from the earlier Penn Action result; [`docs/RESULTS.md`](docs/RESULTS.md), Section 8 discusses why and what this study does not show.

## What is and is not in this repository

**Published here (aggregate and code only):**
- source code, tests, configuration, and the protocol;
- committed records holding hashes, settings and aggregate metrics (`configs/`);
- the official test-membership list of public Penn Action video numbers (`configs/inputs/release1-test-membership.json`);
- aggregate tables and figures (`results/`).

**Not distributed (kept locally, outside Git):**
- the Penn Action dataset (videos, frames, annotations);
- RTMPose outputs and the derived pose inputs;
- model weights and the RTMPose checkpoint;
- per-video predictions and per-video analysis tables.

None of these can be obtained from this repository.

See [`docs/PUBLICATION.md`](docs/PUBLICATION.md) for dataset terms, third-party licences and the figures policy.

**Licence:** this repository's original code and documentation are released under the [MIT License](LICENSE). The licence does not cover the Penn Action dataset, the RTMPose checkpoint, MMPose or other third-party code, or any data derived from them.

## Reproducing the study

You need the Penn Action dataset (download from the [official page](https://dreamdragon.github.io/PennAction/)) placed under `C:\datasets\penn-action\` (or in another folder named by the `PENN_ACTION_ROOT` environment variable), and the RTMPose checkpoint identified by URL and SHA-256 in [`configs/pose/rtmpose_m.yaml`](configs/pose/rtmpose_m.yaml). Every step checks its inputs against committed hashes and refuses to overwrite outputs.

| Stage | Documentation | Main commands |
|---|---|---|
| Frames, frame checks, training-set RTMPose inference | [`docs/INFERENCE.md`](docs/INFERENCE.md) | `scripts/extract_frames.py`, `scripts/verify_frames.py`, `scripts/run_rtmpose.py` |
| Recogniser inputs (training) | [`docs/RECOGNITION.md`](docs/RECOGNITION.md) | `scripts/build_inputs.py` (and `--verify`) |
| Device qualification, Stage A, selection, Stage B | [`docs/RECOGNITION.md`](docs/RECOGNITION.md) | `scripts/run_release1.py <step> --confirm` |
| Test inputs (D-01) | [`docs/RECOGNITION.md`](docs/RECOGNITION.md) | `scripts/d01_test_inputs.py`, `scripts/run_rtmpose_test.py` (`--allow-test`) |
| Freeze record and final evaluation | [`docs/RECOGNITION.md`](docs/RECOGNITION.md) | `scripts/evaluate_test.py freeze-record`, `evaluate --allow-test` |
| Post-hoc analyses | [`docs/RESULTS.md`](docs/RESULTS.md) | `analysis/release1_posthoc.py`, `analysis/release1_posthoc_invisible.py` (`--allow-test`) |

Tests: `.venv\Scripts\python.exe -B -m unittest discover -s tests`. Tests that need the local dataset are skipped if it is absent.

**Environment:**
- **Main:** Python 3.11.9, PyTorch 2.15.0+cu134, CUDA 13.4 (`requirements.txt`, `environment-info.txt`).
- **RTMPose:** a separate pinned environment (MMPose 1.3.2, torch 2.1.2), described in [`environments/rtmpose/`](environments/rtmpose/README.md).
- **Hardware:** all training and evaluation ran deterministically on one qualified device, an NVIDIA GeForce RTX 3060 Ti, under Windows 11.

## Repository structure

- `src/penn_pose/`: preprocessing, recogniser, training, metrics, bootstrap, provenance gates, final evaluation.
- `scripts/`: command-line entry points.
- `analysis/`: post-hoc, exploratory analyses (run after the final evaluation).
- `configs/`: experiment configuration, split lists, estimator settings and committed records.
- `results/`: aggregate tables and figures.
- `docs/`: protocol, implementation notes, results and publication notes.
- `tests/`: unit and integrity tests.

## Use of AI tools

I used AI tools during this project. Claude (Anthropic) assisted with implementation, debugging and documentation, and Claude and ChatGPT (OpenAI) helped me examine methodological choices and review the research. I directed the project, made the final research decisions, ran all experiments on my own PC and reviewed the outputs, supported by automated tests and checks developed with AI assistance. I take responsibility for the methodology, results and conclusions. References in the project history to an "independent methodological review" (protocol v0.2) and an "independent audit" (`docs/RECOGNITION.md`) mean my own review with AI-assisted feedback; there was no external human expert review.

## Citation and acknowledgements

Penn Action dataset: Weiyu Zhang, Menglong Zhu and Konstantinos Derpanis, "From Actemes to Action: A Strongly-supervised Representation for Detailed Action Understanding", ICCV 2013. Pose estimation uses RTMPose from OpenMMLab's MMPose (Apache License 2.0).
