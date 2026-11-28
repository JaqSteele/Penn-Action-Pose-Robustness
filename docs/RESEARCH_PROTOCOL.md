# Research Protocol (Draft)

**Project:** Penn Action: Pose Estimation Robustness in Human Action Recognition
**Document status:** Draft v0.16 for review. Not final.
**Date of this revision:** 2026-11-28 (v0.1 drafted 2026-11-18)
**Project status at time of writing (v0.16):** The Penn Action dataset is stored locally, outside the repository. RTMPose-M inference has been run on the official training partition (1,258 videos; `docs/INFERENCE.md`) and, under D-01, on the official test partition (1,068 videos). The Release 1.0 recogniser work on the training partition is complete and committed: device qualification (`D-36`), Stage A C1 model selection (selected learning rate 0.001, weight decay 0.0001, dropout 0.1, *E* = 130), the descriptive Stage A C2 and C3 validation evaluations, and Stage B training of the final C1 (shared with C2) and C3 models on all 1,258 training videos (records in `configs/recognition/`). **D-01 is complete** (Section 14.1): the official test membership, the test frames and frame checks, the RTMPose-M test outputs and the ground-truth and estimated test recogniser inputs have been produced with the frozen pipeline and bound to committed records. The test inputs and labels were used only to construct and verify these inputs; no model has been evaluated on test data, and no test prediction, metric or comparison has been computed. **The final evaluation (Batch E) has not been run and is not yet authorised.** This document contains **no test-set results**; Stage A validation results are descriptive or used only for model selection as specified (Section 4.4) and are recorded outside this document.

### Revision history

| Version | Date | Summary |
|---|---|---|
| v0.1 | 2026-11-18 | First draft. |
| v0.2 | 2026-11-20 | Targeted revision following independent methodological review. Changes: a primary model-selection strategy (C1 validation, hyperparameters frozen across conditions); a 12-joint primary representation with the head excluded; corruption residuals restricted to the fitting subset; confidence scores excluded from recogniser inputs; visibility handling clarified; repeated C4 corruption draws favoured; paired bootstrap procedure specified; H6 framed as exploratory; PCK definition clarified. The research question, scope and conditions C1–C5 are unchanged. |
| v0.3 | 2026-11-20 | Resolved D-33. After selection on C1 validation and freezing of all settings, final models are reinitialised and trained from scratch on the full official training partition (1,258 videos), with the frozen epoch count and no validation-based early stopping. The corruption model remains derived from the fitting subset only. Sections 4.1, 4.4, 4.5, 7.1–7.4, 8.1, 9.2, 9.3, 11.2, 12 and 14 updated accordingly. No other methodological decisions changed. **v0.3 amendments after internal review (same date):** §4.3 design-stage pose-error analysis restricted to the fitting subset (previously "training partition"); §4.4 Stage B adds that data-fitted preprocessing is refitted on the full official training partition and never on the test partition, with methods still open under D-12 (later Stage B items renumbered); §11.2 Stage A log label corrected to "fitting + validation subsets"; §12 limitation widened from the epoch count to all frozen hyperparameters. No decisions resolved or changed. |
| v0.4 | 2026-11-26 | Resolved D-09 (left/right convention). Inspection of Penn Action training annotations and frames showed that columns labelled LEFT hold the subject's anatomical RIGHT, and vice versa. The Penn Action → COCO mapping therefore swaps every left/right pair (Sections 6.2, 6.4, 14). The original annotation files are unchanged; the swap belongs in project mapping code. Project-status line updated (dataset now stored locally). No other methodological decisions changed; D-11 remains open. |
| v0.5 | 2026-11-26 | Resolved D-11 (joint column order). The 13-column order (1 head; 2–3 shoulders; 4–5 elbows; 6–7 wrists; 8–9 hips; 10–11 knees; 12–13 ankles, 1-based) is recorded as an evidence-supported inference. It is not an explicitly documented fact: no inspected source states that list position *k* corresponds to array column *k*. New Section 6.5; Sections 6.2 and 14 updated. D-09 (left/right) is unchanged and kept separate. No other methodological decisions changed. |
| v0.6 | 2026-11-26 | D-07 split into D-07a (resolved) and D-07b (open). D-07a records the visibility semantics: 0/1 values, meaning not documented; inferred to cover occluded and out-of-frame joints; invisible coordinates unreliable. It also sets the rules for error measurement (visible ground truth only), corruption fitting (visible residuals from the fitting subset only), recogniser inputs (no visibility flags; ground-truth visibility never applied to estimated poses) and test-set use (joint eligibility for evaluation only). D-07b keeps open how invisible ground-truth coordinates enter recogniser inputs (Option A or C), to be decided with D-12 and D-20. New open item D-34: how RTMPose invalid keypoints (score ≤ 0) are handled in recogniser inputs; linked to D-07b but separate from its Option A/C choice, and undecided. D-18 remains open. Sections 5.4, 5.5, 8.2, 9.3, 12 and 14 updated. No other methodological decisions changed. |
| v0.7 | 2026-11-26 | Resolved D-12 (pose-coordinate normalisation). Primary recogniser input: per-video bounding-box normalisation, `(joint − c_v) / s_v`, where `c_v` is the median centre and `s_v` the median diagonal of that video's valid ground-truth boxes, with the same scale for x and y. The transform depends only on boxes, so it is identical for a given video in C1–C5. Within-video movement is preserved: no per-frame recentring or rescaling, rotation alignment or mirroring. Bounding boxes are recorded as supplied oracle information. Pre-registered secondary sensitivity analysis S1 (per-frame hip-midpoint centring with a per-video body scale), run only after the primary analysis. Proposed processing order recorded, dependent on open decisions. D-05, D-06, D-07b, D-19, D-20 and D-34 remain open; the proposal to express corruption residuals in per-video box-diagonal units is conditional on D-06. New Section 9.4; Sections 4.4, 5.5.3, 7.2, 8.2, 9.3, 10.6, 12 and 14 updated. No other methodological decisions changed. |
| v0.8 | 2026-11-26 | Resolved D-05 (ground-truth bounding boxes: validity, fallback and cropping). A box is valid if its row exists, its four values are finite and x2 > x1 and y2 > y1. Rows are aligned to frames from the first frame. D-12 medians use valid boxes only. Frames with an invalid box use the nearest valid box in the same video (ties: earlier frame); videos with no valid box use the full image. All frames and videos are retained. Invalid boxes are replaced before inference. Crop settings are those verified in the project's installed MMPose 1.3.2 inference pipeline (padding 1.25, then enlargement to the 3:4 input aspect ratio). Box provenance recorded as an evidence-supported inference, not a documented fact: the boxes appear to be the extent of the visible ground-truth joints, enlarged 1.2× and clipped to the image. Exact clipping boundaries uncertain. D-07a gains an explicit, documented D-05 exception to rule 4; its prohibition on direct use of ground-truth visibility flags or joint coordinates for estimated poses is unchanged. D-12 wording updated to acknowledge that its boxes carry inferred ground-truth pose information. New Sections 5.2.1–5.2.3; Sections 5.2, 5.5.2, 9.4.1, 9.4.2, 12 and 14 updated. No other methodological decisions changed. |
| v0.9 | 2026-11-26 | Combined update. **D-05 amended:** a valid box also needs a diagonal of at least 0.05 × the actual image diagonal; only training video 1516 (placeholder box) is affected and now uses the existing full-image fallback. **D-02 resolved:** class-stratified 15% split (1,070 fitting / 188 validation) with a fully specified, seeded procedure and recorded list hashes. **D-07a evidence corrected** (rules unchanged in substance): placeholders are top-left corner points (x < 1 and y < 1, including (0,0)); other invisible coordinates are generally anatomically plausible but often frozen; the earlier edge-clamping and distorted-limb-length conclusions mainly reflected corner placeholders. **D-07b resolved:** Option A with coordinate-only placeholder handling. **D-06 split:** D-06a resolved (signed 2D residuals in units of `s_v`); D-06b (PCK threshold α) open. **D-18 resolved:** corruption is not conditioned on target visibility; the residual bank stores only measured residuals with an availability mask; gap handling and sequence sampling moved to D-15 (open). **D-34 narrowed** but still open: native rule and principles recorded; final handling awaits Penn Action inference. D-01, D-03, D-04, D-06b, D-15 and D-34 remain open. New Sections 4.1.1, 5.5.4, 8.2.1 and 8.2.2; Sections 4.1, 5.2.2, 5.4, 5.5, 8.2, 8.4, 9.3, 9.4.3, 9.4.4, 12 and 14 updated. No other methodological decisions changed. |
| v0.10 | 2026-11-26 | **D-06b resolved:** primary PCK threshold α = 0.05 × `s_v`, supplementary α = 0.10 × `s_v`, PCK curve over α = 0–0.20 in steps of 0.01, and its normalised area under the curve (trapezoidal rule); study-defined choices justified by a training-partition scale analysis, not universal conventions. **D-15 split:** D-15a resolved (non-parametric resampling of measured, contiguous whole-pose residual sequences; G0 gap handling; no wrap-around; no source–target overlap; deterministic sampling and concatenation rules; logging); D-15b (numerical seeding scheme) open, to be decided with D-14. **D-34 split:** D-34a resolved (validity checks, preservation of raw output, exclusion from residuals, metric rules, same-joint temporal imputation); D-34b open (imputation steps 2–4, provisional pending measurement E1). The comparable-time-step assumption and the G0 under-corruption limitation are recorded. No experiment has been run. New Sections 5.4.1 and 8.2.3; Sections 5.4, 5.5, 5.5.4, 7.4, 8.2, 8.2.1, 8.2.2, 8.4, 9.3, 9.4.3, 9.4.4, 12 and 14 updated. No other methodological decisions changed. |
| v0.11 | 2026-11-26 | **Release 1.0 scope amendment, made before any pose inference, model training or result** (`D-35`). Release 1.0 runs C1, C2 and C3 with one temporal CNN as the primary learned model plus a majority-class baseline, three seeds, paired video-level bootstrap intervals, pose-error analysis and per-class analysis. C4, C5, the residual bank, artificial corruption, logistic regression, random forest and the S1 sensitivity analysis are **deferred, not removed**: their methodology is retained for a later release. The research question, the C1–C5 definitions and all previously resolved decisions are unchanged. **Resolved:** D-03 (RTMPose-M rationale), D-04 (inference implementation and runtime settings), D-20 (resampling to 64 frames), D-21 (temporal CNN architecture), D-22 (tuning grid and epoch selection on C1 validation), D-24 (class-weighted loss), D-25 (three seeds), D-26 (10,000 bootstrap resamples), D-27 (percentile intervals; pre-specified seed-averaged procedure, with seed variation reported separately) and D-28 (two planned comparisons, H1 and H2). **Deferred:** D-08 (exploratory part), D-14, D-15b, D-16, D-17 and D-19 (new Section 14.3). **Still open:** D-01, D-29, D-30, D-31, D-32 and D-34b. New label [DEFERRED]; new Sections 1.4, 9.5 and 10.7; Sections 2.2, 4.4, 5.1, 7, 8, 9.1, 9.3, 10.2–10.6, 11.1, 12 and 14 updated. |
| v0.12 | 2026-11-26 | Clarification only: the canonical order of the 12-joint primary representation is COCO keypoints 5–16 (Section 6.2); the Penn Action table remains the source mapping. Section 9.5.1 cross-reference updated. No methodological decision changed. |
| v0.13 | 2026-11-26 | **D-34b resolved**, using measurement E1 on the **fitting subset only** (training-partition RTMPose inference at commit `5de1fa8`). Of 885,516 primary keypoint observations in the fitting subset, 20 were invalid under D-34a, in 7 videos. Every one lies in a track with valid estimates elsewhere in the same video, so all 20 were handled by D-34a step 1, and no video required steps 2–4. Steps 2–4 are **retained unchanged as pre-specified safety fallbacks**, and the complete four-step rule is frozen before any test-partition inference. Test-partition E1 results will be descriptive only and cannot change preprocessing (Section 4.3). Sections 5.5, 5.5.4, 9.3, 9.4.3, 9.4.4 and 14 updated. No other methodological decision changed. |
| v0.14 | 2026-11-27 | **Clarification only: Release 1.0 implementation conventions recorded before any recogniser training** (Batch D2 preparation; no model trained, no Stage A or Stage B run, no validation or test result seen). New Section 9.5.8 records ten items, D-36 to D-45: training device and determinism, with a deterministic device qualification run before Stage A and a pre-specified GPU-to-CPU fallback (D-36); the macro-F1 convention (D-37); use of the last partial batch (D-38); initialisation, optimiser and normalisation defaults (D-39); the weighted-loss reduction (D-40); deterministic reruns with state-hash verification for the Stage A C2 evaluation, and committing the selection record before any C2 or C3 descriptive evaluation (D-41); the storage of experiment outputs (D-42); C3 Stage A evaluation at the selected epoch only (D-43); tie handling and random-number streams (D-44); and the bootstrap seed value, which is implemented as a parameter and remains **open** until it is fixed and committed before any test-partition output is opened (D-45). These items fill details that v0.13 left unspecified. They **do not change** the research question, the C1–C5 definitions, the Release 1.0 scope or any decision resolved in v0.13 or earlier. Section 11.3 (Determinism) and part of Section 11.2 (storage locations), both previously **[PROPOSED]**, are superseded for Release 1.0 by D-36 and D-42. Sections 9.5.5, 9.5.7, 9.5.8 (new), 10.1, 10.7, 11.2, 11.3 and 14 updated. |
| v0.15 | 2026-11-28 | **Clarification only: statistical conventions for the final evaluation, locked after Stage A and Stage B and before any test-partition output existed** (no test frames, test pose estimates, test inputs, test predictions or test metrics had been produced or inspected; Stage A and Stage B were complete and committed at `0f69d21`). **D-45 resolved:** the bootstrap seed is **20261128** (the decision date, following the date convention of the D-02 split seed), used for every Release 1.0 bootstrap. New **D-46:** seed variation is summarised by the sample standard deviation (n − 1) of the per-seed paired differences. New **D-47:** percentile intervals use linear interpolation between order statistics (Hyndman–Fan type 7; `numpy.percentile(method="linear")`). D-46 and D-47 record conventions the implementation already used; D-45 fixes a value the protocol already required to be fixed. New Section 9.5.9 records the final-evaluation provenance rule: the Stage A and Stage B records and the training implementation are frozen, and only evaluation, bootstrap, configuration, protocol and test-input changes are allowed. They **do not change** the research question, the C1–C5 definitions, the hypotheses, the metrics, the comparisons, B, the interval levels, the bootstrap design or any earlier decision. Stage A and Stage B ran under v0.14 and their records are not rewritten. Sections 9.5.8, 9.5.9 (new), 10.7 and 14 updated. |
| v0.16 | 2026-11-28 | **Record only: D-01 completed** (no methodological decision changed). The official test membership was derived from the label files' partition flags after all 2,326 label files were verified against their manifest: 1,068 sorted, unique identifiers, disjoint from the 1,258 training identifiers, which equal the D-02 split lists (`configs/inputs/release1-test-membership.json`). The 76,298 test frames were extracted from the hash-verified archive and passed the D-01 frame-level checks (1,068 of 1,068 videos; 57 videos with the known 481/482 width corrected to 480). RTMPose-M test inference used the fixed configuration and checkpoint of D-03/D-04 unchanged (1,068 videos, every frame; no failures or retries). The ground-truth and estimated test inputs were built with the frozen training preprocessing and the training class map, and verified by an exact rebuild (`configs/inputs/release1-test-cache.json`). Section 9.5.9 gains the test-input binding of the freeze record (schema 2). Test labels were used only for input construction and integrity checks. **The final evaluation (Batch E) has not been run and is not yet authorised.** Pose-estimation error analysis (Section 5.4), per-joint pose-error analysis and H6 remain outstanding and undecided. Sections 9.5.9 and 14 and the project status updated. |

---

## How to read this document

Every methodological statement is tagged with one of four labels:

| Label | Meaning |
|---|---|
| **[ESTABLISHED]** | Agreed and fixed for this study. Changing it requires an explicit, recorded protocol amendment. |
| **[PROPOSED]** | The current intended approach. It may still be revised before experiments begin. |
| **[OPEN]** | Not yet decided. Each open item is listed with an identifier (e.g. `D-01`) in Section 14. |
| **[DEFERRED]** | Retained, but outside the scope of Release 1.0 (Section 1.4). Deferred decisions are listed in Section 14.3. |

Facts about the Penn Action dataset are taken from its official documentation and original paper. Where a detail must be verified against the downloaded files, this is stated explicitly.

The **primary experiment** is the pre-specified controlled comparison of C1–C5 described in this protocol. Any analysis outside it is labelled **secondary** or **exploratory**. **Release 1.0** runs the C1–C3 part of the primary experiment (Section 1.4); C4 and C5 are deferred to a later release.

---

## 1. Project purpose and research question

### 1.1 Purpose

Skeleton-based human action recognition is commonly developed and evaluated on manually annotated (ground-truth) pose keypoints. In deployment, however, keypoints are produced by a pose estimator and therefore contain errors. This project quantifies how such errors affect downstream action recognition.

### 1.2 Research question **[ESTABLISHED]**

> How does pose-estimation error affect the performance of downstream human action recognition models?

### 1.3 Scope **[ESTABLISHED]**

This is a **controlled empirical study**. It does not propose a new pose-estimation or action-recognition architecture. Every model used is a standard, well-understood method, so that differences in performance can be attributed to the pose input rather than to architectural novelty.

### 1.4 Release 1.0 scope (`D-35`, resolved in v0.11) **[ESTABLISHED]**

This scope was fixed **before any pose inference, model training or result**. It is therefore a pre-specified reduction, not one informed by outcomes.

**Included in Release 1.0:**
- conditions **C1, C2 and C3** (Section 7);
- one learned recognition model, a **small temporal CNN** (Section 9.5), and a **majority-class baseline**;
- **three training seeds** (`D-25`);
- **paired, class-stratified video-level bootstrap intervals**, with training-seed variation reported separately (Section 10.7);
- pose-estimation error analysis (Section 5.4), per-class performance and confusion matrices, and the exploratory joint-error analysis (H6);
- all data-integrity, split and test-isolation safeguards (Sections 4.1–4.3);
- a reproducible repository and a concise technical report.

**Deferred to a later release** **[DEFERRED]**: conditions **C4 and C5**; the residual bank and artificial corruption (Section 8); logistic regression and random forest (Section 9.1); hypotheses **H3, H4 and H5**; the normalisation sensitivity analysis S1 (Section 9.4.4); the exploratory head analysis (Section 6.3); and condition-specific tuning (Section 4.4). Their methodology, including the decisions already resolved for them (`D-06a`, `D-15a`, `D-18`), is **retained unchanged** so that they can be added without redesign. Deferred decisions are listed in Section 14.3.

**Unchanged by this amendment:** the research question (Section 1.2), the definitions of C1–C5 (Section 7), the official split and the D-02 fitting/validation split, the test-isolation rules, and every previously resolved decision.

**Rationale.** C1 versus C2 measures the effect of real pose-estimation error at test time, and C3 versus C2 measures whether matching the training poses to that error changes it. Together they answer the central research question for one recogniser. C4 and C5 deepen the answer (a controlled severity curve and augmentation) but require substantial additional implementation, so they follow once Release 1.0 is complete.

---

## 2. Research objectives and hypotheses

### 2.1 Objectives **[ESTABLISHED]**

1. Measure the recognition performance obtained from ground-truth poses, as a reference.
2. Measure how performance changes when ground-truth-trained recognisers are tested on estimated poses.
3. Measure whether training on estimated poses changes this effect.
4. Measure the effect of controlled, synthetic pose corruption that is derived from realistic estimation errors.
5. Assess whether corruption-based training augmentation improves robustness to real estimation error.
6. Characterise pose-estimation error by joint, and recognition performance by action class.

### 2.2 Hypotheses **[PROPOSED]**

The following are **proposed hypotheses to be tested**. They are not established findings, and no result is assumed.

| ID | Proposed hypothesis | Primary comparison |
|---|---|---|
| H1 | Recognisers trained and tested on ground-truth poses achieve higher macro-F1 than ground-truth-trained recognisers tested on estimated poses. | C1 vs C2 |
| H2 | Training on estimated poses reduces the train–test mismatch, so that performance on estimated test poses is higher than when training on ground truth. | C3 vs C2 |
| H3 | Corrupting ground-truth test poses with training-derived error patterns degrades performance, and degradation increases with corruption severity. | C1 vs C4 (across severities) |
| H4 | Augmenting ground-truth training poses with synthetic corruption improves performance on estimated test poses relative to un-augmented ground-truth training. | C5 vs C2 |
| H5 | The magnitude of degradation differs between recogniser families (e.g. temporal CNN vs. frame-aggregated classical models). | Model × condition interaction |
| H6 *(exploratory)* | Pose-estimation error is not uniform across joints, and per-class performance changes are associated with errors in particular joints. | Per-joint error and per-class analysis |

The direction stated in each hypothesis is an expectation for testing. A null or reversed result is an equally valid outcome and will be reported as such.

**Release 1.0 (Section 1.4).** Release 1.0 tests **H1 and H2** as its planned comparisons, using the temporal CNN, and reports **H6** as exploratory. **H3, H4 and H5 are deferred** [DEFERRED]: H3 and H4 need C4 and C5, and H5 needs more than one recogniser family. Objectives 4 and 5 (Section 2.1) are deferred for the same reason.

**About H6.** H6 is **exploratory**. Any association found between errors in particular joints and per-class performance is correlational. It will **not** be described as evidence that errors in those joints *caused* the performance changes. Joint errors, action classes, viewpoints and occlusion are not independently manipulated in this design, so they may be confounded with one another.

---

## 3. Dataset and official split

### 3.1 Dataset **[ESTABLISHED]**

- **Name:** Penn Action dataset (Zhang, Zhu & Derpanis, 2013).
- **Official page:** https://dreamdragon.github.io/PennAction
- **Size:** 2,326 video sequences.
- **Action classes (15):** baseball pitch, baseball swing, bench press, bowling, clean and jerk, golf swing, jumping jacks, jump rope, pull-up, push-up, sit-up, squat, strumming guitar, tennis forehand, tennis serve.
- **Pose annotation:** 13 body joints per frame. The joints are the head and the left and right shoulders, elbows, wrists, hips, knees and ankles. *(The study's primary representation uses 12 of these joints; see Section 6.)*
- **Other per-video annotations (to be verified on download):** a per-joint visibility flag, a per-frame person bounding box, the action label, a camera-viewpoint label, and an official train/test flag.

### 3.2 Official split **[ESTABLISHED]**

- The dataset's official training/testing flag is preserved exactly.
- **Training partition:** 1,258 videos. **Test partition:** 1,068 videos.
- On download, the counts per partition and per class will be verified against these figures, and any discrepancy will be recorded before any further processing.

---

## 4. Training, validation and testing protocol

### 4.1 Validation split **[ESTABLISHED]**

- A **fixed, class-stratified 15%** of the official training partition is reserved for validation: **188 of 1,258 videos** (`D-02`, resolved in v0.9; Section 4.1.1).
- The remaining **1,070 videos** form the **fitting subset**, used to train recognisers during model selection.
- After all selection decisions are frozen, the fitting and validation subsets are **recombined** into the full official training partition for final model training (Section 4.4, Stage B).
- The validation subset is generated once, with a recorded random seed, and saved as an explicit list of video identifiers. The **same** list is used for every condition, model and seed.

#### 4.1.1 Split procedure (`D-02`, resolved in v0.9) **[ESTABLISHED]**

1. Take all videos of the official training partition (`train = 1`; 1,258 videos).
2. Process the 15 action classes in **alphabetical order** of their action names.
3. Within each class, sort the video identifiers in **ascending** order and set the number of validation videos to `n_val = floor(0.15 × n_class + 0.5)` (rounding half up).
4. Use **one** generator, `numpy.random.default_rng(20261126)`, shared across all classes in that order. For each class, draw `perm = rng.permutation(n_class)`; the identifiers at positions `perm[:n_val]` form the validation videos for that class.
5. All other training videos form the fitting subset.

This gives **1,070 fitting and 188 validation videos**, with no overlap. Per class, validation counts range from 6 (clean_and_jerk, jump_rope) to 20 (bowl). The procedure was reproduced in memory during the investigation (NumPy 2.4.6), and repeating it gave an identical result.

**Stored lists.** When implementation begins, the two sorted identifier lists will be stored as text files. No such files exist yet. The SHA-256 hashes below were computed on exactly this byte content:
- each identifier is the four-digit, zero-padded video number taken from the label file name (for example `0003`);
- identifiers are sorted in ascending order (string order and numeric order coincide for four-digit identifiers);
- one identifier per line, with lines separated by a single line feed (LF, `\n`), no carriage returns, and **a final line feed after the last identifier**;
- encoded as ASCII (identical to UTF-8 without a byte-order mark), with no other characters or whitespace.

Without the final line feed, or with CRLF line endings, the hashes differ. The recorded values were re-verified against the deterministic split during the v0.9 review:
- validation: `9863e3a89640cdc76861e310a11527d3748e379f15910a1ce166d0468b0d5828`
- fitting: `b84e4fdab0772dd1430df33a1c62bd6f217d6661ca7ab444beadd3e0bcdbed55`

The stored files must reproduce these hashes, and every run log records them (Section 11.2).

**Roles.**
- **Model fitting:** the fitting subset in Stage A, for every condition with that condition's pose source. The full training partition (1,258 videos) in Stage B (Section 4.4).
- **Validation and model selection:** the validation subset, using **C1 ground-truth data only** to select hyperparameters and training duration. These settings are then frozen and applied unchanged in all five conditions. Validation results for C2, C3, C4 and C5, if computed, are **descriptive only**. None of them may be used to tune any setting (`D-13`).
- **Residual bank and corruption design:** the **fitting subset only**, in both stages (`D-10`). A video is never used as the corruption source for itself.
- **Test partition:** used only to evaluate the frozen Stage B models (Section 4.3). It is never used for tuning, because any choice informed by test results would bias the reported test performance and the comparisons between conditions.

**Freezing.** Stage A selections are recorded in versioned configuration files, with the code commit and the split-list hashes, before any Stage B training. Any later change is a dated amendment that states whether test results had been seen (Section 11.4).

**Limitation.** Splitting by video prevents frames of one video from appearing on both sides. A heuristic check found no near-duplicate training videos, but clips that share source footage or a performer cannot be detected from the available metadata. The official train/test split carries the same limitation.

### 4.2 Unit of splitting **[ESTABLISHED]**

All splits are made at the **video level**, never at the frame level. All frames of a video belong to exactly one of the fitting, validation or test subsets. This prevents near-identical neighbouring frames from appearing on both sides of a split.

### 4.3 Isolation of the official test partition **[ESTABLISHED]**

The official test partition is used **only for final evaluation**. It is not used for:

- model fitting;
- hyperparameter or architecture selection;
- early stopping, epoch selection or checkpoint selection;
- choosing preprocessing, normalisation or feature design;
- designing or calibrating synthetic corruption (Section 8);
- any exploratory analysis that informs experimental design.

**[PROPOSED]** Exploratory analysis of pose error during design will be restricted to the fitting subset. Test-set pose-error statistics will be computed only after all design decisions are frozen, and only as reported outcomes (Section 10.5).

### 4.4 Primary model-selection strategy **[ESTABLISHED]**

For the **primary** controlled comparison, model development proceeds in two stages.

*Release 1.0 (Section 1.4):* the items below that concern C4 and C5 (the C4 part of item 6, and items 8 and 10) do not apply until those conditions are run. How Stage A and Stage B are carried out for the temporal CNN in Release 1.0 is specified in Section 9.5.

**Stage A: model selection (fitting and validation subsets)**

1. **Selection on C1 only.** For each model family, the hyperparameters are selected using **C1's ground-truth validation data**: models are fitted on ground-truth poses from the fitting subset and evaluated on ground-truth poses from the validation subset. Where applicable (the temporal CNN), the **training epoch count** is also selected on C1 validation.
2. **Frozen settings.** All selected hyperparameters and training settings, including the epoch count, are then **frozen** and applied unchanged in all five conditions. Conditions are **not** tuned independently in the primary experiment.
3. **Descriptive monitoring only.** During Stage A, C3 and C5 models may be trained on the fitting subset with the frozen settings, and their validation metrics (with the pose source for that condition) logged for descriptive monitoring. These metrics **must not** change hyperparameters, training duration, early stopping or checkpoint selection in the primary experiment.

**Stage B: final refitting (full official training partition)** **[ESTABLISHED]** (`D-33`, resolved)

4. **Reinitialise and refit.** Once Stage A is complete and every selection decision is frozen, the final models are **reinitialised and trained from scratch** on the **entire official training partition**: fitting plus validation subsets, all 1,258 videos.
5. **Fixed training duration.** For the temporal CNN, the **frozen epoch count** from Stage A is reused. **No validation-based early stopping or checkpoint selection** is used during final refitting, because no held-out validation data remains.
6. **Shared final model for C1, C2 and C4.** For each seed, a single final ground-truth-trained model is fitted on ground-truth poses from the full training partition. That **same final model** is evaluated on ground-truth test poses (C1), estimated test poses (C2) and corrupted ground-truth test poses (C4). Only the test-time pose input changes.
7. **Final model for C3.** C3 trains the same architecture with the frozen settings on **estimated** poses from the full official training partition.
8. **Final model for C5.** C5 trains the same architecture with the frozen settings on **ground-truth** poses from the full official training partition, with **synthetic corruption augmentation**.
9. **Data-fitted preprocessing.** Any preprocessing step whose parameters are estimated from data (for example, feature standardisation statistics) is **refitted on the full official training partition** (all 1,258 videos) for the final models. It is **never** fitted using the test partition. Pose normalisation (`D-12`, resolved, Section 9.4) estimates no parameters across videos, so it needs no refitting. In Release 1.0 the only data-fitted step is the class weighting of the temporal CNN's loss (Section 9.5.3), which is refitted in Stage B. No input standardisation is used. Feature standardisation for the deferred classical models (`D-19`) would follow this rule.
10. **Corruption model unchanged.** The corruption model used in C4 and C5 remains derived **exclusively from the original fitting subset** (Section 8.1). Validation residuals are not used to fit or calibrate it, even though validation videos join the final training data.
11. **Shared seeds.** The same model-initialisation and training seeds are used across comparable conditions wherever technically possible. Seed *k* for C3 and C5 uses the same seed value as seed *k* for the shared C1/C2/C4 model.
12. **Test partition untouched.** The official test partition is used in neither Stage A nor Stage B. It is used only for final evaluation of the Stage B models (Section 4.3).

**Role of the validation data.** Validation data is used **first for model selection** (Stage A). Only **after** all selection decisions are frozen does it become part of the final training data (Stage B). It cannot influence a selection decision after being used for training, because no decisions remain to be made at that point. Refitting on all 1,258 videos lets the final models use the full training partition rather than ~85% of it.

**Rationale for the selection strategy.** This strategy puts the controlled comparison first. All conditions share one set of model-selection decisions, made once on clean data. Differences between conditions can therefore be attributed to the pose input used in training or testing, rather than to different tuning outcomes. Tuning each condition independently would add a second source of variation: one condition might perform better simply because its search found more favourable hyperparameters. The trade-off is that conditions C3 and C5 run with settings chosen for ground-truth data, which may understate their best achievable performance (see Section 12).

**Secondary analysis (not part of the primary protocol) [PROPOSED].** Tuning each condition separately on its own validation data may be reported as a clearly labelled secondary analysis. It would estimate how much of any difference between conditions can be recovered by condition-specific tuning. Its results will not replace the primary comparison.

### 4.5 Data flow summary

| Subset | Source | Stage A: model selection | Stage B: final refitting | Final evaluation |
|---|---|---|---|---|
| Fitting | ~85% of official training partition | Training candidate recognisers; **sole source** of residuals for the corruption model (Section 8) | Part of final training data | Not used |
| Validation | 15% of official training partition, class-stratified | Hyperparameter and epoch selection **on C1 (ground-truth) data only**; validation results for C2–C5 are descriptive only and never used for tuning | Part of final training data (after all decisions are frozen); **not** used for early stopping or corruption fitting | Not used |
| Full training partition | Fitting + validation (1,258 videos) | Not used as a single set | Training final models for all conditions with frozen settings | Not used |
| Test | Official test partition (1,068 videos) | Not used | Not used | **Only** use: evaluation of the final models |

---

## 5. Pose-estimation methodology

### 5.1 Estimator **[ESTABLISHED, v0.11]**

- **Estimator:** pretrained **RTMPose** (Jiang et al., 2023), an MMPose-based top-down 2D pose estimator that outputs 17 keypoints in the COCO format.
- **No fine-tuning [ESTABLISHED]:** the estimator is **not** fine-tuned or adapted on Penn Action. Its errors therefore reflect an off-the-shelf estimator applied to a new domain.
- **Variant (`D-03`, resolved in v0.11):** **RTMPose-M**, input 256 × 192, configuration `rtmpose-m_8xb256-420e_coco-256x192.py`, checkpoint `rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth` (SHA-256 `929f00f2d84764aa0297decf13a84556642e43cbf5fca8cfb16e7326d92dfd97`). Its training history (COCO; pretraining on COCO and AI Challenger, partly inferred from file names) is recorded in `docs/POSE_ESTIMATION_SETUP.md`. **Rationale:** a mid-sized official RTMPose checkpoint, chosen before any Penn Action inference, that runs on the project's 8 GB GPU (verified in the smoke tests) and is a standard, widely used top-down estimator. Other sizes were not evaluated, and the choice was not tuned on Penn Action. The licensing of the checkpoint remains a separate open question (`D-30`).
- **Inference implementation (`D-04`, resolved in v0.11):**
  - a separate, locked environment (`environments/rtmpose/`; MMPose 1.3.2, mmcv 2.1.0, PyTorch 2.1.2+cu121), kept apart from the main analysis environment;
  - **one box per inference call** (per-frame inference; no batching), so batched-versus-per-frame equivalence does not arise;
  - flip test on; FP32 only; cuDNN benchmark off; cuDNN deterministic on; TF32 off;
  - images passed as file paths;
  - boxes passed explicitly as `xyxy` after the D-05 rules (Section 5.2.2);
  - all 17 keypoints and their scores stored (Section 5.3);
  - a sample of frames cross-checked on CPU.

  These are the settings listed as proposed in `configs/pose/rtmpose_m.yaml` (`proposed_freeze`). That file's status fields are not changed by this protocol revision; updating them requires a separate, approved configuration change.

### 5.2 Person localisation **[ESTABLISHED]**

- Penn Action's **ground-truth bounding boxes** are used to crop the person before pose estimation.
- **Rationale:** this isolates pose-estimation error from person-detection error. The study measures the effect of keypoint error given a correct person location, not the effect of detection failures.
- **Consequence:** results represent a setting that is optimistic relative to a fully automatic pipeline (see Section 12).
- **Box validity, fallback and cropping** are resolved under `D-05` (v0.8; validity rule amended in v0.9; Sections 5.2.2 and 5.2.3).

#### 5.2.1 Box provenance **[ESTABLISHED, inferred]** (`D-05`)

The dataset documentation does not state how the bounding boxes were produced. Analysis of the **training partition only** supports the following inference. It is **not** a documented dataset fact, and it is not proven.

- **Inferred rule:** each box is the rectangle spanning the **visible** ground-truth joints of that frame (all 13 joints, head included), **enlarged 1.2× about its centre**, then **clipped to the image**.
- **Evidence:** across 87,444 training frames with at least two visible joints, this rule reproduces all four box sides **within 1 pixel in 99.86%** of frames. Agreement is at least 98.4% in every action, viewpoint and image-size group. Without clipping, agreement is 88.4%. Excluding the head gives 21.7%, and other enlargement factors (1.1, 1.15, 1.25, 1.3) give at most 0.01%. The point-shaped and inverted boxes found in the data are consistent with the rule when only one or no joint is visible.
- **Exceptions:** two training videos, **2263** and **2276** (both tennis serve), do not follow the rule (47 frames differ by more than 5 pixels). These exceptions are unexplained.
- **Uncertain:** the exact image-clipping boundaries. Clipped box sides typically lie between about 0.5 and 1 pixel inside the image edges, but the precise clipping rule has not been established.
- **Not examined:** whether test-partition boxes follow the same rule. The policy in Section 5.2.2 does not depend on it.

**What the boxes encode.** If the inference is correct, each box encodes the **overall spatial extent, centre and scale of the visible ground-truth joints** in that frame. It does **not** reveal the position of each individual joint. Because invisible joints are excluded from the extent, the box also changes when joints change visibility. The supplied boxes are therefore **privileged, ground-truth-derived localisation information** (Sections 5.5.2, 9.4.2 and 12).

#### 5.2.2 Box validity and fallback (`D-05`: resolved in v0.8; rule 1 amended in v0.9) **[ESTABLISHED]**

1. **Valid box.** A box is valid if its row exists, all four values are finite (values are cast to float), and **x2 > x1 and y2 > y1**. The check uses only the box values.

   *Amendment (v0.9):* a valid box must also have a **diagonal of at least 0.05 × the actual image diagonal**. The image diagonal is computed from the actual frame size (480 px wide where `dimensions` reports 481 or 482). This uses only the box and the image size.
2. **Row alignment.** Box rows are aligned to frames starting from the first frame. Frames without a box row are treated as having an invalid box, and surplus rows are ignored.
3. **D-12 medians** (Section 9.4.1) are computed from **valid boxes only**.
4. **Frames with an invalid box** are cropped for pose estimation using the box of the **nearest frame with a valid box in the same video**. If two such frames are equally near, the **earlier** frame is used.
5. **Videos with no valid box** use the **full image** `[0, 0, W, H]` for cropping, and the image centre and image diagonal for D-12 normalisation. Such videos are recorded and their number reported.
6. **Retention.** All frames and all videos are retained in every condition. No frame or video is dropped because of its box.
7. **Replacement before inference.** Invalid boxes are replaced (rules 4–5) **before** they are passed to the estimator. The installed MMPose inference function does not reject zero-size boxes.

All rules use only each video's own boxes, frame count and image size. They use no action labels, results or information from other videos, and they were not chosen using the test partition.

**Training-partition evidence:**
- 12 invalid boxes occur in 3 videos: point-shaped boxes in videos 0038 (7 consecutive frames) and 0600 (4 frames, at the start), and one inverted box in video 2173 (last frame).
- One video (1865) has one box row fewer than its frames. Which frame lacks the box cannot be determined, and both possible alignments fit equally well.
- Every training video has at least 18 valid boxes and at least 90% valid boxes under rule 1 as first defined (v0.8). In the three affected videos, excluding the invalid boxes moves the D-12 centre by at most 1.2% of the median diagonal and changes the median diagonal by at most 1.6%.

**Training-partition evidence for the v0.9 amendment:**
- Training video **1516** (push-up) has the same box in all 68 frames, `[0.73, 0.73, 7.31, 7.31]`: a 6.6-pixel square in the image corner, 0.016 of the image diagonal. It is a placeholder, not a person box, but it passed the v0.8 rule. All joints in this video have visibility 0.
- The smallest box in any other training video is 0.086 of the image diagonal. Every box below 0.05 belongs to video 1516, and no other training video is affected by the amendment. Any threshold between about 0.02 and 0.08 would give the same result; 0.05 leaves a margin of about 3× on either side.
- Under the amendment, all of video 1516's boxes are invalid, so rule 5 applies. Its frames (480 × 351 px) are cropped using the full image `[0, 0, 480, 351]`. Its D-12 centre is `c_v` = (240, 175.5) and its D-12 scale is `s_v` = √(480² + 351²) ≈ 594.6 px. Without the amendment, `s_v` would have been 9.3 px. The D-12 method itself is unchanged.
- The threshold was chosen using training data only. It is applied identically to test videos.

#### 5.2.3 Crop settings (`D-05`, resolved in v0.8) **[ESTABLISHED]**

The crop settings are those **verified in this project's installed MMPose 1.3.2 inference pipeline** for the RTMPose-M configuration (`docs/POSE_ESTIMATION_SETUP.md`). They are not claimed to be universal across RTMPose implementations.

- The supplied box is first **padded by 1.25** about its centre.
- The padded region is then **enlarged to the 3:4 model input aspect ratio** (192 × 256). Only the shorter side is lengthened; nothing is shrunk.
- A single affine transform then crops and resizes the image to 192 × 256. Regions outside the image are filled with black.
- These settings are **not tuned** on Penn Action.

As a consequence, crops can include substantial background, especially for wide or thin boxes. Visible joints are almost always inside the crop. Invisible body parts can fall outside it, because they are excluded from the box extent.

### 5.3 Outputs to record **[PROPOSED]**

For every frame of every video:

- 17 COCO keypoint coordinates in original image pixel space;
- the per-keypoint confidence score, where the implementation provides one **[ESTABLISHED requirement]**;
- the bounding box used as input;
- the identifiers of the estimator variant, checkpoint and configuration.

Raw estimator outputs are stored before any joint mapping, so that the mapping can be revised without re-running inference.

**Confidence scores [ESTABLISHED].** In the primary experiment, RTMPose confidence scores are **not** used as inputs to action-recognition models. Ground-truth poses have no equivalent confidence values, so supplying confidence only to estimated-pose conditions would make the inputs unequal between conditions. Confidence scores are still **retained** as estimator outputs and may be used in secondary, descriptive error analysis, for example relating confidence to per-joint error.

### 5.4 Pose-estimation error measurement **[PROPOSED]**

After mapping to the **12-joint primary representation** (Section 6), per-joint error is computed against ground truth. Measures:

- **[ESTABLISHED]** the Euclidean error in units of the video's D-12 scale `s_v` (`D-06a`, Section 8.2.1);
- **[ESTABLISHED]** the Euclidean error in pixels, as descriptive supplementary information;
- the Percentage of Correct Keypoints (PCK).

**PCK definition.** PCK counts a predicted joint as correct when its distance from ground truth is below a threshold *α × s*, where *s* is a stated **reference scale** and *α* is a stated **threshold fraction**. A PCK value has no meaning without both. No result will be labelled in a form such as "PCK@0.2" unless the reference scale is stated with it. The reference scale is *s* = `s_v`, the per-video median box diagonal (`D-06a`).

Only **visible** ground-truth joints are valid for error measurement. Corner placeholders (x < 1 and y < 1, including (0,0); Section 5.5.1) are excluded, and frames with no valid visible ground-truth joint are unscorable (Section 5.5, `D-07a`).

#### 5.4.1 PCK thresholds and AUC (`D-06b`, resolved in v0.10) **[ESTABLISHED]**

- **Primary threshold:** α = **0.05** (a joint is correct if its error is below 0.05 × `s_v`).
- **Supplementary threshold:** α = **0.10**.
- **PCK curve:** PCK evaluated at the 21 thresholds α<sub>i</sub> = 0.00, 0.01, …, 0.20.
- **Normalised AUC:** the area under the PCK curve over the fixed interval [0, 0.20], computed with the trapezoidal rule on those 21 points and divided by the interval width 0.20:

  AUC<sub>norm</sub> = (1 / 0.20) × Σ<sub>i=1..20</sub> 0.01 × (PCK(α<sub>i−1</sub>) + PCK(α<sub>i</sub>)) / 2

  It ranges from 0 to 1. Because correctness requires an error strictly below the threshold, PCK(0) = 0.

**Denominator and counting.** For a given evaluated set (for example, a condition and joint group), PCK(α) = (number of eligible joint instances whose estimate is valid and whose error ‖**r**‖ is below α) / (number of eligible joint instances). An **eligible joint instance** is one frame of one primary joint whose ground truth is visible and not a corner placeholder. **Invalid estimates (`D-34a`, Section 5.5.4) stay in the denominator and count as incorrect.** PCK is pooled over all eligible joint instances in the set; per-joint values are reported separately.

**Euclidean error and invalid rate.** Euclidean-error statistics (‖**r**‖ in `s_v` units, and pixels descriptively) use eligible joint instances with **valid** estimates only. The **invalid rate** (invalid estimates ÷ eligible joint instances) is reported separately, overall and per joint.

**These are study-defined choices, not universal conventions.** They are justified by a training-partition scale analysis (1,257 videos; video 1516 excluded by the D-05 rule; medians over videos):
- The longer box side is 0.909 × `s_v` (equivalently, `s_v` is about 1.10 × the longer box side), and torso length is 0.270 × `s_v`. Thresholds stated relative to other reference scales therefore differ substantially; for example, 0.20 × `s_v` would be about 0.74 torso lengths.
- The shortest primary limb segment, the forearm, is 0.121 × `s_v` (upper arm 0.136, shin 0.199, thigh 0.212). With α = 0.20, a joint off by about one limb segment could count as correct. α = 0.05 is below half a forearm, and α = 0.10 is just under one forearm.
- At the median video (`s_v` = 219 px), α = 0.05 and 0.10 correspond to about 10.9 px and 21.9 px.

The thresholds are fixed **before any Penn Action pose-error result has been seen**, including results on the fitting subset. PCK is a descriptive pose-error measure in this study (Section 10.6). If `D-16` later defines severity levels using PCK, it must use these thresholds.

Head-joint error is outside the primary analysis and may be reported only in the exploratory analysis described in Section 6.3.

### 5.5 Visibility and missing joints

Penn Action provides a per-joint visibility flag. Its handling was investigated on the downloaded annotations and is split into two decisions:
- `D-07a` covers the semantics, error measurement, corruption fitting, the use of visibility as an input, and test-set use. **[ESTABLISHED, v0.6]**
- `D-07b` covers how invisible ground-truth coordinates enter recogniser inputs. **[ESTABLISHED, v0.9]**
- `D-34`, a related but separate decision, covers RTMPose invalid keypoints (Section 5.5.4). **[`D-34a` ESTABLISHED, v0.10; `D-34b` ESTABLISHED, v0.13]**

**[ESTABLISHED]** All rules are applied **consistently across all conditions**, and are recorded before any test-set evaluation.

#### 5.5.1 What is known about visibility

**Documented facts.**
- The visibility array holds **0/1 values**, one per joint per frame (`[frames × 13]`, logical).
- The official website and README describe the annotations only as "2D locations and visibility". **No source defines what 0 and 1 mean.**
- The supplied MATLAB tool (`CreatePointLightDisplay.m`) simply omits joints with visibility 0 from its display.
- The annotation tool used to build the dataset (VATIC-ACTION) documents separate *lost* (outside the view), *occluded* and *generated* (automatically interpolated) flags in its own export format. How these became Penn Action's single flag is not documented.
- The original ICCV 2013 paper could not be accessed during this investigation.

**Empirical findings** (training partition only, `train = 1`: 1,258 videos, 87,543 frames; 78.1% of joint observations visible):
- *Self-occlusion pattern:* in side views, the far side of the body is much less often visible. Visibility of the even versus odd 1-based columns (see `D-09`) is:
  - `pose = left`: 0.604 versus 0.867;
  - `pose = right`: 0.848 versus 0.664;
  - front views: a difference of only 0.04.
- *Corner placeholders* (corrected in v0.9; training partition only): among the 12 primary joints, **78,166 invisible observations and no visible observations** lie at the top-left image corner, **x < 1 and y < 1** (mostly at 0.75 or 0.67 px). Of these, 12 are at exactly (0,0), all in one frame of training video 2173. They carry no positional information.
  - *Observation level:* corner placeholders make up 84% of the **observations** in joint tracks that are never visible in their video (78,154 of 92,791 observations), and almost none elsewhere (12 observations).
  - *Track level* (a separate statistic): 1,095 of the 1,310 never-visible joint tracks (83.6%) consist entirely of corner placeholders.
- *Out-of-frame pattern* (corrected in v0.9):
  - Training partition only: excluding corner placeholders, only **0.4%** of invisible coordinates in partly visible tracks lie within 5 px of the frame edge. The figure of 36.4% recorded in v0.6 mainly reflected corner placeholders. All invisible coordinates lie inside the frame.
  - Joints typically out of shot are mostly invisible (for example, strum_guitar ankles are 3% visible).
  - Separately, 539 of 889,216 visible joints lie outside the frame, so the flag is not a clean in-frame indicator.
- *Frozen positions* (corrected in v0.9; training partition only; corner placeholders excluded, primary joints): **48.4%** of consecutive invisible coordinates are exactly repeated from one frame to the next (median movement 0.67 px), against 26.6% for visible coordinates (median 1.33 px). The v0.6 figure of 65.6% included corner placeholders.
- *Limb lengths* (corrected in v0.9; training partition only; median, proximal joint visible, distal joint invisible but not a corner placeholder, versus distal joint visible):
  - elbow→wrist 23.6 px versus 28.9 px;
  - hip→knee 45.0 px versus 46.0 px;
  - knee→ankle 41.3–42.0 px versus 43.0 px.

  When corner placeholders are included, the medians become 287–357 px. The "distorted limb lengths" recorded in v0.6 therefore mainly reflected corner placeholders.
- *All-invisible frames:* 87 training frames have all 13 joints invisible; 68 of them are the whole of video 1516 (Section 5.2.2).
- *Stability:* 61.3% of joint tracks never change visibility; invisible stretches have a median length of 13 frames.
- *Consistency:* visibility rates vary strongly by action, but the training and test partitions match overall (0.781 versus 0.778). The test partition was used only for this descriptive comparison, which did not inform any preprocessing decision. All other statistics in this section, including every v0.9 correction, use the training partition only, and no test annotations were used to choose or tune any rule.

**Evidence-supported inferences** (not documented facts):
- Visibility 0 **includes both occluded and out-of-shot joints**. The evidence is the self-occlusion pattern in side views and the low visibility of joints that are typically out of shot.
- *(Corrected in v0.9.)* **Invisible coordinates are of two kinds.** Corner placeholders carry no positional information. The remaining invisible coordinates are generally anatomically plausible but often frozen, so they are approximate positions, not measured joint locations. In either case they cannot be treated as true joint positions for error measurement or corruption fitting. The v0.6 inference that invisible coordinates are edge-clamped and give distorted limb lengths is withdrawn, because those patterns mainly reflected corner placeholders.
- No evidence was found either way on whether visibility encodes annotator confidence.

#### 5.5.2 D-07a: rules **[ESTABLISHED, v0.6]**

1. **Pose-estimation error** (Section 5.4) is calculated only on **visible** ground-truth joints. Corner placeholders (x < 1 and y < 1, including (0,0); wording widened from "(0,0) placeholders" in v0.9) are excluded. Frames with no valid visible ground-truth joint are **unscorable** and are reported as such (counted, not silently dropped).
2. **Corruption distributions for C4/C5** (Section 8) are fitted only on residuals at **visible** ground-truth joints in the **fitting subset**.
3. **Visibility flags are never recogniser inputs** in any condition. They exist only for ground-truth poses, so they would make inputs unequal between conditions. They are also strongly action-specific, and could act as a shortcut unrelated to body motion.
4. **Ground-truth visibility is never applied to estimated poses** in C2, C3 or C5, whether as a mask, an imputation rule or any other preprocessing information.

   *Documented exception (`D-05`, v0.8):* the supplied ground-truth bounding boxes. They are inferred to be derived from the visible ground-truth joints (Section 5.2.1), so they **indirectly** encode ground-truth visibility and the overall extent, centre and scale of the visible ground-truth pose. They are used to crop frames for the estimator (Section 5.2.3) and to normalise poses (`D-12`, Section 9.4), identically in every condition. This exception covers the boxes only. Rule 4 continues to **prohibit any direct application of ground-truth visibility flags or ground-truth joint coordinates to estimated poses**: they must never be used to repair, mask or otherwise preprocess estimated poses. *(Clarified in v0.9.)* The coordinate-only placeholder repairs of `D-07b` (Section 5.5.3) use ground-truth coordinates to repair **ground-truth poses only**, so they are consistent with this rule. The resulting limitation is recorded in Section 12.
5. **Visibility-conditioned corruption** is governed by `D-18` (resolved in v0.9: corruption is not conditioned on target visibility; Section 8.2.2).
6. **Test-set visibility** may be used only to decide which ground-truth joints are **eligible for evaluation**. It must not be used for model fitting, preprocessing decisions or hyperparameter selection.

#### 5.5.3 D-07b: invisible ground-truth coordinates in recogniser inputs (resolved in v0.9) **[ESTABLISHED]**

**Option A is adopted:** invisible ground-truth coordinates are retained as released, and corner placeholders are handled by the coordinate-only rules below. Option C (reconstructing all invisible coordinates) was not adopted. It would replace coordinates that are generally plausible (Section 5.5.1), and it would need test-set visibility flags to build C1 and C4 test inputs.

**Two problems, handled separately.**
- *Corner placeholders* (x < 1 and y < 1, including (0,0)) carry no positional information and are replaced.
- *Other invisible coordinates* are retained as released.

**Rules** (applied to ground-truth poses only, in the 12-joint representation, at the original frame rate):
1. **Retain** every invisible coordinate that is not a corner placeholder.
2. **Detect** corner placeholders by their coordinates alone: x < 1 and y < 1. **No visibility flags are used.** The evidence supporting this rule comes from the **training partition only**: there, 78,166 invisible and no visible primary-joint observations satisfy the condition. The rule itself is applied identically to every ground-truth pose given to a recogniser, including test poses in C1 and C4. The prevalence of placeholders in the test partition has **not** been examined.
3. **Partly placeholder tracks** (a joint that has placeholders in some frames of a video but not all; 14 such tracks in training): replace each placeholder by linear interpolation in time between that joint's own nearest non-placeholder observations, holding the nearest observation at the start or end of the video.
4. **Entirely placeholder tracks** (a joint that is a placeholder in every frame of a video; 1,095 such tracks in training): Rule 3 is applied to every partly-placeholder track in the video before rule 4 is evaluated. Copy the **left/right partner joint's track** if that track contains no placeholder. Otherwise use the **constant video centre `c_v`** (Section 9.4.1) in every frame. This choice is made once per track, so no track switches between sources.
5. **Not used:** visibility flags, parent-joint substitution, and per-frame box centres. The per-frame box centre would add frame-level information derived from the visible ground-truth joints (Section 5.2.1); `c_v` adds nothing beyond the D-12 transform, of which it is the origin.

**These replacements are approximations, not recovered anatomical ground truth.** Training evidence (in units of `s_v`, measured where both points are visible): a joint lies a median 0.154 from its partner in side views (0.180 in front and back views), and a median 0.26 from `c_v`. These distances were measured only where the joints involved were visible (training partition; video 1516 excluded because of its placeholder box). They are indirect supporting evidence that partner copying, particularly in side views, and `c_v` are plausible approximations. They do not validate how accurately either reconstructs a joint that is invisible throughout a video, which cannot be measured.

In the training partition, the partner track is placeholder-free after rule 3 for 601 of 1,095 entirely-placeholder tracks (54.9%), which therefore use partner copying. The remaining 494 (45.1%) use the constant video centre `c_v`. As a descriptive frame-level figure only, not the basis for the whole-track rule: the partner is placeholder-free in 41,621 of the 77,825 frames that belong to entirely-placeholder tracks (53.5%).

Training-partition counts by action (partner copies / entirely-placeholder tracks), showing where the `c_v` fallback is concentrated:
- push-up: 176 / 200
- squat: 123 / 273
- strum guitar: 53 / 225
- bench press: 87 / 175
- sit-up: 97 / 105
- pull-up: 33 / 73
- clean and jerk: 15 / 21
- jump rope: 10 / 10
- jumping jacks: 2 / 8
- other actions: 5 / 5

Both partner copying and the `c_v` fallback remain approximations, not recovered anatomical ground truth.

**Consequences for the conditions.** The rules apply to every ground-truth pose given to a recogniser: C1 training and testing, training of the shared C1/C2/C4 model, C4 test poses before corruption, and C5 training poses before corruption. They are never applied to estimated poses.

**Remaining limitation.** Invisible coordinates that are not placeholders are often frozen (Section 5.5.1), whereas estimated poses move. This artefact remains in ground-truth inputs and may slightly widen differences such as C1 versus C2 (Section 12).

**Interaction with other decisions.** D-07b is applied at the original frame rate, before temporal preprocessing (`D-20`, resolved in v0.11) and before normalisation (Section 9.4.3). It does not depend on how D-20 was resolved. Because the D-12 normalisation is computed from boxes rather than joints, D-07b changes only the coordinate values being normalised.

#### 5.5.4 RTMPose invalid keypoints (`D-34a` resolved in v0.10; `D-34b` resolved in v0.13)

Related to D-07b, but a separate decision.

**Native behaviour of the installed MMPose 1.3.2 decoder** (established facts; `docs/POSE_ESTIMATION_SETUP.md`, Section 4):
- A keypoint's score is the smaller of its two axis maxima. When that score is ≤ 0, **both** coordinates are set to −1 SimCC bin, which becomes −0.5 input pixel after decoding. With flip test, the two predictions are averaged before decoding, so it is the averaged score that matters.
- That value is then converted to image coordinates, which places it slightly beyond the top-left corner of the crop. **The resulting coordinate is finite and can lie inside the image** whenever the crop's corner is inside the image. It also depends on the crop, which comes from the ground-truth box.
- Consequently, an invalid keypoint **cannot** be recognised from its location.

**D-34a rules (resolved in v0.10) [ESTABLISHED]:**
1. **Validity checks.** An estimated keypoint is **invalid** if any of the following holds:
   - its score is ≤ 0;
   - its score is not finite;
   - either of its predicted coordinates is not finite.

   A finite coordinate that comes with a score ≤ 0 is still invalid and is never used. Detection uses only these score and coordinate-validity checks, **never the apparent location** of a zero-score prediction. No other score threshold is applied; scores are not recogniser inputs (`D-23`).
2. **Raw output preserved.** The native MMPose decoding is left unchanged, and the raw outputs (17 keypoints in image coordinates, with their scores) are stored unmodified for auditability (Section 5.3). Validity flags are derived from them and stored alongside.
3. **No invalid coordinate in recogniser inputs.** The location of an invalid keypoint never enters a recogniser input, a residual or a metric as if it were a real position.
4. **Residuals.** Invalid estimates are excluded from residual estimation and from the residual bank (`D-06a`, `D-18`, Section 8.2).
5. **Metrics.** In PCK, an invalid estimate counts as **incorrect**. Euclidean-error statistics use valid estimates only, and the invalid rate is reported separately (Section 5.4.1).
6. **Estimator-only repair.** Any repair uses **estimator outputs and image size only**. Ground-truth joint coordinates, ground-truth visibility and ground-truth-derived box centres are never used.
7. **Imputation step 1 (resolved).** For recogniser inputs, an invalid keypoint in the 12-joint representation is replaced, at the original frame rate and before normalisation, by linear interpolation in time between the same keypoint's nearest valid estimates. At the start or end of the video, the nearest valid estimate is held.
8. **No exclusion.** No frame or video is dropped because of invalid keypoints, because paired evaluation requires identical test sets and sequence lengths in every condition.

**D-34b: imputation steps 2–4 (resolved in v0.13) [ESTABLISHED]:**
- **Step 2:** if a keypoint is never valid anywhere in the video, copy its left/right partner's estimated track, but only if that track contains usable estimates after step 1 has been applied to it (that is, the partner has at least one valid estimate in the video). If the partner track is also entirely invalid, go to step 3.
- **Step 3:** otherwise, use the per-video mean position of the valid estimated primary keypoints. The mean is calculated from the **original valid estimates, before any imputation**: the x and y coordinates are each averaged over all valid joint-frame observations of the primary keypoints in that video. Values imputed by step 1 or step 2 are not included.
- **Step 4:** if no primary keypoint is valid anywhere in the video, use the image centre (W/2, H/2). Such a video is flagged, retained and reported.

These steps use no ground-truth coordinates, visibility or box centres.

**Measurement E1 (fitting subset only; RTMPose inference at commit `5de1fa8`).** E1 counts the invalid rate per primary joint and per video, the longest run of invalid frames, the number of keypoint tracks never valid in their video, the number of frames with no valid primary keypoint, and the number of videos that would need steps 2–4. Of 885,516 primary keypoint observations (73,793 frames × 12 joints in 1,070 videos), **20 were invalid** under D-34a (0.0023%), in 7 videos. Every invalid observation lies in a track that has valid estimates elsewhere in the same video, so **all 20 are handled by D-34a step 1**. E1 found no track that is never valid, no frame without a valid primary joint, and therefore **no video requiring step 2, 3 or 4**. The longest run of invalid frames is 6. The validation subset contains no invalid keypoints; it was not used for this decision.

**Status of steps 2–4.** Although E1 found no use for them, steps 2–4 are **retained unchanged as pre-specified safety fallbacks**. The complete four-step rule (D-34a step 1 and D-34b steps 2–4) is **frozen now, before any test-partition inference**, and is applied unchanged to every estimated pose, including test videos. Test-partition E1 results, including the number of keypoints needing each step, will be **descriptive only**: they will be reported, and they **cannot change preprocessing**, because the test partition must not inform preprocessing choices (Section 4.3).

---

## 6. Mapping between Penn Action and COCO joints

### 6.1 Primary joint representation: 12 joints **[ESTABLISHED]**

RTMPose outputs 17 COCO keypoints, and Penn Action annotates 13 joints. All conditions use **one common 12-joint primary representation**, made up of the joints that correspond directly in both formats: the left and right **shoulders, elbows, wrists, hips, knees and ankles**.

- The **head is excluded** from the primary representation in **every** condition, including ground-truth conditions.
- This is a **deliberate representation choice**, not missing data. No reliable correspondence has been established between any COCO keypoint and Penn Action's head annotation, and none is assumed or invented.
- The same 12-joint representation, in the same joint order, is used for recogniser inputs, error measurement and corruption in every condition.

### 6.2 Mapping table

Penn Action joint indices below follow the official numbered joint list (1-based); the 0-based column is the corresponding column of the `x`/`y`/`visibility` arrays. **Column order is resolved (`D-11`, Section 6.5) as an evidence-supported inference.** No inspected source explicitly states that list position *k* is array column *k*.

**Left/right is swapped [ESTABLISHED, v0.4].** Penn Action columns labelled LEFT hold the subject's anatomical RIGHT, and columns labelled RIGHT hold the subject's anatomical LEFT (`D-09`, Section 6.4). Each Penn Action joint is therefore mapped to the COCO keypoint for the **opposite-named** side. COCO keypoints are taken to use the subject's anatomical left/right (see the assumption in Section 6.4).

| Penn Action label (1-based index) | Penn column (0-based) | Subject's anatomical side (D-09) | COCO keypoint (0-based index) | Status |
|---|---|---|---|---|
| Head (1) | 0 | — | None assumed | **Excluded from primary representation [ESTABLISHED].** Exploratory only (`D-08`) |
| Left shoulder (2) | 1 | Right | Right shoulder (6) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Right shoulder (3) | 2 | Left | Left shoulder (5) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Left elbow (4) | 3 | Right | Right elbow (8) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Right elbow (5) | 4 | Left | Left elbow (7) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Left wrist (6) | 5 | Right | Right wrist (10) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Right wrist (7) | 6 | Left | Left wrist (9) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Left hip (8) | 7 | Right | Right hip (12) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Right hip (9) | 8 | Left | Left hip (11) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Left knee (10) | 9 | Right | Right knee (14) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Right knee (11) | 10 | Left | Left knee (13) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Left ankle (12) | 11 | Right | Right ankle (16) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |
| Right ankle (13) | 12 | Left | Left ankle (15) | Primary; swap **[ESTABLISHED]** (`D-09`); column order **[ESTABLISHED, inferred]** (`D-11`) |

Throughout the project, the 12 primary joints are named by the subject's **anatomical** side, not by Penn Action's column labels. Code should define the mapping by explicit names and check those names against the estimator's keypoint metadata. The swap must be applied in project code. It must never be applied by editing the original annotation files.

**Canonical primary order [ESTABLISHED, v0.12].** The 12 primary joints are stored and used in **COCO keypoint order 5–16**: left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle. The table above is in Penn Action column order and defines only the **source mapping** from the original annotations. It does not define the order of the primary representation.

COCO keypoints not used in the primary representation: nose (0), left eye (1), right eye (2), left ear (3), right ear (4).

### 6.3 The head joint (exploratory only) **[OPEN]**

The Penn Action head annotation is **retained** in the stored data. The RTMPose/COCO output has **no keypoint labelled "head"**, and its facial keypoints (nose, eyes, ears) are **not assumed** to be equivalent to Penn Action's head annotation. That annotation's precise anatomical definition, for example head centre or top of head, must first be established by inspecting the annotations.

A separate **exploratory** head analysis will be carried out only if a defensible correspondence can be established using the **fitting subset only**. Candidate approaches to examine include a single facial keypoint, the mean of available facial keypoints, or a fitted offset from facial keypoints (`D-08`). If no defensible correspondence is found, the head analysis will not be performed, and the reason will be reported. No exploratory head result will alter the primary 12-joint experiment.

### 6.4 Left/right convention **[ESTABLISHED, v0.4]** (`D-09`, resolved)

**Adopted convention.** Penn Action columns labelled LEFT correspond to the subject's anatomical RIGHT, and columns labelled RIGHT correspond to the subject's anatomical LEFT. When Penn Action joints are mapped to COCO/RTMPose keypoints, every left/right pair is swapped: shoulders, elbows, wrists, hips, knees and ankles (Section 6.2).

**Rationale.** RTMPose outputs COCO keypoints, which follow the subject's anatomical left/right. Without the swap, every ground-truth joint would be paired with the estimator's prediction for the opposite side of the body. That would add a large, systematic, artificial error to every estimated-pose condition and to the corruption model fitted from those residuals. The swap makes ground truth and estimates refer to the same anatomical joint.

**Evidence** (training partition only, `train = 1`; no test-partition videos were used). The dataset archive was obtained from the official URL and has SHA-256 `e3e41bd99deb7b3beb9785f78b209de272bb0fa60ff4432ffa88118907a797de`.

1. *Annotation statistics.* Across training videos, the labels flip with the viewpoint label. Consider frames where both shoulders are visible, and ask whether the LEFT-labelled shoulder lies to the image right of the RIGHT-labelled shoulder:
   - `pose = front`: 3.9% of 16,604 frames (5.4% of 295 videos by majority);
   - `pose = back`: 82.1% of 11,930 frames (77.4% of 345 videos);
   - actions with a stable viewpoint: bowl, pullup and squat give 0% for front and 100% for back.

   This shows the labels follow the body, not the image side. On its own, it cannot show which anatomical side is meant.
2. *Visual inspection.* Ground-truth overlays were made for 44 frames from 15 training videos (bowl, squat, pullup and jumping_jacks; front and back views). The videos were selected by joint visibility only. Facing direction was judgeable in 7 videos:
   - front: 1037, 1739, 0543, 1157;
   - back: 0536, 0496, 1192.

   In **all 7**, the LEFT-labelled joints lie on the subject's anatomical **right**. Facing direction was judged inconclusive in 3 videos (1177, 1146, 1702), and those videos did not contradict the finding. The remaining 5 overlays (0542, 1741, 1167, 1038, 1735) were not individually assessed for facing direction.
3. *Independent review.* The researcher independently reviewed the overlays for videos 1037 (front), 1739 (front) and 1192 (back) and reached the same conclusion.

RTMPose predictions were **not** used to decide this convention.

**Assumption.** COCO/RTMPose keypoints are taken to use the subject's anatomical left/right. The MMPose COCO metadata names the keypoints by side, with matching flip pairs. One RTMPose test image of a subject facing the camera placed `left_wrist` on the image's right, which is consistent with this assumption. COCO's annotation convention was not independently re-verified in this project.

**Limitations.**
- The convention was verified visually on a **sample** of training videos (7 judgeable videos from 4 actions), not on every video.
- It assumes the convention is applied consistently across the whole dataset.
- Actions where the body rotates during the movement (for example baseball pitch, golf swing, tennis serve) were not visually inspected.
- Facing direction was judged by eye, at low resolution in some videos.
- Individual annotation errors, where one video or frame has its sides swapped, would not be corrected by this global rule. Such errors would appear as ground-truth noise.

**Data handling.** The original Penn Action annotation files are **unchanged**: all 2,326 `.mat` files were verified against SHA-256 checksums recorded before inspection. The dataset, frames and overlays are stored locally, outside the repository, and are not redistributed. The swap will be applied only by the project's mapping code, which is not yet implemented.

### 6.5 Joint column order **[ESTABLISHED, v0.5, inferred]** (`D-11`, resolved)

**Adopted column order** (1-based column of the `x`, `y` and `visibility` arrays; the 0-based index is one less):

| Columns (1-based) | Joint type |
|---|---|
| 1 | Head |
| 2–3 | Shoulders |
| 4–5 | Elbows |
| 6–7 | Wrists |
| 8–9 | Hips |
| 10–11 | Knees |
| 12–13 | Ankles |

**Status of this mapping.** It is an **evidence-supported inference, not an explicitly documented fact**. The official dataset website gives a numbered list of 13 annotated joints in this order. The annotation arrays have 13 columns. But **no source inspected in this project explicitly states that list position *k* corresponds to array column *k***. The sources inspected were:
- the official website;
- the archive's README;
- the supplied MATLAB tools (`visualize.m`, `CreatePointLightDisplay.m`, which treat all 13 columns identically);
- the website's `Keypoints.png` figure (point-light displays, not a numbered joint diagram).

**Supporting evidence** (training partition only, `train = 1`, 1,258 videos; no test-partition videos were used):
1. *Agreement with the official numbered joint list* for every column.
2. *Training-set annotation geometry*, testing body positions without using the LEFT/RIGHT names. "Upright actions" excludes bench_press, pushup and situp.
   - *Vertical order in upright actions:* column 1 above shoulder columns 2/3 in 99.0%/98.7% of frames; shoulders (2, 3) above hips (8, 9) in 99.8%/99.9%; hips above knees (10, 11) in 99.1%/98.0%; knees above ankles (12, 13) in 97.2%/98.9%.
   - *Proximity along the limb:* knee columns (10/11) lie nearer the hips than ankle columns (12/13) in 98.3%/98.7% of frames. This makes the **leg-chain order strongly supported**. Elbow columns (4/5) lie nearer the shoulders than wrist columns (6/7) in only 68.8%/69.1%, because arms frequently bend (for example bench press, pull-ups, clean and jerk). So the **elbow-versus-wrist distinction is only weakly supported by geometry**, and rests mainly on evidence items 1 and 3.
   - *Consistent pairing:* pairing even columns with even (2-4-6-8-10-12) and odd with odd (3-5-7-9-11-13) gives the shorter limb connections in 97.1–99.5% of frames across all five limb segments. Each pair is therefore ordered consistently, with the even columns forming one body side and the odd columns the other.
3. *Visual inspection:* ground-truth overlays were made for 44 frames from 15 training videos (bowl, squat, pullup, jumping_jacks). Ten of these overlays (29 frames) were individually viewed. In all 10, each labelled joint lay on the corresponding body part and the limb chains were anatomically coherent. The researcher independently reviewed three of these overlays (videos 1037, 1739, 1192). The figure of seven judgeable videos reported in Section 6.4 refers to facing direction for D-09, not to joint placement.

No inspected evidence contradicts this column order.

**Relationship to D-09.** D-11 establishes **which type of joint** each column holds, and that each left/right pair is ordered consistently. D-09 (Section 6.4) separately establishes **which anatomical side** each group of paired columns represents: columns labelled LEFT, which are the even 1-based columns, hold the subject's anatomical RIGHT. The two decisions rest on different evidence and together give the complete mapping in Section 6.2. Neither decision's evidence is used to prove the other.

**Limitations.**
- The original ICCV 2013 paper could not be accessed during this investigation; the publisher's site refused automated access. Whether it contains a numbered joint diagram is unknown.
- The column-to-joint correspondence is inferred, not stated by the dataset authors.
- The elbow-versus-wrist distinction has weaker geometric support than the other joints.
- Individual annotation errors, such as a mislabelled joint in a particular video or frame, are possible. They would act as ground-truth noise and are not ruled out by this dataset-level decision.
- The precise anatomical meaning of the head point (for example head centre or top of head) is a separate question under `D-08` and is not resolved here.

**Data handling.** As for D-09, the original annotation files are unchanged, and the analyses and overlays are stored locally, outside the repository.

---

## 7. Experimental conditions C1–C5 **[ESTABLISHED]**

The five conditions are fixed and are reproduced exactly:

- **C1:** Ground-truth poses for training and testing.
- **C2:** Ground-truth poses for training and estimated poses for testing.
- **C3:** Estimated poses for training and testing.
- **C4:** Ground-truth poses for training and artificially corrupted testing poses.
- **C5:** Ground-truth poses with corruption augmentation for training, and estimated poses for testing.

**Release 1.0 (Section 1.4):** C1, C2 and C3 are run. C4 and C5 are **deferred** [DEFERRED]; their definitions above are unchanged.

### 7.1 Summary table

| Condition | Training poses | Test poses | Final model (per seed) | Role in the study |
|---|---|---|---|---|
| C1 | Ground truth | Ground truth | Shared final ground-truth-trained model | Reference performance |
| C2 | Ground truth | Estimated (RTMPose) | Same shared final model as C1 | Effect of real estimation error at test time |
| C3 | Estimated (RTMPose) | Estimated (RTMPose) | Separately trained; frozen settings | Effect of matching training data to test-time error |
| C4 | Ground truth | Ground truth + synthetic corruption | Same shared final model as C1 | Controlled, severity-graded effect of error |
| C5 | Ground truth + synthetic corruption augmentation | Estimated (RTMPose) | Separately trained; frozen settings | Whether synthetic augmentation improves robustness to real error |

All poses use the 12-joint primary representation (Section 6.1). All final models are trained on the full official training partition (1,258 videos) with settings frozen in Stage A (Section 4.4).

### 7.2 Controls common to all conditions **[ESTABLISHED]**

- Identical fitting, validation and test video lists.
- The same final training data: the full official training partition, with the pose source for that condition.
- The same recogniser families and architectures.
- **Hyperparameters and training duration selected once on C1 validation, then frozen** for all conditions (Section 4.4).
- Final models trained from scratch with the frozen epoch count and no validation-based early stopping.
- The same model-initialisation seeds across comparable conditions, wherever technically possible.
- The same 12-joint primary representation and joint order.
- No confidence scores as recogniser inputs (Section 5.3).
- Consistent treatment of visibility and missing joints (Section 5.5).

**[ESTABLISHED]** The same per-video pose normalisation is applied in every condition, and a given video receives the identical transform in C1–C5 (`D-12`, Section 9.4).

**[ESTABLISHED, v0.11]** The same temporal preprocessing (`D-20`, resampling to 64 frames; Section 9.5.1) is applied in every condition, and all preprocessing steps, including corruption and normalisation, follow the fixed, documented order in Section 9.4.3.

### 7.3 Validation data in C3 and C5 (resolved) **[ESTABLISHED]**

Validation data with the condition's own pose source (estimated poses for C3; ground-truth poses with or without corruption for C5) does **not** determine model selection in the primary experiment. It may be logged for descriptive monitoring only, during Stage A (Section 4.4). In Stage B the validation videos are part of the training data, so no validation monitoring takes place. Which descriptive validation metrics are logged will be recorded in the run configuration (`D-13`, resolved).

### 7.4 Test-time corruption sampling in C4 **[PROPOSED; DEFERRED from Release 1.0]**

For each severity level, C4 uses **multiple fixed corruption draws**, each generated from its own recorded seed, rather than a single random draw. Each final ground-truth-trained model (shared with C1 and C2) is evaluated on every draw. Repeated draws make it possible to separate the effect of **corruption severity** from the **random sampling variation** of any one particular corrupted test set. The number of draws per severity (`D-14`) and the numerical seeding scheme for corruption draws, including whether a draw's source assignment is reused across severity levels (`D-15b`; Section 8.2.3), are decided together and are **deferred** with C4 (Section 14.3).

---

## 8. Artificial corruption methodology

**[DEFERRED from Release 1.0]** C4, C5, the residual bank and artificial corruption are not part of Release 1.0 (Section 1.4). The methodology below, including the resolved decisions `D-06a`, `D-15a` and `D-18`, is retained unchanged for a later release. The residual definition of Section 8.2.1 is still used in Release 1.0 to report pose-estimation error (Section 5.4).

### 8.1 Principles **[ESTABLISHED]**

- C4 and C5 use synthetic pose corruption.
- Corruption is applied to **ground-truth** poses in the 12-joint primary representation.
- Corruption is derived from realistic error patterns, measured as RTMPose residuals against ground truth.
- **Residuals come from the fitting subset only.** Residuals from the validation subset and the official test partition are **never** used to estimate, calibrate or select the corruption distribution or its severity levels (`D-10`, resolved). This remains true in the final refitting stage. Although C5's final model is trained on all 1,258 training videos, the corruption model applied to them is the one derived from the fitting subset (Section 4.4, Stage B).
- C4 evaluates a ground-truth-trained recogniser on corrupted ground-truth test poses.
- C5 uses corrupted ground-truth pose augmentation during training, and estimated poses during testing.

**Rationale for using the fitting subset only.** This is a conservative choice. The validation subset is used for model selection, and the test partition is used for final evaluation. Keeping both entirely separate from corruption design ensures that neither has influenced the error model that C4 and C5 depend on, so neither can contribute to an optimistic bias in their results.

### 8.2 Proposed procedure **[PROPOSED]**

1. Run RTMPose on the **fitting subset** and map the output to the 12-joint primary representation (Sections 5–6).
2. Compute residuals as defined in Section 8.2.1 (`D-06a`) and store them in the residual bank described in Section 8.2.2 (`D-18`).
3. Generate corruption by **resampling measured, contiguous whole-pose residual sequences** from the bank (`D-15a`, resolved in v0.10; Section 8.2.3). No parametric error model is fitted. The candidate families considered were independent per-joint Gaussian or empirical distributions, models with x–y correlation, models with temporal correlation, models with outliers or left/right swaps, and resampling of measured sequences.
4. Define a set of severity levels, for example by scaling the fitted error model (`D-16`).
5. **C4:** apply corruption at each severity level to ground-truth test poses, using multiple fixed, recorded corruption draws (Section 7.4, `D-14`). The seeding scheme is `D-15b` (deferred).
6. **C5:** apply corruption stochastically to ground-truth training poses during training, with an augmentation probability and severity range to be decided (`D-17`). The augmentation settings are chosen without reference to C5 validation or test performance.

#### 8.2.1 Residual definition (`D-06a`, resolved in v0.9) **[ESTABLISHED]**

For video *v*, frame *t* and primary joint *j*, with ground-truth position *p* and estimated position *p̂* in **original-image pixel coordinates**, after the Penn Action → COCO mapping (`D-09`, `D-11`):

**r**<sub>v,t,j</sub> = (p̂<sub>v,t,j</sub> − p<sub>v,t,j</sub>) / s<sub>v</sub> = û<sub>v,t,j</sub> − u<sub>v,t,j</sub>

Here *s*<sub>v</sub> is the video's D-12 scale and *u* = (p − c<sub>v</sub>)/s<sub>v</sub> is the D-12-normalised coordinate (Section 9.4.1).

- **Signed x and y components are kept separately.** No reduction to a single distance is made when storing residuals.
- **Source:** the **fitting subset only** (`D-10`).
- **Eligible entries:** the ground-truth joint is **visible** and **not a corner placeholder** (`D-07a`), **and** the estimate is **valid and not imputed** (validity checks of `D-34a`, Section 5.5.4).
- **Reporting:** pose error is reported as the Euclidean norm ‖**r**‖ in `s_v` units. Pixel error is given as descriptive supplementary information. The PCK reference scale is `s_v`; the thresholds and AUC are defined in Section 5.4.1 (`D-06b`).
- **Relationship to D-12:** because **r** is the error in the D-12-normalised space the recogniser receives, adding a residual in that space is identical to adding **r** · s<sub>v</sub> in pixels before normalisation. This satisfies the condition under which corruption and normalisation can be applied in either order (Section 9.4.3).
- **Same units everywhere:** the same definition applies in every video and condition.

**No residual distribution has yet been measured.** RTMPose has not been run on Penn Action, so the structure of real errors (per-joint spread, bias, x–y correlation, correlation between joints, persistence over time, differences between videos) is still unknown.

#### 8.2.2 Residual bank and visibility (`D-18`, resolved in v0.9) **[ESTABLISHED]**

- **Not conditioned on target visibility.** Corruption is applied to a target pose without regard to the target's ground-truth visibility. This needs no test-set visibility in C4, and it mirrors the estimator, which has no access to visibility.
- **Measured residuals only.** The residual bank stores only **genuinely measured** residuals: eligible entries as defined in Section 8.2.1. Each entry is stored with an **availability mask** that marks where a measured residual exists.
- **Three kinds of value are distinguished:**
  - *measured residuals*: real estimator errors at visible, non-placeholder ground-truth joints with valid estimates. Only these enter the bank.
  - *temporally interpolated values*: invented values filling gaps between measured residuals. They are smoother than real errors and would probably understate errors during occlusion.
  - *values borrowed from other fitting videos*: real errors, but taken from a different video and pose, which breaks the consistency between joints.

  Interpolated and borrowed values are **not** stored as measured residuals. Under `D-15a` (Section 8.2.3), neither is used when corruption is applied.
- **Gap handling and sequence sampling:** resolved under `D-15a` (Section 8.2.3). Wrap-around of a shorter source sequence is not used.
- **Training evidence on missing data** (ground-truth side only): 76.8% of primary-joint entries in the training partition have a visible, non-placeholder ground truth. Only 21.5% of frames have all 12 primary joints visible, so restricting the bank to fully observed frames would be impractical and biased by class. Missing data on the estimator side is unknown until inference.
- **Limitation:** errors at occluded joints are never measured, so the corruption may understate them (Section 12).

#### 8.2.3 Corruption sampling (`D-15a` resolved in v0.10; `D-15b` deferred)

**D-15a (resolved in v0.10) [ESTABLISHED].** Corruption is generated by **non-parametric resampling of measured, contiguous whole-pose residual sequences**. No parametric error model is fitted, and no Gaussian or independence assumption is made. This is a documented method; it has **not** yet been implemented or run.

**Bank.** For each video *v* in the fitting subset (`D-02`): the residuals **R**<sub>v</sub> (T<sub>v</sub> frames × 12 joints × 2 signed components, in `s_v` units; `D-06a`) and the availability mask **M**<sub>v</sub> (T<sub>v</sub> × 12; true only where a measured residual exists, `D-18`).

**Eligible sources for a target video τ:** S(τ) = the fitting-subset videos *v* with *v* ≠ τ and at least one measured residual, listed in ascending video-identifier order. A video is therefore never its own source (no source–target overlap). Videos with no measured residual, such as video 1516, are never sources.

**Sampling for a target of T frames,** given a random generator *g* supplied for that sampling event (the seeding scheme is `D-15b`):
0. **Fail fast if there is no eligible source.** If S(τ) is empty, sampling **stops with an error** for that target and the run is not continued. No empty, partial or uncorrupted sequence is substituted silently.
1. **Single window (preferred).** Let L = the members of S(τ) with T<sub>v</sub> ≥ T, in ascending identifier order. If L is not empty:
   - draw *i* = *g*.integers(0, |L|) and take *v* = L[*i*];
   - draw the offset *o* = *g*.integers(0, T<sub>v</sub> − T + 1);
   - take **E** = **R**<sub>v</sub>[*o* : *o* + T] and **A** = **M**<sub>v</sub>[*o* : *o* + T].

   There is no seam.
2. **Concatenation (only if no eligible source has at least T frames).**
   - Draw a permutation P = *g*.permutation(S(τ)) of the identifier-ordered list.
   - Take sources in the order of P. Append each source's **whole** sequence, starting at its first frame.
   - When the accumulated length reaches or exceeds T, **trim the last appended source from its end**, keeping only its first (T − length accumulated before it) frames.
   - If P is exhausted before T frames are reached, draw a new permutation of S(τ) with the same generator and continue. A source is therefore reused only after every eligible source has been used once in the current pass.
   - **Seam positions** are the target frame indices (other than 0) at which a new source begins.
3. **Application (G0 gap handling).** For each frame *t* and joint *j*:
   - **ũ**<sub>t,j</sub> = **u**<sub>t,j</sub> + *k* · **E**<sub>t,j</sub> if **A**<sub>t,j</sub> is true;
   - otherwise **ũ**<sub>t,j</sub> = **u**<sub>t,j</sub>: **no residual is added where no measured residual is available**.

   Here **u** is the D-12-normalised ground-truth pose (after `D-07b`) and *k* is the severity multiplier (`D-16`, deferred). Whether a C5 training example is corrupted, and at which severity, is `D-17` (deferred).

**Guarantees.**
- **No wrap-around:** a source is never read past its end.
- **No fabricated values:** only measured residuals are added; no interpolated or borrowed values (`D-18`).
- **No source–target overlap.**
- **No validation or test residuals:** the bank comes from the fitting subset only (`D-10`).
- **The target contributes only its length and its own ground-truth pose.** No target labels, visibility or results are used.

**Logging (for every sampled target).** The target identifier and length; the case used (single window or concatenation); the source identifiers in order; the offset (single window); the seam positions (concatenation); the coverage (fraction of the T × 12 entries with a measured residual); the severity *k*; and the seed identifier under the `D-15b` scheme.

**D-15b (deferred with C4 and C5): numerical seeding scheme.** How generators are seeded for C4 draws and C5 augmentation, including whether a C4 draw's source assignment is reused across severity levels, is decided together with `D-14` (number of draws). It is not fixed here.

**Measurements planned after Penn Action inference (descriptive; fitting subset only; none has been run):**
- **E2:**
  - bank coverage overall, per joint and per action;
  - the distribution of gap lengths, combining ground-truth and estimator gaps;
  - how often seams occur, simulated over fitting-video lengths;
  - how often a corrupted joint switches between corrupted and uncorrupted frames.
- **E3 (the realism check of Section 8.3):** leave-one-video-out within the fitting subset. At measured entries only, compare synthetic and real residuals:
  - per-joint |**r**| quantiles;
  - lag-1 autocorrelation;
  - the distribution of frame-to-frame changes;
  - left/right partner correlation.

  E3 cannot evaluate behaviour inside gaps, where real errors are unmeasurable.

**Assumption (unverified):** Penn Action's frame rate is not recorded in the annotations. Transplanting residual sequences between videos assumes that a frame is a comparable time step across videos.

**Limitations:**
- **G0 under-corrupts:** joints without a measured residual are left uncorrupted. On the ground-truth side alone, about 23% of primary-joint entries have no measured residual (Section 8.2.2), and estimator-side gaps will add to this. C4 may therefore be milder than real estimation error, especially at occluded joints.
- A corrupted joint can switch back to its ground-truth position at the edges of a gap.
- When the target is longer than every source, the single-window rule favours long source videos, and concatenation introduces seams.

### 8.3 Realism check **[PROPOSED]**

As a descriptive diagnostic, which does not change the conditions, the distribution of synthetic residuals can be compared with that of real RTMPose residuals **within the fitting subset**. Comparing C4 and C2 performance at the end of the study is a reported outcome. It may **not** be used to retune the corruption model after test results are seen.

### 8.4 Unresolved questions **[DEFERRED from Release 1.0]**

- *(The corruption family, gap handling and sequence sampling are now resolved: `D-15a`, Section 8.2.3.)*
- The numerical seeding scheme for corruption sampling (`D-15b`), decided together with `D-14`.
- The number and definition of severity levels (`D-16`).
- The augmentation probability and severity schedule for C5 (`D-17`).
- The number of C4 corruption draws per severity (`D-14`).
- *(Whether corruption accounts for joint visibility is now resolved: `D-18`, Section 8.2.2.)*

---

## 9. Downstream action-recognition models

### 9.1 Planned model families **[ESTABLISHED]**

| Model | Role | Input form | Release 1.0 |
|---|---|---|---|
| Majority-class baseline | Lower bound; chance-level reference given class imbalance | None (uses training label distribution only) | **Included** |
| Logistic regression | Linear classical model | Fixed-length per-video feature vector built from the 12-joint representation (`D-19`) | **[DEFERRED]** |
| Random forest | Non-linear classical model | Fixed-length per-video feature vector built from the 12-joint representation (`D-19`) | **[DEFERRED]** |
| Small temporal CNN | Model that operates over time | Sequence of 12-joint coordinates resampled to 64 frames (`D-20`) | **Included: primary learned model** (Section 9.5) |

### 9.2 Model selection and consistency across conditions **[ESTABLISHED]**

- The same model families and architectures are used in every condition.
- **Hyperparameters, and the training duration where applicable, are selected on C1 ground-truth validation data only, then frozen across all five conditions** (Section 4.4).
- No condition is tuned independently in the primary experiment.
- Condition-specific tuning may appear only as a labelled secondary analysis.
- **Final models are reinitialised and trained from scratch on the full official training partition** (1,258 videos) with the frozen settings. The temporal CNN uses the frozen epoch count, without validation-based early stopping (Section 4.4, Stage B; `D-33`, resolved).
- Recogniser inputs contain **joint coordinates only**. RTMPose confidence scores are not used as inputs (Section 5.3; `D-23`, resolved).

### 9.3 Unspecified details **[OPEN]**

- *(Temporal CNN architecture, tuning procedure and temporal preprocessing are now resolved: `D-21`, `D-22`, `D-20`, Section 9.5.)*
- *(Pose normalisation is now resolved: `D-12`, Section 9.4.)*
- *(Representation of invisible ground-truth joints in model input is now resolved: `D-07b`, Section 5.5.3.)* Visibility flags are never inputs, and ground-truth visibility is never applied to estimated poses (`D-07a`).
- *(Representation of invalid RTMPose keypoints in model input is now resolved: `D-34a` in v0.10 and `D-34b` in v0.13, Section 5.5.4.)*
- Feature engineering for classical models, such as summary statistics over time, velocities or joint angles (`D-19`, deferred with those models).
- *(Class-imbalance handling is now resolved: `D-24`, Section 9.5.)*

### 9.4 Pose-coordinate normalisation (`D-12`, resolved in v0.7) **[ESTABLISHED]**

#### 9.4.1 Primary representation

Recogniser inputs use **per-video bounding-box normalisation** of the 12-joint primary representation (Section 6; mapping per `D-09` and `D-11`). For each video *v*, using that video's **valid** ground-truth bounding boxes:

- **Centre** `c_v`: the median, over valid boxes, of the box centres `((x1 + x2) / 2, (y1 + y2) / 2)`.
- **Scale** `s_v`: the median, over valid boxes, of the box diagonals `sqrt((x2 − x1)² + (y2 − y1)²)`. The **same scale is used for x and y**, so body proportions and angles are preserved.
- **Transform:** `normalised_joint = (joint_coordinate − c_v) / s_v`.

What counts as a valid box, and the fallback for a video with no valid box (image centre and image diagonal), are defined by `D-05` (resolved in v0.8; validity rule amended in v0.9; Section 5.2.2).

Rules:

1. **Identical across conditions.** The transform depends only on the video's ground-truth boxes. It is never computed directly from joint coordinates (ground-truth or estimated). The same per-video transform is therefore used in C1–C5. The boxes themselves are inferred to be derived from the visible ground-truth joints (Section 5.2.1), so the transform indirectly reflects the extent of the visible ground-truth pose, identically in every condition.
2. **Within-video movement is preserved.** There is **no** per-frame recentring, per-frame rescaling, rotation alignment or mirroring.
3. **No parameters fitted across videos.** Each video is normalised using only its own boxes. Nothing is fitted on the training partition, so nothing is refitted in Stage B, and nothing is estimated from the test partition.

**Supporting evidence** (empirical findings, training partition only, 1,258 videos; no test data used):

- The per-video median box height ranges from 77 px to 294 px (5th to 95th percentile), a ratio of about 3.8. Raw pixel coordinates would therefore mix in large differences in subject scale.
- Within videos, the box diagonal is the most stable box measure: median coefficient of variation 0.076, against 0.117 for box height and 0.151 for box width.
- All four torso joints are visible in a median of only 36% of frames per video. A body-centred reference would often depend on invisible ground-truth coordinates, which are unreliable (Section 5.5.1).

#### 9.4.2 Bounding boxes as supplied oracle information

Ground-truth bounding boxes are **supplied oracle information** in this study's design (Section 5.2). At test time, each test video is normalised using **that test video's own ground-truth boxes**. This uses the same box information that is already given to the pose estimator in C2, C3 and C5. It does **not** fit any model parameters, and it does **not** use action labels, other test videos or test results. However, the boxes **carry inferred ground-truth pose information**: the overall extent, centre and scale of the visible ground-truth joints (Section 5.2.1). Because the normalisation uses per-video medians rather than each frame's box, this information enters only in aggregated form, and identically in every condition. This use of the boxes is covered by the documented `D-05` exception to `D-07a` rule 4 (Section 5.5.2). As with box-based cropping, this makes the setting optimistic relative to a fully automatic pipeline (Section 12).

#### 9.4.3 Processing order **[PROPOSED]**

The proposed order of preprocessing steps is listed below. Where a step depends on an open decision, its content, and if necessary its position, will be confirmed when that decision is made.

1. **Joint mapping** to the 12-joint primary representation (`D-09`, `D-11`).
2. **Unreliable coordinates:** corner placeholders in ground-truth poses (`D-07b`, resolved in v0.9; ground-truth poses only; Section 5.5.3) and RTMPose invalid keypoints (`D-34a` and `D-34b` resolved; estimated poses only; Section 5.5.4). This step is placed before normalisation so that placeholder or sentinel locations are dealt with before they are treated as image positions.
3. **Corruption** (C4 and C5 only, so not used in Release 1.0; `D-15a` and `D-18` resolved, Sections 8.2.2–8.2.3; `D-14`, `D-15b`, `D-16` and `D-17` deferred).
4. **Per-video normalisation** (`D-12`, this section).
5. **Temporal preprocessing** (`D-20`, resolved in v0.11: resampling to 64 frames; Section 9.5.1). Corruption is placed before this step because the residual sequences resampled under `D-15a` (Section 8.2.3) are defined at the original frame rate.
6. **Feature construction and any data-fitted standardisation** (Release 1.0: none for the temporal CNN; classical-model features `D-19` deferred; Section 4.4, Stage B, item 9).

**Corruption and normalisation.** The normalisation is a per-video translation plus a uniform scaling. If a corruption residual `e` is expressed in units of the same per-video scale `s_v`, then adding `e · s_v` in pixel space before normalisation gives exactly the same result as adding `e` after it: `((p + e · s_v) − c_v) / s_v = (p − c_v) / s_v + e`. In that case the two steps can be applied in either order. **This equivalence holds only when corruption is expressed in compatible per-video scale units.** It does not hold in general, for example for residuals expressed in pixels or in a per-frame scale. *(Updated in v0.9.)* Residuals are now expressed in units of `s_v` (`D-06a`, resolved; Section 8.2.1), so this condition is met for corruption built from them. The corruption method adopted under `D-15a` (Section 8.2.3) resamples residuals in these units, so the equivalence holds for it.

#### 9.4.4 Pre-registered sensitivity analysis S1 (secondary) **[DEFERRED from Release 1.0]**

- **Representation:** per-frame **hip-midpoint centring** with a **per-video body scale**.
- **Computed from the pose actually supplied to the model:** ground truth in C1, estimated poses in C2, C3 and C5 testing, and corrupted ground truth in C4. A reference derived from ground truth is **never** applied to estimated poses, consistent with `D-07a` rule 4.
- **Timing:** run only **after the primary analysis is complete**, with all primary settings frozen (no retuning). It is reported as a secondary analysis and does not replace the primary result.
- **Purpose:** to test whether conclusions depend on the coordinate representation. Under S1, estimator error in the hip joints also shifts the reference point, so differences between S1 and the primary result are themselves informative.
- **Not yet specified, and not implemented:** the exact body-scale definition, and the handling of frames where the hip joints are invisible or invalid. These will be fixed before S1 is run, consistently with `D-07b` (resolved in v0.9), `D-34a` (resolved in v0.10) and `D-34b` (resolved in v0.13).

### 9.5 Release 1.0 recogniser specification (resolved in v0.11) **[ESTABLISHED]**

#### 9.5.1 Input and temporal preprocessing (`D-20`)

- **Input:** the 12 primary joints after the D-07b (ground truth) or D-34 (estimates) handling and the D-12 per-video normalisation, giving 24 channels per frame (x and y of each joint, in the canonical primary order of Section 6.2: COCO keypoints 5–16). **Coordinates only:** no confidence scores (`D-23`), no visibility flags (`D-07a`), no velocities and no other derived features.
- **Fixed length by resampling:** every sequence of N frames is resampled to **T = 64** frames by linear interpolation in time, separately for each coordinate. The sample positions are t<sub>k</sub> = k · (N − 1) / 63, for k = 0, …, 63, on the original frame index scale. A single-frame sequence is repeated. 64 is close to the median training length (57 frames; range 18–657, training partition), so most sequences change length only modestly.
- **Order:** resampling is the last preprocessing step, after normalisation (Section 9.4.3). It is identical in every condition.
- **No data augmentation** in Release 1.0, and **no data-fitted input standardisation**. D-12 already places coordinates on a common scale. The only quantity fitted on training data is the class weighting (Section 9.5.3).
- **Assumption:** frames are treated as comparable time steps across videos (Section 12).

#### 9.5.2 Architecture (`D-21`)

A deliberately small one-dimensional temporal convolutional network:

| Layer | Specification |
|---|---|
| Input | 24 channels × 64 frames |
| Block 1 | Conv1d (24 → 64 channels, kernel 5, padding 2, no bias) → BatchNorm → ReLU → Dropout (*p*) → MaxPool (2) |
| Block 2 | Conv1d (64 → 128, kernel 5, padding 2, no bias) → BatchNorm → ReLU → Dropout (*p*) → MaxPool (2) |
| Block 3 | Conv1d (128 → 128, kernel 5, padding 2, no bias) → BatchNorm → ReLU → Dropout (*p*) |
| Pooling | Global average over time |
| Output | Dropout (*p*) → Linear (128 → 15 classes) |

About **133,000 parameters** (133,135 by direct count). The architecture is fixed; only the hyperparameters in Section 9.5.4 are selected. The same architecture is used in every condition.

#### 9.5.3 Training (`D-24`, `D-25`)

- **Loss:** cross-entropy with **class weights** w<sub>c</sub> = N / (K · N<sub>c</sub>), where N is the number of training videos in that run, K = 15 is the number of classes and N<sub>c</sub> is the number of training videos of class *c*. The weights are computed from the training labels of each run: the fitting subset in Stage A, the full training partition in Stage B. This is a data-fitted step, refitted in Stage B as Section 4.4 item 9 requires. **Rationale:** the primary metric, macro-F1, weights every class equally, and training class sizes range from 40 to 135 videos.
- **Optimiser:** AdamW with a **constant learning rate** (no schedule), so that an epoch count selected in Stage A means the same thing in Stage B. Batch size 32. Training videos are shuffled each epoch by a seeded generator.
- **Seeds (`D-25`):** three seeds, **0, 1 and 2**. A seed controls weight initialisation, data order and dropout. The same three seed values are used in Stage A and Stage B, and for C1/C2 and C3. Seeding and determinism follow Section 11.3. Three seeds give a first indication of training variability; they **do not establish** seed stability (Section 12).
- **Majority-class baseline:** predicts the most frequent class in the training set of the run. It has no hyperparameters or seeds.

#### 9.5.4 Model selection on C1 validation (`D-22`)

- **Search:** a full grid of **8 configurations**: learning rate ∈ {0.001, 0.003} × weight decay ∈ {0.0001, 0.001} × dropout *p* ∈ {0.1, 0.3}.
- **Stage A selection runs:** each configuration is trained with each of the 3 seeds on **ground-truth poses of the fitting subset** (1,070 videos) for at most **150 epochs**. Macro-F1 on **ground-truth poses of the validation subset** (188 videos) is recorded every 5 epochs (epochs 5, 10, …, 150). That is 24 runs in total.
- **Selection rule:** choose the configuration and epoch count *E* with the highest **mean validation macro-F1 across the 3 seeds**. Ties are broken by the smaller *E*, then the smaller learning rate, then the smaller weight decay, then the smaller dropout.
- **Frozen settings:** the selected configuration and *E* are recorded in a versioned configuration file before Stage B, and then used unchanged in every condition (Section 4.4).

#### 9.5.5 Validation representation across C1, C2 and C3

| Condition | Stage A (fitting → validation) | Stage B (all 1,258 training videos → test) |
|---|---|---|
| **C1** | Trained on ground truth (fitting); evaluated on **ground-truth** validation poses. **This is the only result used for selection.** | One model per seed trained on ground truth for *E* epochs; tested on ground-truth test poses |
| **C2** | The C1 Stage A models evaluated on **estimated** validation poses: **descriptive only** | The **same** final models as C1; tested on estimated test poses |
| **C3** | Trained with the frozen settings on **estimated** poses (fitting); evaluated on estimated validation poses: **descriptive only** | One model per seed trained on estimated poses for *E* epochs; tested on estimated test poses |

C2 and C3 validation results are logged but **never** used to change any setting (`D-13`). In Stage B there is no validation monitoring and no early stopping (`D-33`).

*Clarified in v0.14 (Section 9.5.8):*
- The C2 Stage A result is obtained by deterministic reruns of the selected C1 configuration to *E*. Each rerun must reproduce the recorded state hash and ground-truth validation macro-F1 exactly (`D-41`).
- C3 Stage A models are evaluated only at *E* (`D-43`).
- Both descriptive evaluations run only after the selection record has been committed.

#### 9.5.6 Comparable budgets across conditions

C1/C2 and C3 use the same architecture, frozen hyperparameters, epoch count *E*, batch size, optimiser, class-weighting rule, preprocessing pipeline and seed values. The only differences are the pose source used for training and testing.

#### 9.5.7 Freeze before test evaluation

Before any test label or test pose output is opened:
- the Stage A selection record and the Stage B configuration are committed to Git;
- all Stage B models are trained;
- the code commit is recorded.

Test labels and test pose outputs are read **only** by the final evaluation step, which runs once on the frozen models (Section 4.3).

*Clarified in v0.14:* within Stage A, the selection record is committed **before** any C2 or C3 descriptive evaluation is run (`D-41`, Section 9.5.8). The bootstrap seed value (`D-45`) is also fixed and committed before any test-partition output is opened.

#### 9.5.8 Implementation conventions (`D-36` to `D-45`, recorded in v0.14) **[ESTABLISHED]**

These conventions fill details that Sections 9.5.1–9.5.7 and 10.1–10.7 leave unspecified. They were fixed **before any recogniser was trained** and before any Stage A, Stage B, validation or test result existed. They are **clarifications and implementation conventions**. They do not change any decision resolved in v0.13 or earlier, and they apply identically to every condition and stage. The labels I-1 to I-7 and G-1 to G-3 used during their review are given in brackets.

**D-36: Training device and determinism (I-1).**
- **Settings:** all recogniser training and evaluation run in FP32, with:
  - `torch.use_deterministic_algorithms(True)`;
  - cuDNN deterministic on and cuDNN benchmark off;
  - TF32 off for both cuDNN and matrix multiplication;
  - the environment variable `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before CUDA is initialised;
  - no data-loading worker processes.
- **Preferred device:** the project GPU.
- **Deterministic device qualification, before Stage A:**
  - A short training run (at least five epochs, so that the first five-epoch state hash is included) is repeated twice with identical configuration, seed and data. The SHA-256 of the model state and the **training-only metrics** (for example per-epoch training loss and training accuracy) must be **bit-identical** between the two repetitions.
  - The qualification uses fitting-subset inputs only. It **must not compute or inspect any validation or test metric**, so it cannot inform model selection.
- **Fallback, decided in advance:**
  - If the GPU fails qualification, or deterministic mode raises an error for a required operation, the same qualification is repeated on the CPU with **one thread**.
  - If the CPU also fails, the work **stops**. Nondeterministic results are never accepted silently, and any continuation requires a dated protocol amendment.
- **One device throughout:** the qualified device is recorded and fixed before Stage A. It is then used unchanged in every experimental stage and condition: Stage A (C1, C2 and C3), Stage B and the final evaluation. The device never changes between stages or conditions.
- **Provenance:** every run records the device, and the PyTorch, CUDA, cuDNN, NumPy, SciPy and scikit-learn versions, in addition to the items in Section 11.2.

**D-37: Macro-F1 convention (I-2).** Macro-F1 is averaged over **all 15 classes**, always using the fixed label set 0–14. A class that is never predicted has precision, and therefore F1, set to **0** (`zero_division = 0`). Accuracy is the ordinary proportion of correctly classified videos. Both are computed per video (Section 10.1). The same convention is used for Stage A selection, descriptive results and the bootstrap (Section 10.7).

**D-38: Last partial batch (I-3).** The last incomplete batch of each epoch is kept (`drop_last = False`), so every training video is used in every epoch. With batch size 32, an epoch is 34 optimiser steps in Stage A (1,070 videos) and 40 in Stage B (1,258 videos). This difference follows from `D-33` and is covered by the limitation in Section 12.

**D-39: Initialisation, optimiser and normalisation defaults (I-4).**
- **Defaults:**
  - PyTorch's default parameter initialisation;
  - PyTorch's default BatchNorm settings, with evaluation in inference mode, using running statistics and no gradients;
  - AdamW's default settings apart from the learning rate and weight decay selected under `D-22`.
- **Weight decay** applies to **all** parameters, including biases and BatchNorm parameters.
- **Not used:** gradient clipping, learning-rate warm-up, learning-rate schedules, label smoothing and mixed precision.

**D-40: Weighted-loss reduction (I-5).** The class-weighted cross-entropy of `D-24` is computed as PyTorch's standard weighted cross-entropy with `reduction = "mean"`. Each batch's loss is the weighted sum of the per-video losses divided by the sum of the weights of the videos in that batch.

**D-41: Stage A C2 evaluation by deterministic rerun (I-6).**
- **During Stage A:** the SHA-256 of the model state is recorded at every five-epoch evaluation point of every C1 run. No checkpoint needs to be kept.
- **After selection:** the selected configuration is retrained to the selected epoch *E* for each of the three seeds. Each rerun must reproduce **exactly** the recorded state hash at *E* and the recorded ground-truth validation macro-F1 at *E*. Only then are the rerun models evaluated on estimated validation poses, giving the descriptive C2 result (Section 9.5.5).
- **If a rerun does not reproduce exactly,** the work stops. The cause is investigated before anything further is run.
- **Commit order:** the Stage A selection record is **committed to Git before any C2 or C3 descriptive evaluation** is run. This provides time-stamped evidence that neither result could have influenced selection (`D-13`).

**D-42: Storage of experiment outputs (I-7).**
- **Outside Git:** experiment outputs are stored under `C:\datasets\penn-action\experiments\release1\`, alongside the dataset. They include per-run logs, per-epoch metrics, per-video predictions, state hashes and the Stage B model checkpoints. Each output folder has a SHA-256 manifest and is protected against overwriting.
- **In Git:**
  - the experiment configuration;
  - the Stage A selection record and the frozen Stage B configuration (Section 9.5.7);
  - aggregate tables;
  - compact provenance records that anchor each output folder's manifest hash.
- **Never committed:** derived pose data, per-video predictions and model weights (Section 13).

**D-43: C3 Stage A evaluation epoch (G-1).** In Stage A, C3 models are trained with the frozen settings for exactly *E* epochs and evaluated on estimated validation poses **only at *E***. They are not evaluated at the other five-epoch points.

**D-44: Ties and random-number streams (G-2).**
- **Ties:** a tie in the `D-22` selection rule means **exact equality of the unrounded float64 mean macro-F1 values**.
- **Random-number streams:** separate seeded random-number streams are used for weight initialisation, data ordering and the other stochastic operations (dropout). Evaluation passes therefore never alter the training random-number sequence.
- **Matched seeds:** with the same seed, comparable C1 and C3 runs start from **identical initial model states** and use **identical data ordering**. Their training videos are in the same identifier order, so only the pose source differs (Section 9.5.6). This is verified by tests.

**D-45: Bootstrap seed value (G-3) [RESOLVED in v0.15, Section 9.5.9].** The bootstrap of Section 10.7 is implemented with its seed as a configurable parameter. *(v0.14 text:)* the **value** of the seed is not yet chosen. It must be fixed and committed to Git **before any test-partition output is opened** (Batch E).

#### 9.5.9 Final-evaluation statistical conventions and provenance (`D-45` resolved, `D-46`, `D-47`; recorded in v0.15) **[ESTABLISHED]**

These conventions were fixed on 2026-11-28, **after** Stage A and Stage B were complete and committed (`0f69d21`) and **before** any test-partition output existed: no test frames had been checked, no test pose inference had been run, no test inputs had been built, and no test prediction or metric had been computed or inspected. No result of any kind informed them. They are clarifications: they do not change the hypotheses (H1, H2), the metrics (macro-F1 primary, accuracy secondary; `D-37`), the comparisons, the paired class-stratified bootstrap, B = 10,000, the 95% and Bonferroni-adjusted 97.5% intervals, the mean-of-seed-differences point estimate, or the separate reporting of seed variation (Section 10.7).

**D-45: Bootstrap seed (resolved).** The bootstrap seed is **20261128**, the date of this decision, following the date convention of the D-02 split seed (20261126). It is the only bootstrap seed used in Release 1.0: for H1, for H2 and for every per-condition summary. Because the resamples are a deterministic function of the seed, B and the ordered test labels, every condition, training seed and comparison uses the same resampled video identifiers (Section 10.3). The seed is recorded in the committed experiment configuration. The bootstrap functions still require it to be passed explicitly; they have no default.

**D-46: Seed-variation standard deviation.** The standard deviation of the three per-seed paired differences d<sub>s</sub> (Section 10.7, step 4) is the **sample standard deviation**, with divisor n − 1 (`ddof = 1`). The three seeds are treated as a sample from the distribution of training runs, and n − 1 is the conventional estimator of that distribution's spread; the divisor n would describe only the three observed values and, with n = 3, understate the spread by a factor of about 0.82. The standard deviation is always reported together with the three per-seed values and their range. It is descriptive and does not establish seed stability (Section 12). If a standard deviation of per-condition per-seed metrics is reported, it uses the same convention.

**D-47: Percentile interpolation.** Percentile intervals (`D-27`) are computed with **linear interpolation between order statistics** (Hyndman–Fan type 7; `numpy.percentile(..., method="linear")`), stated explicitly rather than taken from a library default. With B = 10,000, the 95% interval uses positions 249.975 and 9,749.025 of the sorted bootstrap values (0-indexed), and the 97.5% interval positions 124.9875 and 9,874.0125. At this B, the common alternative methods differ by less than one spacing between adjacent bootstrap values.

**Final-evaluation provenance rule.** Stage A and Stage B ran under protocol v0.14 with one protected implementation (protected tree `5af6d7db…`, implementation commit `5f2c9da`). Recording D-45 to D-47 and implementing the final evaluation necessarily change protected files, so the Stage A and Stage B code-identity gates no longer apply to the final evaluation. It instead requires:
- the Stage B record commit (`0f69d21`) and the training implementation commit (`5f2c9da`) to be ancestors of the evaluation commit, and the protected tree at `5f2c9da` to equal the one recorded in the selection record;
- the device, selection, C2, C3 and Stage B records to be byte-identical to their state at `0f69d21`;
- every protected file to be identical to `5f2c9da`, except an explicit list of allowed paths: this protocol, the experiment configuration, the bootstrap module, the experiment module and the final-evaluation module. In the experiment module only the protocol version, the configuration definition and the Stage B model loader may change; every other top-level definition must be unchanged. Test-input and final-evaluation modules may be added to the allowed list only by a reviewed, committed change;
- all six Stage B runs to be verified against the Stage B record: manifests, model-state hashes, configuration, seeds, epoch count, training-set size, absence of evaluation and early stopping, matched initial states for C1 and C3, and provenance consistent with the selection record;
- the evaluation's own code identity to be recorded.

The test videos are evaluated in sorted identifier order. Before any metric or bootstrap, the ground-truth and estimated test inputs must have identical, strictly increasing identifiers and identical labels.

Stage A and Stage B records keep their v0.14 provenance; they are not rewritten or relabelled.

*Added in v0.16 (D-01 complete):* the freeze record (schema 2) also binds the committed D-01 test-input record (its SHA-256, the cache manifest and file hashes, the identifier and label hashes, the membership hash and the count). The evaluation gate requires that record to be committed, unmodified and exactly as bound; the built-in loader then requires every cache file to match the record, the identifiers and labels to match the membership manifest, the input-producing code to match the hashes recorded at build time, and an exact rebuild from the label files and the RTMPose outputs to reproduce the cache, before loading the hashed bytes without pickle. This adds no methodological decision.

---

## 10. Evaluation metrics and statistical analysis

### 10.1 Metrics **[ESTABLISHED]**

- **Primary metric:** macro-averaged F1 over the 15 classes. It is chosen because it weights each class equally regardless of class frequency.
- **Secondary metric:** accuracy.
- Both metrics are computed at the **video level**: one prediction per test video.
- *Clarified in v0.14 (`D-37`, Section 9.5.8):* macro-F1 always averages over the fixed set of all 15 classes, and a class that is never predicted scores F1 = 0 (`zero_division = 0`). Accuracy is the ordinary proportion correct.

### 10.2 Training seeds **[ESTABLISHED / PROPOSED]**

- **[ESTABLISHED]** Training is repeated with **multiple random seeds** for each model and condition, with seeds shared across comparable conditions (Section 4.4).
- **[ESTABLISHED, v0.11]** Release 1.0 uses **three training seeds** (0, 1, 2) (`D-25`, Section 9.5.3). More seeds may be added in a later release, using the same procedure. The earlier proposal of five seeds is superseded for Release 1.0.
- For deterministic procedures where the seed has little or no effect, such as some logistic-regression solvers, this will be noted rather than reporting identical repeats as independent evidence.

### 10.3 Paired comparisons between conditions **[ESTABLISHED]**

All conditions are evaluated on the **same test videos**, so comparisons between conditions use **paired** evaluation. The planned bootstrap procedure for comparing conditions is:

1. resample test videos **with replacement within each action class**, a stratified bootstrap;
2. use the **same resampled video identifiers** for every condition in the comparison;
3. recalculate macro-F1 for each condition on each resample;
4. compute the **paired difference** in macro-F1 for each resample;
5. report the paired difference and its confidence interval.

The number of resamples (`D-26`) and the interval method (`D-27`) are now resolved (Section 10.7).

### 10.4 Sources of variability **[ESTABLISHED]**

Two sources of variability are kept **distinct**:

- **training-seed variability:** variation across models trained with different seeds;
- **test-video sampling variability:** uncertainty because the test set is a finite sample, estimated by the bootstrap.

**[PROPOSED]** Both are reported separately, for example a bootstrap confidence interval per seed alongside the spread across seeds. They are combined into a single interval only if a clearly specified combined procedure is adopted and documented in advance (`D-27`). *Release 1.0:* the pre-specified procedure is in Section 10.7. Its interval reflects test-video sampling only; seed variation is reported separately.

For C4, corruption-draw variability (Section 7.4) is a third source. It is reported separately in the same way.

### 10.5 Planned comparisons and multiple testing **[PROPOSED]**

- The family of planned confirmatory comparisons is pre-specified by hypotheses H1–H5. H6 is exploratory. *Release 1.0:* the planned comparisons are **H1 and H2** only; H3–H5 are deferred (Section 2.2).
- Multiple comparisons in Release 1.0: resolved (`D-28`, Section 10.7).
- Effect sizes (paired differences in macro-F1 with confidence intervals) are prioritised over significance tests alone.

### 10.6 Secondary and exploratory analyses

**[ESTABLISHED]**

- Per-class performance (per-class F1, confusion matrices) for each condition.
- Pose-estimation error by joint for the 12 primary joints (Section 5.4). During design this is computed on the fitting subset; the test partition is analysed only after all design decisions are frozen.
- Normalisation sensitivity analysis S1: per-frame hip-midpoint centring with a per-video body scale, run only after the primary analysis with primary settings frozen (Section 9.4.4, `D-12`). **[DEFERRED from Release 1.0]**

**[PROPOSED]** Exploratory analyses that are labelled as such:

- associations between joint errors and per-class performance (H6), which are correlational and not causal;
- the relationship between per-video pose error and recognition correctness;
- relationships between confidence scores and per-joint error (descriptive);
- breakdowns by camera viewpoint label;
- breakdowns by joint visibility;
- the exploratory head analysis (Section 6.3), if performed;
- condition-specific tuning (Section 4.4), as a secondary analysis.

*Release 1.0* reports per-class F1 and confusion matrices, per-joint pose error (Section 5.4.1) and the H6 analysis. The other exploratory items above are optional, and any that are reported will be labelled exploratory.

### 10.7 Release 1.0 statistical plan (resolved in v0.11) **[ESTABLISHED]**

**Planned comparisons (`D-28`).** Two, both on the temporal CNN with macro-F1 as the metric:
- **H1:** C1 versus C2;
- **H2:** C3 versus C2.

Each is reported as a paired difference in macro-F1 with a 95% interval. Because there are two planned comparisons, Bonferroni-adjusted 97.5% intervals are also reported. Conclusions rest on effect sizes and intervals, not on significance tests. Accuracy, per-class results, per-joint pose error and H6 are secondary or exploratory, with no multiplicity adjustment. The majority-class baseline is reported descriptively as a floor.

**Bootstrap (`D-26`).** The paired, class-stratified video-level bootstrap of Section 10.3, with **B = 10,000** resamples drawn from a fixed, recorded seed. The **same** resampled video identifiers are used for every condition and seed within a comparison. *(v0.14:)* the seed is a configurable parameter. *(v0.15, `D-45`, Section 9.5.9:)* the seed is **20261128**, fixed and committed before any test-partition output existed, and used for every comparison and per-condition summary.

**Intervals (`D-27`).** Percentile intervals. *(v0.15, `D-47`, Section 9.5.9:)* computed by linear interpolation between order statistics (`numpy.percentile(method="linear")`).

**Pre-specified procedure for three seeds:**
1. For seed *s* and comparison (A versus B), compute the per-seed difference d<sub>s</sub> = macro-F1(A, *s*) − macro-F1(B, *s*) on the full test set.
2. **Point estimate:** the mean of d<sub>s</sub> over the three seeds.
3. **Interval for test-video sampling:** on each bootstrap resample, compute d<sub>s</sub> for every seed on the same resampled videos and average them over the seeds. The 2.5th and 97.5th percentiles of these averages give the 95% interval (the 1.25th and 98.75th give the 97.5% interval).
4. **Seed variation, reported separately:** the three per-seed differences d<sub>s</sub>, their range and standard deviation (sample standard deviation, n − 1; `D-46`, Section 9.5.9), and the per-seed bootstrap interval for each seed.

**What the interval means.** It reflects uncertainty from the finite test set, with the three trained models held fixed. It does **not** include training-seed uncertainty. Three seeds are too few to estimate that reliably, so seed variation is shown separately and is not presented as evidence of stability (Section 12).

**Per-condition results:** for each condition, macro-F1 and accuracy are reported per seed and as the mean over seeds, each with a percentile bootstrap interval computed in the same way.

---

## 11. Reproducibility and experiment logging

### 11.1 Environment (recorded) **[ESTABLISHED]**

Recorded in `environment-info.txt` and `requirements.txt` at the time of writing:

- Python 3.11.9; PyTorch 2.15.0+cu134; CUDA 13.4;
- NVIDIA GeForce RTX 3060 Ti (8 GB), driver 617.42;
- Windows 11 Home (build 26300), 64-bit; pip 26.3;
- relevant libraries include NumPy 2.4.6, pandas 3.1.1, SciPy 1.17.1, scikit-learn 1.9.1, OpenCV 5.1.0.95, PyYAML 6.0.3, matplotlib 3.11.2 and seaborn 0.13.2.

**Note (updated in v0.11, `D-04`):** pose-estimation inference runs in a **separate, locked environment**, documented in `environments/rtmpose/` (lock file `requirements-rtmpose.lock.txt`; environment information `environment-info-rtmpose.txt`). It is deliberately **not** added to `requirements.txt`, which describes the main analysis environment only.

### 11.2 Proposed logging practice **[PROPOSED]**

For every run, record:

- the **stage** of the run: Stage A (selection: fitting + validation subsets) or Stage B (final refit, full training partition);
- the condition, model, seed, corruption severity and corruption-draw seed (if applicable);
- the full configuration file, stored under `configs/`;
- the **frozen hyperparameters and epoch count** selected on C1 validation, with a reference to the Stage A selection run that produced them;
- for Stage B runs: confirmation that the model was reinitialised and trained on all 1,258 training videos, the number of epochs actually run, and that no early stopping was applied;
- for C1, C2 and C4: the identifier of the **shared final model** evaluated, so that each evaluation can be traced to one model;
- the Git commit hash of the code used, and whether the working tree was clean;
- the identifiers and checksums of the split lists;
- the estimator variant, checkpoint checksum and joint-mapping version (for estimated-pose conditions);
- the identifier and version of the corruption model (for C4 and C5);
- Stage A validation metrics: those used for C1 selection, and any descriptive-only metrics for C2–C5;
- final test metrics, and per-video predictions to allow paired bootstrap analysis;
- wall-clock time and hardware.

Proposed repository locations, consistent with the existing structure:

- configurations in `configs/`;
- run records in `experiments/`;
- logs in `logs/`;
- model checkpoints in `checkpoints/` (not committed to Git);
- aggregated tables and figures in `results/tables/` and `results/figures/`.

*Superseded in part for Release 1.0 (v0.14, `D-42`, Section 9.5.8):*
- **Outside the repository:** run records, logs, per-video predictions, state hashes and model checkpoints are stored under `C:\datasets\penn-action\experiments\release1\`, with SHA-256 manifests and overwrite protection.
- **In Git:** configurations, selection and freeze records, aggregate tables and compact provenance records.

Every run also records the device and the PyTorch, CUDA, cuDNN, NumPy, SciPy and scikit-learn versions (`D-36`).

### 11.3 Determinism (general proposal; Release 1.0 governed by D-36)

- Seed all random number generators: Python, NumPy, PyTorch and scikit-learn.
- Record whether deterministic GPU algorithms were enabled.
- Acknowledge that complete bit-for-bit GPU determinism may not be achievable. Seed repetition (Section 10.2) is the primary safeguard.

*Superseded for Release 1.0 (v0.14, `D-36`, Section 9.5.8) **[ESTABLISHED]**:*
- **Settings:** deterministic algorithms are required, with FP32, cuDNN deterministic, benchmark off, TF32 off and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Qualification:** before Stage A, the device must pass a repeated short training run with bit-identical state hashes and training-only metrics; no validation or test metric is computed or inspected. If the GPU fails, the CPU with one thread is tested the same way. If both fail, the work stops.
- **One device:** the qualified device is used unchanged in every stage and condition.
- **Seed repetition** remains the safeguard for training variability. Determinism makes each individual run exactly reproducible.

### 11.4 Protocol versioning **[PROPOSED]**

This protocol is version-controlled. Any change after experiments begin is recorded as a dated amendment, with a justification, and it states whether the change was made before or after test results were seen.

---

## 12. Limitations and threats to validity

**Internal validity**

- **Ground-truth bounding-box crops** remove detection error, so the results likely underestimate the degradation that a fully automatic pipeline would show. The same oracle boxes are also used for pose normalisation (Section 9.4.2), so the recognisers never face errors in person localisation or scale.
- **Privileged, ground-truth-derived localisation:** the boxes are inferred to be derived from the visible ground-truth joints (Section 5.2.1). The estimator therefore receives the overall extent, centre and scale of the visible ground-truth pose through its crop, although not the position of each individual joint. Estimated-pose errors, and differences such as C1 versus C2, are therefore likely to be smaller than with a person detector. The findings concern **pose estimation under oracle-box conditions**, not a fully automatic person-detection pipeline. Because the same boxes are used in every condition, the comparisons between conditions remain internally consistent. This use is a documented exception to `D-07a` rule 4 (Section 5.5.2).
- **Camera motion in normalised coordinates:** per-video normalisation preserves within-video movement, but it cannot separate subject movement from camera panning. Camera motion therefore remains in the inputs. It is identical across conditions for a given video (Section 9.4).
- **Model selection on C1 only:** hyperparameters and training duration chosen on clean ground-truth data may not suit C3 and C5. Their primary-experiment performance may therefore understate what condition-specific tuning could achieve. The optional secondary analysis (Section 4.4) addresses this.
- **Ground-truth annotation noise:** Penn Action annotations are themselves imperfect, so "error" is measured relative to a noisy reference.
- **Invisible joints** do not have reliable ground-truth coordinates: some are corner placeholders, and the rest are plausible but often frozen (Section 5.5.1; corrected in v0.9). They are excluded from error measurement and corruption fitting (`D-07a`). As a result, estimator accuracy on occluded or out-of-frame joints is not measured against ground truth, and the corruption model is fitted only on visible joints, so it may understate errors at occluded joints (`D-18`). In recogniser inputs, corner placeholders are replaced by approximations (partner track or video centre), not recovered ground truth, and frozen invisible coordinates remain (`D-07b`). Both may affect ground-truth versus estimated-pose comparisons such as C1 versus C2.
- **Synthetic corruption fidelity:** the corruption model may not capture all properties of real estimator errors, such as temporal correlation, structured failures or left/right swaps. This limits how far C4 results generalise.
- **Release 1.0 scope (Section 1.4):** results come from **one** learned recogniser (a small temporal CNN), so they may not generalise to other recogniser families; H5 is deferred. Only **three** training seeds are used, so training-seed variability is shown but not reliably estimated. Without C4 and C5, Release 1.0 measures the effect of real estimation error but not a controlled severity curve or augmentation.
- **Fixed-length resampling:** resampling every video to 64 frames (`D-20`) compresses long videos and stretches short ones, which may blur fast movements in long sequences.
- **Under-corruption from G0 gap handling:** where no measured residual exists, no corruption is added (`D-15a`, Section 8.2.3). About 23% of primary-joint entries lack a measured residual on the ground-truth side alone (training partition), so C4 and C5 corruption may be milder than real estimation error, especially at occluded joints.
- **Comparable time steps (unverified assumption):** Penn Action's frame rate is not recorded in the annotations. Resampling residual sequences across videos, and temporal preprocessing (`D-20`), assume that frames are comparable time steps across videos.
- **Frozen hyperparameters transferred to a larger training set:** all hyperparameters, including the epoch count for the temporal CNN, are selected while training on ~85% of the training partition, then reused when refitting on 100%. The optimal values on the larger set may differ slightly. For example, the effective strength of regularisation can depend on the number of training samples, and the best training duration may change. No validation check is possible during refitting. This applies equally to all conditions.
- **Smaller corruption-fitting sample:** using the fitting subset only (~85% of training videos) gives slightly less data for estimating the error model, which is accepted in exchange for strict data separation.
- **Multiple sources of variance:** training seeds, corruption draws and test-set sampling all affect the precision of comparisons (Section 10.4).

**External validity**

- **A single dataset:** Penn Action contains mostly single-person, sports and exercise footage, so the conclusions may not transfer to other action domains, multi-person scenes or 3D settings.
- **A single estimator:** the results characterise one pretrained RTMPose configuration. Other estimators may produce different error patterns.
- **Restricted model families:** the recognisers are deliberately simple. Larger skeleton-based models, such as graph convolutional networks, may respond to pose error differently.

**Construct validity**

- **Joint-set reduction:** the primary representation uses 12 of Penn Action's 13 joints, and 12 of RTMPose's 17 keypoints. Head and facial information is excluded, which may disadvantage actions where head position is informative. This affects all conditions equally.
- **No confidence inputs:** excluding confidence scores keeps the inputs symmetric, but it means the study does not measure how much confidence-aware recognisers could mitigate estimation error.
- **Metric choice:** macro-F1 on 15 classes with modest per-class test counts may have wide confidence intervals.
- **Correlational joint analysis:** joint–class associations (H6) cannot establish causation.

---

## 13. Data handling and licensing considerations

**[ESTABLISHED]**

- Penn Action files, and any **derived annotations or estimated poses**, are **not redistributed** through this repository (consistent with `README.md`).
- The repository's `.gitignore` excludes `data/raw/`, `data/processed/`, `data/poses/`, `checkpoints/`, logs, model-weight files and common dataset or archive formats.
- Only code, configuration, documentation and aggregate results (tables and figures) are intended for publication.

**[OPEN]**

- The Penn Action terms of use must be read from the official dataset page and recorded here, including any citation requirement and restrictions on derived data (`D-29`).
- The licence and terms of the RTMPose/MMPose code and pretrained weights, and of the datasets those weights were trained on, must be checked and recorded (`D-30`).
- A licence for this repository's own code has not yet been chosen (`D-31`).
- The study will consider whether published figures may include dataset video frames, or only skeleton plots and aggregate statistics (`D-32`).

---

## 14. Decisions still requiring confirmation

### 14.1 Resolved decisions

| ID | Topic | Resolution |
|---|---|---|
| D-01 *(v0.9 label audit; completed v0.16)* | Dataset verification | Label level (v0.9): 2,326 label files; 15 actions; 13 joints; 1,258/1,068 split; known discrepancies as recorded (481/482 `dimensions` widths for 480-px frames, action names differing from the README, video 1865 with one box row fewer than its frames, video 1516 with no visible joints). Frame level: training 87,543 JPEGs in 1,258 folders (`manifests/frames-train-sha256.txt`, `1faf3f0ff7bb30df016a38233c3836872f63095c705dbb10b0611d9a08ed2d7c`); test 76,298 JPEGs in 1,068 folders (`manifests/frames-test-sha256.txt`, `b9efd23cfb5f331fefbe5c3e31ab197b8b80ea344b405746f13f1d8c6beb1868`; report `d01-frames-test.json`, `005a577a3814e0a9be1f50cf95c6459b80c1127a3cef53074886e5c8f84e8a7e`), every video passing (JPEG count equal to `nframes`; size consistent with `dimensions`). Official test membership `configs/inputs/release1-test-membership.json` (SHA-256 `177d2af2981685baae56739a09da163b4518314db29f2e4252db4b06bbbe2552`; `ids_sha256` `91bf4a94949c532807794c0fb6728bfa0666d9e04a2dad6b5a0218fa06d30480`). RTMPose-M test outputs `manifests/poses-rtmpose_m-test-sha256.txt` (`c0b6965fcb63d1bb4e55ca8418a2eb4e1c0819b9eb2f45b442d68d22d64e973a`; config `f27da50a81c3d3b5c426262118b9a030d15c9dbddccda7100b8cc0bcd07f6fff`, checkpoint `929f00f2d84764aa0297decf13a84556642e43cbf5fca8cfb16e7326d92dfd97`). Test-input cache `inputs/release1-test` (manifest `d402a65f07f7483d4fd529413baa1ee736fca837a8393f989cbc7963dec6fbd0`; `gt_test.npz` `fa84a32f612b06e3440dc95410b062a73e01fa731577f1f084a7a47c643849b5`, `est_test.npz` `7e61f78eb074b409032eb9ca6feb65112595a0a150fe825acce7400d20fcaf23`; labels `6de1b8338f1a51b7d7fe02cb7318752a64a6d001a1820da2e3d1a26f7e6039c1`), recorded in `configs/inputs/release1-test-cache.json` and verified by an exact rebuild. The SHA-256 of the test-inference wrapper `scripts/run_rtmpose_test.py` was not captured at inference launch: each output records the Git commit (`013b300`, with uncommitted changes) and the configuration and checkpoint hashes, and the wrapper calls the unchanged model-loading and inference functions of the frozen `scripts/run_rtmpose.py`. Its association with the run is inferred from its modification time (14:22:18 UTC) preceding the run start (14:23:22, local clock); its current hash, with that of `scripts/run_rtmpose.py`, was recorded afterwards in the test-cache record. Labels used only for input construction and integrity checks. |
| D-45 *(v0.14; resolved v0.15)* | Bootstrap seed value | **20261128** (the decision date, following the D-02 seed convention), the only bootstrap seed in Release 1.0, used for H1, H2 and every per-condition summary. Fixed after Stage B and before any test-partition output existed (Section 9.5.9). |
| D-46 *(v0.15, clarification)* | Seed-variation standard deviation | Sample standard deviation (n − 1, `ddof = 1`) of the per-seed paired differences, reported with the per-seed values and range; descriptive only (Sections 9.5.9, 10.7). |
| D-47 *(v0.15, clarification)* | Percentile interpolation | Linear interpolation between order statistics (Hyndman–Fan type 7; `numpy.percentile(method="linear")`) for every percentile interval (Sections 9.5.9, 10.7). |
| D-36 *(v0.14, clarification)* | Training device and determinism | FP32; `torch.use_deterministic_algorithms(True)`; cuDNN deterministic on, benchmark off; TF32 off; `CUBLAS_WORKSPACE_CONFIG=:4096:8`; no data-loading worker processes. GPU preferred. **Before Stage A**, the device must pass a short repeated training run (at least five epochs; fitting-subset inputs only) with bit-identical model-state SHA-256 and training-only metrics (for example per-epoch training loss and training accuracy); no validation or test metric is computed or inspected. If the GPU fails, the CPU with one thread is qualified the same way; if that also fails, work stops. The qualified device is fixed before Stage A and never changes between stages or conditions, including the final evaluation. Device and PyTorch, CUDA, cuDNN, NumPy, SciPy and scikit-learn versions are recorded for every run. Supersedes the **[PROPOSED]** Section 11.3 for Release 1.0 (Section 9.5.8). |
| D-37 *(v0.14, clarification)* | Macro-F1 convention | Macro-F1 averages over all 15 classes, always using the fixed label set 0–14; a never-predicted class scores F1 = 0 (`zero_division = 0`); accuracy is the ordinary proportion correct; computed per video. Used for selection, descriptive results and the bootstrap. Clarifies Section 10.1 without changing it (Section 9.5.8). |
| D-38 *(v0.14, implementation convention)* | Last partial batch | `drop_last = False`: every training video is used in every epoch (34 steps per epoch in Stage A, 40 in Stage B) (Section 9.5.8). |
| D-39 *(v0.14, implementation convention)* | Initialisation, optimiser and normalisation defaults | PyTorch default initialisation and BatchNorm settings (inference mode for evaluation); AdamW defaults apart from the `D-22` learning rate and weight decay; weight decay on all parameters, including biases and BatchNorm parameters; no gradient clipping, warm-up, learning-rate schedule, label smoothing or mixed precision (Section 9.5.8). |
| D-40 *(v0.14, implementation convention)* | Weighted-loss reduction | Standard weighted cross-entropy with `reduction = "mean"`: per batch, the weighted sum of losses divided by the sum of the batch's weights. Implements `D-24` without changing its weights (Section 9.5.8). |
| D-41 *(v0.14, clarification)* | Stage A C2 evaluation and commit order | Model-state SHA-256 recorded at every five-epoch point of every C1 Stage A run. The C2 descriptive result comes from deterministic reruns of the selected configuration to *E* for each seed, which must reproduce the recorded state hash and ground-truth validation macro-F1 at *E* exactly; otherwise work stops. The selection record is committed to Git before any C2 or C3 descriptive evaluation. Clarifies Sections 9.5.5 and 9.5.7 (Section 9.5.8). |
| D-42 *(v0.14, implementation convention)* | Storage of experiment outputs | Outputs (logs, per-epoch metrics, per-video predictions, state hashes, Stage B checkpoints) under `C:\datasets\penn-action\experiments\release1\`, outside Git, with SHA-256 manifests and overwrite protection. Committed: configurations, selection and freeze records, aggregate tables and compact provenance records anchoring each output manifest. Supersedes part of the **[PROPOSED]** Section 11.2 for Release 1.0 (Section 9.5.8). |
| D-43 *(v0.14, clarification)* | C3 Stage A evaluation epoch | C3 Stage A models are trained for exactly *E* epochs and evaluated on estimated validation poses only at *E* (Section 9.5.8). |
| D-44 *(v0.14, clarification)* | Ties and random-number streams | A `D-22` tie means exact equality of unrounded float64 mean macro-F1 values. Separate seeded random-number streams for initialisation, data ordering and other stochastic operations (dropout). Matched seeds give comparable C1 and C3 runs identical initial model states and identical data ordering, verified by tests (Section 9.5.8). |
| D-34b *(v0.13)* | RTMPose invalid keypoints: fallback imputation | Steps 2–4 **retained unchanged as pre-specified safety fallbacks**: step 2, when a keypoint is never valid in the video, copy the partner's estimated track only if it contains usable estimates after step 1 (at least one valid estimate); step 3, if the partner track is also entirely invalid, the per-video mean of the original valid estimated primary-keypoint observations (x and y averaged over valid joint-frame observations, before any imputation); step 4, if no primary keypoint is valid anywhere in the video, the image centre (video flagged, retained, reported). No ground-truth coordinates, visibility or box centres. **Evidence (E1, fitting subset only):** 20 of 885,516 primary keypoint observations invalid, in 7 videos; all handled by D-34a step 1; no video required steps 2–4. The complete four-step rule is frozen before any test-partition inference; test-partition E1 results are descriptive only and cannot change preprocessing (Sections 4.3, 5.5.4). |
| D-35 *(v0.11)* | Release 1.0 scope | Release 1.0 runs **C1, C2 and C3**, with one temporal CNN as the primary learned model plus a majority-class baseline, three seeds, paired video-level bootstrap intervals, pose-error analysis and per-class analysis. C4, C5, the residual bank, artificial corruption, logistic regression, random forest, H3–H5, S1, the head analysis and condition-specific tuning are **deferred, not removed**. Fixed before any pose inference, training or result. The research question, the C1–C5 definitions and all earlier resolved decisions are unchanged (Section 1.4). |
| D-03 *(v0.11)* | RTMPose variant | **RTMPose-M**, 256 × 192; configuration and checkpoint SHA-256 values as recorded in Section 5.1 and `docs/POSE_ESTIMATION_SETUP.md`. Rationale: a mid-sized official checkpoint, chosen before any Penn Action inference, that runs on the project's 8 GB GPU and is a standard top-down estimator. Other sizes were not evaluated; not tuned on Penn Action. Licensing remains D-30. |
| D-04 *(v0.11)* | Inference implementation | A separate, locked environment (`environments/rtmpose/`), not part of `requirements.txt`. One box per call (per-frame inference, no batching); flip test on; FP32; cuDNN benchmark off; deterministic on; TF32 off; file-path input; explicit `xyxy` boxes after D-05; all 17 keypoints and scores stored; a CPU cross-check on a sample. The YAML status fields are unchanged pending a separate, approved configuration change (Sections 5.1, 11.1). |
| D-20 *(v0.11)* | Temporal preprocessing | Each sequence is resampled to **64 frames** by linear interpolation at t<sub>k</sub> = k(N − 1)/63, as the last preprocessing step, identically in every condition. No augmentation; no data-fitted input standardisation. Frames are assumed to be comparable time steps (Section 9.5.1). |
| D-21 *(v0.11)* | Temporal CNN architecture | Three Conv1d blocks (24 → 64 → 128 → 128 channels, kernel 5, BatchNorm, ReLU, dropout; max-pool 2 after blocks 1 and 2), global average pooling, dropout, then a linear layer to 15 classes; about 133,000 parameters; fixed across conditions (Section 9.5.2). |
| D-22 *(v0.11)* | Tuning procedure | A grid of 8: learning rate {0.001, 0.003} × weight decay {0.0001, 0.001} × dropout {0.1, 0.3}. AdamW with a constant learning rate, batch size 32. Each configuration is trained with 3 seeds on ground-truth fitting poses for up to 150 epochs, with ground-truth validation macro-F1 recorded every 5 epochs. The configuration and epoch count with the highest mean across seeds are selected (ties: smaller epoch count, then smaller learning rate, weight decay, dropout), then frozen for all conditions (Section 9.5.4). |
| D-24 *(v0.11)* | Class imbalance | Class-weighted cross-entropy, w<sub>c</sub> = N/(K·N<sub>c</sub>), computed from the training labels of each run (fitting subset in Stage A; full training partition in Stage B) (Section 9.5.3). |
| D-25 *(v0.11)* | Number of seeds | **Three seeds (0, 1, 2)** for Release 1.0, shared across stages and conditions. They do not establish seed stability; more may be added later (Sections 9.5.3, 10.2). |
| D-26 *(v0.11)* | Bootstrap count | **B = 10,000** paired, class-stratified video-level resamples from a fixed, recorded seed (Section 10.7). |
| D-27 *(v0.11)* | CI methodology | **Percentile** intervals. Pre-specified for three seeds: point estimate = the mean of the per-seed differences; interval = percentiles of the seed-averaged difference over shared resamples (test-video sampling only). Per-seed differences, their range and standard deviation, and per-seed intervals are reported separately (Section 10.7). |
| D-28 *(v0.11)* | Multiple comparisons | Two planned comparisons in Release 1.0, **H1 (C1 vs C2)** and **H2 (C3 vs C2)**, on the temporal CNN with macro-F1, each with a 95% interval and a Bonferroni-adjusted 97.5% interval. Other analyses are secondary or exploratory, without adjustment. Effect sizes and intervals, not significance tests (Section 10.7). |
| D-06b *(v0.10)* | PCK thresholds and AUC | Primary α = **0.05** × `s_v`; supplementary α = **0.10** × `s_v`; PCK curve at α = 0.00, 0.01, …, 0.20; normalised AUC = trapezoidal area over [0, 0.20] divided by 0.20 (range 0–1). Correct means error strictly below α × `s_v`. Denominator: eligible joint instances (visible, non-placeholder ground truth); invalid estimates count as incorrect. Euclidean-error statistics use valid estimates only, with the invalid rate reported separately. **Study-defined choices, not universal conventions**, justified by a training-partition scale analysis (forearm 0.121 × `s_v`; torso 0.270 × `s_v`; longer box side 0.909 × `s_v`). Fixed before any Penn Action pose-error result has been seen (Section 5.4.1). |
| D-15a *(v0.10)* | Corruption family, gaps and sampling | Non-parametric resampling of **measured, contiguous whole-pose residual sequences** from the fitting-subset bank; no parametric model. **G0:** no residual added where none was measured. Sources: fitting videos other than the target with at least one measured residual, in identifier order. A single window from a source at least as long as the target (index, then offset drawn uniformly); otherwise deterministic concatenation of whole sequences in a drawn permutation, trimmed from the end of the last piece, with reuse only after every source has been used once; seams recorded. No wrap-around; no source–target overlap; no fabricated values. If no eligible source exists, sampling stops with an error (no silent empty or partial sequence). Logged per target: sources, offsets, seams, coverage, severity, seed identifier. Not yet implemented or run. Limitations: G0 under-corruption; comparable-time-step assumption (Section 8.2.3). |
| D-34a *(v0.10)* | RTMPose invalid keypoints: validity, metrics and first imputation step | Invalid if score ≤ 0, score not finite, or a predicted coordinate not finite; a finite coordinate with score ≤ 0 is still invalid. Detection never uses the apparent location (which is finite and can lie inside the image). Native decoding and raw outputs are preserved for auditability. Invalid estimates are excluded from residuals, count as incorrect in PCK and are excluded from Euclidean-error statistics (invalid rate reported). Recogniser-input imputation step 1: same-joint linear interpolation in time, holding the nearest valid value at the ends. Repairs use estimator outputs and image size only; no frame or video is excluded (Section 5.5.4). |
| D-02 *(v0.9)* | Validation split | Class-stratified 15% split of the official training partition: **1,070 fitting / 188 validation** videos. Classes in alphabetical order; IDs sorted ascending within each class; `n_val = floor(0.15·n_class + 0.5)`; one `numpy.random.default_rng(20261126)` generator across all classes, with `perm[:n_val]` of `rng.permutation(n_class)` as validation. Sorted ID lists to be stored as text files when implementation begins (not yet created); SHA-256 validation `9863e3a89640cdc76861e310a11527d3748e379f15910a1ce166d0468b0d5828`, fitting `b84e4fdab0772dd1430df33a1c62bd6f217d6661ca7ab444beadd3e0bcdbed55`. Roles: fitting subset for Stage A fitting and the residual bank (a video is never its own corruption source); C1 validation for model and hyperparameter selection; C2–C5 validation results descriptive only and never used to tune settings; hashes computed on four-digit zero-padded IDs, ascending, LF-separated with a final LF, ASCII; all 1,258 for Stage B; test partition only for final evaluation (Section 4.1.1). |
| D-06a *(v0.9)* | Residual units and error reference scale | **r** = (p̂ − p)/s<sub>v</sub> = û − u, in original-image pixel coordinates after the D-09/D-11 mapping; signed x and y kept separately. Fitting subset only; eligible entries need visible, non-placeholder ground truth and a valid, non-imputed estimate (validity as defined by D-34a). Error reported as ‖**r**‖ in `s_v` units, with pixel error as descriptive supplementary information; PCK reference scale `s_v`. Satisfies the condition for corruption and normalisation to commute (Section 9.4.3). No residual distribution has yet been measured (Section 8.2.1). PCK thresholds: D-06b (resolved in v0.10). |
| D-07b *(v0.9)* | Invisible ground-truth coordinates in recogniser inputs | **Option A.** Invisible coordinates that are not corner placeholders are retained as released. Corner placeholders (x < 1 and y < 1, including (0,0)) are detected by coordinates alone, with no visibility flags. The supporting evidence is from the training partition only; the rule is applied to all ground-truth poses given to a recogniser, and test-partition prevalence has not been examined. Partly placeholder tracks: linear interpolation in time from the same joint's own non-placeholder observations, holding at the endpoints. Entirely placeholder tracks: the partner joint's track if it is placeholder-free, otherwise the constant video centre `c_v`, decided once per track (training partition: 601 of 1,095 tracks use partner copying, 54.9%; 494 use `c_v`, 45.1%). No parent-joint or per-frame box-centre substitution. Partner copying and the video-centre fallback are **approximations, not recovered anatomical ground truth**. Applied to ground-truth poses only, at the original frame rate. Limitation: frozen invisible coordinates remain (Section 5.5.3). |
| D-18 *(v0.9)* | Visibility in corruption | Corruption is **not conditioned on target visibility**. The residual bank stores only **genuinely measured** residuals (visible, non-placeholder ground truth; valid estimates), with an availability mask. Measured residuals are distinguished from temporally interpolated or borrowed values, which are not stored as measured residuals. Gap handling and sequence sampling are deferred to D-15 (resolved as D-15a in v0.10: G0, no interpolated or borrowed values; Section 8.2.3). Limitation: errors at occluded joints are not measured (Section 8.2.2). |
| D-05 *(v0.8; amended v0.9)* | Ground-truth bounding boxes: validity, fallback and cropping | **Valid box:** row exists, four finite values, x2 > x1 and y2 > y1 (box values only). Rows aligned to frames from the first frame; frames without a row are invalid; surplus rows ignored. D-12 medians use valid boxes only. Invalid-box frames use the nearest valid box in the same video (ties: earlier frame); videos with no valid box use the full image `[0, 0, W, H]` (and the image centre and diagonal for D-12), and are reported. All frames and videos retained. Invalid boxes replaced before inference. Crop settings as verified in the project's installed MMPose 1.3.2 pipeline: padding 1.25, then enlargement to the 3:4 input aspect ratio; not tuned. *Evidence-supported inference, not a documented fact:* boxes are the visible-joint extent (head included) enlarged 1.2× and clipped to the image; reproduces 99.86% of training boxes within 1 px; exceptions 2263 and 2276 unexplained; clipping boundaries uncertain. Boxes therefore carry privileged ground-truth-derived localisation: a documented exception to D-07a rule 4, and a limitation (Sections 5.2, 5.5.2, 12). **Amendment (v0.9):** a valid box also needs a diagonal ≥ 0.05 × the actual image diagonal. Only training video 1516 (placeholder box `[0.73, 0.73, 7.31, 7.31]`, 0.016 of the image diagonal; smallest elsewhere 0.086) is affected; it uses the full-image fallback, `c_v` = (240, 175.5) and `s_v` ≈ 594.6 px. Other D-05 rules and the D-12 method are unchanged. |
| D-12 *(v0.7)* | Pose normalisation and ordering | **Per-video bounding-box normalisation:** `(joint − c_v) / s_v`, where `c_v` is the median centre and `s_v` the median diagonal of that video's **valid** ground-truth boxes, with the same scale for x and y. The transform depends only on boxes, so it is identical for a given video in C1–C5. Within-video movement is preserved: no per-frame recentring or rescaling, rotation alignment or mirroring. Boxes are supplied oracle information; test videos are normalised with their own ground-truth boxes, with no model parameters fitted and no labels used. The boxes carry inferred ground-truth pose information (extent, centre and scale of the visible joints; Section 5.2.1), entering only through per-video medians, under the D-05 exception to D-07a rule 4. Box validity and fallback rules: D-05 (resolved v0.8; amended v0.9). Proposed processing order recorded (Section 9.4.3), dependent on D-07b, D-34a, D-34b, D-14, D-15a, D-15b, D-16, D-17, D-18, D-20 and D-19. Corruption and normalisation are interchangeable in order **only** if residuals use compatible per-video scale units; residuals in units of `s_v` were adopted under D-06a (v0.9). Pre-registered secondary sensitivity analysis S1: per-frame hip-midpoint centring with a per-video body scale, computed from the pose supplied to the model, run only after the primary analysis (Section 9.4). |
| D-07a *(v0.6)* | Visibility semantics and use | Values are 0/1, and their meaning is not documented. *Inferred:* 0 includes occluded and out-of-shot joints, and invisible coordinates are not reliable joint positions. *Evidence corrected in v0.9:* placeholders are top-left corner points (x < 1 and y < 1, including (0,0); 78,166 invisible and no visible training observations); excluding them, invisible coordinates are generally anatomically plausible but often frozen; the earlier edge-clamping and distorted-limb-length conclusions mainly reflected corner placeholders and are withdrawn. Rules (unchanged in substance): error measured on visible ground-truth joints only, excluding corner placeholders, with frames lacking any valid visible joint reported as unscorable; corruption fitted on visible residuals from the fitting subset only; visibility flags never recogniser inputs; ground-truth visibility never applied to estimated poses (C2, C3, C5), with one documented exception (v0.8): the supplied bounding boxes, which indirectly encode visible ground-truth pose information (D-05). Apart from that exception, ground-truth visibility flags and ground-truth joint coordinates must never be used to repair, mask or otherwise preprocess estimated poses. D-07b's coordinate-only repairs apply exclusively to ground-truth poses; test-set visibility used only for evaluation eligibility. Visibility-conditioned corruption: governed by D-18 (resolved in v0.9) (Section 5.5). |
| D-11 *(v0.5)* | Joint column order | 1-based columns: 1 head; 2–3 shoulders; 4–5 elbows; 6–7 wrists; 8–9 hips; 10–11 knees; 12–13 ankles. This is an **evidence-supported inference**, not a documented fact: the official website lists the 13 joints in this order, but no inspected source states that list position *k* is array column *k*. Evidence: agreement with the official list; geometry across all 1,258 training videos (leg chain strongly supported; elbow-versus-wrist weaker because arms bend); visual inspection of 10 overlays (29 frames), 3 independently reviewed by the researcher. Kept separate from D-09 (left/right). Limitations: paper not accessible; individual annotation errors possible; head-point meaning remains under D-08 (Section 6.5). |
| D-09 *(v0.4)* | Left/right convention | Penn Action columns labelled LEFT hold the subject's anatomical RIGHT, and columns labelled RIGHT hold the anatomical LEFT. Every left/right pair (shoulders, elbows, wrists, hips, knees, ankles) is swapped when mapping to COCO/RTMPose. Evidence: training-partition annotation statistics, plus visual inspection of 15 training videos (7 judgeable, all consistent; 3 independently confirmed by the researcher). RTMPose was not used for the decision. Limitation: verified on a sample, not every video. The original annotation files are unchanged; the swap is applied in project code (Sections 6.2, 6.4). |
| D-33 *(v0.3)* | Final refit | Final models are **reinitialised and trained from scratch on the full official training partition** (fitting plus validation, 1,258 videos) after all Stage A selection decisions are frozen. The temporal CNN reuses the frozen epoch count, without validation-based early stopping. C1, C2 and C4 share one final model per seed; C3 and C5 are trained on the full partition with their own pose sources. The corruption model remains derived from the fitting subset only (Section 4.4, Stage B). |
| D-10 *(v0.2)* | Residual source | Corruption model derived from the **fitting subset only**. Validation and test residuals are never used to estimate, calibrate or select it (Section 8.1). |
| D-13 *(v0.2)* | Validation pose source in C3 and C5 | Primary model selection uses **C1 ground-truth validation only**, with settings frozen across conditions. C3 and C5 validation is descriptive monitoring only (Sections 4.4, 7.3). |
| D-23 *(v0.2)* | Confidence as recogniser input | **Not used** as recogniser inputs in the primary experiment. Retained as estimator outputs for secondary descriptive analysis (Section 5.3). |
| D-08 *(primary part, v0.2)* | Head in primary representation | **Excluded** from the 12-joint primary representation in every condition (Section 6.1). The exploratory head mapping remains open below. |

### 14.2 Open

| ID | Topic | Decision required |
|---|---|---|
| D-29 | Dataset terms | Record the Penn Action terms of use and citation requirements. |
| D-30 | Estimator licensing | Record the RTMPose/MMPose code and weight licences. |
| D-31 | Repository licence | Choose a licence for this repository's code. |
| D-32 | Figures | Whether dataset frames may appear in published figures. |

### 14.3 Deferred to a later release **[DEFERRED]** (v0.11)

These decisions are needed only for work outside the Release 1.0 scope (Section 1.4). They remain undecided and will be resolved before the corresponding work begins.

| ID | Topic | Decision required |
|---|---|---|
| D-08 *(exploratory part)* | Exploratory head mapping | Whether a defensible COCO-to-head correspondence exists (assessed on the fitting subset only), and if so which one. Otherwise the head analysis is not performed. Deferred with the exploratory head analysis. |
| D-14 | C4 corruption draws | Number of fixed corruption draws per severity level. Multiple draws are favoured (Section 7.4). To be decided together with D-15b. Deferred with C4. |
| D-15b | Corruption seeding scheme | The numerical seeding scheme for corruption sampling in C4 draws and C5 augmentation, including whether a C4 draw's source assignment is reused across severity levels. To be decided together with D-14 (Sections 7.4, 8.2.3). Deferred with C4 and C5. |
| D-16 | Severity levels | The number of severity levels and how each is defined. If PCK is used, it must use the D-06b thresholds. Deferred with C4. |
| D-17 | C5 augmentation | Augmentation probability, severity range or schedule. Deferred with C5. |
| D-19 | Classical-model features | The per-video feature representation for logistic regression and random forest. Deferred with those models. |

---

## 15. References

1. Zhang, W., Zhu, M., & Derpanis, K. G. (2013). From Actemes to Action: A Strongly-supervised Representation for Detailed Action Understanding. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 2248–2255.
2. Penn Action Dataset. Official dataset page: https://dreamdragon.github.io/PennAction
3. Jiang, T., Lu, P., Zhang, L., Ma, N., Han, R., Lyu, C., Li, Y., & Chen, K. (2023). RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose. *arXiv preprint* arXiv:2303.07399.
4. MMPose Contributors. (2020). OpenMMLab Pose Estimation Toolbox and Benchmark. https://github.com/open-mmlab/mmpose
5. Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common Objects in Context. In *European Conference on Computer Vision (ECCV)*, pp. 740–755.
6. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.

*Reference details should be checked against the original publications before the protocol is finalised.*
