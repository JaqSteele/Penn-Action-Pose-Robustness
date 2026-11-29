# Results and discussion: Release 1.0

**Revision:** Release 1.0.1 clarifies wording and adds two interpretive caveats and Section 8 (relation to prior work); Release 1.0.2 adds links to the supporting tables and figures. No results have changed. Protocol status and departures: `docs/PROTOCOL_STATUS.md`.
**Study:** Penn Action: Pose Estimation Robustness in Human Action Recognition
**Protocol:** `docs/RESEARCH_PROTOCOL.md`, v0.16 (authoritative for every definition used here)
**Final evaluation:** one frozen run (Batch E), bound by the [freeze record](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/e59f34e66d7b4b7fe240651274e61996542aad1b/configs/recognition/release1-final-freeze.json); aggregate record `configs/recognition/release1-final-evaluation.json`
**Post-hoc analyses:** `analysis/release1_posthoc.py`, `analysis/release1_posthoc_invisible.py`; aggregate outputs in `results/`

This document separates two kinds of evidence. **Confirmatory results** (Section 3) are the two planned comparisons, H1 and H2, evaluated once on the held-out test partition with every setting frozen in advance. **Exploratory, post-hoc results** (Sections 4–6) were produced after the final evaluation, to understand it. They did not influence any modelling, preprocessing or selection decision, and they should be read as descriptive and hypothesis-generating.

---

## 1. Research question and design

**Research question.** How does pose-estimation error affect the performance of downstream human action recognition models?

**Conditions** (Release 1.0 runs C1–C3; C4 and C5 are deferred):

| Condition | Training poses | Test poses |
|---|---|---|
| C1 | ground truth | ground truth |
| C2 | ground truth | estimated (RTMPose-M) |
| C3 | estimated | estimated |

**Planned comparisons** (protocol Section 2.2, D-28):
- **H1** (C1 vs C2): recognisers trained and tested on ground-truth poses achieve higher macro-F1 than ground-truth-trained recognisers tested on estimated poses.
- **H2** (C3 vs C2): training on estimated poses reduces the train–test mismatch, so that performance on estimated test poses is higher than when training on ground truth.
- **H6** (exploratory): pose-estimation error is not uniform across joints, and per-class performance changes are associated with errors in particular joints.

**Data.** Penn Action: 2,326 videos of 15 actions with 13 annotated joints. The official split is 1,258 training and 1,068 test videos. A class-stratified 15% of the training partition (188 videos) formed the validation subset for model selection (D-02).

**Poses.** The recogniser input is 12 primary joints (shoulders, elbows, wrists, hips, knees, ankles; the head is excluded).
- **Ground truth:** the Penn Action annotations after left/right correction and the D-07b repair of corner placeholders (invisible coordinates that are not placeholders are kept as released).
- **Estimates:** RTMPose-M (MMPose 1.3.2, fixed configuration and checkpoint), with one ground-truth box per frame as the crop.
- **Shared steps:** both are normalised per video by the same box-derived centre and scale (D-12) and resampled to 64 frames.

**Recogniser.** A small temporal CNN (133,135 parameters).
- **Selection:** hyperparameters and the epoch count were selected once, on C1 validation macro-F1 only: learning rate 0.001, weight decay 0.0001, dropout 0.1, *E* = 130 (mean validation macro-F1 0.9687).
- **Freeze:** these settings were frozen for every condition.
- **Final models:** trained on all 1,258 training videos with seeds 0, 1 and 2. The C1 models are shared with C2.

**Evaluation.**
- **Metrics:** macro-F1 over all 15 classes is primary; accuracy is secondary.
- **Uncertainty:** paired, class-stratified, video-level percentile bootstrap, with B = 10,000 resamples from seed 20261128, shared across conditions, seeds and comparisons.
- **Intervals and seeds:** 95% intervals and Bonferroni-adjusted 97.5% intervals for the two planned comparisons; seed variation is reported separately (sample SD).
- **Scope of the intervals:** they reflect test-set sampling with the three trained models held fixed, not training-seed uncertainty (Section 10.7).

**Integrity.** The test partition was untouched until the evaluation code, statistical conventions (D-45–D-47), test inputs (D-01) and Stage B models were committed and bound in a freeze record. The final evaluation ran once, and every reported metric was recomputed from the saved predictions as a verification check.

---

## 2. Reference points

- **Majority-class baseline** (predicts *bowl*, the most frequent training class): test macro-F1 0.0098, accuracy 0.0796.
- **Stage A validation** (188 videos; descriptive for C2 and C3), mean over seeds:
  - C1 macro-F1 0.9687;
  - C2 0.9479 (seeds 0.9334, 0.9420, 0.9681);
  - C3 0.9916 (seeds 0.9908, 0.9919, 0.9920).

Table (Stage A model selection on C1 validation): `results/tables/release1_stage_a_c1_validation.csv`. Records: `configs/recognition/release1-selection.json`, `configs/recognition/release1-stage-a-c2.json`, `configs/recognition/release1-stage-a-c3.json`.

---

## 3. Confirmatory results (held-out test set, 1,068 videos)

### 3.1 Per-condition performance

| Condition | Metric | Seed 0 | Seed 1 | Seed 2 | Mean | 95% CI (mean) |
|---|---|---|---|---|---|---|
| C1 | macro-F1 | 0.9354 | 0.9213 | 0.9194 | **0.9254** | [0.9105, 0.9399] |
| C2 | macro-F1 | 0.9603 | 0.9252 | 0.9494 | **0.9449** | [0.9330, 0.9560] |
| C3 | macro-F1 | 0.9754 | 0.9702 | 0.9685 | **0.9714** | [0.9623, 0.9797] |
| C1 | accuracy | 0.9410 | 0.9260 | 0.9251 | 0.9307 | [0.9173, 0.9438] |
| C2 | accuracy | 0.9616 | 0.9279 | 0.9522 | 0.9473 | [0.9360, 0.9579] |
| C3 | accuracy | 0.9757 | 0.9710 | 0.9691 | 0.9719 | [0.9632, 0.9800] |

Record: `configs/recognition/release1-final-evaluation.json`. Table (per-class F1 by seed, post hoc): `results/tables/posthoc_per_class_f1.csv`.

### 3.2 Planned comparisons (macro-F1)

| | Difference | Point estimate | 95% CI | Bonferroni 97.5% CI | Per-seed differences (0, 1, 2) | Range | Sample SD |
|---|---|---|---|---|---|---|---|
| **H1** | C1 − C2 | **−0.0196** | [−0.0343, −0.0051] | [−0.0364, −0.0030] | −0.0249, −0.0039, −0.0300 | 0.0261 | 0.0138 |
| **H2** | C3 − C2 | **+0.0264** | [0.0170, 0.0364] | [0.0158, 0.0377] | +0.0151, +0.0451, +0.0191 | 0.0300 | 0.0163 |

Per-seed 95% intervals:
- H1: [−0.0397, −0.0103], [−0.0235, 0.0154], [−0.0471, −0.0127];
- H2: [0.0056, 0.0251], [0.0294, 0.0614], [0.0065, 0.0325].

Accuracy differences per seed (descriptive; no interval was pre-specified for them):
- C1 − C2: −0.0206, −0.0019, −0.0272;
- C3 − C2: +0.0140, +0.0431, +0.0169.

### 3.3 Interpretation of the planned comparisons

**H2 is supported.** Training on estimated poses gave higher macro-F1 on estimated test poses than training on ground truth.
- **Consistency:** the difference is positive for every seed, each seed's own interval excludes zero, and both pooled intervals exclude zero.
- **Accuracy agrees:** it moves in the same direction.

**H1 is not supported; the observed result is reversed.** Ground-truth-trained recognisers scored **lower** on ground-truth test poses than on estimated test poses, by 0.0196 macro-F1.
- **Pooled intervals:** both exclude zero on the negative side.
- **Seeds:** all three point estimates are negative, but seed 1's own interval includes zero.
- **Interpretation:** the protocol treats a reversed result as a valid outcome. It does not mean that estimated poses are more accurate than the annotations. Section 4 investigates what lies behind it.

Two cautions apply to both results:
- **Seed uncertainty:** the intervals do not include training-seed uncertainty, and three seeds cannot establish seed stability.
- **Ceiling effects:** all conditions are close to ceiling (macro-F1 0.925–0.971), so the absolute differences are small. Per-class test counts are modest (42–117 videos), which limits per-class precision.

---

## 4. Exploratory investigation of the H1 reversal (post hoc)

This investigation was designed after the final evaluation, with access to the test outcomes. The thresholds used below (0.5 × s_v and 5%) are **descriptive choices made after observing the results**, not pre-specified tests. Its findings are therefore hypothesis-generating.

### 4.1 What the ground-truth test inputs contain

Of the 915,576 ground-truth joint observations in the test inputs (12 joints × 76,298 frames):
- **76.5%** are visible annotations;
- **14.9%** are invisible coordinates kept as released (D-07b rule 1, "retained-invisible");
- **8.6%** are corner placeholders replaced under D-07b:
  - 4.4% copied from the partner joint;
  - 4.1% set to the constant video centre;
  - 0.03% interpolated.

That is 78,493 repaired points, in 518 partner-copied and 518 centre-fallback tracks. The validation subset is similar: 75.2% visible, 17.4% retained-invisible, 7.4% placeholders.

Figure: `results/figures/posthoc_gt_composition_by_action_test.png`. Tables: `results/tables/posthoc_gt_composition_by_split.csv`, `results/tables/posthoc_gt_composition_by_action_test.csv`, `results/tables/posthoc_gt_composition_by_joint_test.csv`.

### 4.2 The estimator is not the source of the test–validation contrast

At visible, non-placeholder joints, RTMPose-M accuracy is essentially the same on test and validation:
- median error 0.0197 against 0.0203 × s_v;
- PCK@0.05 0.896 against 0.891.

The contrast between validation (C1 above C2) and test (C2 above C1) therefore does not reflect a change in estimator accuracy at measurable joints.

### 4.3 Placeholder repairs do not account for the reversal

| Test stratum | Videos | C1 accuracy | C2 accuracy | C3 accuracy |
|---|---|---|---|---|
| Video has a centre-fallback track | 161 | 0.9027 | 0.8447 | 0.9400 |
| Partner-copy track, no centre fallback | 153 | 0.9499 | 0.9499 | 0.9804 |
| No placeholder repair | 754 | 0.9328 | 0.9686 | 0.9770 |

Accuracies are means over seeds. Videos with centre-fallback tracks favour **C1**, not C2. The reversal is concentrated in videos without placeholder repairs.

Table (test and validation strata): `results/tables/posthoc_c1_c2_by_gt_stratum.csv`.

### 4.4 Retained-invisible coordinates

Measured in the recogniser-input space as the distance between the ground-truth and estimated coordinates of the same joint, in units of s_v:
- **Visible joints:** they agree closely (median 0.020).
- **Retained-invisible joints:** they differ more (median 0.084), with a heavy tail on test (90th percentile 0.931 × s_v).

| Subset | Retained-invisible observations | Share > 0.5 × s_v from the estimate | 90th percentile (× s_v) | Outside the image | Frozen (repeated from the previous frame) |
|---|---|---|---|---|---|
| Fitting (training) | 136,444 | 6.5% | 0.328 | 0.0007% | 44.5% |
| Validation | 28,689 | 7.7% | 0.346 | 0% | 52.2% |
| **Test** | 136,311 | **15.1%** | **0.931** | 0.02% | 50.1% |

None of these distant coordinates lie outside the image. **Test videos with a high share of distant retained-invisible coordinates are where the reversal concentrates:**

| Test stratum (share of a video's observations that are retained-invisible and > 0.5 × s_v from the estimate) | Videos | C1 accuracy | C2 accuracy | C3 accuracy | Seed–video pairs C1 wrong, C2 right | C1 right, C2 wrong |
|---|---|---|---|---|---|---|
| 0 | 874 | 0.9642 | 0.9519 | 0.9767 | 42 | 74 |
| > 0 and < 5% | 99 | 0.9428 | 0.9394 | 0.9394 | 11 | 12 |
| ≥ 5% | **95** | **0.6105** | **0.9123** | 0.9614 | **92** | 6 |

- **Concentration:** the 95 videos (8.9% of the test set) contain 92 of the 145 cases in which C1 was wrong and C2 right (63%).
- **Elsewhere:** in the other 973 videos, C1 is level with or better than C2.
- **By action:** the share of distant retained-invisible coordinates is markedly higher on test than in the fitting subset for jumping jacks (0.72 against 0.00), sit-up (0.35 against 0.14), bowl (0.09 against 0.02) and push-up (0.27 against 0.12). The largest per-class C1 − C2 deficits on test are in:
  - sit-up −0.089;
  - jump rope −0.077;
  - push-up −0.052;
  - strum guitar −0.046.

  All are seed-consistent except strum guitar.
- **Validation contrast:** validation per-class differences rest on 6–20 videos per class. Its two largest positive values come from 7 and 6 videos respectively: strum guitar +0.235 and jump rope +0.113.

Figure: `results/figures/posthoc_per_class_c1_minus_c2.png`. Tables: `results/tables/posthoc_input_discrepancy_by_gt_category.csv`, `results/tables/posthoc_invisible_by_split.csv`, `results/tables/posthoc_invisible_test_strata.csv`, `results/tables/posthoc_invisible_by_action.csv`, `results/tables/posthoc_per_class_f1.csv`.

### 4.5 Interpretation and limits

The most plausible account consistent with these observations is a **ground-truth input artefact**:
- **The artefact:** the test annotations contain more invisible-joint coordinates that disagree strongly with the visible pose evidence the estimator uses.
- **The mechanism:** models trained on ground truth encountered such coordinates less often in training, and misclassify videos dominated by them, whereas the estimated inputs place those joints consistently with the visible body.
- **Anticipated by the protocol:** it expected retained invisible coordinates to affect C1 versus C2 (Section 5.5.3, "Remaining limitation"), although it expected them to widen the difference rather than reverse it.
- **Fixed in advance:** the rule that retains these coordinates (D-07b, Option A) was fixed in protocol v0.9, before any pose inference, model training or result.

This account is **not established**:
1. **Correctness can't be measured.** It cannot be determined whether the annotations or the estimates are correct at invisible joints, because invisible joints have no reliable ground truth (Section 5.5). The analysis shows *disagreement*, not error on either side, and RTMPose is not treated here as more accurate than the annotations.
2. **Post-hoc design.** The analysis is post hoc and correlational, and its cut-offs were chosen after inspecting the results.
3. **No intervention.** No intervention was made: the frozen design was not altered, and no model was retrained with a different treatment of invisible coordinates. Doing so would require a protocol amendment and is left as future work.
4. **Action confounding.** Action class, viewpoint, occlusion and the annotation properties are confounded, so the concentration by action may reflect any of them.
5. **Selection on disagreement.** The strata are defined by the distance between ground-truth and estimated coordinates, which is exactly where the C1 and C2 test inputs differ. Differences between C1 and C2 are therefore expected to concentrate in these videos by construction. What the analysis adds is the direction of the difference there (C2 above C1), and that the disagreement lies at retained invisible joints.

---

## 5. Pose-estimation error (protocol Section 5.4; descriptive)

Error definitions follow D-06a, D-06b, D-07a and D-34a exactly:
- **Eligible joint instance:** one frame of one primary joint whose ground truth is visible and not a corner placeholder.
- **Error:** Euclidean distance in units of s_v (median valid-box diagonal), on valid estimates only.
- **PCK:** invalid estimates count as incorrect; α = 0.05 is primary and α = 0.10 supplementary; the curve runs α = 0.00–0.20.
- **AUC:** normalised trapezoidal area over [0, 0.20].

### 5.1 Overall

| Subset | Eligible instances | Invalid estimates | Unscorable frames | Median error (× s_v) | Mean | 90th percentile | Median (px) | PCK@0.05 | PCK@0.10 | AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Test | 700,772 | 3 (4.3 × 10⁻⁶) | 91 of 76,298 | 0.0197 | 0.0288 | 0.0508 | 4.47 | 0.8964 | 0.9750 | 0.8651 |
| Validation | 124,051 | 0 | 7 of 13,750 | 0.0203 | 0.0311 | 0.0517 | 4.43 | 0.8913 | 0.9698 | 0.8591 |

- **Imputation:** D-34 imputation was needed for 13 test observations (step 1 only); steps 2–4 were not needed.
- **By action:** test PCK@0.05 ranges from 0.807 (sit-up) and 0.831 (bowl) to 0.955 (baseball swing).
- **Error versus recognition:** across quartiles of per-video mean error, accuracy was highest in the lowest-error quartile and lowest in the highest-error quartile for every condition (C2: 0.985 against 0.926), though not monotonically. This is correlational, and the higher-error videos also contain more placeholder repairs.

Figure: `results/figures/posthoc_pck_curve.png`. Tables: `results/tables/posthoc_pose_error_per_joint.csv`, `posthoc_pck_curve.csv`, `posthoc_pose_error_by_action_test.csv`, `posthoc_quality_vs_accuracy_test.csv`.

### 5.2 Per joint (test)

| Joint (left / right) | Eligible instances | Median error (× s_v) | PCK@0.05 |
|---|---|---|---|
| Shoulder | 52,384 / 54,749 | 0.0200 / 0.0211 | 0.926 / 0.923 |
| Elbow | 57,273 / 59,061 | 0.0157 / 0.0160 | 0.896 / 0.900 |
| Wrist | 54,263 / 55,338 | 0.0201 / 0.0194 | 0.876 / 0.886 |
| Hip | 59,251 / 60,114 | **0.0326 / 0.0334** | **0.796 / 0.777** |
| Knee | 62,575 / 65,247 | 0.0159 / 0.0161 | 0.952 / 0.943 |
| Ankle | 59,212 / 61,305 | 0.0170 / 0.0177 | 0.946 / 0.933 |

- **Ranking:** hips have about twice the median error of elbows and knees (about 7.4 px against 3.5 px); validation shows the same ranking.
- **Hip caveat:** Penn Action and COCO may define the hip landmark differently, so part of the hip "error" may be a systematic offset between annotation conventions rather than estimator failure. This cannot be separated with the available data.
- **Left/right:** there is no systematic asymmetry. Per-video median left − right differences are close to zero for every pair, with left worse in 45–51% of videos. The far side of the body is less often eligible, because its ground truth is less often visible.
- **Coverage:** accuracy at occluded or out-of-frame joints is not measured, because those joints are not eligible.

Figure: `results/figures/posthoc_per_joint_error_test.png`. Table: `results/tables/posthoc_left_right_test.csv`.

---

## 6. H6 (exploratory)

**Part 1, "pose-estimation error is not uniform across joints": descriptively supported.**
- **The evidence:** error differs clearly across joints (Section 5.2), with hips the least and elbows and knees the most accurate.
- **Unknown cause:** whether this reflects estimator behaviour or the landmark definitions cannot be determined.

**Part 2, "per-class performance changes are associated with errors in particular joints": inconclusive, and confounded.**
- **The confound:** the per-class change from C1 to C2 is dominated by the ground-truth input properties described in Section 4, not by estimation error at measurable joints.
- **Weak evidence:** a provisional class-level analysis, whose method was chosen after the final evaluation rather than specified in the protocol (Spearman correlation across the 15 classes between per-joint median error and the change in per-class F1) gives coefficients between −0.09 and +0.54 for C2 − C1 and between −0.33 and +0.25 for C3 − C1. These come from n = 15 classes, 24 coefficients and no multiplicity adjustment.
- **Conclusion:** no reliable association between errors in particular joints and class-level recognition changes is claimed. Any association would in any case be correlational, not causal (protocol Section 2.2).

Table: `results/tables/posthoc_h6_exploratory_test.csv`.

---

## 7. Discussion

### 7.1 What the study shows

- **H2 (confirmatory):** with a fixed recogniser and fixed hyperparameters, matching the pose source between training and testing improved recognition on estimated test poses (H2, +0.026 macro-F1).
- **Context (descriptive):** C3 is the strongest condition on both validation and test.
- **The estimator:** RTMPose-M, given oracle boxes, produced accurate and almost always valid estimates on Penn Action (PCK@0.05 ≈ 0.90; 3 invalid estimates among 700,772 eligible instances).
- **The annotations:** treating ground-truth annotations as an upper bound for pose-based recognition was not borne out on this test set (H1 reversed). The exploratory evidence points to properties of the annotated invisible joints, rather than to estimated poses being intrinsically better.

### 7.2 What the study does not show

- **Not established:** that estimated poses are more accurate than the annotations, or that the retained-invisible coordinates caused the H1 reversal.
- **Pose-error effects:** how recognition degrades with controlled pose-error severity (C4 and C5, deferred).
- **Generalisation:** whether the results hold for other recognisers, estimators or datasets, or without oracle boxes.

### 7.3 Implications for robust action recognition

- **Ground truth isn't a clean ceiling:** benchmark annotations, especially for occluded joints, can carry systematic artefacts, so ground truth is not automatically a clean upper bound for skeleton-based recognition.
- **Source consistency matters:** consistency of the pose source between training and deployment (H2) may matter as much as pose accuracy. Training on the estimator that will be used at test time is a simple, effective strategy in this setting.
- **Treat invisible joints explicitly:** how occluded or invisible joints are represented is a methodological choice with measurable downstream consequences, and deserves explicit treatment and reporting.

### 7.4 Limitations

- **Single dataset and estimator:** Penn Action (largely single-person sports and exercise footage) and one RTMPose-M configuration.
- **Oracle boxes:** crops and normalisation use ground-truth-derived boxes, which removes detection error and conveys the visible pose's extent and scale. Real-world degradation is likely to be larger.
- **Three seeds:** seed variation is reported but not reliably estimated, and the intervals exclude training-seed uncertainty.
- **One small recogniser:** results may not transfer to other recogniser families (H5 deferred).
- **Annotation and landmark uncertainty:**
  - error is measured against imperfect annotations;
  - invisible joints are not evaluable;
  - Penn Action and COCO landmark definitions may differ (notably the hip);
  - whether retained-invisible annotations or RTMPose estimates are correct at invisible joints cannot be established.
- **Ceiling and class size:** performance is near ceiling, and per-class test counts are modest.
- **Small validation subset:** 188 videos, 6–20 per class. Validation contrasts, including the validation C1 > C2 direction, are imprecise.
- **Post-hoc analyses:** Sections 4–6 are exploratory, with thresholds chosen after observing the results.
- **Hyperparameters:** selected on C1 only and transferred to the other conditions and to the larger final training set, which may understate C2/C3-specific performance.
- **Other design limits:** the protocol's remaining limitations (Section 12) also apply, including camera motion in normalised coordinates, fixed-length resampling and the frame-rate assumption.

### 7.5 Future work

- **Invisible joints:** a pre-specified sensitivity analysis of how invisible ground-truth joints are represented (for example masking or reconstruction), requiring a protocol amendment and retraining.
- **Deferred conditions:** C4 and C5 (controlled corruption), and additional recogniser families (H5).
- **Detection error:** a detector-based pipeline without oracle boxes.
- **Landmark correspondence:** a per-joint landmark-correspondence study between Penn Action and COCO definitions.

---

## 8. Relation to prior work

I added this section in Release 1.0.1, after the results were known. It did not influence the design or analysis.

**Annotated versus estimated poses.** On J-HMDB, Jhuang et al. (2013) found pose features from annotated joints far ahead of a dense-trajectory baseline (76.0% against 56.6%). Features from estimated joints were much weaker (54.1% on the sub-J-HMDB subset, with an estimator of about 22% pose accuracy) but still beat the baseline there (46.0%). Gaussian noise added to the annotated joints cost under 2 percentage points. Yao et al. (2011) similarly found pose features on the TUM Kitchen dataset robust to synthetic noise added at test time, up to about 100 mm. Both studies used estimators far weaker than current ones, and their noise experiments used synthetic perturbations rather than real estimation error.

**Estimated poses as standard input.** Skeleton-based recognisers are now routinely trained and evaluated on estimated poses, for example OpenPose skeletons on Kinetics in ST-GCN (Yan et al., 2018). PoseC3D (Duan et al., 2022) reports that estimated 2D keypoints outperformed sensor-captured 3D skeletons on NTU RGB+D 60 with the same recogniser (91.9% against 89.4%), that estimator quality mattered less in a top-down pipeline, and that graph-convolutional recognisers are sensitive to small coordinate perturbations. The H2 result, that matching the pose source between training and testing helps, is consistent with this practice rather than new.

**The closest comparison on Penn Action.** Liu et al. (2024) report that a recogniser trained on Penn Action's annotated skeletons reached 90.54% top-1 accuracy, while one trained and tested on PifPaf estimates (ResNet-152 backbone), without their distillation method, reached 83.43%. That is the opposite of the C1 versus C3 ordering here. The studies differ in the estimator (bottom-up PifPaf versus top-down RTMPose-M with oracle boxes), the recogniser, the metric and possibly preprocessing, such as how invisible joints are represented. My results suggest that with a strong top-down estimator, the properties of annotations at invisible joints can matter as much as estimation error; they do not show that this holds beyond this setting.

**Incomplete and occluded skeletons.** Work on missing or occluded joints, such as RA-GCN (Song et al., 2021), treats incomplete skeletons as a recognition problem. This study points to a related but different issue: coordinates for invisible joints may be present but unreliable, and how they are represented is a design choice with measurable effects (Section 4).

### References

- Duan, H., Zhao, Y., Chen, K., Lin, D., & Dai, B. (2022). Revisiting skeleton-based action recognition. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 2969–2978.
- Jhuang, H., Gall, J., Zuffi, S., Schmid, C., & Black, M. J. (2013). Towards understanding action recognition. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*.
- Liu, C., Jiang, Y., Du, C., & Li, Z. (2024). Enhancing action recognition from low-quality skeleton data via part-level knowledge distillation. *Signal Processing*, 221, 109486. https://doi.org/10.1016/j.sigpro.2024.109486
- Song, Y.-F., Zhang, Z., Shan, C., & Wang, L. (2021). Richly activated graph convolutional network for robust skeleton-based action recognition. *IEEE Transactions on Circuits and Systems for Video Technology*, 31(5), 1915–1925. https://doi.org/10.1109/TCSVT.2020.3015051
- Yan, S., Xiong, Y., & Lin, D. (2018). Spatial temporal graph convolutional networks for skeleton-based action recognition. In *Proceedings of the AAAI Conference on Artificial Intelligence*, 32. https://doi.org/10.1609/aaai.v32i1.12328
- Yao, A., Gall, J., Fanelli, G., & Van Gool, L. (2011). Does human action recognition benefit from pose estimation? In *Proceedings of the British Machine Vision Conference (BMVC)*, pp. 67.1–67.11. BMVA Press. https://doi.org/10.5244/C.25.67
- Zhang, W., Zhu, M., & Derpanis, K. G. (2013). From actemes to action: A strongly-supervised representation for detailed action understanding. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 2248–2255.
