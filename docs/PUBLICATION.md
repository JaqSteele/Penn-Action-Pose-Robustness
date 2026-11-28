# Publication, licensing and data-sharing notes (protocol D-29 to D-32)

These notes record what was checked, what was found, and what the owner decided (decisions recorded 2026-11-28). Nothing is assumed: citing a dataset does not grant redistribution rights, and the absence of a stated licence is **not** a permission.

**Checked on 2026-11-28:**
- the `README` inside the hash-verified dataset archive;
- the official dataset page (https://dreamdragon.github.io/PennAction/);
- the dataset's GitHub repository (https://github.com/dreamdragon/PennAction);
- the MMPose repository's `LICENSE`;
- the existing checkpoint notes in `docs/POSE_ESTIMATION_SETUP.md`, Section 7.

## D-29: Penn Action dataset terms

**Findings:**
- The archive `README`, the official page and the GitHub repository contain **no licence, terms of use, usage restriction or redistribution statement**.
- The only usage-related text is a citation request: "If you use our dataset, please cite the following paper".
- The GitHub repository has no `LICENSE` file.
- The download location stated by the maintainers is `https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz`. It was not re-fetched; the local archive's SHA-256 is recorded in the protocol.

**Handling in this project:**
- **Not redistributed:** no dataset content (frames, videos, annotations, derived poses, or per-video predictions) is in the repository.
- **Identifiers only:** the official test-membership list contains only the public video numbers and is needed for reproducibility.
- **Citation:** the dataset is cited as the maintainers request.
- **Use:** non-commercial academic research.

**Decision (owner, 2026-11-28): decided.**
- The dataset is retained **locally only** and is **not redistributed** in any form.
- The dataset is **cited** as the maintainers request: Weiyu Zhang, Menglong Zhu and Konstantinos G. Derpanis, "From Actemes to Action: A Strongly-supervised Representation for Detailed Action Understanding", ICCV 2013.
- The dataset maintainers are **not contacted**; no written confirmation is sought, because this repository distributes no dataset content.
- Because no terms are stated, any future redistribution of dataset content, or use beyond academic research, would still require the maintainers' permission.

## D-30: estimator code and checkpoint licensing

| Component | Finding |
|---|---|
| MMPose (and MMCV, MMEngine) code | Apache License 2.0 (the MMPose repository's `LICENSE`) |
| RTMPose-M checkpoint (`rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192`) | **No official licence statement found** for the pretrained weights (`docs/POSE_ESTIMATION_SETUP.md`, Section 7, with the open MMPose issues cited there) |
| Training data inherited by the checkpoint | ImageNet, COCO and AI Challenger. Published terms for AI Challenger were not found. |

**Handling:**
- **Checkpoint not distributed:** the checkpoint is used for non-commercial academic research and identified only by URL and SHA-256 (`configs/pose/rtmpose_m.yaml`). It is not distributed.
- **No derived pose data published:** no weights or derived pose data are published.
- **No MMPose code included:** no MMPose code is vendored into this repository.

**Decision (owner, 2026-11-28): decided.**
- The RTMPose-M checkpoint is retained **locally only** and is **not redistributed**; it is identified only by URL and SHA-256.
- The MMPose / OpenMMLab maintainers are **not contacted**.
- The checkpoint's terms remain unknown, so redistribution of the weights or commercial use stays out of scope.

## D-31: licence for this repository's code

**Decision (owner, 2026-11-28): MIT License.**
- The repository's **original code and documentation** are released under the MIT License (`LICENSE`, copyright 2026 Jaq Steele).
- The licence **does not cover** the Penn Action dataset or any data derived from it, the RTMPose checkpoint, MMPose/MMCV/MMEngine, or any other third-party code or data. The `LICENSE` file carries a scope note and the README states the same.

## D-32: figures

**Decision (owner, 2026-11-28): approved.** Only aggregate figures and tables are published; no frames, video identifiers or per-video data.
- **Published figures:** aggregate plots and tables only, with no dataset frames or video images, and no individual video identifiers in figure annotations.
- **The current figures comply:** `results/figures/posthoc_*.png` are aggregate charts.
- **Skeleton plots:** any future skeleton figure derived from annotations should be reviewed against D-29 before publication.
- **Overlays stay local:** overlay images created for internal checks (`scripts/make_overlays.py`) are local and are not published.

## Summary of decisions

| Item | Decision (2026-11-28) |
|---|---|
| D-29 Penn Action | Retained locally; cited (Zhang, Zhu, Derpanis, ICCV 2013); not redistributed; maintainers not contacted |
| D-30 RTMPose checkpoint | Retained locally; not redistributed; maintainers not contacted |
| D-31 Repository licence | MIT, for this repository's original code and documentation only |
| D-32 Figures | Aggregate figures and tables only; no frames, identifiers or per-video data |
