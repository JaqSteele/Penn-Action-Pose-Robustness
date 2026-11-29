# Protocol status and departures

`docs/RESEARCH_PROTOCOL.md` is kept exactly as it was frozen at v0.16, before the final evaluation. Its status wording describes the project at that point, and I have deliberately not updated it. This note, added in Release 1.0.1, records what happened afterwards and the departures from the protocol I identified.

The frozen protocol is tagged `protocol-v0.16`; Release 1.0 is tagged `v1.0`.

## 1. Timeline

| Date (2026) | Event | Record |
|---|---|---|
| 20 Nov | First committed protocol (v0.3); hypotheses H1–H6 already stated | [protocol v0.3](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/50052eddad9dd7d2d9dd21cdcf8ad1eb302c4c82/docs/RESEARCH_PROTOCOL.md) |
| 26 Nov | Rule for invisible ground-truth joints fixed (D-07b, v0.9), before any pose inference or training | [protocol v0.9](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/71cbd5b7b219f1a06a7b69a4d75e02af3a404be2/docs/RESEARCH_PROTOCOL.md) |
| 26 Nov | Release 1.0 scope set (D-35, v0.11), before any pose inference, training or result | [protocol v0.11](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/6df7ea3141757252fc8d056226478888076b181a/docs/RESEARCH_PROTOCOL.md) |
| 28 Nov | Statistical conventions locked (v0.15), after model selection and final training, before any test output existed | [protocol v0.15](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/8922f8a629bb004782e581f0cf2b8e2463fdc290/docs/RESEARCH_PROTOCOL.md) |
| 28 Nov | Final protocol (v0.16) recorded with the completed test inputs | [protocol v0.16](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/77761c72479cdaf1eeb94683e45cc36a63952eb4/docs/RESEARCH_PROTOCOL.md) |
| 28 Nov | Freeze record binding code, conventions, test inputs and final models | [freeze record](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/e59f34e66d7b4b7fe240651274e61996542aad1b/configs/recognition/release1-final-freeze.json) |
| 28 Nov | Single final evaluation | [evaluation record](https://github.com/JaqSteele/Penn-Action-Pose-Robustness/blob/0374b6ce2b36b98702a900dc0673e33a7cc82955/configs/recognition/release1-final-evaluation.json) |
| 28 Nov | Release 1.0: results, post-hoc analyses and documentation | tag `v1.0` |

Versions v0.1 and v0.2 (18 and 20 Nov) predate the first commit of the protocol and are known only from its revision history.

## 2. Out-of-date wording in the frozen protocol

| Protocol wording | Current status |
|---|---|
| "Research Protocol (Draft)"; "Draft v0.16 for review. Not final." | v0.16 is the final protocol for Release 1.0. |
| "The final evaluation (Batch E) has not been run and is not yet authorised." | It was authorised by the freeze record and run once. |
| "[PROPOSED]" labels, including on the hypotheses | These show the state at the time of writing. Outcomes are in `docs/RESULTS.md`, Sections 3 and 6. |
| "Pre-registered" (e.g. Section 9.4.4) | Pre-specified in this repository: committed before the relevant results existed. No external registry was used. |
| "Independent methodological review" (v0.2 entry) | My own review with AI-assisted feedback; there was no external human expert review. |
| "Reference details should be checked … before the protocol is finalised." | The protocol's reference list was not revised. `docs/RESULTS.md`, Section 8 adds further literature. |

## 3. Departures from the protocol

1. **Deferred scope.** The v0.11 scope amendment, made before any result, deferred conditions C4 and C5 (H3, H4), the residual bank and artificial corruption, logistic regression and random forest (H5), and sensitivity analysis S1. Their methodology remains in the protocol.
2. **Post-hoc investigation of the H1 reversal.** `docs/RESULTS.md`, Section 4 is not part of the protocol. I designed it after the final evaluation, with the test outcomes known, and chose its thresholds after seeing the results. It is exploratory.
3. **H6 analysis method.** H6 was pre-specified as exploratory, but the class-level Spearman analysis in `docs/RESULTS.md`, Section 6 was chosen after the final evaluation.
4. **Timing of the statistical conventions.** The bootstrap, interval and seed-reporting conventions (v0.15) were fixed after model selection and final training on the training partition, but before any test output was produced.

I identified these from the protocol's revision history, the records in `configs/recognition/`, the commit history and `docs/RESULTS.md`, not from a line-by-line comparison of the code with the protocol, so the list is not a guarantee that no other departure exists. According to the freeze and evaluation records, the two confirmatory comparisons (H1 and H2) were evaluated once with the frozen settings.
