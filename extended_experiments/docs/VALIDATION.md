# Reproduction checks — 2026-12-12

This compact teacher package removes development handoffs/logs, duplicate datasets, old personal
notebooks and first-experiment results. One frozen dataset and the current main/E4 experiments
remain. The adjacent model/ scientific code/results and data_analysis/ files are unchanged.
The model/README.md cross-reference points to extended_experiments/.

## Executed checks

- Consolidated tests: 83 passed, 1 Windows-only test skipped; 3 subtests passed.
- Original data verifier in an isolated runtime layout: 615 images, 1,251 frozen asset checksums
  and 40 exact preprocessing pixel references passed on this Mac.
- All 6,475 main and 925 E4 saved native prediction masks were checked against GT. Dice, IoU,
  precision and recall match the delivered CSVs with maximum absolute error zero.
- Both main and E4 source aggregates, registered plans/locks, checkpoint hashes and completion
  records passed. The main/E4 training implementations and original feature definitions retain
  their original hashes; analysis imports support the compact layout.
- Main and E4 analysis and figure commands completed in fresh workspaces. 27 key quantitative
  tables match the original current-experiment tables with absolute tolerance 1e-12.
- The reproduction notebook's six code cells execute without errors and read results from disk.
- All 8,806 retained data/run/evaluation files match the pre-cleanup hashes. All 4,966 files
  outside extended_experiments, excluding the root and model READMEs, remain byte-identical.

Run `python -m reproduction verify` for the current retained-file count and machine-readable
checks. Its reference inventory covers the retained teacher package; it does not claim to verify
removed development files or reconstruct the full old workspace archive.

## Scope

These checks use macOS CPU. No new model training or CUDA forward replay was performed here.
The recorded Windows replay evidence is retained in protocol/recorded_main_verification.json
and protocol/e4/verification_e4.json. CUDA commands retain the recorded environment/device guards.

The original Windows strict CLAHE hash mismatch and bounded pixel check are distinct; the
record is protocol/preprocessing_check_windows.json. The failed main pilot, all-background grid
run and failed E4 repeatability gate remain documented as failures/deviations. No source,
reference, data split or checkpoint was changed to force a pass.
