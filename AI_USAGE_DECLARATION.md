# AI Usage Declaration

## Tools used
- OpenCode (AI coding agent) with model "Big Pickle" (opencode/big-pickle) — used on 2026-12-05 to scaffold the repository, implement code, run experiments, and draft documentation/report text.

## How AI outputs were used
- Code generation: AI drafted scripts/modules for data generation, splits, feature extraction, retrieval evaluation, plotting, and tests.
- Experiment execution: commands were run locally by the agent; numerical outputs come from actual executed runs logged in `experiments/logs/`.
- Writing: AI drafted README, protocol, limitations, and LaTeX report text based on the executed results.

## Verification and real tested experiments
- Smoke tests were executed for data/split/metric logic (`tests/test_pipeline.py` logic run via Python; passed).
- Real end-to-end experiments were executed on the deterministic synthetic multiview fixture (frozen ResNet18 encoder, CPU):
  - `scripts/download_data.py` generated the fixture (192 frames, 24 objects).
  - `scripts/prepare_splits.py` created object-disjoint gallery/query splits (18 test objects, 36 test queries).
  - `scripts/run_baselines.py` ran whole-image and center-crop baselines (real outputs recorded).
  - `scripts/run_proposed.py` ran the proposed foreground-masked multi-view mean method (real output recorded).
  - `scripts/run_ablations.py` ran background-removal, gallery-views-per-object, and lighting-variation ablations (real outputs recorded).
  - `scripts/evaluate.py` generated comparison plots and case studies.
- Evidence of executed runs is committed in `experiments/results.csv`, `experiments/ablation.csv`, `experiments/*.json`, `experiments/figures/`, `experiments/case_studies.md`, and `experiments/logs/`.
- LaTeX report was compiled with `latexmk`/`pdflatex` into `report/main.pdf`.

## Limits
- No real CO3D experiment was executed in this environment. CO3D is documented as the target dataset with access instructions.
- The executed numbers are from a synthetic fixture and should not be presented as CO3D benchmark performance.
