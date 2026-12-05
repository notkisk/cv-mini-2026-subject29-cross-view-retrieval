# AI Usage Declaration

## Tools used
- OpenCode (AI coding agent) with model "Big Pickle" (opencode/big-pickle) — used on 2026-12-05 to scaffold the repository, implement code, run local experiments, and draft documentation/report text.

## How AI outputs were used
- Code generation: AI drafted scripts/modules for data generation, splits, feature extraction, retrieval evaluation, plotting, and tests.
- Experiment execution: commands were run locally by the agent; numerical outputs come from actual executed runs logged in `experiments/logs/`.
- Writing: AI drafted README, protocol, limitations, and LaTeX report text based on the actual executed results.

## Human/student responsibilities (required)
- The student must review every file, understand the method and results, verify claims, and be able to defend the submission.
- The student must replace placeholder identity fields (student ID/name/repo URL) before final submission.
- The student must re-check dataset licenses/terms before using real CO3D/ObjectNet data.
- Any result reported as executed must correspond to committed logs/CSVs; this repo includes synthetic-fixture validation runs only.

## Verification performed by agent
- Smoke tests for data/split/metric logic were executed (`tests/test_pipeline.py` logic).
- End-to-end pipeline was executed on the synthetic fixture; outputs saved to `experiments/results.csv`, `experiments/ablation.csv`, `experiments/*.json`, `experiments/figures/`, and `experiments/logs/`.
- LaTeX report was compiled with `tectonic`.

## Limits
- No real CO3D experiment was executed in this environment. CO3D is documented as the target dataset with access instructions.
- The executed numbers are from a synthetic fixture and should not be presented as CO3D benchmark performance.
