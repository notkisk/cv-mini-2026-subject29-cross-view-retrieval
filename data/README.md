# Data README

## What this folder contains

- `synthetic_multiview/` (generated locally): a small, license-clean synthetic multiview object dataset used for the executed end-to-end validation run in this repository. It is generated deterministically by `scripts/download_data.py` and is safe to regenerate/redistribute (no third-party images).
- `splits/`: deterministic object-disjoint train/dev/test role manifests (CSV).
- `sample/`: optional small sample; the synthetic fixture itself is small and stored under `synthetic_multiview/` when generated.
- `dataset_manifest.csv`: manifest of all frames used in the executed run.

## CO3D (target benchmark, not redistributed)

The subject specifies **CO3D (Common Objects in 3D)** as the target multiview dataset.

- Official project page: https://ai.meta.com/datasets/co3d-downloads/
- Paper: Reizenstein et al., "Common Objects in 3D: Large-Scale Learning and Evaluation of Real-life 3D Category Reconstruction", ICCV 2021.
- GitHub: https://github.com/facebookresearch/co3d
- License/terms: review the official CO3D dataset license/terms on the Meta dataset page before download/use. This repository does **not** redistribute CO3D data.
- Access date checked: 2026-12-05 (terms page should be re-checked before any reuse).

### How to obtain CO3D (authorized)
1. Review and accept the CO3D license/terms on the official Meta page.
2. Download the desired categories/sequences using the official CO3D download instructions/tools.
3. Place the subset under `data/co3d_subset/<category>/<sequence_id>/images/*.jpg`.
4. Update `configs/experiment.yaml`:
   - `data.source: co3d`
   - `data.co3d.root: data/co3d_subset`
   - set categories / limits
5. Run:
   ```bash
   .venv/bin/python scripts/prepare_splits.py --config configs/experiment.yaml
   .venv/bin/python scripts/run_baselines.py --config configs/experiment.yaml
   .venv/bin/python scripts/run_proposed.py --config configs/experiment.yaml
   .venv/bin/python scripts/run_ablations.py --config configs/experiment.yaml
   .venv/bin/python scripts/evaluate.py --config configs/experiment.yaml
   ```

## ObjectNet (comparison reference, not used as training data)

ObjectNet is referenced as a viewpoint-shift recognition benchmark for comparison context.

- Official site: https://objectnet.dev/
- Paper: Barbu et al., "ObjectNet: A large-scale bias-controlled dataset for pushing the limits of object recognition models", NeurIPS 2019.
- License/terms: ObjectNet has its own license/terms; review before download. This repository does not redistribute ObjectNet.

## Leakage / split policy

- Object identities are split object-disjoint into dev/test.
- Within an object, gallery and query roles use different frames.
- Splits are deterministic (seeded) and stored in `data/splits/`.
- No adjacent-frame leakage across object-disjoint splits is possible because splits are by object identity; within-object gallery/query selection enforces a minimum viewpoint gap.
