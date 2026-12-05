# cv-mini-2026-subject29-cross-view-retrieval (Subject 29)

**Students:** Haithem Bekkari, Yahia Hassan  
**Supervisor:** Naoui Mohammed Anouar

## Cross-View Object Retrieval with Frozen Vision Foundation Models

This repository implements a reproducible mini-project for **Subject 29**: cross-view object retrieval using frozen vision encoders. It compares whole-image and center-crop baselines against a simple proposed method that combines **segmented-foreground descriptors across multiple gallery views**.

> **Important transparency note:** The committed executed results in `experiments/` were produced on a **local synthetic multiview fixture** (license-clean, deterministically generated) because CO3D is large and requires authorized download/terms acceptance. The code also supports a CO3D-style subset layout; see `data/README.md` for authorized CO3D access instructions. No unexecuted CO3D experiment is reported as a result.

## Research question
Can foreground-aware embeddings from a frozen vision encoder retrieve the same physical object across substantially different viewpoints?

## Repository layout
See the required structure in this repo: `src/`, `scripts/`, `configs/`, `data/`, `experiments/`, `report/`, `prompts/`, `docs/`, `tests/`.

## Setup

```bash
# from repository root
uv venv .venv
uv pip install -r requirements.txt --python .venv/bin/python
```

Notes:
- The executed run uses `resnet18` (torchvision pretrained weights, downloaded by torchvision on first run).
- The code also supports DINOv2 (`dinov2_vits14`, `dinov2_vitb14`) via `torch.hub` and has a SigLIP path (requires `timm`/model availability).
- CPU is sufficient for the synthetic fixture.

## Exact reproducible run command (synthetic fixture, executed)

```bash
cd /path/to/cv-mini-2026-subject29-cross-view-retrieval
.venv/bin/python scripts/download_data.py --config configs/experiment.yaml && \
.venv/bin/python scripts/prepare_splits.py --config configs/experiment.yaml && \
.venv/bin/python scripts/run_baselines.py --config configs/experiment.yaml && \
.venv/bin/python scripts/run_proposed.py --config configs/experiment.yaml && \
.venv/bin/python scripts/run_ablations.py --config configs/experiment.yaml && \
.venv/bin/python scripts/evaluate.py --config configs/experiment.yaml
```

## Run on a real CO3D subset (authorized)
1. Obtain CO3D under its official terms (see `data/README.md`).
2. Place subset under `data/co3d_subset/<category>/<sequence_id>/images/`.
3. Set `data.source: co3d` in `configs/experiment.yaml`.
4. Run the same commands above (skip `download_data.py` unless using synthetic fixture).

## Tests

```bash
.venv/bin/python -m pytest -q   # if pytest installed
# or
.venv/bin/python - <<'PY'
from tests.test_pipeline import test_metrics, test_generate_fixture_and_splits
import tempfile, pathlib
test_metrics()
with tempfile.TemporaryDirectory() as d:
    test_generate_fixture_and_splits(pathlib.Path(d))
print('ok')
PY
```

## Outputs
- `experiments/results.csv` - baseline/proposed metrics.
- `experiments/ablation.csv` - ablation metrics.
- `experiments/*.json` - per-experiment details including per-query predictions.
- `experiments/figures/` - plots.
- `experiments/logs/` - run logs.
- `experiments/case_studies.md` - success/failure examples.
- `report/main.pdf` - compiled report (source in `report/main.tex`).

## Ethics / data rights
- No CO3D/ObjectNet media is redistributed.
- No credentials or private data are stored.
- See `data/README.md` and `docs/data_sources.csv`.
