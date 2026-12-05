# Research Protocol

## Topic
Cross-View Object Retrieval with Frozen Vision Foundation Models (Subject 29).

## Research question
Can foreground-aware embeddings from a frozen vision encoder retrieve the same physical object across substantially different viewpoints?

## Hypothesis
A frozen encoder provides useful semantic features, but whole-image embeddings are contaminated by background and view-dependent context. Segmenting the foreground and aggregating multiple gallery views should improve same-object retrieval, especially at larger viewpoint gaps.

## Scope (6-week / mini-project)
- Build instance/object-disjoint gallery/query splits from a public multiview subset (CO3D target) or a local synthetic fixture for executable validation.
- Do **not** reconstruct 3D meshes.
- Use frozen encoders only (no backbone fine-tuning).

## Data
- Target benchmark: CO3D selected object sequences with verified object identity and view information (not redistributed here).
- Executed validation run: deterministic synthetic multiview fixture generated locally by `scripts/download_data.py`.
- Split policy: object-disjoint dev/test; within-object gallery/query role assignment with minimum viewpoint gap; no frame reused across gallery/query.

## Methods
- Baseline 1: whole-image cosine retrieval.
- Baseline 2: center-crop cosine retrieval.
- Proposed: segmented-foreground descriptor + mean aggregation across multiple gallery views.

## Primary evaluation
- Recall@1, Recall@5, mAP.
- Performance versus viewpoint gap bins.

## Mandatory ablations
- Background removal (whole/center/foreground mask/foreground crop).
- Gallery views per object (1/2/3/4).
- Lighting variation (normal/bright/dim).

## Safeguards
- No train/test object identity leakage.
- No adjacent-frame leakage across object-disjoint splits; gallery/query use different frames with viewpoint-gap constraint.
- No unexecuted experiments reported as real results.
- Real CO3D evaluation is documented as the target; synthetic fixture results are labeled as executed fixture validation.

## Reproducibility
- Fixed seeds in config.
- Pinned dependency list in `requirements.txt`.
- Commands documented in `README.md`.
- Raw CSV/JSON outputs and logs committed under `experiments/`.
