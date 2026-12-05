"""Retrieval and evaluation."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .data import FrameRecord
from .features import FrozenEncoder, apply_foreground, center_crop, load_image, load_or_make_mask


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, eps, None)


def embed_records(records: List[FrameRecord], encoder: FrozenEncoder, mode: str = "whole",
                  batch_size: int = 16, image_size: int = 224) -> np.ndarray:
    """mode: whole | center_crop | foreground_mask | foreground_crop"""
    images = []
    for r in records:
        img = load_image(r.path, image_size=image_size).resize((image_size, image_size))
        if mode == "whole":
            proc = img
        elif mode == "center_crop":
            proc = center_crop(img, fraction=0.7).resize((image_size, image_size))
        elif mode == "foreground_mask":
            mask = load_or_make_mask(r, img)
            proc = apply_foreground(img, mask, mode="mask_black").resize((image_size, image_size))
        elif mode == "foreground_crop":
            mask = load_or_make_mask(r, img)
            proc = apply_foreground(img, mask, mode="crop_bbox").resize((image_size, image_size))
        else:
            raise ValueError(mode)
        images.append(proc)
    emb = encoder.encode_pil_images(images, batch_size=batch_size)
    return emb


def aggregate_gallery(records: List[FrameRecord], embeddings: np.ndarray,
                      agg: str = "none") -> Tuple[List[str], np.ndarray, Dict[str, List[int]]]:
    """Aggregate gallery embeddings per object.

    agg='none': keep one entry per gallery frame (object_id may repeat).
    agg='mean': average all gallery view embeddings per object.
    Returns (object_ids, embeddings, mapping object_id->source indices).
    """
    if agg == "none":
        return [r.object_id for r in records], embeddings, {r.object_id: [i] for i, r in enumerate(records)}
    by_obj: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_obj[r.object_id].append(i)
    obj_ids = sorted(by_obj.keys())
    vecs = []
    mapping = {}
    for oid in obj_ids:
        idxs = by_obj[oid]
        mapping[oid] = idxs
        vecs.append(embeddings[idxs].mean(axis=0))
    return obj_ids, np.stack(vecs, axis=0), mapping


def cosine_similarity_matrix(queries: np.ndarray, gallery: np.ndarray, normalize: bool = True) -> np.ndarray:
    q = l2_normalize(queries) if normalize else queries
    g = l2_normalize(gallery) if normalize else gallery
    return q @ g.T


def rank_gallery(sims: np.ndarray) -> np.ndarray:
    # descending similarity
    return np.argsort(-sims, axis=1)


def compute_metrics(query_records: List[FrameRecord], gallery_ids: Sequence[str], ranks: np.ndarray,
                    ks: Sequence[int] = (1, 5)) -> Dict[str, float]:
    """gallery_ids: object_id per gallery entry (aligned with rank indices)."""
    n = len(query_records)
    if n == 0:
        return {f"Recall@{k}": 0.0 for k in ks} | {"mAP": 0.0}
    correct_obj = [r.object_id for r in query_records]
    out = {}
    for k in ks:
        hits = 0
        for i in range(n):
            topk = [gallery_ids[j] for j in ranks[i, :k]]
            if correct_obj[i] in topk:
                hits += 1
        out[f"Recall@{k}"] = hits / n
    # mAP
    aps = []
    for i in range(n):
        rel = [1 if gallery_ids[j] == correct_obj[i] else 0 for j in ranks[i]]
        if sum(rel) == 0:
            aps.append(0.0)
            continue
        cum = 0.0
        found = 0
        for rank_pos, is_rel in enumerate(rel, start=1):
            if is_rel:
                found += 1
                cum += found / rank_pos
        aps.append(cum / sum(rel))
    out["mAP"] = float(np.mean(aps))
    out["num_queries"] = n
    out["num_gallery_entries"] = len(gallery_ids)
    return out


def viewpoint_gap(query: FrameRecord, gallery_records: List[FrameRecord]) -> float:
    """Minimum absolute viewpoint angle gap to same-object gallery views."""
    same = [g for g in gallery_records if g.object_id == query.object_id]
    if not same:
        return float("nan")
    return min(abs(query.view_angle - g.view_angle) for g in same)


def metrics_by_viewpoint_gap(query_records: List[FrameRecord], gallery_records: List[FrameRecord],
                             gallery_ids: Sequence[str], ranks: np.ndarray,
                             bins: Sequence[Tuple[str, float, float]], ks: Sequence[int] = (1, 5)) -> List[Dict]:
    rows = []
    gaps = np.array([viewpoint_gap(q, gallery_records) for q in query_records])
    for name, lo, hi in bins:
        mask = (gaps >= lo) & (gaps < hi)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            rows.append({"gap_bin": name, "count": 0, **{f"Recall@{k}": None for k in ks}, "mAP": None})
            continue
        sub_q = [query_records[i] for i in idxs]
        sub_ranks = ranks[idxs]
        m = compute_metrics(sub_q, gallery_ids, sub_ranks, ks=ks)
        rows.append({"gap_bin": name, "count": int(len(idxs)),
                     **{f"Recall@{k}": m[f"Recall@{k}"] for k in ks}, "mAP": m["mAP"]})
    return rows


def parse_bins(bin_specs: Sequence[str]) -> List[Tuple[str, float, float]]:
    out = []
    for spec in bin_specs:
        name = spec
        if spec.endswith("+"):
            lo = float(spec[:-1])
            hi = float("inf")
        else:
            lo, hi = spec.split("-")
            lo, hi = float(lo), float(hi)
        out.append((name, lo, hi))
    return out
