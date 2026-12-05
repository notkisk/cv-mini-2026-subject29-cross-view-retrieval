"""Experiment runner."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .data import FrameRecord
from .features import FrozenEncoder
from .retrieval import (
    aggregate_gallery,
    compute_metrics,
    cosine_similarity_matrix,
    embed_records,
    metrics_by_viewpoint_gap,
    parse_bins,
    rank_gallery,
)
from .utils import ensure_dir, save_json


def run_retrieval_experiment(
    *,
    name: str,
    gallery_records: List[FrameRecord],
    query_records: List[FrameRecord],
    encoder: FrozenEncoder,
    mode: str,
    gallery_agg: str,
    batch_size: int = 16,
    image_size: int = 224,
    normalize: bool = True,
    ks=(1, 5),
    viewpoint_bins=("0-30", "30-60", "60-90", "90+"),
    output_dir: str | Path = "experiments",
) -> Dict:
    output_dir = ensure_dir(output_dir)
    # Embed
    g_emb = embed_records(gallery_records, encoder, mode=mode, batch_size=batch_size, image_size=image_size)
    q_emb = embed_records(query_records, encoder, mode=mode, batch_size=batch_size, image_size=image_size)

    g_ids, g_emb_agg, _ = aggregate_gallery(gallery_records, g_emb, agg=gallery_agg)

    sims = cosine_similarity_matrix(q_emb, g_emb_agg, normalize=normalize)
    ranks = rank_gallery(sims)
    metrics = compute_metrics(query_records, g_ids, ranks, ks=ks)
    bins = parse_bins(viewpoint_bins)
    gap_rows = metrics_by_viewpoint_gap(query_records, gallery_records, g_ids, ranks, bins=bins, ks=ks)

    # per-query details for case studies
    per_query = []
    for i, q in enumerate(query_records):
        pred_ids = [g_ids[j] for j in ranks[i, :5]]
        per_query.append({
            "query_object": q.object_id,
            "query_frame": q.frame_id,
            "query_path": q.path,
            "query_angle": q.view_angle,
            "query_lighting": q.lighting,
            "top5_pred_object_ids": pred_ids,
            "correct_at_1": pred_ids[0] == q.object_id,
            "correct_at_5": q.object_id in pred_ids,
        })

    result = {
        "name": name,
        "mode": mode,
        "gallery_agg": gallery_agg,
        "encoder": encoder.name,
        "normalize": normalize,
        "metrics": metrics,
        "by_viewpoint_gap": gap_rows,
        "per_query": per_query,
    }

    save_json(Path(output_dir) / f"{name}.json", result)

    # flat row for results.csv
    row = {
        "experiment": name,
        "encoder": encoder.name,
        "mode": mode,
        "gallery_agg": gallery_agg,
        "num_queries": metrics.get("num_queries", 0),
        "num_gallery_entries": metrics.get("num_gallery_entries", 0),
        "Recall@1": metrics.get("Recall@1"),
        "Recall@5": metrics.get("Recall@5"),
        "mAP": metrics.get("mAP"),
    }
    return result, row
