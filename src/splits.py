"""Deterministic object-disjoint splits for cross-view retrieval.

Design:
- Objects are split into dev/test (object-disjoint) so evaluation measures
  generalization to unseen object identities.
- Within each object, views are assigned to gallery or query roles.
- Gallery/query views for the same object must be different frames and
  separated by a minimum viewpoint gap to avoid near-duplicate leakage.
- The same physical object identity appears in both gallery and query
  (retrieval target), but never across dev/test object splits.
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from .data import FrameRecord
from .utils import ensure_dir


def make_splits(records: List[FrameRecord], dev_object_ratio: float = 0.25,
                gallery_views_per_object: int = 2, query_views_per_object: int = 2,
                min_view_gap_degrees: float = 30.0, seed: int = 42) -> List[FrameRecord]:
    rng = random.Random(seed)
    by_obj: Dict[str, List[FrameRecord]] = defaultdict(list)
    for r in records:
        by_obj[r.object_id].append(r)
    for obj in by_obj:
        by_obj[obj].sort(key=lambda x: x.view_angle)

    obj_ids = sorted(by_obj.keys())
    rng.shuffle(obj_ids)
    n_dev = max(1, int(round(len(obj_ids) * dev_object_ratio)))
    dev_ids = set(obj_ids[:n_dev])
    test_ids = set(obj_ids[n_dev:])
    if not test_ids:
        # tiny dataset fallback
        test_ids = set(obj_ids[-1:])
        dev_ids = set(obj_ids[:-1])

    out: List[FrameRecord] = []
    for obj_id in obj_ids:
        frames = by_obj[obj_id]
        group = "dev" if obj_id in dev_ids else "test"
        # pick gallery views spread out, then query views with enough gap
        indices = list(range(len(frames)))
        rng_obj = random.Random(seed + hash(obj_id) % 100000)
        rng_obj.shuffle(indices)
        gallery_idx = sorted(indices[:gallery_views_per_object])
        # query candidates: not in gallery and sufficiently far from nearest gallery view
        gallery_angles = [frames[i].view_angle for i in gallery_idx]
        candidates = []
        for i in indices[gallery_views_per_object:]:
            ang = frames[i].view_angle
            gap = min(abs(ang - ga) for ga in gallery_angles) if gallery_angles else 999
            candidates.append((i, gap))
        # prefer candidates meeting min gap; fall back to max-gap
        candidates.sort(key=lambda x: (-int(x[1] >= min_view_gap_degrees), -x[1]))
        query_idx = sorted([i for i, _ in candidates[:query_views_per_object]])
        assigned = set(gallery_idx) | set(query_idx)

        for i, fr in enumerate(frames):
            role = "gallery" if i in gallery_idx else ("query" if i in query_idx else "unused")
            out.append(FrameRecord(
                object_id=fr.object_id,
                frame_id=fr.frame_id,
                path=fr.path,
                view_angle=fr.view_angle,
                lighting=fr.lighting,
                background=fr.background,
                split_group=group,
                role=role,
            ))
    return out


def save_splits(records: List[FrameRecord], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    fieldnames = ["object_id", "frame_id", "path", "view_angle", "lighting", "background", "split_group", "role"]
    for group in ["dev", "test"]:
        for role in ["gallery", "query", "unused"]:
            rows = [r for r in records if r.split_group == group and r.role == role]
            path = out_dir / f"{group}_{role}.csv"
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for r in rows:
                    w.writerow(r.__dict__)
    # full manifest
    with open(out_dir / "all_splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow(r.__dict__)


def load_split_csv(path: str | Path) -> List[FrameRecord]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(FrameRecord(
                object_id=row["object_id"], frame_id=row["frame_id"], path=row["path"],
                view_angle=float(row["view_angle"]), lighting=row.get("lighting", "unknown"),
                background=row.get("background", "unknown"), split_group=row.get("split_group", ""),
                role=row.get("role", "")))
    return rows
