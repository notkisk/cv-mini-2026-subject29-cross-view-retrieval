#!/usr/bin/env python3
"""Create deterministic object-disjoint gallery/query splits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_manifest, load_co3d_layout
from src.splits import make_splits, save_splits
from src.utils import load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / args.config)
    source = cfg["data"]["source"]
    if source == "synthetic_fixture":
        manifest = ROOT / cfg["data"]["synthetic_fixture"]["out_dir"] / "manifest.csv"
        records = load_manifest(manifest)
    elif source == "co3d":
        c = cfg["data"]["co3d"]
        records = load_co3d_layout(ROOT / c["root"], c["categories"],
                                   c.get("max_objects_per_category", 20),
                                   c.get("max_frames_per_object", 12))
    else:
        raise SystemExit(f"Unknown source: {source}")

    s = cfg["splits"]
    split_records = make_splits(
        records,
        dev_object_ratio=float(s["dev_object_ratio"]),
        gallery_views_per_object=int(s["gallery_views_per_object"]),
        query_views_per_object=int(s["query_views_per_object"]),
        min_view_gap_degrees=float(s["min_view_gap_degrees"]),
        seed=int(s.get("seed", 42)),
    )
    out = ROOT / "data" / "splits"
    save_splits(split_records, out)
    n_test_q = sum(1 for r in split_records if r.split_group == "test" and r.role == "query")
    n_test_g = sum(1 for r in split_records if r.split_group == "test" and r.role == "gallery")
    n_dev = len(set(r.object_id for r in split_records if r.split_group == "dev"))
    n_test = len(set(r.object_id for r in split_records if r.split_group == "test"))
    print(f"Splits written to {out}")
    print(f"Dev objects: {n_dev}, Test objects: {n_test}")
    print(f"Test gallery: {n_test_g}, Test query: {n_test_q}")


if __name__ == "__main__":
    main()
