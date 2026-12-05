#!/usr/bin/env python3
"""Run proposed method: segmented-foreground descriptors aggregated across multiple gallery views."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import FrozenEncoder
from src.pipeline import run_retrieval_experiment
from src.splits import load_split_csv
from src.utils import ensure_dir, load_yaml, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    cfg = load_yaml(ROOT / args.config)
    set_seed(int(cfg.get("seed", 42)))
    model_name = args.model or cfg["model"]["name"]
    device = cfg["model"].get("device", "cpu")
    image_size = int(cfg["data"].get("synthetic_fixture", {}).get("image_size", 224))

    split_dir = ROOT / "data" / "splits"
    gallery = load_split_csv(split_dir / f"{args.split}_gallery.csv")
    query = load_split_csv(split_dir / f"{args.split}_query.csv")
    if not gallery or not query:
        raise SystemExit("Splits not found. Run scripts/download_data.py and scripts/prepare_splits.py first.")

    encoder = FrozenEncoder(name=model_name, device=device, image_size=image_size)
    out_dir = ROOT / cfg["experiment"]["output_dir"]
    ensure_dir(out_dir)

    # Proposed: foreground-masked embeddings + mean aggregation across gallery views per object
    result, row = run_retrieval_experiment(
        name="proposed_fg_multiview_mean",
        gallery_records=gallery,
        query_records=query,
        encoder=encoder,
        mode="foreground_mask",
        gallery_agg="mean",
        batch_size=int(cfg["model"].get("batch_size", 16)),
        image_size=image_size,
        normalize=bool(cfg["retrieval"].get("normalize", True)),
        ks=tuple(cfg["evaluation"].get("ks", [1, 5])),
        viewpoint_bins=tuple(cfg["evaluation"].get("viewpoint_bins", ["0-30", "30-60", "60-90", "90+"])),
        output_dir=out_dir,
    )
    m = row
    print(f"proposed_fg_multiview_mean: Recall@1={m['Recall@1']:.4f} Recall@5={m['Recall@5']:.4f} mAP={m['mAP']:.4f}")

    results_path = out_dir / "results.csv"
    existing = []
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r["experiment"] != "proposed_fg_multiview_mean"]
    fieldnames = ["experiment", "encoder", "mode", "gallery_agg", "num_queries", "num_gallery_entries", "Recall@1", "Recall@5", "mAP"]
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in existing + [row]:
            w.writerow(r)
    print(f"Results written to {results_path}")


if __name__ == "__main__":
    main()
