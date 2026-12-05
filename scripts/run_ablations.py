#!/usr/bin/env python3
"""Run mandatory ablations: background removal, gallery views per object, lighting variation."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_manifest
from src.features import FrozenEncoder
from src.pipeline import run_retrieval_experiment
from src.splits import load_split_csv, make_splits
from src.utils import ensure_dir, load_yaml, set_seed


def write_rows(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    cfg = load_yaml(ROOT / args.config)
    set_seed(int(cfg.get("seed", 42)))
    model_name = args.model or cfg["model"]["name"]
    device = cfg["model"].get("device", "cpu")
    image_size = int(cfg["data"].get("synthetic_fixture", {}).get("image_size", 224))
    ks = tuple(cfg["evaluation"].get("ks", [1, 5]))
    bins = tuple(cfg["evaluation"].get("viewpoint_bins", ["0-30", "30-60", "60-90", "90+"]))

    split_dir = ROOT / "data" / "splits"
    gallery = load_split_csv(split_dir / "test_gallery.csv")
    query = load_split_csv(split_dir / "test_query.csv")
    if not gallery or not query:
        raise SystemExit("Splits not found. Run prepare_splits.py first.")

    encoder = FrozenEncoder(name=model_name, device=device, image_size=image_size)
    out_dir = ensure_dir(ROOT / cfg["experiment"]["output_dir"])
    ablation_rows = []

    # 1) Background removal ablation (same gallery aggregation = none)
    for label, mode in [("whole_image", "whole"), ("center_crop", "center_crop"),
                        ("foreground_mask", "foreground_mask"), ("foreground_crop", "foreground_crop")]:
        _, row = run_retrieval_experiment(
            name=f"ablation_bg_{label}", gallery_records=gallery, query_records=query,
            encoder=encoder, mode=mode, gallery_agg="none",
            batch_size=int(cfg["model"].get("batch_size", 16)), image_size=image_size,
            normalize=True, ks=ks, viewpoint_bins=bins, output_dir=out_dir)
        ablation_rows.append({"ablation": "background_removal", "setting": label, **row})

    # 2) Gallery views per object ablation
    # rebuild splits with varying gallery view counts
    manifest_path = ROOT / cfg["data"]["synthetic_fixture"]["out_dir"] / "manifest.csv"
    all_records = load_manifest(manifest_path)
    for gvo in [1, 2, 3, 4]:
        split_records = make_splits(
            all_records,
            dev_object_ratio=float(cfg["splits"]["dev_object_ratio"]),
            gallery_views_per_object=gvo,
            query_views_per_object=int(cfg["splits"]["query_views_per_object"]),
            min_view_gap_degrees=float(cfg["splits"]["min_view_gap_degrees"]),
            seed=int(cfg["splits"].get("seed", 42)),
        )
        g = [r for r in split_records if r.split_group == "test" and r.role == "gallery"]
        q = [r for r in split_records if r.split_group == "test" and r.role == "query"]
        _, row = run_retrieval_experiment(
            name=f"ablation_gvo_{gvo}", gallery_records=g, query_records=q,
            encoder=encoder, mode="foreground_mask", gallery_agg="mean",
            batch_size=int(cfg["model"].get("batch_size", 16)), image_size=image_size,
            normalize=True, ks=ks, viewpoint_bins=bins, output_dir=out_dir)
        ablation_rows.append({"ablation": "gallery_views_per_object", "setting": f"{gvo}_views", **row})

    # 3) Lighting variation ablation
    for lighting in ["normal", "bright", "dim"]:
        q_sub = [r for r in query if r.lighting == lighting]
        if not q_sub:
            continue
        _, row = run_retrieval_experiment(
            name=f"ablation_lighting_{lighting}", gallery_records=gallery, query_records=q_sub,
            encoder=encoder, mode="foreground_mask", gallery_agg="mean",
            batch_size=int(cfg["model"].get("batch_size", 16)), image_size=image_size,
            normalize=True, ks=ks, viewpoint_bins=bins, output_dir=out_dir)
        ablation_rows.append({"ablation": "lighting_variation", "setting": lighting, **row})

    fieldnames = ["ablation", "setting", "experiment", "encoder", "mode", "gallery_agg",
                  "num_queries", "num_gallery_entries", "Recall@1", "Recall@5", "mAP"]
    write_rows(out_dir / "ablation.csv", ablation_rows, fieldnames)
    print(f"Ablations written to {out_dir / 'ablation.csv'}")
    for r in ablation_rows:
        print(f"  [{r['ablation']}] {r['setting']}: R@1={float(r['Recall@1']):.4f} R@5={float(r['Recall@5']):.4f} mAP={float(r['mAP']):.4f}")


if __name__ == "__main__":
    main()
