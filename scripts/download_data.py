#!/usr/bin/env python3
"""Prepare dataset for the experiment.

Default: generates a reproducible synthetic multiview fixture (license-clean).
Optional: verifies a user-provided CO3D subset directory exists.

This script does NOT bypass CO3D terms. For CO3D, follow data/README.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import generate_synthetic_fixture
from src.utils import load_yaml, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--source", default=None, help="synthetic_fixture|co3d")
    args = ap.parse_args()

    cfg = load_yaml(ROOT / args.config)
    source = args.source or cfg["data"]["source"]

    if source == "synthetic_fixture":
        s = cfg["data"]["synthetic_fixture"]
        out = ROOT / s["out_dir"]
        records = generate_synthetic_fixture(
            out_dir=out,
            num_objects=int(s["num_objects"]),
            views_per_object=int(s["views_per_object"]),
            image_size=int(s.get("image_size", 224)),
            seed=int(cfg.get("seed", 42)),
            backgrounds=s.get("backgrounds"),
        )
        print(f"Generated synthetic fixture: {len(records)} frames at {out}")
        print(f"Manifest: {out / 'manifest.csv'}")
    elif source == "co3d":
        root = ROOT / cfg["data"]["co3d"]["root"]
        if not root.exists():
            raise SystemExit(
                f"CO3D subset not found at {root}. See data/README.md for authorized download instructions. "
                "This project does not redistribute CO3D."
            )
        print(f"CO3D subset found at {root}. Use scripts/run_baselines.py with config pointing to co3d source.")
    else:
        raise SystemExit(f"Unknown source: {source}")


if __name__ == "__main__":
    main()
