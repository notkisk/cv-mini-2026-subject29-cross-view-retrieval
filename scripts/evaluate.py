#!/usr/bin/env python3
"""Aggregate results and generate figures/case studies."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import ensure_dir, load_yaml


def read_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    args = ap.parse_args()
    cfg = load_yaml(ROOT / args.config)
    out_dir = ROOT / cfg["experiment"]["output_dir"]
    fig_dir = ensure_dir(out_dir / "figures")
    ensure_dir(ROOT / "report" / "figures")

    results = read_csv(out_dir / "results.csv")
    # main comparison
    names = [r["experiment"] for r in results]
    r1 = [float(r["Recall@1"]) for r in results]
    r5 = [float(r["Recall@5"]) for r in results]
    mapv = [float(r["mAP"]) for r in results]

    x = range(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - width for i in x], r1, width, label="Recall@1")
    ax.bar(list(x), r5, width, label="Recall@5")
    ax.bar([i + width for i in x], mapv, width, label="mAP")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Cross-view retrieval: baselines vs proposed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "main_comparison.png", dpi=180)
    fig.savefig(ROOT / "report" / "figures" / "main_comparison.png", dpi=180)
    plt.close(fig)

    # viewpoint gap curve (from JSONs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in names:
        p = out_dir / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        rows = d.get("by_viewpoint_gap", [])
        xs = [r["gap_bin"] for r in rows]
        ys = [r["Recall@1"] if r["Recall@1"] is not None else float("nan") for r in rows]
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("Viewpoint gap bin (degrees)")
    ax.set_ylabel("Recall@1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Recall@1 vs viewpoint gap")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "recall_vs_viewpoint_gap.png", dpi=180)
    fig.savefig(ROOT / "report" / "figures" / "recall_vs_viewpoint_gap.png", dpi=180)
    plt.close(fig)

    # ablations
    abl_path = out_dir / "ablation.csv"
    if abl_path.exists():
        abls = read_csv(abl_path)
        for abl_name in sorted(set(r["ablation"] for r in abls)):
            sub = [r for r in abls if r["ablation"] == abl_name]
            labels = [r["setting"] for r in sub]
            x = range(len(labels))
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar([i - 0.2 for i in x], [float(r["Recall@1"]) for r in sub], 0.2, label="Recall@1")
            ax.bar([i for i in x], [float(r["Recall@5"]) for r in sub], 0.2, label="Recall@5")
            ax.bar([i + 0.2 for i in x], [float(r["mAP"]) for r in sub], 0.2, label="mAP")
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels, rotation=15, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_title(f"Ablation: {abl_name}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(fig_dir / f"ablation_{abl_name}.png", dpi=180)
            fig.savefig(ROOT / "report" / "figures" / f"ablation_{abl_name}.png", dpi=180)
            plt.close(fig)

    # case studies
    case_path = out_dir / "case_studies.md"
    lines = ["# Case studies (test split)", ""]
    for name in names:
        p = out_dir / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        per = d.get("per_query", [])
        failures = [q for q in per if not q["correct_at_1"]][:3]
        successes = [q for q in per if q["correct_at_1"]][:2]
        lines.append(f"## {name}")
        lines.append("")
        lines.append("### Success examples")
        for s in successes:
            lines.append(f"- query `{s['query_object']}/{s['query_frame']}` (angle={s['query_angle']:.1f}, {s['query_lighting']}): top1={s['top5_pred_object_ids'][0]} (correct)")
        if not successes:
            lines.append("- (none)")
        lines.append("")
        lines.append("### Failure examples")
        for s in failures:
            lines.append(f"- query `{s['query_object']}/{s['query_frame']}` (angle={s['query_angle']:.1f}, {s['query_lighting']}): top5={s['top5_pred_object_ids']} (gt={s['query_object']})")
        if not failures:
            lines.append("- (none)")
        lines.append("")
    case_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote figures to {fig_dir} and case studies to {case_path}")


if __name__ == "__main__":
    main()
