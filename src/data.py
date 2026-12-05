"""Dataset loading and synthetic fixture generation.

The synthetic fixture is a fully reproducible, license-clean multiview object dataset
used to validate the pipeline end-to-end. It simulates viewpoint changes with
perspective transforms, scale/translation, background changes, and lighting variation.

For real experiments, the loader supports a CO3D-style directory layout (see data/README.md).
"""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .utils import ensure_dir


@dataclass
class FrameRecord:
    object_id: str
    frame_id: str
    path: str
    view_angle: float  # degrees, proxy for viewpoint
    lighting: str
    background: str
    split_group: str = ""  # dev/test
    role: str = ""  # gallery/query/unused


def _make_object_canvas(seed: int, size: int = 224) -> Tuple[Image.Image, Image.Image]:
    """Create a distinct object on transparent background. Returns (rgba_object, mask)."""
    rng = random.Random(seed)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    mask_draw = ImageDraw.Draw(mask)

    # base color
    color = (rng.randint(30, 225), rng.randint(30, 225), rng.randint(30, 225), 255)
    accent = (rng.randint(30, 225), rng.randint(30, 225), rng.randint(30, 225), 255)
    cx, cy = size // 2 + rng.randint(-10, 10), size // 2 + rng.randint(-10, 10)

    shape_type = seed % 4
    if shape_type == 0:
        # rounded rectangle + inner bar (backpack-like)
        box = [cx - 55, cy - 65, cx + 55, cy + 65]
        draw.rounded_rectangle(box, radius=12, fill=color)
        mask_draw.rounded_rectangle(box, radius=12, fill=255)
        draw.rectangle([cx - 35, cy - 20, cx + 35, cy + 20], fill=accent)
        draw.rectangle([cx - 45, cy - 60, cx - 25, cy - 30], fill=accent)
    elif shape_type == 1:
        # circle + stripes (toy-like)
        box = [cx - 60, cy - 50, cx + 60, cy + 50]
        draw.ellipse(box, fill=color)
        mask_draw.ellipse(box, fill=255)
        for i in range(-2, 3):
            y = cy + i * 15
            draw.rectangle([cx - 55, y - 4, cx + 55, y + 4], fill=accent)
    elif shape_type == 2:
        # polygon (chair-like silhouette)
        pts = [(cx, cy - 70), (cx + 55, cy - 10), (cx + 35, cy + 70), (cx - 35, cy + 70), (cx - 55, cy - 10)]
        draw.polygon(pts, fill=color)
        mask_draw.polygon(pts, fill=255)
        draw.rectangle([cx - 20, cy - 5, cx + 20, cy + 35], fill=accent)
    else:
        # composite (mug-like)
        draw.rectangle([cx - 45, cy - 55, cx + 45, cy + 55], fill=color)
        mask_draw.rectangle([cx - 45, cy - 55, cx + 45, cy + 55], fill=255)
        draw.ellipse([cx + 20, cy - 25, cx + 70, cy + 25], outline=accent, width=8)
        draw.ellipse([cx - 30, cy - 45, cx + 30, cy - 15], fill=accent)

    # add texture dots for feature richness
    for _ in range(80):
        x = cx + rng.randint(-50, 50)
        y = cy + rng.randint(-60, 60)
        r = rng.randint(1, 3)
        dc = tuple(max(0, min(255, c + rng.randint(-40, 40))) for c in color[:3]) + (255,)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=dc)

    return canvas, mask


def _background(kind: str, size: int, seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (size, size), (0, 0, 0))
    px = img.load()
    if kind == "indoor":
        base = (210, 190, 170)
    elif kind == "outdoor":
        base = (120, 170, 210)
    else:
        base = (rng.randint(80, 220), rng.randint(80, 220), rng.randint(80, 220))
    for y in range(size):
        for x in range(size):
            noise = rng.randint(-15, 15)
            # simple gradient/wall-floor hint
            if kind == "indoor" and y > size * 0.65:
                b = (160, 130, 100)
            elif kind == "outdoor" and y > size * 0.6:
                b = (100, 160, 90)
            else:
                b = base
            px[x, y] = tuple(max(0, min(255, b[i] + noise)) for i in range(3))
    # blur slightly
    img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
    return img


def _apply_viewpoint(obj: Image.Image, mask: Image.Image, angle_deg: float, size: int) -> Tuple[Image.Image, Image.Image]:
    """Simulate viewpoint by perspective-like affine transform + horizontal shift/scale."""
    # angle in [-75,75] controls apparent yaw
    yaw = max(-75, min(75, angle_deg))
    scale_x = 0.45 + 0.55 * math.cos(math.radians(abs(yaw)))
    shear = 0.35 * math.sin(math.radians(yaw))
    # PIL affine: data is (a,b,c,d,e,f) for x=a*x+b*y+c
    # approximate yaw via horizontal scale and shear
    a = scale_x
    b = shear * 0.3
    c = (1 - a) * size / 2 - b * size / 2
    d = shear * 0.05
    e = 1.0 - abs(yaw) * 0.0015
    f = (1 - e) * size / 2 - d * size / 2
    obj2 = obj.transform((size, size), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BICUBIC)
    mask2 = mask.transform((size, size), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BICUBIC)
    # slight rotation for realism
    rot = yaw * 0.08
    obj2 = obj2.rotate(rot, resample=Image.BICUBIC, expand=False)
    mask2 = mask2.rotate(rot, resample=Image.BICUBIC, expand=False)
    return obj2, mask2


def generate_synthetic_fixture(out_dir: str | Path, num_objects: int = 24, views_per_object: int = 8,
                               image_size: int = 224, seed: int = 42,
                               backgrounds: Optional[List[str]] = None) -> List[FrameRecord]:
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    rng = random.Random(seed)
    backgrounds = backgrounds or ["indoor", "outdoor", "plain"]
    records: List[FrameRecord] = []

    # define view angles covering a wide range
    base_angles = np.linspace(-70, 70, views_per_object)

    for i in range(num_objects):
        obj_id = f"obj_{i:03d}"
        obj_dir = out_dir / obj_id
        ensure_dir(obj_dir)
        obj_canvas, obj_mask = _make_object_canvas(seed=1000 + i, size=image_size)
        # per-object view order shuffled so "adjacent frames" are not adjacent angles
        angles = list(float(a) for a in base_angles)
        rng.shuffle(angles)
        for j, angle in enumerate(angles):
            bg_kind = backgrounds[(i + j) % len(backgrounds)]
            bg = _background(bg_kind, image_size, seed=5000 + i * 100 + j)
            view_obj, view_mask = _apply_viewpoint(obj_canvas, obj_mask, angle, image_size)
            # lighting variation
            lighting = ["normal", "bright", "dim"][j % 3]
            composed = Image.alpha_composite(bg.convert("RGBA"), view_obj).convert("RGB")
            if lighting == "bright":
                composed = ImageEnhance.Brightness(composed).enhance(1.25)
            elif lighting == "dim":
                composed = ImageEnhance.Brightness(composed).enhance(0.75)
            # also save mask for foreground ablation
            ang = int(round(angle))
            frame_id = f"view_{j:02d}_ang{'p' if ang>=0 else 'm'}{abs(ang):02d}" 
            img_path = obj_dir / f"{frame_id}.jpg"
            mask_path = obj_dir / f"{frame_id}_mask.png"
            composed.save(img_path, quality=95)
            view_mask.save(mask_path)
            records.append(FrameRecord(
                object_id=obj_id,
                frame_id=frame_id,
                path=str(img_path).replace("\\", "/"),
                view_angle=float(angle),
                lighting=lighting,
                background=bg_kind,
            ))

    # write manifest
    manifest_path = out_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["object_id", "frame_id", "path", "view_angle", "lighting", "background"])
        w.writeheader()
        for r in records:
            w.writerow({"object_id": r.object_id, "frame_id": r.frame_id, "path": r.path,
                        "view_angle": f"{r.view_angle:.2f}", "lighting": r.lighting, "background": r.background})
    return records


def load_manifest(manifest_path: str | Path) -> List[FrameRecord]:
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(FrameRecord(
                object_id=row["object_id"],
                frame_id=row["frame_id"],
                path=row["path"],
                view_angle=float(row["view_angle"]),
                lighting=row.get("lighting", "unknown"),
                background=row.get("background", "unknown"),
                split_group=row.get("split_group", ""),
                role=row.get("role", ""),
            ))
    return rows


def load_co3d_layout(root: str | Path, categories: List[str], max_objects_per_category: int = 20,
                     max_frames_per_object: int = 12) -> List[FrameRecord]:
    """Load a CO3D-style subset.

    Expected layout (one of):
      root/<category>/<sequence_id>/images/frame.jpg
    The loader samples frames uniformly and records frame index as a viewpoint proxy.
    For real CO3D, prefer using frame annotations (viewpoint rotation) when available.
    """
    root = Path(root)
    records: List[FrameRecord] = []
    for cat in categories:
        cat_dir = root / cat
        if not cat_dir.exists():
            continue
        seqs = sorted([p for p in cat_dir.iterdir() if p.is_dir()])[:max_objects_per_category]
        for seq in seqs:
            img_dir = seq / "images"
            if not img_dir.exists():
                # some exports place images directly
                img_dir = seq
            imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            if not imgs:
                continue
            # uniform sample to avoid adjacent-frame leakage
            if len(imgs) > max_frames_per_object:
                idxs = np.linspace(0, len(imgs) - 1, max_frames_per_object, dtype=int).tolist()
                imgs = [imgs[i] for i in idxs]
            for k, img in enumerate(imgs):
                # proxy angle: position along sequence mapped to [0, 180)
                angle = 180.0 * k / max(1, len(imgs))
                records.append(FrameRecord(
                    object_id=f"{cat}/{seq.name}",
                    frame_id=img.stem,
                    path=str(img),
                    view_angle=angle,
                    lighting="unknown",
                    background="unknown",
                ))
    return records
