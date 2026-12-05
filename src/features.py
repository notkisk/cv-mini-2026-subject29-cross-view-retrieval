"""Frozen feature extractors and foreground handling."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from .data import FrameRecord


def load_image(path: str, image_size: int = 224) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return img


def center_crop(img: Image.Image, fraction: float = 0.7) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * fraction), int(h * fraction)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def simple_foreground_mask(img: Image.Image) -> Image.Image:
    """Heuristic foreground mask for real images (no GT mask).

    Uses GrabCut initialized with a central rectangle; falls back to a center
    ellipse if OpenCV is unavailable.
    """
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    try:
        import cv2
        mask = np.zeros((h, w), np.uint8)
        rect = (max(1, w // 8), max(1, h // 8), max(2, w * 3 // 4), max(2, h * 3 // 4))
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(arr, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        out = np.where((mask == 2) | (mask == 0), 0, 255).astype("uint8")
        ratio = out.mean() / 255.0
        if ratio < 0.05 or ratio > 0.95:
            raise ValueError("degenerate mask")
        return Image.fromarray(out, mode="L")
    except Exception:
        # Fallback: central ellipse mask
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2, w / 2
        ry, rx = h / 3, w / 3
        out = (((yy - cy) ** 2) / (ry ** 2) + ((xx - cx) ** 2) / (rx ** 2) <= 1).astype(np.uint8) * 255
        return Image.fromarray(out, mode="L")


def load_or_make_mask(record: FrameRecord, img: Image.Image) -> Image.Image:
    # synthetic fixture stores mask next to image
    p = Path(record.path)
    mask_path = p.with_name(p.stem + "_mask.png")
    if mask_path.exists():
        return Image.open(mask_path).convert("L").resize(img.size)
    return simple_foreground_mask(img)


def apply_foreground(img: Image.Image, mask: Image.Image, mode: str = "mask_black") -> Image.Image:
    """mode: mask_black | crop_bbox | none"""
    if mode == "none":
        return img
    img = img.convert("RGB")
    mask = mask.convert("L").resize(img.size)
    if mode == "mask_black":
        arr = np.array(img).astype(np.float32)
        m = (np.array(mask).astype(np.float32) / 255.0)[:, :, None]
        # blend with neutral gray background to avoid black-background bias
        gray = np.full_like(arr, 127.0)
        out = arr * m + gray * (1 - m)
        return Image.fromarray(out.astype(np.uint8))
    if mode == "crop_bbox":
        m = np.array(mask)
        ys, xs = np.where(m > 127)
        if len(xs) == 0 or len(ys) == 0:
            return img
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        pad = int(0.05 * max(img.size))
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        x1 = min(img.size[0], x1 + pad); y1 = min(img.size[1], y1 + pad)
        return img.crop((x0, y0, x1, y1))
    raise ValueError(mode)


class FrozenEncoder:
    def __init__(self, name: str = "resnet18", device: str = "cpu", image_size: int = 224):
        self.name = name
        self.device = device
        self.image_size = image_size
        self.model = None
        self.preprocess = None
        self._kind = None
        self._build()

    def _build(self):
        import torch
        import torchvision.transforms as T

        name = self.name.lower()
        if name == "resnet18":
            from torchvision.models import resnet18, ResNet18_Weights
            weights = ResNet18_Weights.DEFAULT
            model = resnet18(weights=weights)
            # remove classifier
            model.fc = torch.nn.Identity()
            model.eval().to(self.device)
            self.model = model
            self.preprocess = weights.transforms()
            self._kind = "torch"
        elif name.startswith("dinov2"):
            # e.g. dinov2_vits14, dinov2_vitb14
            model = torch.hub.load("facebookresearch/dinov2", name)
            model.eval().to(self.device)
            self.model = model
            self.preprocess = T.Compose([
                T.Resize(self.image_size, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(self.image_size),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
            self._kind = "torch"
        elif "siglip" in name:
            # try timm first, then transformers
            try:
                import timm
                model = timm.create_model("vit_base_patch16_siglip_224", pretrained=True, num_classes=0)
                model.eval().to(self.device)
                data_cfg = timm.data.resolve_model_data_config(model)
                self.preprocess = timm.data.create_transform(**data_cfg, is_training=False)
                self.model = model
                self._kind = "torch"
            except Exception as e:
                raise RuntimeError(
                    "SigLIP requires timm/transformers with the selected model available. "
                    "Install timm and retry, or use --model resnet18/dinov2_vits14."
                ) from e
        else:
            raise ValueError(f"Unsupported model: {self.name}")

    def encode_pil_images(self, images: List[Image.Image], batch_size: int = 16) -> np.ndarray:
        import torch
        vecs = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i + batch_size]
                tensors = [self.preprocess(img.convert("RGB")) for img in batch]
                x = torch.stack(tensors).to(self.device)
                out = self.model(x)
                if isinstance(out, (list, tuple)):
                    out = out[0]
                if out.ndim > 2:
                    out = out.flatten(1)
                vecs.append(out.detach().cpu().numpy())
        if not vecs:
            return np.zeros((0, 1), dtype=np.float32)
        return np.concatenate(vecs, axis=0).astype(np.float32)
