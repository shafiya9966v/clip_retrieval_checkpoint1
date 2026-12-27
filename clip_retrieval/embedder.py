"""
Thin wrapper around open_clip for frame/text embedding.

Model choice: ViT-B-32 with 'openai' pretrained weights.
- Small enough to run indexing/search on CPU in reasonable time.
- Well-documented baseline used throughout CLIP literature.
- Swappable: pass --model-name / --pretrained to use a stronger model
  (e.g. ViT-L-14) if GPU time is available; the manifest records whichever
  was actually used so search-time compatibility can be checked.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

DEFAULT_MODEL_NAME = "ViT-B-32"
DEFAULT_PRETRAINED = "openai"


@dataclass
class ClipHandles:
    model: torch.nn.Module
    preprocess: object
    tokenizer: object
    device: str
    model_name: str
    pretrained: str
    embedding_dim: int


def load_clip(model_name: str = DEFAULT_MODEL_NAME,
              pretrained: str = DEFAULT_PRETRAINED,
              device: str = "cpu") -> ClipHandles:
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device,
        force_quick_gelu=(pretrained == "openai"),
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    torch.set_grad_enabled(False)

    # Determine embedding dim from the model's visual projection.
    embedding_dim = model.visual.output_dim if hasattr(model.visual, "output_dim") else None
    if embedding_dim is None:
        # Fallback: run a dummy forward pass.
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        with torch.no_grad():
            feat = model.encode_image(dummy)
        embedding_dim = feat.shape[-1]

    return ClipHandles(
        model=model,
        preprocess=preprocess,
        tokenizer=tokenizer,
        device=device,
        model_name=model_name,
        pretrained=pretrained,
        embedding_dim=int(embedding_dim),
    )


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    h, w = image_bgr.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    padded = cv2.copyMakeBorder(image_bgr, top, s - h - top, left, s - w - left,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return Image.fromarray(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))


@torch.no_grad()
def embed_images(clip: ClipHandles, images_bgr: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Return L2-normalized float32 embeddings, shape (N, D)."""
    all_feats = []
    for i in range(0, len(images_bgr), batch_size):
        batch = images_bgr[i:i + batch_size]
        tensors = torch.stack([clip.preprocess(bgr_to_pil(img)) for img in batch]).to(clip.device)
        feats = clip.model.encode_image(tensors)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_feats.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(all_feats, axis=0) if all_feats else np.zeros((0, clip.embedding_dim), dtype=np.float32)


@torch.no_grad()
def embed_text(clip: ClipHandles, text: str) -> np.ndarray:
    """Return a single L2-normalized float32 embedding, shape (D,)."""
    tokens = clip.tokenizer([text]).to(clip.device)
    feats = clip.model.encode_text(tokens)
    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype(np.float32)[0]


VIEWS_PER_FRAME = 7  # the whole frame plus a 3x2 grid of overlapping crops


def make_views(image_bgr: np.ndarray) -> list[np.ndarray]:
    """Whole frame first, then crops, so small objects get more pixels."""
    h, w = image_bgr.shape[:2]
    cw, ch = w // 2, round(h * 0.6)
    xs = [0, (w - cw) // 2, w - cw]
    ys = [0, h - ch]
    return [image_bgr] + [image_bgr[y:y + ch, x:x + cw] for y in ys for x in xs]
