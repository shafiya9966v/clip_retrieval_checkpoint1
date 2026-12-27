"""
On-disk index format.

index/
  embeddings.npy       float32 array, shape (N, D), L2-normalized rows
  frames_meta.json     list of N dicts: video_id, timestamp_s, frame_index,
                        pts_source, thumb_path
  manifest.json        model/version/config metadata + integrity fields
  thumbs/<video_id>/<frame_index>.jpg   downscaled frame for contact sheets

The manifest is the contract `search` checks before trusting the index.
If anything is missing or mismatched (wrong embedding dim, wrong model),
`search` raises immediately rather than silently falling back to
re-indexing — a silent fallback would defeat the "query without repeating
indexing" requirement exactly when it matters.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
import open_clip
import torch

MANIFEST_VERSION = 1


class IndexIntegrityError(RuntimeError):
    pass


@dataclass
class Manifest:
    manifest_version: int
    model_name: str
    pretrained_tag: str
    embedding_dim: int
    dtype: str
    normalize: bool
    video_ids: list[str]
    per_video_fps: dict          # video_id -> fps actually used
    per_video_fps_reason: dict   # video_id -> justification string
    total_frames: int
    device_used: str
    indexing_time_s: float
    torch_version: str
    open_clip_version: str
    python_version: str
    created_at_utc: str


def write_index(
    out_dir: str,
    embeddings: np.ndarray,
    frames_meta: list[dict],
    manifest: Manifest,
    thumbs: dict[tuple[str, int], "np.ndarray"] | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "embeddings.npy"), embeddings.astype(np.float32))

    with open(os.path.join(out_dir, "frames_meta.json"), "w") as f:
        json.dump(frames_meta, f, indent=2)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(asdict(manifest), f, indent=2)

    if thumbs:
        import cv2
        thumb_root = os.path.join(out_dir, "thumbs")
        os.makedirs(thumb_root, exist_ok=True)
        for (video_id, frame_index), img_bgr in thumbs.items():
            vdir = os.path.join(thumb_root, video_id)
            os.makedirs(vdir, exist_ok=True)
            fdir = os.path.join(out_dir, "frames", video_id)  # for the verifier
            os.makedirs(fdir, exist_ok=True)
            h, w = img_bgr.shape[:2]
            scale = min(1.0, 1024 / max(h, w))
            large = cv2.resize(img_bgr, (round(w * scale), round(h * scale)),
                               interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(fdir, f"{frame_index}.jpg"), large,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            small = cv2.resize(img_bgr, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(vdir, f"{frame_index}.jpg"), small,
                        [cv2.IMWRITE_JPEG_QUALITY, 80])


def load_index(index_dir: str, expected_model_name: str | None = None,
                expected_pretrained: str | None = None) -> tuple[np.ndarray, list[dict], Manifest]:
    manifest_path = os.path.join(index_dir, "manifest.json")
    embeddings_path = os.path.join(index_dir, "embeddings.npy")
    meta_path = os.path.join(index_dir, "frames_meta.json")

    for p in (manifest_path, embeddings_path, meta_path):
        if not os.path.exists(p):
            raise IndexIntegrityError(
                f"Index is missing required file: {p}. "
                f"Run `python main.py index ...` first; `search` will not silently rebuild it."
            )

    with open(manifest_path) as f:
        manifest_dict = json.load(f)
    manifest = Manifest(**manifest_dict)

    if manifest.manifest_version != MANIFEST_VERSION:
        raise IndexIntegrityError(
            f"Index manifest_version={manifest.manifest_version} does not match "
            f"expected {MANIFEST_VERSION}. Rebuild the index with the current code."
        )

    embeddings = np.load(embeddings_path)
    with open(meta_path) as f:
        frames_meta = json.load(f)

    if embeddings.shape[0] != len(frames_meta):
        raise IndexIntegrityError(
            f"Index corrupt: embeddings has {embeddings.shape[0]} rows but "
            f"frames_meta has {len(frames_meta)} entries."
        )
    if embeddings.shape[1] != manifest.embedding_dim:
        raise IndexIntegrityError(
            f"Index corrupt: embeddings dim {embeddings.shape[1]} != "
            f"manifest embedding_dim {manifest.embedding_dim}."
        )
    if expected_model_name and manifest.model_name != expected_model_name:
        raise IndexIntegrityError(
            f"Index was built with model_name={manifest.model_name!r}, "
            f"but search was asked to use {expected_model_name!r}. "
            f"These must match for embeddings to be comparable."
        )
    if expected_pretrained and manifest.pretrained_tag != expected_pretrained:
        raise IndexIntegrityError(
            f"Index was built with pretrained_tag={manifest.pretrained_tag!r}, "
            f"but search was asked to use {expected_pretrained!r}."
        )

    return embeddings, frames_meta, manifest


def library_versions() -> dict:
    return {
        "torch_version": torch.__version__,
        "open_clip_version": open_clip.__version__ if hasattr(open_clip, "__version__") else "unknown",
        "python_version": sys.version.split()[0],
    }
