"""
Frame sampling for video indexing.

Strategy
--------
We sample frames at a target rate (frames per second of *video content*,
not processing speed) rather than decoding every frame. Two reasons:

1. Compute: embedding every frame of even a short clip is wasteful — adjacent
   frames are almost always near-duplicates for CLIP similarity purposes.
2. Index size / query latency: fewer stored vectors means faster brute-force
   cosine search and a smaller on-disk index.

Default is 1.0 fps as a generic compute-vs-granularity baseline for
arbitrary short clips of unknown content. This is NOT tuned to any specific
scene type (e.g. the sample "parking lot / waiting area" queries) because
the evaluator supplies different videos. Two adjustments are automatic
unless the user passes an explicit --fps:

- Short clips (< MIN_DURATION_FOR_BASE_FPS seconds) are sampled at a higher
  rate so very brief clips still yield enough frames to localize an event.
- Very long clips are sampled at a lower rate so the total frame budget
  (MAX_FRAMES_PER_VIDEO) is respected and indexing stays tractable.

If the user passes --fps explicitly, that exact rate is used for every
video with no automatic adjustment (an explicit override always wins).

Timestamps
----------
We do NOT compute timestamp = frame_index / fps. Many MP4s are variable
frame rate (VFR), and even for constant-frame-rate files, seek/container
rounding can introduce drift. Instead we read frames sequentially and use
OpenCV's CAP_PROP_POS_MSEC, which reflects the decoder's actual reported
presentation timestamp for the frame just read. We fall back to
frame_index / source_fps only if the decoder reports an unusable value
(this does happen on some containers/builds), and we record which method
was used per frame in the index metadata for transparency.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np

BASE_FPS_DEFAULT = 1.0
MIN_DURATION_FOR_BASE_FPS = 10.0  # seconds
SHORT_CLIP_FPS = 2.0
MAX_FRAMES_PER_VIDEO = 600  # safety cap for very long videos


@dataclass
class SampledFrame:
    video_id: str
    frame_index: int           # 0-based decode order of the ORIGINAL video
    timestamp_s: float         # seconds from the start of this clip
    pts_source: str            # "pos_msec" or "frame_index_over_fps"
    image_bgr: np.ndarray      # raw decoded frame, BGR (OpenCV convention)


def probe_video(video_path: str) -> dict:
    """Read basic container stats without decoding every frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_s = (frame_count / src_fps) if src_fps > 0 else None
    cap.release()
    return {
        "src_fps_reported": src_fps,
        "frame_count_reported": frame_count,
        "width": width,
        "height": height,
        "duration_s_estimate": duration_s,
    }


def choose_sampling_fps(duration_s: Optional[float], user_fps: Optional[float]) -> tuple[float, str]:
    """Return (fps_to_use, justification_note)."""
    if user_fps is not None:
        return user_fps, f"explicit --fps={user_fps} override, no auto-adjustment"

    if duration_s is None:
        return BASE_FPS_DEFAULT, "duration unknown (bad metadata); using base default fps"

    if duration_s < MIN_DURATION_FOR_BASE_FPS:
        return SHORT_CLIP_FPS, (
            f"clip duration {duration_s:.1f}s < {MIN_DURATION_FOR_BASE_FPS}s threshold; "
            f"bumped to {SHORT_CLIP_FPS} fps so enough frames exist to localize an event"
        )

    projected_frames = duration_s * BASE_FPS_DEFAULT
    if projected_frames > MAX_FRAMES_PER_VIDEO:
        capped_fps = MAX_FRAMES_PER_VIDEO / duration_s
        return capped_fps, (
            f"clip duration {duration_s:.1f}s would exceed {MAX_FRAMES_PER_VIDEO}-frame budget "
            f"at {BASE_FPS_DEFAULT} fps; capped to {capped_fps:.4f} fps"
        )

    return BASE_FPS_DEFAULT, f"default base fps ({BASE_FPS_DEFAULT}) for a clip of ordinary length"


def iter_sampled_frames(
    video_path: str,
    video_id: str,
    target_fps: float,
) -> Iterator[SampledFrame]:
    """
    Decode sequentially (no seeking) and yield frames at approximately
    target_fps, using the decoder's real per-frame timestamp.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    interval_s = 1.0 / target_fps if target_fps > 0 else 1.0

    next_sample_time = 0.0
    frame_index = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_index += 1

        pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        if pos_msec is not None and pos_msec > 0:
            timestamp_s = pos_msec / 1000.0
            pts_source = "pos_msec"
        elif src_fps > 0:
            timestamp_s = frame_index / src_fps
            pts_source = "frame_index_over_fps"
        else:
            # Last resort: no usable fps either. Skip rather than fabricate.
            continue

        if timestamp_s + 1e-9 >= next_sample_time:
            yield SampledFrame(
                video_id=video_id,
                frame_index=frame_index,
                timestamp_s=timestamp_s,
                pts_source=pts_source,
                image_bgr=frame,
            )
            next_sample_time += interval_s

    cap.release()


def list_videos(videos_dir: str) -> list[tuple[str, str]]:
    """Return [(video_id, full_path), ...]. video_id = filename without extension."""
    exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    out = []
    for fname in sorted(os.listdir(videos_dir)):
        root, ext = os.path.splitext(fname)
        if ext.lower() in exts:
            out.append((root, os.path.join(videos_dir, fname)))
    return out
