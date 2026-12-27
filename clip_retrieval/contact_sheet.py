"""Build a single tiled image: best frame per query, labeled with id + timestamp."""
from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw, ImageFont

THUMB_W = 320
THUMB_H = 180
LABEL_H = 40
PADDING = 8


def _load_font(size: int = 16):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def build_contact_sheet(entries: list[dict], index_dir: str, out_path: str) -> None:
    """
    entries: list of dicts with keys id, status, video_id, time_s, score,
             and frame_index (needed to locate the saved thumbnail).
    """
    n = len(entries)
    if n == 0:
        raise ValueError("No entries to build a contact sheet from.")

    cols = min(3, n)
    rows = math.ceil(n / cols)

    cell_w = THUMB_W + 2 * PADDING
    cell_h = THUMB_H + LABEL_H + 2 * PADDING

    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(16)

    for i, entry in enumerate(entries):
        r, c = divmod(i, cols)
        x0 = c * cell_w + PADDING
        y0 = r * cell_h + PADDING

        thumb_img = None
        if entry.get("status") == "FOUND" and entry.get("video_id") and "frame_index" in entry:
            thumb_path = os.path.join(index_dir, "thumbs", entry["video_id"], f"{entry['frame_index']}.jpg")
            if os.path.exists(thumb_path):
                thumb_img = Image.open(thumb_path).convert("RGB")

        if thumb_img is not None:
            thumb_img = thumb_img.resize((THUMB_W, THUMB_H))
        else:
            thumb_img = Image.new("RGB", (THUMB_W, THUMB_H), (80, 0, 0))

        sheet.paste(thumb_img, (x0, y0))

        label_lines = [
            f"{entry['id']}: {entry.get('status', '?')}",
            f"video={entry.get('video_id', '-')} t={entry.get('time_s', '-')}",
            f"score={entry.get('score', 0):.3f}" if entry.get("score") is not None else "score=-",
        ]
        ty = y0 + THUMB_H + 2
        for line in label_lines:
            draw.text((x0, ty), line, fill=(255, 255, 255), font=font)
            ty += 14

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sheet.save(out_path)
