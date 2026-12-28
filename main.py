#!/usr/bin/env python3
"""
CLI interface:

  python main.py index --videos videos --out index
  python main.py search --index index --queries queries.json --out answers.json

See README.md for details on sampling strategy, index format, and score meaning.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from clip_retrieval import embedder, index_io, sampler
from clip_retrieval.contact_sheet import build_contact_sheet
from clip_retrieval.early_stop import check_until_pass
from clip_retrieval.verifier import THRESHOLD, Verifier


def cmd_index(args: argparse.Namespace) -> None:
    t_start = time.time()

    videos = sampler.list_videos(args.videos)
    if not videos:
        print(f"No video files found in {args.videos}", file=sys.stderr)
        sys.exit(1)

    clip = embedder.load_clip(model_name=args.model_name, pretrained=args.pretrained, device=args.device)
    print(f"[index] loaded {args.model_name} ({args.pretrained}) on {args.device}, "
          f"embedding_dim={clip.embedding_dim}")

    all_embeddings = []
    all_meta = []
    thumbs = {}
    per_video_fps = {}
    per_video_fps_reason = {}
    total_frames = 0

    for video_id, path in videos:
        stats = sampler.probe_video(path)
        duration_s = stats["duration_s_estimate"]
        fps_to_use, reason = sampler.choose_sampling_fps(duration_s, args.fps)
        per_video_fps[video_id] = fps_to_use
        per_video_fps_reason[video_id] = reason

        print(f"[index] {video_id}: duration~{duration_s}, sampling at {fps_to_use:.4f} fps "
              f"({reason})")

        frames = list(sampler.iter_sampled_frames(path, video_id, fps_to_use))
        if not frames:
            print(f"[index] WARNING: no frames sampled from {video_id}", file=sys.stderr)
            continue

        images = [v for f in frames for v in embedder.make_views(f.image_bgr)]
        embs = embedder.embed_images(clip, images, batch_size=args.batch_size)
        n = embedder.VIEWS_PER_FRAME

        for i, f in enumerate(frames):
            # one row per view; search takes the best row, so no search change
            for emb in embs[i * n:(i + 1) * n]:
                all_embeddings.append(emb)
                all_meta.append({
                    "video_id": f.video_id,
                    "frame_index": f.frame_index,
                    "timestamp_s": round(f.timestamp_s, 3),
                    "pts_source": f.pts_source,
                })
            thumbs[(f.video_id, f.frame_index)] = f.image_bgr

        total_frames += len(frames)
        print(f"[index] {video_id}: {len(frames)} frames embedded")

    if not all_embeddings:
        print("No frames were embedded across any video. Aborting.", file=sys.stderr)
        sys.exit(1)

    embeddings_arr = np.stack(all_embeddings, axis=0)
    indexing_time_s = time.time() - t_start

    versions = index_io.library_versions()
    manifest = index_io.Manifest(
        manifest_version=index_io.MANIFEST_VERSION,
        model_name=clip.model_name,
        pretrained_tag=clip.pretrained,
        embedding_dim=clip.embedding_dim,
        dtype="float32",
        normalize=True,
        video_ids=[vid for vid, _ in videos],
        per_video_fps=per_video_fps,
        per_video_fps_reason=per_video_fps_reason,
        total_frames=total_frames,
        device_used=args.device,
        indexing_time_s=round(indexing_time_s, 3),
        torch_version=versions["torch_version"],
        open_clip_version=versions["open_clip_version"],
        python_version=versions["python_version"],
        created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )

    index_io.write_index(args.out, embeddings_arr, all_meta, manifest, thumbs=thumbs)

    print(f"[index] wrote index to {args.out}: {embeddings_arr.shape[0]} vectors, "
          f"dim={embeddings_arr.shape[1]}, indexing_time={indexing_time_s:.2f}s")


def cmd_search(args: argparse.Namespace) -> None:
    embeddings, frames_meta, manifest = index_io.load_index(
        args.index,
        expected_model_name=args.model_name,
        expected_pretrained=args.pretrained,
    )
    print(f"[search] loaded index: {embeddings.shape[0]} vectors, dim={embeddings.shape[1]}, "
          f"model={manifest.model_name} ({manifest.pretrained_tag})")

    clip = embedder.load_clip(model_name=manifest.model_name, pretrained=manifest.pretrained_tag, device=args.device)

    verifier = Verifier()

    with open(args.queries) as f:
        queries = json.load(f)

    answers = []
    contact_sheet_entries = []
    latencies = []

    for q in queries:
        qid = q["id"]
        qtext = q["text"]

        t0 = time.time()
        qvec = embedder.embed_text(clip, qtext)
        sims = embeddings @ qvec  # cosine similarity since both sides are L2-normalized
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        latency_s = time.time() - t0
        latencies.append(latency_s)

        meta = frames_meta[best_idx]

        top = []  # the 3 best distinct frames according to CLIP
        for i in np.argsort(-sims):
            m = frames_meta[int(i)]
            key = (m["video_id"], m["frame_index"])
            if key not in top:
                top.append(key)
            if len(top) == 3:
                break
        p, checks = check_until_pass(
            lambda k: verifier.p_yes(
                os.path.join(args.index, "frames", k[0], f"{k[1]}.jpg"), qtext),
            top, THRESHOLD)
        latency_s = time.time() - t0
        latencies[-1] = latency_s
        print(f"[search] {qid}: verifier p_yes={p:.3f} checks={checks}")

        too_low = args.min_score is not None and best_score < args.min_score
        status = "NOT_FOUND" if too_low or p < THRESHOLD else "FOUND"

        answer = {
            "id": qid,
            "status": status,
            "video_id": meta["video_id"],
            "time_s": meta["timestamp_s"],
            "score": round(best_score, 4),
        }
        answers.append(answer if status == "FOUND" else {"id": qid, "status": status})
        contact_sheet_entries.append({**answers[-1], "frame_index": meta["frame_index"]})

        print(f"[search] {qid}: {status} video={meta['video_id']} t={meta['timestamp_s']}s "
              f"score={best_score:.4f} latency={latency_s*1000:.1f}ms")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(answers, f, indent=2)

    if args.contact_sheet:
        build_contact_sheet(contact_sheet_entries, args.index, args.contact_sheet)
        print(f"[search] wrote contact sheet to {args.contact_sheet}")

    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    avg_warm_latency = sum(warm_latencies) / len(warm_latencies) if warm_latencies else 0.0
    print(f"[search] wrote {len(answers)} answers to {args.out}; "
          f"avg warm query latency ~{avg_warm_latency*1000:.1f}ms")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CLIP-based semantic video frame retrieval.")
    sub = p.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build an index over a directory of videos.")
    p_index.add_argument("--videos", required=True, help="Directory of video files.")
    p_index.add_argument("--out", required=True, help="Directory to write the index to.")
    p_index.add_argument("--fps", type=float, default=None,
                          help="Sampling rate override (frames/sec). Default: auto "
                               "(1.0 fps baseline, adjusted for very short/long clips).")
    p_index.add_argument("--model-name", default=embedder.DEFAULT_MODEL_NAME)
    p_index.add_argument("--pretrained", default=embedder.DEFAULT_PRETRAINED)
    p_index.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p_index.add_argument("--batch-size", type=int, default=32)
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="Query an existing index.")
    p_search.add_argument("--index", required=True, help="Index directory produced by `index`.")
    p_search.add_argument("--queries", required=True, help="Path to queries.json.")
    p_search.add_argument("--out", required=True, help="Path to write answers.json.")
    p_search.add_argument("--model-name", default=None,
                           help="Expected model name; checked against the index manifest.")
    p_search.add_argument("--pretrained", default=None,
                           help="Expected pretrained tag; checked against the index manifest.")
    p_search.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p_search.add_argument("--min-score", type=float, default=None,
                           help="If set, queries scoring below this cosine similarity are marked "
                                "NOT_FOUND instead of FOUND. Disabled (always FOUND) by default, "
                                "since it is unverified whether unseen eval queries include "
                                "deliberately-unanswerable cases. See README for how to calibrate "
                                "this on sample queries before enabling it.")
    p_search.add_argument("--contact-sheet", default=None,
                           help="Optional path to write a contact sheet PNG.")
    p_search.set_defaults(func=cmd_search)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
