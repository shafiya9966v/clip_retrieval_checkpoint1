"""Save the top-5 frames per query and print where the Q06 evidence frame ranks.

Evaluation only: the search command does not use this file.
Usage: python rank.py <index_dir> <name>
"""
import json
import sys

from clip_retrieval import embedder, index_io

index_dir, name = sys.argv[1], sys.argv[2]
emb, meta, man = index_io.load_index(index_dir)
clip = embedder.load_clip(man.model_name, man.pretrained_tag, "cpu")

with open("queries_all.json", encoding="utf-8-sig") as f:
    queries = json.load(f)

report = {}
for q in queries:
    sims = emb @ embedder.embed_text(clip, q["text"])
    best = {}  # one score per frame (the maximum, if a frame has several crops)
    for m, s in zip(meta, sims):
        key = (m["video_id"], m["timestamp_s"])
        best[key] = max(best.get(key, -1.0), float(s))
    ranked = sorted(best.items(), key=lambda x: -x[1])
    report[q["id"]] = [
        {"video_id": v, "time_s": t, "score": round(s, 4)}
        for (v, t), s in ranked[:5]
    ]
    if q["id"] == "Q06":
        for i, ((v, t), s) in enumerate(ranked, 1):
            if v == "V1" and abs(t - 4.0) < 0.5:
                print(f"Q06 evidence frame V1 t={t}: rank {i} of {len(ranked)}, score {s:.4f}")

with open(f"results/top5_{name}.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(f"saved results/top5_{name}.json")