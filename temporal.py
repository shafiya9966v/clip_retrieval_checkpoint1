import re
from clip_retrieval import embedder, index_io

PATTERN = re.compile(
    r"^(?:(?:show|find)\s+)?(.+?)\s+after\s+(.+?)\s+"
    r"(?:is|are|has|have)\s+(?:gone|left|passed|disappeared)\W*$", re.I)

def search_after(clip, emb, meta, text):
    m = PATTERN.match(text.strip())
    if not m:
        return None  # not an "after X is gone" query
    target, gone = m.groups()
    objects = [re.sub(r"^(the|a|an)\s+", "", x.strip(), flags=re.I)
               for x in re.split(r",|\band\b", gone) if x.strip()]
    sims = [emb @ embedder.embed_text(clip, f"a photo of a {o}") for o in objects]

    videos = {}
    for i, f in enumerate(meta):
        videos.setdefault(f["video_id"], []).append(i)

    # the video where these objects show up most strongly
    vid = max(videos, key=lambda v: sum(s[videos[v]].max() for s in sims))
    ids = videos[vid]

    last = -1.0
    for name, s in zip(objects, sims):
        cut = (s[ids].min() + s[ids].max()) / 2
        seen = [meta[i]["timestamp_s"] for i in ids if s[i] >= cut]
        print(f"{name}: seen at {sorted(seen)}")
        last = max(last, max(seen))

    later = [i for i in ids if meta[i]["timestamp_s"] > last]
    if not later:
        return None
    q = emb @ embedder.embed_text(clip, target)
    best = max(later, key=lambda i: q[i])
    return vid, meta[best]["timestamp_s"], float(q[best])

if __name__ == "__main__":
    emb, meta, man = index_io.load_index("index")
    clip = embedder.load_clip(man.model_name, man.pretrained_tag, "cpu")
    print(search_after(clip, emb, meta,
          "Show a pedestrian walking left across the foreground after the bus and bicycle are gone."))