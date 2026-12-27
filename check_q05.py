from clip_retrieval import embedder, index_io

embeddings, frames_meta, manifest = index_io.load_index('index')
clip = embedder.load_clip(model_name=manifest.model_name, pretrained=manifest.pretrained_tag, device='cpu')
qvec = embedder.embed_text(clip, 'Show a pedestrian walking left across the foreground after the bus and bicycle are gone.')
sims = embeddings @ qvec

for m, s in sorted(zip(frames_meta, sims), key=lambda x: x[0]['timestamp_s']):
    if m['video_id'] == 'V2':
        print(f"t={m['timestamp_s']:6.1f}s  score={s:.4f}")