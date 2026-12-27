# CLIP semantic video frame retrieval (Checkpoint 1)
 
Finds a described moment across silent videos. Each video is indexed once.
A query's CLIP text embedding is compared with the stored frame embeddings.
 
## Setup
 
```bash
pip install -r requirements.txt
```
 
Tested with Python 3.12 on CPU. The first run downloads the model weights.
 
## Usage
 
```bash
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```
 
Optional: `--fps`, `--model-name`, `--pretrained`, `--device cpu|cuda`,
`--min-score`, and `--contact-sheet <path>` (on `search`).
 
## Sampling
 
- 1 frame per second by default. This keeps indexing fast on CPU, but events
  shorter than 1s can be missed.
- Clips under 10s use 2 fps. Very long clips are capped at 600 frames.
- Timestamps come from the decoder (`CAP_PROP_POS_MSEC`), with
  `frame_index / fps` as a fallback.
 
## Preprocessing
 
Frames are padded to a square, because CLIP's default centre crop cuts off the
sides of wide frames. QuickGELU is enabled to match the OpenAI weights.
 
## Index
 
`index/` holds `embeddings.npy` (L2-normalised), `frames_meta.json`,
`manifest.json` and thumbnails. `search` loads these and does not re-index.
 
## Score
 
`score` is the cosine similarity between the query and the best frame. It is a
ranking score, not a probability. All queries return `FOUND` unless
`--min-score` is set.
 
## Weak result: Q05
 
Query: a pedestrian walking left after the bus and bicycle are gone.
 
Without padding, the search returned V2 t=19s, where the bus is still visible.
With padding, it returned V2 t=49s: a pedestrian is visible, with no bus or
bicycle. Q01-Q04 still looked correct.
 
Explanation: the centre crop removed part of the scene. This can be tested by
running the search with and without padding. CLIP still does not understand
"after" or walking direction.
 
## Metrics
 
| Metric | Value |
|---|---|
| Model / weights | ViT-B-32 / openai |
| Device | CPU |
| Frames processed | 120 |
| Index size | 2,011 KB |
| Indexing time | 40.41 s |
| Warm query latency | 73.6 ms |
 
## Layout
 
```
main.py                 CLI entry point
clip_retrieval/         sampler, embedder, index I/O, contact sheet
videos/                 input MP4s (not committed)
queries.json            sample queries
answers.json            search output
contact_sheet.png       best frame per query
agent_log.md            instruction, check, decision
CHANGELOG.md
requirements.txt
```
 
## Libraries
 
Uses `open_clip` and `opencv-python`. Built with help from a coding agent.
 

