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
ranking score, not a probability. Since Checkpoint 3 a verifier can return `NOT_FOUND` (see below).
 
## Weak result: Q05
 
Query: a pedestrian walking left after the bus and bicycle are gone.
 
Without padding, the search returned V2 t=19s, where the bus is still visible.
With padding, it returned V2 t=49s: a pedestrian is visible, with no bus or
bicycle. Q01-Q04 still looked correct.
 
Explanation: the centre crop removed part of the scene. This can be tested by
running the search with and without padding. CLIP still does not understand
"after" or walking direction.
 
## Metrics (Checkpoint 1, two videos)
 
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

## Checkpoint 2: search for details (four videos)

**Change:** each frame is embedded as the whole frame plus 6 overlapping crops
(3x2 grid). A frame's score is the best of its 7 views, so `score` is now the
highest cosine similarity among them.

**Investigated miss (Q06, camouflage backpack):** the baseline returned a gym
frame with no backpack. The evidence frame (V1, 4s) ranked 134 of 240. My
explanation was that a small object barely affects a whole-frame embedding.
After the change it ranked 60 of 240, and the returned frame (V1, 52s) shows
the backpack. The prediction was written first, in `PREDICTION.md`.

Correct answers, judged by viewing the returned frames:
before 7 of 13, after 8 of 13.

| Query | Before | After |
|---|---|---|
| Q01 waiting area | wrong | wrong |
| Q02 bus | correct | correct |
| Q03 cyclist | correct | correct |
| Q04 pink bench | wrong | correct |
| Q05 pedestrian | correct | correct |
| Q06 backpack | wrong | correct |
| Q07 hydrant | correct | correct |
| Q08 dispensers | correct | correct |
| Q09 snacks | correct | correct |
| Q10 red top left of chairs | correct | wrong (regression) |
| Q11 bending, high bun | wrong | wrong |
| Q12 reaching for drinks | wrong | wrong |
| Q13 getting up | wrong | wrong |

**Regression (Q10):** the returned person is among the chairs, not left of the
whole block. A likely cause is that a crop shows only part of the chair block,
so "left of the entire block" cannot be judged from it. This is not yet tested.

**Still failing:** Q11 to Q13 describe actions, and single frames with CLIP do
not capture them reliably. Q01 is still matched to the gym.

| Cost (240 frames) | Before | After |
|---|---|---|
| Vectors | 240 | 1680 |
| Indexing time | 83.7 s | 162.7 s |
| Index size | 3,768 KB | 6,811 KB |
| Warm query latency | about 61 ms | about 100 ms |

Files: `results/` holds both answer sets, contact sheets and top-5 rankings.
`rank.py` is for evaluation only and is not used by `search`.
Test: `python -m unittest discover -s tests`. It checks that the crops cover
the frame and enlarge a small object. It does not test CLIP accuracy.

## Checkpoint 3: when search returns nothing

**Rule:** CLIP picks the 3 best frames. SmolVLM-500M-Instruct is asked whether
each shows the request. If the highest probability of "Yes" is below 0.04, the
answer is `NOT_FOUND`; otherwise CLIP's top frame is returned.

**How it was chosen:** on 12 separate calibration requests (`CALIBRATION.md`),
and committed before running Q01-Q20. A CLIP score cut-off was tried first and
rejected, because present and absent scores overlapped.

Verdicts come from viewing the returned frames. Q14, Q16, Q18 and Q20 were
confirmed absent, and Q19 present (V4, about 50s), by watching the videos.

| All 20 queries | Baseline | With rejection |
|---|---|---|
| Correct answers | 9 | 11 |
| Correct frames returned | 9 | 7 |
| False matches | 11 | 4 |

- Absent requests correctly rejected: Q14, Q16, Q18, Q20.
- Wrong frames also rejected: Q11, Q12, Q19 (Q19's event does exist).
- Genuine matches lost: Q06, Q08.
- False matches still accepted: Q01, Q10, Q13, Q15.

**Cost:** warm query latency rose from about 62 ms to about 55 s on CPU.
Indexing took 164.8 s and the index is 43,109 KB, because it now stores
larger frames for the verifier. The first search downloads about 1 GB.

**Limits:** the calibration set is small and its absent examples were easier
than near-matches. The cut-off was not changed after seeing these results.

## Checkpoint 4
See `REPORT.md` for timings and failure analyses. Benchmark:
`python bench.py <name>` (needs `all_public.json` and an index in `index_cp3`).
