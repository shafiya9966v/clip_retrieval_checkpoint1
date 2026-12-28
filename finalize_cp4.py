"""Run once from the project folder: writes REPORT.md and updates the logs."""
import json
import shutil
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


before, after = load("results/cp4_before_timing.json"), load("results/cp4_after_timing.json")
ans_before, ans_after = load("results/cp4_before_answers.json"), load("results/cp4_after_answers.json")
if ans_before != ans_after:
    raise SystemExit("STOP: before and after answers differ. Do not submit this report.")

manifest = load("index_cp3/manifest.json")
vectors = len(load("index_cp3/frames_meta.json"))
size_mb = sum(f.stat().st_size for f in Path("index_cp3").rglob("*") if f.is_file()) / 1024 ** 2
found = sum(a["status"] == "FOUND" for a in ans_after)
missing = len(ans_after) - found


def pass_medians(timing):
    rows = np.array(timing["latencies_s"]).reshape(timing["passes"], timing["queries"])
    return ", ".join(f"{np.median(r):.1f}" for r in rows)


def row(label, key):
    return f"| {label} | {before[key]:.1f} s | {after[key]:.1f} s |"


report = f"""# Checkpoint 4 report: repeated search

## System
One frame per second; each frame embedded with CLIP ViT-B-32 (whole frame plus
6 crops). `search` takes CLIP's 3 best frames and asks SmolVLM-500M-Instruct
whether they show the request; below 0.04 the answer is NOT_FOUND.

## Index
| Indexed frames | {manifest["total_frames"]} ({vectors} vectors) |
|---|---|
| Build time | {manifest["indexing_time_s"]:.1f} s |
| Size on disk | {size_mb:.1f} MB |

## Bottleneck and change
Verification dominated search time (about 62 ms per query before it was added).
The change stops checking frames once one reaches the cut-off. The decision is
unchanged, because the maximum is at least 0.04 exactly when some frame is.

## Method
Windows laptop, CPU only, same index, {before["queries"]} queries and image size in
both runs. One warm-up, then {before["passes"]} passes, each query timed including CLIP,
frame loading and verification. No answer or result caching; the operating
system may cache files. Cold start is from process launch to the first answer.

## Results
| Measure | Before | After |
|---|---|---|
| Verifier checks per pass | {3 * len(ans_after)} | {found + 3 * missing} |
{row("Cold start", "cold_start_s")}
{row("Warm median", "warm_median_s")}
{row("Warm p95", "warm_p95_s")}
{row("Warm mean", "warm_mean_s")}

Median per pass, before: {pass_medians(before)} s. After: {pass_medians(after)} s.

Answers ({found} FOUND, {missing} NOT_FOUND) were identical before and after, and
across all passes.

**Trade-offs and limits.** No answer changed. The logged `p_yes` is now the
first passing score rather than the maximum. NOT_FOUND queries still need 3
checks, so they are not helped. Laptop speed varied between and during runs, so
the measured speedup is larger than the drop in checks explains; the check
count is the more reliable figure.

## Failure analyses
**1. Q23 (event order), returned V1 10.0 s.** The request needs a customer at a
snack table, upright again after bending over a bag. V1 is the waiting room and
has no snack table. The verifier still accepted it. Likely cause: each frame is
judged alone, so "after bending" cannot be checked, and the small model can say
yes to a partial match. Possible next step: check several frames in time order.

**2. Q19, returned NOT_FOUND; the event is visible in V4 at about 50 s.**
CLIP's top frame was V4 56.0 s and the verifier's best score was 0.031, below
the 0.04 cut-off. The reach is a brief, small action. Possible causes, not yet
tested: the right frame was not among the 3 checked, or the model is weak on
small actions.

## A suggestion that was rejected
The AI assistant suggested averaging the whole-frame score with the best crop
score to recover Q10. It did recover Q10, but returned wrong frames for Q04 and
Q05, so it was rejected.

## Not verified
Q21 to Q24 use no temporal reasoning. Apart from Q23 above, their answers have
not been checked against the video.
"""

Path("REPORT.md").write_text(report, encoding="utf-8")


def append(name, text):
    path = Path(name)
    old = path.read_text(encoding="utf-8-sig")
    if "## Checkpoint 4" not in old:
        path.write_text(old.rstrip() + "\n" + text, encoding="utf-8")


append("agent_log.md", """
---

## Checkpoint 4

**Instruction:** Make repeated search faster without changing answers.

**Check:** Unit test comparing early stopping with checking all frames, then a
3-pass benchmark before and after, comparing answer files.

**Decision:** Kept early stopping. Answers were identical.
""")
append("CHANGELOG.md", """
## Checkpoint 4
- Verification stops at the first frame that passes.
- Added `bench.py`, a test and `REPORT.md`.
""")
append("README.md", """
## Checkpoint 4
See `REPORT.md` for timings and failure analyses. Benchmark:
`python bench.py <name>` (needs `all_public.json` and an index in `index_cp3`).
""")

shutil.copy("results/cp4_after_answers.json", "answers.json")
shutil.copy("results/cp4_after_sheet.png", "contact_sheet.png")
print(f"Done. Answers identical. Index {size_mb:.1f} MB.")