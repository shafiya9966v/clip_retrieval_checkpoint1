# Checkpoint 4 report: repeated search

## System
One frame per second; each frame embedded with CLIP ViT-B-32 (whole frame plus
6 crops). `search` takes CLIP's 3 best frames and asks SmolVLM-500M-Instruct
whether they show the request; below 0.04 the answer is NOT_FOUND.

## Index
| Indexed frames | 240 (1680 vectors) |
|---|---|
| Build time | 164.8 s |
| Size on disk | 42.1 MB |

## Bottleneck and change
Verification dominated search time (about 62 ms per query before it was added).
The change stops checking frames once one reaches the cut-off. The decision is
unchanged, because the maximum is at least 0.04 exactly when some frame is.

## Method
Windows laptop, CPU only, same index, 24 queries and image size in
both runs. One warm-up, then 3 passes, each query timed including CLIP,
frame loading and verification. No answer or result caching; the operating
system may cache files. Cold start is from process launch to the first answer.

## Results
| Measure | Before | After |
|---|---|---|
| Verifier checks per pass | 72 | 42 |
| Cold start | 55.4 s | 42.5 s |
| Warm median | 56.4 s | 23.3 s |
| Warm p95 | 109.5 s | 75.3 s |
| Warm mean | 66.8 s | 34.6 s |

Median per pass, before: 55.7, 56.9, 91.2 s. After: 25.0, 26.9, 21.4 s.

Answers (15 FOUND, 9 NOT_FOUND) were identical before and after, and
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
