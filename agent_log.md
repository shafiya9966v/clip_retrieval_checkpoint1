# Agent log
 
**Instruction:** Investigate why Q03 and Q05 returned the same frame
(V2 t=34s).
 
**Check:** Printed Q05 scores for every V2 frame and noticed a QuickGELU
mismatch warning.
 
**Decision:** Enabled QuickGELU for the OpenAI weights and re-indexed. Q05
moved to t=19s but was still wrong, because the bus was visible.
 
---
 
**Instruction:** Check whether CLIP's centre crop affects Q05.
 
**Check:** Padded frames to a square, re-indexed and compared all five results
on the contact sheet.
 
**Decision:** Kept padding. Q05 moved to t=49s, showing a pedestrian with no
bus or bicycle, and Q01-Q04 still looked correct.

---

## Checkpoint 2

**Instruction:** Run the unchanged baseline on all four videos, then add
overlapping crops to help with small objects.

**Check:** Compared the rank of the Q06 evidence frame and viewed the returned
frames for all 13 queries before and after.

**Decision:** Kept the crops: Q04 and Q06 were fixed. Recorded Q10 as a
regression, with about 2x indexing time and higher query latency.

---

## Checkpoint 3

**Instruction:** Reject requests that have no matching evidence.

**Check:** Scored 12 separate calibration requests with CLIP, then with a small
vision-language model on the top 3 frames.

**Decision:** CLIP scores overlapped, so used the verifier with a 0.04 cut-off,
fixed before evaluation. It removed 7 false matches but lost Q06 and Q08, and
made queries much slower.

**Also tried after Checkpoint 2:** averaging the whole-frame score with the best
crop score. It recovered Q10 but broke Q04 and Q05, so it was rejected.

---

## Checkpoint 4

**Instruction:** Make repeated search faster without changing answers.

**Check:** Unit test comparing early stopping with checking all frames, then a
3-pass benchmark before and after, comparing answer files.

**Decision:** Kept early stopping. Answers were identical.
