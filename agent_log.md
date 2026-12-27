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
