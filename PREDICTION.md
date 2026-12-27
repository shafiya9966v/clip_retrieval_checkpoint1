# Prediction (written before the change)
Miss: Q06 returned V3 10s (no backpack). The backpack is visible in V1 at 4s.
Explanation: the backpack covers a very small part of the frame, so one
whole-frame embedding barely captures it.
Change: embed the full frame plus 6 overlapping crops; a frame's score is the
best of the 7.
Prediction: the rank of V1 4s for Q06 will improve. Q01 and Q04 may stay
wrong. Index size and indexing time will grow a lot.
