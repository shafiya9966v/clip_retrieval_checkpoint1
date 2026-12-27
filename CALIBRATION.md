# Rejection rule and calibration (written before running Q01-Q20)

Rule: CLIP picks the 3 best frames. SmolVLM-500M-Instruct is asked whether each
shows the request. If the highest probability of "Yes" is below 0.04, the answer
is NOT_FOUND. Otherwise CLIP's top frame is returned.

A CLIP score cut-off did not work: an absent request (motorcycle on a gym floor,
0.306) scored above a present one (ATM machine, 0.264).

Calibration requests (none of them are among Q01-Q20):

| Present | p_yes | Absent | p_yes |
|---|---|---|---|
| ATM machine | 0.059 | dog on gym floor | 0.000 |
| orange boom lift | 0.133 | yellow taxi | 0.004 |
| basketball hoop | 0.509 | purple umbrella | 0.003 |
| row of lockers | 0.924 | guitar player | 0.000 |
| red SUV | 0.970 | motorcycle in gym | 0.001 |
| grey trash bin | 0.010 | green suitcase | 0.024 |

At 0.04: 5 of 6 present accepted, 6 of 6 absent rejected.
Limits: small set, narrow gap, and the absent examples are easier than
near-matches with one wrong detail.
