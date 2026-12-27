"""Run once from the project folder: records Checkpoint 3 in the docs."""
from pathlib import Path

size_kb = sum(f.stat().st_size for f in Path("index_cp3").rglob("*") if f.is_file()) / 1024

README = f"""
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
Indexing took 164.8 s and the index is {size_kb:,.0f} KB, because it now stores
larger frames for the verifier. The first search downloads about 1 GB.

**Limits:** the calibration set is small and its absent examples were easier
than near-matches. The cut-off was not changed after seeing these results.
"""

LOG = """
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
"""

CHANGE = """
## Checkpoint 3
- `search` returns NOT_FOUND when the verifier does not confirm the request.
- The index stores larger frames for the verifier.
- Added transformers and num2words to requirements.
"""


def append(name, text):
    path = Path(name)
    old = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    if "## Checkpoint 3" in old:
        print(f"{name}: already updated, skipped")
        return
    path.write_text(old.rstrip() + "\n" + text, encoding="utf-8")
    print(f"{name}: updated")


readme = Path("README.md")
body = readme.read_text(encoding="utf-8-sig")
body = body.replace("All queries return `FOUND` unless\n`--min-score` is set.",
                    "Since Checkpoint 3 a verifier can return `NOT_FOUND` (see below).")
readme.write_text(body, encoding="utf-8")

append("README.md", README)
append("agent_log.md", LOG)
append("CHANGELOG.md", CHANGE)