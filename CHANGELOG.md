# Changelog

Record of changes made after the initial Checkpoint 1 submission.

## [Unreleased]

Nothing yet — this file will be updated as new checkpoint requirements
arrive and the code is extended to meet them.

- Saved thumbnails at 320x180 to reduce index size.

## Checkpoint 2
- Embed the whole frame plus 6 overlapping crops; score is the best view.
- Added a test, `rank.py` for evaluation, and before/after results.

## Checkpoint 3
- `search` returns NOT_FOUND when the verifier does not confirm the request.
- The index stores larger frames for the verifier.
- Added transformers and num2words to requirements.

## Checkpoint 4
- Verification stops at the first frame that passes.
- Added `bench.py`, a test and `REPORT.md`.
