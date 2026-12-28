def check_until_pass(score, frames, threshold):
    """Score frames in order; stop at the first one that reaches the threshold.

    Returns (best score seen, number of frames scored). The FOUND/NOT_FOUND
    decision is the same as scoring every frame and taking the maximum.
    """
    best, checks = 0.0, 0
    for frame in frames:
        best = max(best, score(frame))
        checks += 1
        if best >= threshold:
            break
    return best, checks
