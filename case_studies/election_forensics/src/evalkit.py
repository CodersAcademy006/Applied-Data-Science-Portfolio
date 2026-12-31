"""Scoring helpers shared by parts 2 and 3."""
import numpy as np


def threshold(y, score, rate=.05):
    """Alarm level that flags `rate` of the honest rows."""
    return float(np.quantile(np.asarray(score)[np.asarray(y) == 0], 1 - rate))


def det_at(y, score, rate=.05):
    """Share of tampered rows above that level."""
    y, score = np.asarray(y), np.asarray(score)
    return float((score[y == 1] > threshold(y, score, rate)).mean())
