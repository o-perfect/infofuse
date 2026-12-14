"""Time synchronisation between sensors (all times in Unix seconds)"""
import numpy as np


def nearest_frames(t_ref, t_other, max_offset):
    """For each reference time: index of the closest other frame (-1 if too far) and offset [s]."""
    right = np.clip(np.searchsorted(t_other, t_ref), 1, len(t_other) - 1)
    idx = np.where(t_ref - t_other[right - 1] <= t_other[right] - t_ref, right - 1, right)
    offset = t_other[idx] - t_ref
    return np.where(np.abs(offset) <= max_offset, idx, -1), offset


def rate_and_gaps(t, gap_factor = 1.5):
    """Median rate [Hz], frame periods [s] and indices i with a gap between frames i and i+1."""
    period = np.diff(t)
    return 1 / np.median(period), period, np.flatnonzero(period > gap_factor * np.median(period))
