"""
Shared utility functions used by all trajectory dataset classes.
"""

import numpy as np


def compute_kinematics(xy: np.ndarray) -> np.ndarray:
    """Build (T, 5) feature array from (T, 2) positions. Assumes uniform dt=1."""
    T = len(xy)
    speed     = np.zeros(T, dtype=np.float64)
    heading   = np.zeros(T, dtype=np.float64)
    turn_rate = np.zeros(T, dtype=np.float64)

    for i in range(1, T):
        dx, dy     = xy[i, 0] - xy[i-1, 0], xy[i, 1] - xy[i-1, 1]
        speed[i]   = np.sqrt(dx**2 + dy**2)
        heading[i] = np.arctan2(dy, dx)
        dh         = heading[i] - heading[i-1]
        turn_rate[i] = (dh + np.pi) % (2 * np.pi) - np.pi

    return np.stack([xy[:, 0], xy[:, 1], speed, heading, turn_rate], axis=1).astype(np.float32)


def normalize_window(window: np.ndarray) -> np.ndarray:
    """Subtract the first point's position so the window starts at the origin."""
    w = window.copy()
    w[:, 0] -= window[0, 0]
    w[:, 1] -= window[0, 1]
    return w