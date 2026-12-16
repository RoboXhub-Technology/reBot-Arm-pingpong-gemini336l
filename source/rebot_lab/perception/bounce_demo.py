"""Restricted ball observation volume for short Gemini demonstrations, in metres."""
from itertools import product

import numpy as np

# These are bounds on the ball centre relative to the nominal HOME face,
# not a change to the trained policy's apex or the arm's joint limits.
HALF = 0.12
Z = (-0.05, 0.50)
PORT = 9874  # separate from the full-volume stream on 9870
MAX_AGE = 0.10


def inside(point, home):
    p = np.asarray(point, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        return False
    dx, dy, dz = p - home
    return abs(dx) < HALF and abs(dy) < HALF and Z[0] < dz < Z[1]


def corners(home, padding=0.0):
    edge = HALF + padding
    for xyz in product((-edge, edge), (-edge, edge), (Z[0] - padding, Z[1] + padding)):
        yield np.asarray(home) + xyz
