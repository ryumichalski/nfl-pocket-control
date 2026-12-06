"""
Space control model and pocket measures.

Who controls a spot on the field? Work out how long each player needs to get there: a short
reaction time spent moving along his current velocity, then a straight run at top speed. Each team's
time is its fastest player's time. The team that gets there sooner controls the spot, softened by a
logistic curve so that a close race gives a value near one half. This is the time to reach idea
behind Spearman's pitch control, kept simple enough to run in the browser.

The quarterback is left out on purpose: the pocket is the space his teammates protect for him.
"""
from __future__ import annotations

import numpy as np

REACT = 0.5          # seconds spent moving along current velocity before changing course
VMAX = 7.0           # top speed, yards per second
SIGMA = 0.45         # spread of the time race, seconds
K = np.pi / (np.sqrt(3) * SIGMA)

R = 3.0              # pocket radius around the QB, yards (3 predicted pressure best of 3, 4, 5)
STEP = 0.5           # grid step for the pocket, yards
COLLAPSE = 0.5       # pocket counts as collapsed when blockers control less than this share
FPS = 10

OFF = ("k", "o")     # pass blockers and route runners
DEF = ("r", "c")     # pass rushers and coverage players

_g = np.arange(-R, R + 1e-9, STEP)
_gx, _gy = np.meshgrid(_g, _g, indexing="ij")
_m = _gx ** 2 + _gy ** 2 <= R ** 2
DISK = np.stack([_gx[_m], _gy[_m]], axis=1).astype(np.float32)    # (C, 2) offsets from the QB
CELL = STEP * STEP
DISK_AREA = len(DISK) * CELL


def reach_times(px, py, vx, vy, cx, cy):
    """px etc: (F, N). cx, cy: (F, C). Returns (F, N, C) seconds to reach each cell."""
    ex = (px + vx * REACT)[:, :, None]
    ey = (py + vy * REACT)[:, :, None]
    return REACT + np.hypot(cx[:, None, :] - ex, cy[:, None, :] - ey) / VMAX


def pocket(p: dict) -> dict:
    roles = np.array([r for _, r, _, _ in p["ents"]])
    q = int(np.where(roles == "q")[0][0])
    off = np.isin(roles, OFF)
    dfn = np.isin(roles, DEF)
    X, Y, VX, VY = (p[k].T for k in ("X", "Y", "VX", "VY"))          # (F, N)
    cx = X[:, q:q + 1] + DISK[None, :, 0]
    cy = Y[:, q:q + 1] + DISK[None, :, 1]
    T = reach_times(X, Y, VX, VY, cx, cy)                               # (F, N, C)
    t_off = T[:, off].min(axis=1)
    td = T[:, dfn]
    t_def = td.min(axis=1)
    ctrl = 1 / (1 + np.exp(-K * (t_def - t_off)))                       # blockers' share of each cell
    area = ctrl.sum(axis=1) * CELL                                      # square yards the blockers hold
    # who takes the space: each cell's lost share goes to the defender who would get there first
    owner = td.argmin(axis=1)                                           # (F, C) index into defenders
    lost = 1 - ctrl
    didx = np.where(dfn)[0]
    taken = np.zeros((X.shape[0], len(didx)), np.float32)
    for j in range(len(didx)):
        taken[:, j] = (lost * (owner == j)).sum(axis=1) * CELL
    share = area / DISK_AREA
    below = np.where(share < COLLAPSE)[0]
    return {
        "area": area.astype(np.float32),
        "share": share.astype(np.float32),
        "collapse": (below[0] / FPS) if len(below) else None,   # seconds after snap, None if it never fell
        "end": (len(area) - 1) / FPS,
        "taken": {int(p["ents"][i][0]): taken[:, j] for j, i in enumerate(didx)},
    }


def field(p: dict, f: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Blockers' control over a grid at one frame. Used to check the browser version matches."""
    roles = np.array([r for _, r, _, _ in p["ents"]])
    off, dfn = np.isin(roles, OFF), np.isin(roles, DEF)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    cx, cy = gx.ravel()[None], gy.ravel()[None]
    sl = lambda k: p[k][:, f][None]
    T = reach_times(sl("X"), sl("Y"), sl("VX"), sl("VY"), cx, cy)[0]
    return (1 / (1 + np.exp(-K * (T[dfn].min(0) - T[off].min(0))))).reshape(gx.shape)
