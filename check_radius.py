"""
Picks the pocket radius. For 3, 4 and 5 yards, how well does the offense's share of the pocket
1.5 s after the snap separate plays that PFF charged with pressure from those it did not?
Needs plays.pkl from prep.py.
"""
import os, pickle, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

DATA = os.environ.get("BDB_DATA_DIR", "../data")
HERE = os.path.dirname(os.path.abspath(__file__))


def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def set_radius(r):
    M.R = r
    g = np.arange(-r, r + 1e-9, M.STEP)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    m = gx ** 2 + gy ** 2 <= r ** 2
    M.DISK = np.stack([gx[m], gy[m]], 1).astype(np.float32)
    M.DISK_AREA = len(M.DISK) * M.CELL


P = pickle.load(open(os.path.join(HERE, "plays.pkl"), "rb"))
plays = pd.read_csv(os.path.join(DATA, "plays.csv")).set_index(["gameId", "playId"])
for r in (3.0, 4.0, 5.0):
    set_radius(r)
    y, s = [], []
    for k, p in P.items():
        if str(plays.loc[k].dropBackType).startswith("DESIGNED") or p["X"].shape[1] < 16:
            continue
        if not any(e[1] == "r" for e in p["ents"]):
            continue
        y.append(int(any(e[3] for e in p["ents"])))
        s.append(-M.pocket(p)["share"][15])
    print(f"radius {r:.0f} yds: AUC {auc(np.array(y), np.array(s)):.3f}")
