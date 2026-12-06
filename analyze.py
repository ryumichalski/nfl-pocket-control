"""
Pocket analysis: collapse curves, offensive line and pass rusher rankings, replay library.
Needs plays.pkl from prep.py. Writes results.json for the page.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

DATA = os.environ.get("BDB_DATA_DIR", "../data")
HERE = os.path.dirname(os.path.abspath(__file__))
FPS = M.FPS
GRID = np.round(np.arange(0, 4.01, 0.1), 1)
MARK = 2.5            # seconds: "pocket still standing at 2.5 s"
WIN = (5, 25)         # frames 0.5 s to 2.5 s: the window for space taken by a rusher
MIN_REPS = 150        # pass rushes needed to appear in the rusher table
BOOT = 500
SEED = 3


def km(time: np.ndarray, event: np.ndarray, grid=GRID) -> np.ndarray:
    """Kaplan Meier: share of pockets still standing at each grid time. event=1 collapsed, 0 censored."""
    order = np.argsort(time)
    t, e = time[order], event[order]
    s, out, i, n = 1.0, [], 0, len(t)
    at_risk = n
    for g in grid:
        while i < n and t[i] <= g + 1e-9:
            j = i
            d = 0
            while j < n and abs(t[j] - t[i]) < 1e-9:
                d += e[j]
                j += 1
            if at_risk > 0:
                s *= 1 - d / at_risk
            at_risk -= j - i
            i = j
        out.append(s)
    return np.array(out)


def km_at(time, event, when=MARK):
    return float(km(time, event, np.array([when]))[0])


def main():
    P = pickle.load(open(os.path.join(HERE, "plays.pkl"), "rb"))
    plays = pd.read_csv(os.path.join(DATA, "plays.csv")).set_index(["gameId", "playId"])
    players = pd.read_csv(os.path.join(DATA, "players.csv")).set_index("nflId")
    rng = np.random.default_rng(SEED)

    rows, reps, store = [], [], {}
    for key, p in P.items():
        meta = plays.loc[key]
        if str(meta.dropBackType).startswith("DESIGNED"):
            continue
        r = M.pocket(p)
        nrush = sum(1 for e in p["ents"] if e[1] == "r")
        col = r["collapse"]
        rows.append(dict(gameId=key[0], playId=key[1], off=meta.possessionTeam, dfn=meta.defensiveTeam,
                         rushers=nrush, blitz=int(nrush >= 5), end=r["end"],
                         time=col if col is not None else r["end"], event=int(col is not None),
                         res=meta.passResult, press=int(any(e[3] for e in p["ents"])),
                         s0=float(r["share"][0]), smin=float(r["share"].min())))
        store[key] = r
        lo, hi = WIN
        for e in p["ents"]:
            if e[1] != "r":
                continue
            tk = r["taken"][e[0]]
            w = tk[lo:hi + 1]
            if len(w):
                reps.append(dict(nflId=e[0], gameId=key[0], playId=key[1], team=meta.defensiveTeam,
                                 frames=len(w), taken_sum=float(w.sum()), peak=float(tk.max()), press=int(e[3])))
    d = pd.DataFrame(rows)
    rp = pd.DataFrame(reps)
    print(f"{len(d)} dropbacks, collapsed on {d.event.mean():.0%}")

    # ---- collapse curves: four man rush vs blitz ----
    curves = {}
    for name, m in (("All dropbacks", np.ones(len(d), bool)), ("Four man rush", d.rushers == 4), ("Blitz (5+)", d.rushers >= 5)):
        s = km(d.time.values[m], d.event.values[m])
        med = GRID[np.argmax(s <= 0.5)] if (s <= 0.5).any() else None
        curves[name] = dict(s=[round(float(v), 4) for v in s], n=int(m.sum()), median=None if med is None else float(med),
                            at=round(km_at(d.time.values[m], d.event.values[m]), 3))
    # bootstrap the blitz gap at 2.5 s, by game
    games = d.gameId.unique()
    gi = {g: np.where(d.gameId.values == g)[0] for g in games}
    gaps = []
    for _ in range(BOOT):
        idx = np.concatenate([gi[g] for g in rng.choice(games, len(games))])
        b = d.iloc[idx]
        f, bl = b[b.rushers == 4], b[b.rushers >= 5]
        gaps.append(km_at(f.time.values, f.event.values) - km_at(bl.time.values, bl.event.values))
    gap = dict(point=round(curves["Four man rush"]["at"] - curves["Blitz (5+)"]["at"], 3),
               lo=round(float(np.quantile(gaps, 0.05)), 3), hi=round(float(np.quantile(gaps, 0.95)), 3))

    # ---- validation against PFF pressure labels (the model never sees them) ----
    def auc(y, sc):
        from scipy.stats import rankdata
        r = rankdata(sc); n1 = y.sum(); n0 = len(y) - n1
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    L = d[(d.end >= 1.5) & (d.rushers > 0)]
    s15, d15 = [], []
    for r in L.itertuples():
        p, k = P[(r.gameId, r.playId)], (r.gameId, r.playId)
        roles = np.array([e[1] for e in p["ents"]]); q = np.where(roles == "q")[0][0]; rs = roles == "r"
        s15.append(store[k]["share"][15])
        d15.append(np.hypot(p["X"][rs, 15] - p["X"][q, 15], p["Y"][rs, 15] - p["Y"][q, 15]).min())
    yv = L.press.values
    valid = dict(auc_pocket=round(auc(yv, -np.array(s15)), 3), auc_dist=round(auc(yv, -np.array(d15)), 3),
                 sack_collapsed=round(float(d[d.res == "S"].event.mean()), 3),
                 clean_collapsed=round(float(d[d.press == 0].event.mean()), 3), n=int(len(L)))
    print("validation", valid)

    # ---- offensive lines: pocket still standing at 2.5 s, four man rushes only ----
    # (teams that face more blitzes would otherwise look worse for reasons that are not the line's fault)
    ol = []
    for team, g in d[d.rushers == 4].groupby("off"):
        pt = km_at(g.time.values, g.event.values)
        gg = g.gameId.unique()
        idx = {x: np.where(g.gameId.values == x)[0] for x in gg}
        bs = []
        for _ in range(BOOT):
            ii = np.concatenate([idx[x] for x in rng.choice(gg, len(gg))])
            bs.append(km_at(g.time.values[ii], g.event.values[ii]))
        ol.append(dict(team=team, n=int(len(g)), standing=round(pt, 3), lo=round(float(np.quantile(bs, 0.05)), 3),
                       hi=round(float(np.quantile(bs, 0.95)), 3), blitz_faced=round(float(g.blitz.mean()), 3),
                       press_rate=round(float(g.press.mean()), 3)))
    ol.sort(key=lambda x: -x["standing"])
    olr = pd.DataFrame(ol)
    ol_corr = float(np.corrcoef(olr.standing, -olr.press_rate)[0, 1])

    # ---- pass rushers: pocket space taken, 0.5 s to 2.5 s ----
    agg = rp.groupby("nflId").agg(reps=("frames", "size"), frames=("frames", "sum"), taken=("taken_sum", "sum"),
                                  press=("press", "mean"), team=("team", lambda s: s.mode().iloc[0]))
    agg["space"] = agg.taken / agg.frames
    elig = agg[agg.reps >= MIN_REPS].copy()
    rush_corr = float(np.corrcoef(elig.space, elig.press)[0, 1])
    # split half stability of the rusher measure, by game parity
    rp["half"] = rp.gameId.rank(method="dense").astype(int) % 2
    hh = rp.groupby(["nflId", "half"]).agg(f=("frames", "sum"), t=("taken_sum", "sum")).reset_index()
    hh["s"] = hh.t / hh.f
    hw = hh.pivot(index="nflId", columns="half", values="s").loc[elig.index].dropna()
    rush_stab = float(np.corrcoef(hw[0], hw[1])[0, 1])
    elig = elig.sort_values("space", ascending=False)
    pos = players.officialPosition.to_dict()
    names = players.displayName.to_dict()
    top = []
    for nid, r in elig.head(15).iterrows():
        best = rp[rp.nflId == nid].sort_values("peak", ascending=False).iloc[0]
        top.append(dict(nflId=int(nid), name=names.get(nid, str(nid)), pos=pos.get(nid, ""), team=r.team,
                        reps=int(r.reps), space=round(float(r.space), 2), press=round(float(r.press), 3),
                        best=f"{int(best.gameId)}_{int(best.playId)}"))
    league_space = float(agg.taken.sum() / agg.frames.sum())

    # ---- replay library ----
    lib = {}
    def add(key, tag, focus=None):
        k = f"{key[0]}_{key[1]}"
        lib.setdefault(k, dict(tags=[], focus=focus))
        lib[k]["tags"].append(tag)
        if focus and not lib[k]["focus"]:
            lib[k]["focus"] = focus
    for t in top[:12]:
        g, pid = map(int, t["best"].split("_"))
        add((g, pid), f"{t['name']}, best rep", t["nflId"])
    sacks = d[(d.res == "S") & (d.event == 1)].sort_values("time").head(6)
    for r in sacks.itertuples():
        add((r.gameId, r.playId), "Fastest collapse")
    clean = d[(d.event == 0) & (d.end >= 4.0)].sample(6, random_state=SEED)
    for r in clean.itertuples():
        add((r.gameId, r.playId), "Pocket held 4+ s")
    for r in d[d.rushers == 4].sample(6, random_state=SEED).itertuples():
        add((r.gameId, r.playId), "Four man rush")
    for r in d[d.rushers >= 5].sample(6, random_state=SEED + 1).itertuples():
        add((r.gameId, r.playId), "Blitz")

    out_plays = {}
    for k, info in lib.items():
        g, pid = map(int, k.split("_"))
        p, r, m = P[(g, pid)], store[(g, pid)], plays.loc[(g, pid)]
        X, Y = np.round(p["X"] * 10).astype(int), np.round(p["Y"] * 10).astype(int)
        VX, VY = np.round(p["VX"] * 10).astype(int), np.round(p["VY"] * 10).astype(int)
        enc = lambda A: [np.concatenate([[a[0]], np.diff(a)]).tolist() for a in A]
        ents = [[e[1], e[2], e[0], int(e[3])] for e in p["ents"]]
        focus = info["focus"]
        y = int(m.prePenaltyPlayResult)
        res = {"C": f"Complete, {y} yds", "I": "Incomplete", "IN": "Intercepted", "S": f"Sack, {y} yds",
               "R": f"Scramble, {y} yds"}.get(m.passResult, str(m.passResult))
        out_plays[k] = dict(
            tags=info["tags"], focus=focus, e=ents, x=enc(X), y=enc(Y), vx=enc(VX), vy=enc(VY), n=int(X.shape[1]),
            share=[round(float(v), 3) for v in r["share"]], collapse=r["collapse"],
            taken=[round(float(v), 2) for v in r["taken"][focus]] if focus else None,
            res=res, off=m.possessionTeam, dfn=m.defensiveTeam, down=int(m.down), ytg=int(m.yardsToGo),
            q=int(m.quarter), clock=m.gameClock, cov=str(m.pff_passCoverage),
            rushers=int(sum(1 for e in p["ents"] if e[1] == "r")),
            desc=str(m.playDescription)[:160],
        )

    out = dict(
        meta=dict(dropbacks=int(len(d)), games=int(d.gameId.nunique()), R=M.R, collapse=M.COLLAPSE,
                  react=M.REACT, vmax=M.VMAX, sigma=M.SIGMA, mark=MARK, min_reps=MIN_REPS,
                  disk_area=round(M.DISK_AREA, 1), league_space=round(league_space, 2),
                  collapsed=round(float(d.event.mean()), 3), share_at_snap=round(float(d.s0.median()), 3)),
        grid=GRID.tolist(), curves=curves, gap=gap, ol=ol, ol_corr=round(ol_corr, 3),
        rushers=top, rush_corr=round(rush_corr, 3), rush_stab=round(rush_stab, 3), n_rushers=int(len(elig)),
        plays=out_plays, valid=valid,
    )
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), separators=(",", ":"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("plays", "ol", "rushers", "grid")}, indent=1)[:1500])
    print("OL top/bottom", [(o["team"], o["standing"]) for o in ol[:4]], [(o["team"], o["standing"]) for o in ol[-4:]])
    print("rushers", [(t["name"], t["space"], t["press"]) for t in top[:8]])
    print("library", len(out_plays), "plays", os.path.getsize(os.path.join(HERE, "results.json")) // 1024, "KB")


if __name__ == "__main__":
    main()
