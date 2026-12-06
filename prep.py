"""Load every tracking file once and keep each dropback as compact arrays (snap to throw or sack)."""
import os, sys, pickle
import numpy as np, pandas as pd

DATA = os.environ.get("BDB_DATA_DIR", "../data")
TRACK = os.environ.get("BDB_TRACKING_DIR", os.path.join(DATA, "tracking"))
ROLE = {"Pass": "q", "Pass Block": "k", "Pass Route": "o", "Pass Rush": "r", "Coverage": "c"}

def main(out="plays.pkl"):
    plays = pd.read_csv(os.path.join(DATA, "plays.csv"))
    pff = pd.read_csv(os.path.join(DATA, "pffScoutingData.csv"))
    games = pd.read_csv(os.path.join(DATA, "games.csv"))
    role = pff.set_index(["gameId", "playId", "nflId"]).pff_role.map(ROLE).to_dict()
    hit = pff.assign(h=pff[["pff_hurry", "pff_hit", "pff_sack"]].fillna(0).sum(axis=1) > 0)
    hit = hit[hit.pff_role == "Pass Rush"].set_index(["gameId", "playId", "nflId"]).h.to_dict()
    meta = plays.set_index(["gameId", "playId"])
    res = {}
    for g in games.gameId:
        t = pd.read_csv(os.path.join(TRACK, f"tracking_{g}.csv"),
                        usecols=["playId", "nflId", "frameId", "playDirection", "x", "y", "s", "dir", "event", "jerseyNumber", "team"])
        for pid, tp in t.groupby("playId"):
            if (g, pid) not in meta.index:
                continue
            snap = tp.loc[tp.event.isin(["ball_snap", "autoevent_ballsnap"]), "frameId"].min()
            if pd.isna(snap):
                continue
            tp = tp[tp.frameId >= snap]
            frames = np.sort(tp.frameId.unique())
            left = tp.playDirection.iloc[0] == "left"
            x = np.where(left, 120 - tp.x.values, tp.x.values)
            y = np.where(left, 53.3 - tp.y.values, tp.y.values)
            d = np.deg2rad(np.where(left, (tp.dir.values + 180) % 360, tp.dir.values))
            # tracking dir: 0 deg points along +y, clockwise. so vy = s*cos, vx = s*sin
            tp = tp.assign(vx=np.nan_to_num(tp.s.values * np.sin(d)), vy=np.nan_to_num(tp.s.values * np.cos(d)))
            ball = tp[tp.team == "football"].set_index("frameId").reindex(frames)
            los = float(ball.x.iloc[0]) if ball.x.notna().iloc[0] else float(tp[tp.frameId == snap].x.median())
            ents, X, Y, VX, VY = [], [], [], [], []
            for nid, e in tp[tp.team != "football"].groupby("nflId"):
                r = role.get((g, pid, int(nid)))
                if r is None:
                    continue
                e = e.set_index("frameId").reindex(frames).ffill().bfill()
                ents.append((int(nid), r, int(e.jerseyNumber.iloc[0]), bool(hit.get((g, pid, int(nid)), False))))
                X.append(e.x.values - los); Y.append(e.y.values); VX.append(e.vx.values); VY.append(e.vy.values)
            if not any(r == "q" for _, r, _, _ in ents):
                continue
            ev = tp.groupby("frameId").event.first().reindex(frames)
            res[(g, pid)] = dict(ents=ents, X=np.array(X, np.float32), Y=np.array(Y, np.float32),
                                 VX=np.array(VX, np.float32), VY=np.array(VY, np.float32),
                                 BX=(ball.x.values - los).astype(np.float32), BY=ball.y.values.astype(np.float32),
                                 events=[(i, e) for i, e in enumerate(ev.values) if isinstance(e, str) and e != "None"])
        print(g, len(res), flush=True)
    pickle.dump(res, open(out, "wb"))

if __name__ == "__main__":
    main()
