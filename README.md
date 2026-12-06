# Who owns the pocket?

**Live tool: https://ryumichalski.github.io/nfl-pocket-control/**

Every spot on the field belongs to the team that would get there first. Colour the field that way,
ten times a second, and you can watch the space around the quarterback shrink as the rush arrives.
Then measure it: how much of the pocket the offense still holds, when it collapses, and which
rushers take it.

![Space control map of a Javon Hargrave rush](docs/preview.png)

## What's on the page

1. **A live space control map** of real plays from NFL player tracking data. Blue is space the
   defense would reach first and orange is space the offense would reach first. The dashed circle is
   the pocket. A readout shows the offense's share of the pocket frame by frame and marks when it
   collapses. You can scrub, slow it down, zoom to the pocket or see the full width.
2. **When the pocket collapses.** Survival curves for four man rushes against blitzes.
3. **Rankings.** Pass rushers by how much of the pocket they take, and offensive lines by how long
   they keep it. Click a rusher to watch his best rep.

## What it found

Across 8,094 dropbacks from weeks 1 to 8 of 2021:

- **A blitz breaks the pocket 1.3 s sooner.** Median time to collapse is 3.6 s against a four man
  rush and 2.3 s against five or more. At 2.5 s, 74% of pockets are still standing against four
  rushers and 44% against a blitz. The gap is 30 points, with a 90% range of 28 to 32 from
  resampling games.
- **Interior linemen take the most pocket.** Javon Hargrave, Jonathan Allen, Kenny Clark, Aaron
  Donald and Vita Vea are all in the top seven. Edge rushers like Myles Garrett rank higher on PFF
  pressure, because they win around the pocket rather than through it.
- **Green Bay and Washington kept the pocket longest** on four man rushes. Miami and Houston lost it
  fastest. Most of the middle of the table overlaps, and the page shows the ranges.

## The model

For each spot, each player's time to get there is 0.5 s spent moving along his current velocity,
then a straight run at 7 yards per second. Each team's time is its fastest player's. The team that
gets there first owns the spot, softened by a logistic curve (spread 0.45 s) so a close race gives
about 50%. This is the time to reach idea behind Spearman's pitch control in football (soccer),
kept simple enough to run live in the browser.

The pocket is the 3 yard circle around the QB. The QB himself is left out, because the pocket is
the space his teammates protect for him. A pocket collapses when the offense holds less than half
of it. Plays that end in a throw first are counted until the throw and then left out
(Kaplan Meier survival analysis), so quick throws do not flatter anyone.

A rusher's score is the average square yards of the pocket he owns between 0.5 and 2.5 s after the
snap. Each spot the offense loses goes to the defender who would get there first.

## Does it work?

PFF's pressure labels are never used by the model, so they make a fair test.

- **It sees pressure coming.** At 1.5 s after the snap, the pocket share separates plays that will
  see pressure from those that won't, with an AUC of 0.63 (0.5 is a coin flip). The closest rusher's
  distance at the same moment scores 0.52, so the pocket model is reading something distance can't.
- **It agrees with what happened.** 93% of sacks come after a collapsed pocket, against 34% of plays
  with no pressure.
- **The rusher scores repeat.** Split the games in half and the scores correlate at r = 0.61. They
  also track PFF pressure rate (r = 0.40) without copying it.
- **The radius was chosen by the data.** 3 yards beat 4 and 5 on the pressure test
  (`check_radius.py`).

## What it cannot see

Every player is treated as equally fast, and a rusher can "run through" a blocker, so an engaged
rusher looks more dangerous than he is. Tracking stops at the throw. Eight weeks of one season. A
mobile QB who escapes keeps his pocket, because the circle moves with him.

## Run it

Put the NFL Big Data Bowl 2023 files in `../data`: `plays.csv`, `pffScoutingData.csv`,
`games.csv`, `players.csv`, and the 122 `tracking_*.csv` files in `../data/tracking`. Or set
`BDB_DATA_DIR` and `BDB_TRACKING_DIR`.

```bash
pip install -r requirements.txt
python prep.py           # about 4 minutes: every dropback from the snap to the throw, as arrays
python analyze.py        # pocket for every play, curves, rankings, checks, replay library
python build_page.py     # writes index.html, which opens straight from disk
python check_radius.py   # optional: the 3 vs 4 vs 5 yard test
```

| File | What it is |
|---|---|
| `model.py` | The space control model and pocket measures |
| `prep.py` | Reads the tracking files, flips every play to go the same way, keeps snap to throw |
| `analyze.py` | Survival curves, bootstrap ranges, rankings, validation, the 36 replay plays |
| `template.html` | The page. Runs the same model in JavaScript to draw the map live |
| `index.html` | The tool |
| `results.json` | The numbers and replay data behind the tool |

The JavaScript model matches the Python one to within 0.014 on a 0 to 1 scale, the difference
coming from rounding positions to a tenth of a yard for the page.

Data: NFL Big Data Bowl 2023, owned by NFL Next Gen Stats and Pro Football Focus, used under the
competition terms.
