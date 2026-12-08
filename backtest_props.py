"""Out-of-sample test of player prop projections.

There is no free history of sportsbook prop lines, so this measures projection accuracy and
probability calibration, not betting profit. Each season is projected by models trained only on
earlier seasons; the calibration shrink for a season is fit only on earlier seasons' projections.
Calibration is checked against a stand-in line: the player's recent average rounded to a half point."""
import sys

import numpy as np
import pandas as pd

from nflmodel import props as P
from nflmodel.features import EloParams, build_features, load_games

FIRST = 2014  # first projected season; calibration results start a season later


def main(out=sys.stdout):
    p = lambda *a: print(*a, file=out)
    gf = build_features(load_games(), EloParams(k=16, hfa=65, qb_penalty=40))
    pf = P.build_prop_features(P.load_player_weeks(), gf)
    r = P.walk_forward_props(pf, FIRST)
    seasons = sorted(r.season.unique())

    # Calibrated probabilities, season by season, shrink fit on earlier seasons only.
    r["line"] = P.proxy_line(r.baseline)
    r["p_raw"] = P.raw_prob_over(r, r.line)
    r["p_cal"] = np.nan
    for s in seasons[1:]:
        k = P.fit_shrink(r[r.season < s])
        cur = (r.season == s).values
        r.loc[cur, "p_cal"] = P.over_under(r[cur], r.line[cur], k)[0]
    r["over"] = (r.actual > r.line).astype(int)
    t = r[r.p_cal.notna()]

    p(f"# Player prop projections: out-of-sample test ({seasons[1]}-{seasons[-1]})\n")
    p("No free history of sportsbook prop lines exists, so this checks accuracy and calibration,"
      " not betting profit.\n")
    p("## Accuracy (mean absolute error)\n")
    p("| Prop | Player-games | Model | Recent average | Improvement |\n|---|---|---|---|---|")
    for prop, d in r.groupby("prop"):
        if prop in P.COUNT_PROPS:
            continue
        a, b = np.mean(abs(d.actual - d.pred)), np.mean(abs(d.actual - d.baseline))
        p(f"| {P.PROP_NAMES[prop]} | {len(d):,} | {a:.2f} | {b:.2f} | {100*(1-a/b):.1f}% |")
    p("\nTouchdown props, scored as probability of at least one (Brier score, lower is better):\n")
    p("| Prop | Model | Recent average |\n|---|---|---|")
    from scipy.stats import poisson
    for prop in sorted(P.COUNT_PROPS):
        d = r[r.prop == prop]
        hit = (d.actual >= 1).astype(int) if prop == "anytime_td" else (d.actual >= 2).astype(int)
        k = 0 if prop == "anytime_td" else 1
        pm, pn = 1 - poisson.cdf(k, d.pred), 1 - poisson.cdf(k, d.baseline.clip(0.01))
        p(f"| {P.PROP_NAMES[prop]}{'' if prop == 'anytime_td' else ' (2+)'} | {np.mean((pm-hit)**2):.4f} | {np.mean((pn-hit)**2):.4f} |")

    p("\n## Calibration of over/under probabilities\n")
    p("When the model says X% chance of the over, how often did it go over? (stand-in lines)\n")
    bins = [0, .35, .45, .55, .65, 1]
    labels = ["<35%", "35-45%", "45-55%", "55-65%", ">65%"]
    p("| Prop | Brier (raw) | Brier (calibrated) | Brier (always 50%) | " + " | ".join(labels) + " |")
    p("|---|---|---|---|" + "---|" * len(labels))
    for prop, d in t.groupby("prop"):
        br = lambda x: np.mean((x - d.over) ** 2)
        cells = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            b = d[(d.p_cal > lo) & (d.p_cal <= hi)]
            cells.append(f"{100*b.p_cal.mean():.0f}→{100*b.over.mean():.0f} (n={len(b)})" if len(b) >= 30 else "—")
        p(f"| {P.PROP_NAMES[prop]} | {br(d.p_raw):.4f} | {br(d.p_cal):.4f} | {br(0.5):.4f} | " + " | ".join(cells) + " |")
    p("\nCells read predicted→actual over %. Calibrated probabilities are pulled toward 50% by a "
      "factor fit on earlier seasons:\n")
    p(", ".join(f"{P.PROP_NAMES[k]} {v:.2f}" for k, v in sorted(P.fit_shrink(r).items())))
    p("\n## Caveats\n")
    p("- Sportsbook lines are sharper than a player's recent average, so real edges will be smaller "
      "than the calibration table suggests.")
    p("- Players who didn't record a stat in a game are missing from nflverse's weekly stats, and "
      "projections can't see role changes that weren't announced (a new starter, a player leaving mid-game).")
    p("- Prop limits are low and books cut bettors who win, so even a real edge is hard to scale.")


if __name__ == "__main__":
    main()
