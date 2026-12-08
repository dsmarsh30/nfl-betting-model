"""Weekly player prop projections, and value bets against your sportsbook's prop lines.

    python props.py                       # projections for the next unplayed week
    python props.py --refresh             # update data first (games, player stats, injuries)
    python props.py --template            # write props_lines.csv to fill in with your book's lines
    python props.py --lines props_lines.csv --bankroll 1000   # flag +EV props, with stakes
    python props.py --player "Josh Allen"  # one player's projections

Lines CSV columns: player, prop, line, over_odds, under_odds (odds default to -110).
Props: pass_yds, pass_att, completions, pass_tds, rush_yds, rush_att, receptions, rec_yds,
anytime_td (for anytime_td, give the "yes" price as over_odds; line is ignored)."""
import argparse
import os
import urllib.request

import numpy as np
import pandas as pd

from nflmodel import data as D
from nflmodel import props as P
from nflmodel.features import GAMES_URL, EloParams, build_features, load_games
from nflmodel.model import american_to_decimal

PARAMS = EloParams(k=16, hfa=65, qb_penalty=40)
COLS = [("pass_yds", "PassYd", "{:.0f}"), ("pass_tds", "PassTD", "{:.1f}"), ("completions", "Cmp", "{:.1f}"),
        ("rush_att", "RushAt", "{:.1f}"), ("rush_yds", "RushYd", "{:.0f}"), ("receptions", "Rec", "{:.1f}"),
        ("rec_yds", "RecYd", "{:.0f}"), ("anytime_td", "TD%", "{:.0%}")]


def norm(s):
    return D._norm(pd.Series(s).astype(str))


def fair_odds(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return f"{-100 * p / (1 - p):+.0f}" if p >= 0.5 else f"+{100 * (1 - p) / p:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--player", help="show one player (name, partial ok)")
    ap.add_argument("--template", action="store_true", help="write props_lines.csv to fill in")
    ap.add_argument("--lines", help="CSV of sportsbook prop lines")
    ap.add_argument("--min-ev", type=float, default=0.03)
    ap.add_argument("--bankroll", type=float, default=1000.0)
    ap.add_argument("--kelly", type=float, default=0.25)
    ap.add_argument("--max-stake", type=float, default=0.02)
    ap.add_argument("--no-weather", action="store_true")
    a = ap.parse_args()

    if a.refresh:
        print("Refreshing games, player stats and injuries...")
        urllib.request.urlretrieve(GAMES_URL, f"{D.DATA}/games.csv")
        D.refresh([int(pd.read_csv(f"{D.DATA}/games.csv").season.max())])

    games = load_games()
    upcoming = games[~games.played]
    season = a.season or int(upcoming.season.min())
    week = a.week or int(upcoming[upcoming.season == season].week.min())
    if not a.no_weather:
        games = D.fill_forecasts(games)
    gf = build_features(games, PARAMS)

    print(f"Projecting {season} week {week}...")
    inj = D.player_injury_status(season)
    proj = P.project(season, week, gf, games, inj)
    if proj.empty:
        raise SystemExit("No players to project for that week.")
    # Calibration shrink from past out-of-sample projections.
    hist = P.walk_forward_props(P.build_prop_features(P.load_player_weeks(), gf), season - 3)
    shrink = P.fit_shrink(hist[hist.season < season])
    proj["median"] = P.median_projection(proj)
    td = proj.prop == "anytime_td"
    proj.loc[td, "median"] = 1 - np.exp(-proj.loc[td, "pred"])   # P(scores), Poisson

    os.makedirs("output", exist_ok=True)
    out_csv = f"output/props_{season}_wk{week:02d}.csv"
    proj[["season", "week", "game_id", "team", "opponent_team", "player", "position", "prop", "pred", "median"]] \
        .rename(columns={"pred": "mean"}).round(2).to_csv(out_csv, index=False)

    if a.template:
        t = proj[["player", "team", "position", "prop", "median"]].rename(columns={"median": "model_median"}).round(1)
        t["line"], t["over_odds"], t["under_odds"] = "", "", ""
        t.sort_values(["team", "position", "player", "prop"]).to_csv("props_lines.csv", index=False)
        print("Wrote props_lines.csv: fill in line/over_odds/under_odds for the props you can bet, "
              "delete the rest, then run: python props.py --lines props_lines.csv")
        return

    wide = proj.pivot_table(index=["game_id", "team", "opponent_team", "position", "player"], columns="prop",
                            values="median", aggfunc="first").reset_index()
    if a.player:
        wide = wide[norm(wide.player).str.contains(norm([a.player]).iloc[0], regex=False).values]
    pos_order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3}
    wide["po"] = wide.position.map(pos_order)
    usage = proj.pivot_table(index="player", columns="prop", values="pred", aggfunc="first")
    wide["sortkey"] = wide.player.map((usage.get("pass_yds", 0).fillna(0) + usage.get("rush_yds", 0).fillna(0)
                                       + usage.get("rec_yds", 0).fillna(0)))
    print(f"\nProjections, {season} week {week} (medians; PassTD = average; TD% = chance of a rushing/receiving TD)\n")
    hdr = f"{'Player':<24}{'Pos':<4}" + "".join(f"{h:>8}" for _, h, _ in COLS)
    for gid, grp in wide.groupby("game_id", sort=False):
        print(f"--- {gid.split('_', 2)[2].replace('_', ' @ ')} ---")
        print(hdr)
        for r in grp.sort_values(["team", "po", "sortkey"], ascending=[True, True, False]).itertuples():
            cells = "".join(f"{(f.format(getattr(r, k)) if k in wide and pd.notna(getattr(r, k, np.nan)) else ''):>8}"
                            for k, _, f in COLS)
            print(f"{(r.player + ' ' + r.team)[:23]:<24}{r.position:<4}{cells}")
        print()
    print(f"All projections saved to {out_csv}")

    if not a.lines:
        print("To find value: python props.py --template, fill in your book's lines, then "
              "python props.py --lines props_lines.csv")
        return

    lines = pd.read_csv(a.lines).dropna(subset=["line"] if "line" in pd.read_csv(a.lines) else None)
    lines = lines[lines.prop.isin(P.PROPS)]
    lines["key"] = norm(lines.player).values
    proj["key"] = norm(proj.player).values
    m = lines.merge(proj, on=["key", "prop"], how="left", suffixes=("", "_p"))
    missing = m[m.pred.isna()]
    if len(missing):
        print(f"\nNo projection for: {', '.join(missing.player + ' ' + missing.prop)}")
    m = m[m.pred.notna()].copy()
    m["line"] = np.where(m.prop == "anytime_td", 0.5, m.line.astype(float))
    m["over_odds"] = pd.to_numeric(m.get("over_odds"), errors="coerce").fillna(-110)
    m["under_odds"] = pd.to_numeric(m.get("under_odds"), errors="coerce")
    m.loc[m.prop != "anytime_td", "under_odds"] = m.under_odds.fillna(-110)
    po, pu, pp = P.over_under(m, m.line.values, shrink)
    rows = []
    for i, r in enumerate(m.itertuples()):
        for side, p_win, odds in (("Over", po[i], r.over_odds), ("Under", pu[i], r.under_odds)):
            if pd.isna(odds):
                continue
            dec = float(american_to_decimal(odds))
            ev = p_win * (dec - 1) - (1 - p_win - pp[i])
            kelly = max(ev / (dec - 1), 0)
            label = ("Yes" if side == "Over" else "No") if r.prop == "anytime_td" else f"{side} {r.line:g}"
            rows.append(dict(player=r.player, prop=P.PROP_NAMES[r.prop], bet=label, odds=int(odds),
                             p=p_win, fair=fair_odds(p_win), proj=r.median, ev=ev, kelly=kelly))
    res = pd.DataFrame(rows)
    bets = res[res.ev >= a.min_ev].sort_values("ev", ascending=False)
    print(f"\nProp bets with EV >= {a.min_ev:.0%} (stake = {a.kelly:g}x Kelly, capped at "
          f"{a.max_stake:.0%} of ${a.bankroll:,.0f}):\n")
    if bets.empty:
        print("  None. Your lines are close to the model's numbers.")
    for r in bets.itertuples():
        stake = min(r.kelly * a.kelly, a.max_stake) * a.bankroll
        proj_s = f"{r.proj:.0%}" if r.prop == "Anytime TD" else f"{r.proj:.1f}"
        print(f"  {r.player:<22} {r.prop:<11} {r.bet:<11} {r.odds:+5d}   model {r.p:5.1%} (fair {r.fair:>5})  "
              f"proj {proj_s:>6}  EV {r.ev:+.1%}  stake ${stake:,.0f}{'  <- check news' if r.ev > 0.15 else ''}")
    if (bets.ev > 0.15).any():
        print("\n  '<- check news': an edge this big usually means the book knows something the model "
              "doesn't (injury, role change, weather). Verify before betting.")
    print("\nProps can't be backtested against real lines (no free history). Projections beat recent "
          "averages by 1-3%; see PROPS_BACKTEST.md.")


if __name__ == "__main__":
    main()
