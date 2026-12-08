"""Predictions and value flags for upcoming games.

    python predict.py --refresh       # update scores/lines, this season's EPA + injuries, then predict
    python predict.py                 # predict the next unplayed week from cached data
    python predict.py --min-ev 0.02 --bankroll 1000 --kelly 0.25
    python predict.py --odds my_odds.csv   # use your own book's prices (see README)

Weather for upcoming outdoor games is fetched from Open-Meteo (forecasts reach ~15 days out).
Injury reports come out Wednesday-Friday, so re-run with --refresh late in the week."""
import argparse
import urllib.request

import pandas as pd

from nflmodel import data as D
from nflmodel.features import GAMES_URL, EloParams, build_features, load_games
from nflmodel.model import blend_with_market, pick_bets, walk_forward

# Output of backtest.tune_elo (re-run backtest.py to re-tune).
PARAMS = EloParams(k=16, hfa=65, qb_penalty=40)


def fmt_odds(o):
    return f"{int(o):+d}" if pd.notna(o) else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="download latest games, EPA and injuries")
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--min-ev", type=float, default=0.02, help="minimum EV per unit to flag a bet")
    ap.add_argument("--bankroll", type=float, default=1000.0)
    ap.add_argument("--kelly", type=float, default=0.25, help="fraction of full Kelly to stake")
    ap.add_argument("--max-stake", type=float, default=0.03, help="cap per bet, fraction of bankroll")
    ap.add_argument("--no-weather", action="store_true", help="skip weather forecasts")
    ap.add_argument("--odds", help="CSV of your own lines: game_id or away_team,home_team plus any of "
                    "spread_line,home_spread_odds,away_spread_odds,home_moneyline,away_moneyline,"
                    "total_line,over_odds,under_odds")
    a = ap.parse_args()

    if a.refresh:
        print("Refreshing games, EPA and injury data...")
        urllib.request.urlretrieve(GAMES_URL, f"{D.DATA}/games.csv")
        D.refresh([int(pd.read_csv(f"{D.DATA}/games.csv").season.max())])

    g = load_games()
    if a.odds:
        mine = pd.read_csv(a.odds)
        key = "game_id" if "game_id" in mine else ["away_team", "home_team"]
        cols = [c for c in ["spread_line", "home_spread_odds", "away_spread_odds", "home_moneyline",
                            "away_moneyline", "total_line", "over_odds", "under_odds"] if c in mine]
        g = g.set_index(key)
        g.update(mine.set_index(key)[cols])
        g = g.reset_index()

    upcoming = g[~g.played]
    season = a.season or int(upcoming.season.min())
    week = a.week or int(upcoming[upcoming.season == season].week.min())
    if not a.no_weather:
        g = D.fill_forecasts(g)

    df = build_features(g, PARAMS)
    preds = blend_with_market(walk_forward(df, 2003))
    wk = preds[(preds.season == season) & (preds.week == week)].copy()
    inj_known = wk.injury_known.any()

    print(f"\nNFL {season} week {week}   (trust in model vs market: spread {wk.weight_margin.iloc[0]:.2f}, "
          f"total {wk.weight_total.iloc[0]:.2f})\n")
    print(f"{'Matchup':<12} {'Line':>6} {'Model':>6} {'Home win':>8}  {'Total':>5} {'Model':>6}  "
          f"{'Weather':<14} {'Injury load A/H':<16} Notes")
    for r in wk.itertuples():
        line = f"{-r.spread_line:+.1f}" if pd.notna(r.spread_line) else "—"
        tot = f"{r.total_line:.1f}" if pd.notna(r.total_line) else "—"
        if not r.outdoors:
            wx = "indoors"
        elif r.weather_source in ("forecast", "recorded"):
            wx = f"{r.temp_f:.0f}F {r.wind_mph:.0f}mph"
        else:
            wx = "no forecast"
        inj = f"{r.away_injury:.1f} / {r.home_injury:.1f}" if inj_known else "not out yet"
        notes = ", ".join(f"new {t} QB" for t, f in ((r.away_team, r.away_qb_change), (r.home_team, r.home_qb_change)) if f)
        print(f"{r.away_team+' @ '+r.home_team:<12} {line:>6} {-r.pred_margin:+6.1f} {100*r.p_home_win:7.1f}%  "
              f"{tot:>5} {r.pred_total:6.1f}  {wx:<14} {inj:<16} {notes}")
    print("\nLine/Model are the home team's spread (negative = home favored). Model = market-blended "
          "estimate.\nInjury load ~ number of full-time starters newly out, weighted by position.")
    if not inj_known:
        print("This week's injury reports aren't published yet; re-run with --refresh Thursday-Saturday.")

    bets = pd.concat([pick_bets(wk, m, a.min_ev).assign(market=name)
                      for m, name in (("spread", "Spread"), ("ml", "Moneyline"), ("total", "Total"))])
    print(f"\nBets with EV >= {a.min_ev:.0%} (stake = {a.kelly:g}x Kelly, capped at {a.max_stake:.0%} of ${a.bankroll:,.0f}):\n")
    if bets.empty:
        print("  None this week. The model mostly agrees with the market.")
    for r in bets.sort_values("ev", ascending=False).itertuples():
        stake = min(r.kelly * a.kelly, a.max_stake) * a.bankroll
        if r.market == "Spread":
            sp = r.spread_line if r.side == "away" else -r.spread_line
            what = f"{r.team} {sp:+.1f} ({fmt_odds(r.odds)})"
        elif r.market == "Total":
            what = f"{r.side.title()} {r.total_line:.1f} ({fmt_odds(r.odds)})"
        else:
            what = f"{r.team} ML ({fmt_odds(r.odds)})"
        print(f"  {r.market:<9} {what:<22} {r.away_team} @ {r.home_team:<4} EV {100*r.ev:+.1f}%   stake ${stake:,.0f}")
    print("\nBacktests show no edge over closing lines that can be told apart from luck (see BACKTEST.md).\n")


if __name__ == "__main__":
    main()
