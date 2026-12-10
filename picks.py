"""Weekly top-10 picks, with a permanent ledger and a running record by category.

    python picks.py                 # grade finished picks, then show (or make) this week's top 10
    python picks.py --refresh       # update data first (do this each time)
    python picks.py --record        # just the record
    python picks.py --prop-lines props_lines.csv   # let player props compete for the top 10
    python picks.py --replace       # re-pick games that haven't kicked off yet (new lines/injuries)

Only Friday picks are official (OFFICIAL_DAY): on other days the top 10 is shown as a preview and not recorded
(--official overrides). Official picks are saved to picks/ledger.csv the first time they're made for a week, along with the line and
price at that moment, and graded against those. Running again later in the week shows the same
picks unless --replace is given; --replace never touches games that have already started."""
import argparse
import os
import urllib.request

import numpy as np
import pandas as pd

from nflmodel import data as D
from nflmodel import props as P
from nflmodel.features import GAMES_URL, EloParams, build_features, load_games
from nflmodel.model import american_to_decimal, blend_with_market, pick_bets, walk_forward

PARAMS = EloParams(k=16, hfa=65, qb_penalty=40)
OFFICIAL_DAY = "Friday"   # the only day (US/Eastern) whose picks count toward the record
LEDGER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picks", "ledger.csv")
COLUMNS = ["season", "week", "rank", "category", "game_id", "kickoff", "pick", "side", "team", "player",
           "prop", "line", "odds", "ev", "model_prob", "made_at", "result", "actual", "units"]
CATEGORIES = ["Spread", "Moneyline", "Total", "Player prop"]


# ------------------------------------------------------------------ ledger

def load_ledger() -> pd.DataFrame:
    if os.path.exists(LEDGER):
        return pd.read_csv(LEDGER, dtype={"result": "object", "player": "object", "prop": "object"})
    return pd.DataFrame(columns=COLUMNS)


def save_ledger(led: pd.DataFrame):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    led[COLUMNS].sort_values(["season", "week", "rank"]).to_csv(LEDGER, index=False)


def kickoff_times(games: pd.DataFrame) -> pd.Series:
    t = games.gametime.where(games.gametime.notna(), "13:00")
    return pd.to_datetime(games.gameday.dt.strftime("%Y-%m-%d") + " " + t).dt.tz_localize("America/New_York")


def grade(led: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Grade pending picks whose games are final. Profit is per 1-unit stake."""
    led = led.reset_index(drop=True)
    g = games.set_index("game_id")
    pw = None
    for i, r in led[led.result.isna() | (led.result == "")].iterrows():
        if r.game_id not in g.index or pd.isna(g.loc[r.game_id, "result"]):
            continue
        gm = g.loc[r.game_id]
        if r.category == "Player prop":
            if pw is None:
                pw = P.load_player_weeks()
            st = pw[(pw.game_id == r.game_id) & (D._norm(pw.player) == D._norm(pd.Series([r.player])).iloc[0])]
            if st.empty:
                led.loc[i, ["result", "actual", "units"]] = ["Push", "did not play (void)", 0.0]
                continue
            stat = P.PROPS[r.prop][0]
            val = float(st.iloc[0][stat]) if stat in st else float(st.iloc[0].rushing_tds + st.iloc[0].receiving_tds)
            diff = (val - r.line) if r.side in ("Over", "Yes") else (r.line - val)
            actual = f"{val:g}"
        elif r.category == "Spread":
            diff = (gm.result - r.line) if r.side == "home" else (r.line - gm.result)
            actual = f"{gm.away_team} {gm.away_score:.0f} - {gm.home_team} {gm.home_score:.0f}"
        elif r.category == "Moneyline":
            diff = gm.result if r.side == "home" else -gm.result
            actual = f"{gm.away_team} {gm.away_score:.0f} - {gm.home_team} {gm.home_score:.0f}"
        else:  # Total
            diff = (gm.total - r.line) if r.side == "over" else (r.line - gm.total)
            actual = f"{gm.total:.0f} total pts"
        dec = float(american_to_decimal(r.odds))
        res, units = ("Win", round(dec - 1, 3)) if diff > 0 else ("Loss", -1.0) if diff < 0 else ("Push", 0.0)
        led.loc[i, ["result", "actual", "units"]] = [res, actual, units]
    return led


def record_table(led: pd.DataFrame) -> str:
    done = led[led.result.isin(["Win", "Loss", "Push"])]
    lines = [f"{'Category':<13}{'W':>4}{'L':>4}{'P':>4}{'Win %':>8}{'Units':>8}"]
    for cat in CATEGORIES + ["All picks"]:
        d = done if cat == "All picks" else done[done.category == cat]
        w, l, p = (d.result == "Win").sum(), (d.result == "Loss").sum(), (d.result == "Push").sum()
        pct = f"{100 * w / (w + l):.1f}%" if w + l else "—"
        if cat == "All picks":
            lines.append("-" * 41)
        lines.append(f"{cat:<13}{w:>4}{l:>4}{p:>4}{pct:>8}{d.units.astype(float).sum():>+8.2f}")
    pend = (~led.result.isin(["Win", "Loss", "Push"])).sum()
    if pend:
        lines.append(f"({pend} picks pending)")
    lines.append("Units = profit at 1 unit per pick, at the price when picked.")
    return "\n".join(lines)


# ------------------------------------------------------------------ making picks

def game_candidates(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for market, cat in (("spread", "Spread"), ("ml", "Moneyline"), ("total", "Total")):
        for r in pick_bets(preds, market, -1.0).itertuples():
            if market == "spread":
                ln = r.spread_line if r.side == "away" else -r.spread_line
                label = f"{r.team} {ln:+g}"
                prob = r.p_home_cover if r.side == "home" else r.p_away_cover
            elif market == "ml":
                label, prob = f"{r.team} ML", (r.p_home_win if r.side == "home" else 1 - r.p_home_win)
            else:
                label = f"{r.away_team}@{r.home_team} {r.side.title()} {r.total_line:g}"
                prob = r.p_over if r.side == "over" else r.p_under
            rows.append(dict(category=cat, game_id=r.game_id, pick=f"{label} ({int(r.odds):+d})", side=r.side,
                             team=r.team if market != "total" else "", player="", prop="",
                             line=r.total_line if market == "total" else r.spread_line,
                             odds=int(r.odds), ev=r.ev, model_prob=prob, matchup=f"{r.away_team} @ {r.home_team}"))
    c = pd.DataFrame(rows)
    # Spread and moneyline on the same team are nearly the same bet: keep the better one.
    sm = c[c.category.isin(["Spread", "Moneyline"])].sort_values("ev", ascending=False)
    keep_sm = sm.drop_duplicates(["game_id", "team"])
    return pd.concat([keep_sm, c[c.category == "Total"]])


def prop_candidates(path, season, week, gf, games) -> pd.DataFrame:
    proj = P.project(season, week, gf, games, D.player_injury_status(season))
    hist = P.walk_forward_props(P.build_prop_features(P.load_player_weeks(), gf), season - 3)
    shrink = P.fit_shrink(hist[hist.season < season])
    lines = pd.read_csv(path).dropna(subset=["line"])
    lines = lines[lines.prop.isin(P.PROPS)].copy()
    lines["key"] = D._norm(lines.player).values
    proj["key"] = D._norm(proj.player).values
    m = lines.merge(proj.drop(columns=["player"]), on=["key", "prop"], how="inner")
    if m.empty:
        return pd.DataFrame()
    m["line"] = np.where(m.prop == "anytime_td", 0.5, m.line.astype(float))
    m["over_odds"] = pd.to_numeric(m.over_odds, errors="coerce").fillna(-110)
    m["under_odds"] = pd.to_numeric(m.under_odds, errors="coerce")
    m.loc[m.prop != "anytime_td", "under_odds"] = m.under_odds.fillna(-110)
    po, pu, pp = P.over_under(m, m.line.values, shrink)
    rows = []
    for i, r in enumerate(m.itertuples()):
        for side, pr, odds in (("Over", po[i], r.over_odds), ("Under", pu[i], r.under_odds)):
            if pd.isna(odds):
                continue
            dec = float(american_to_decimal(odds))
            ev = pr * (dec - 1) - (1 - pr - pp[i])
            td = r.prop == "anytime_td"
            s = ("Yes" if side == "Over" else "No") if td else side
            label = f"{r.player} {'anytime TD' if td else P.PROP_NAMES[r.prop]} {s}{'' if td else f' {r.line:g}'}"
            rows.append(dict(category="Player prop", game_id=r.game_id, pick=f"{label} ({int(odds):+d})", side=s,
                             team=r.team, player=r.player, prop=r.prop, line=r.line, odds=int(odds), ev=ev,
                             model_prob=pr, matchup=r.game_id.split("_", 2)[2].replace("_", " @ ")))
    c = pd.DataFrame(rows).sort_values("ev", ascending=False)
    return c.drop_duplicates(["player", "prop"])


def make_picks(season, week, games, prop_lines, exclude_games=()):
    gf = build_features(D.fill_forecasts(games), PARAMS)
    preds = blend_with_market(walk_forward(gf, 2003))
    wk = preds[(preds.season == season) & (preds.week == week) & ~preds.game_id.isin(exclude_games)]
    cands = [game_candidates(wk)]
    if prop_lines:
        pc = prop_candidates(prop_lines, season, week, gf, games)
        if len(pc):
            cands.append(pc[~pc.game_id.isin(exclude_games)])
    c = pd.concat(cands, ignore_index=True)
    c = c[c.ev < 0.15]   # bigger "edges" almost always mean the model is missing news
    return c.sort_values("ev", ascending=False)


# ------------------------------------------------------------------ CLI

def show_week(led, season, week):
    wk = led[(led.season == season) & (led.week == week)].sort_values("rank")
    print(f"\nTop {len(wk)} picks: {season} week {week}  (made {wk.made_at.iloc[0][:16]} UTC)\n")
    print(f"{'#':>2}  {'Category':<12}{'Pick':<44}{'EV':>7}{'Model':>7}  Result")
    for r in wk.itertuples():
        res = r.result if isinstance(r.result, str) and r.result else "pending"
        if res != "pending":
            res = f"{res} ({r.actual})"
        print(f"{int(r.rank):>2}  {r.category:<12}{r.pick:<44}{r.ev:>+7.1%}{r.model_prob:>7.0%}  {res}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--record", action="store_true", help="show the record only")
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--prop-lines", help="your book's prop lines (see props.py --template)")
    ap.add_argument("--replace", action="store_true", help="re-pick this week's games that haven't started")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--official", action="store_true",
                    help="record picks even if it isn't the official day (Friday)")
    a = ap.parse_args()

    if a.refresh:
        print("Refreshing data...")
        urllib.request.urlretrieve(GAMES_URL, f"{D.DATA}/games.csv")
        D.refresh([int(pd.read_csv(f"{D.DATA}/games.csv").season.max())], epa=True, injuries=True, players=True)

    games = load_games()
    led = grade(load_ledger(), games)
    save_ledger(led)
    if a.record:
        print(f"\nRecord (official {OFFICIAL_DAY} top-10 picks)\n")
        print(record_table(led))
        return

    upcoming = games[~games.played]
    season = a.season or int(upcoming.season.min())
    week = a.week or int(upcoming[upcoming.season == season].week.min())
    now = pd.Timestamp.now(tz="UTC")
    games["kickoff"] = kickoff_times(games)
    started = set(games[(games.season == season) & (games.week == week) & (games.kickoff <= now)].game_id)

    official_day = now.tz_convert("America/New_York").day_name() == OFFICIAL_DAY
    locked = ((led.season == season) & (led.week == week)).any()
    if not (official_day or a.official) and not (locked and not a.replace):
        c = make_picks(season, week, games, a.prop_lines, exclude_games=started).head(a.n)
        prev = c.assign(season=season, week=week, made_at=now.strftime("%Y-%m-%d %H:%M"), result="",
                        actual="", units=np.nan, kickoff="", rank=range(1, len(c) + 1))
        print(f"PREVIEW ONLY: not recorded. Official picks (the ones the record tracks) are made on {OFFICIAL_DAY}s.")
        show_week(prev[COLUMNS], season, week)
        print(f"\nRecord (official {OFFICIAL_DAY} top-10 picks)\n")
        print(record_table(led))
        return

    have = led[(led.season == season) & (led.week == week)]
    if len(have) and not a.replace:
        print("(This week's picks are already locked in. Use --replace to re-pick games that haven't started.)")
    else:
        keep = have[have.game_id.isin(started)]          # picks on started games stay as made
        n_new = a.n - len(keep)
        c = make_picks(season, week, games, a.prop_lines, exclude_games=started)
        c = c[~c.pick.isin(keep.pick)].head(n_new)
        ko = games.set_index("game_id").kickoff
        new = c.assign(season=season, week=week, made_at=now.strftime("%Y-%m-%d %H:%M"), result="", actual="",
                       units=np.nan, kickoff=c.game_id.map(ko).astype(str).str[:16])
        week_picks = pd.concat([keep, new], ignore_index=True).sort_values("ev", ascending=False)
        week_picks["rank"] = range(1, len(week_picks) + 1)
        led = pd.concat([led[~((led.season == season) & (led.week == week))], week_picks[COLUMNS]], ignore_index=True)
        save_ledger(led)
        if len(have):
            print(f"Replaced picks on games that haven't started ({len(keep)} kept from games already under way).")

    show_week(led, season, week)
    print("\nEV = expected profit per $1 bet at that price. Model = model's chance the bet wins.")
    print(f"\nRecord (official {OFFICIAL_DAY} top-10 picks)\n")
    print(record_table(led))


if __name__ == "__main__":
    main()
