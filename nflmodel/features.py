"""Pre-game feature construction. Every feature for a game uses only games played before it."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# Relocated franchises keep one rating history.
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

# Fill values for outdoor games with no recorded weather (roughly the historical medians).
DEFAULT_TEMP, DEFAULT_WIND = 55.0, 8.0


@dataclass
class EloParams:
    k: float = 20.0          # update speed
    hfa: float = 48.0        # home-field advantage, Elo points
    revert: float = 1 / 3    # fraction regressed to the mean each offseason
    qb_penalty: float = 40.0  # Elo points lost when a team starts a new QB
    mean: float = 1505.0


def load_games(path: str | None = None) -> pd.DataFrame:
    g = pd.read_csv(path or os.path.join(DATA, "games.csv"))
    g["home_team"] = g["home_team"].replace(FRANCHISE)
    g["away_team"] = g["away_team"].replace(FRANCHISE)
    g["gameday"] = pd.to_datetime(g["gameday"])
    g = g.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    g["neutral"] = (g["location"] == "Neutral").astype(int)
    g["playoff"] = (g["game_type"] != "REG").astype(int)
    g["played"] = g["result"].notna()
    g["weather_source"] = np.where(g.temp.notna(), "recorded", None)
    return g


def _load_epa() -> dict:
    path = os.path.join(DATA, "team_epa.csv")
    if not os.path.exists(path):
        print("note: data/team_epa.csv missing; run `python -m nflmodel.data` for EPA features")
        return {}
    e = pd.read_csv(path)
    return {(r.game_id, r.team): r for r in e.itertuples(index=False)}


def _attach_injuries(g: pd.DataFrame) -> pd.DataFrame:
    path = os.path.join(DATA, "injury_load.csv")
    g = g.copy()
    if not os.path.exists(path):
        print("note: data/injury_load.csv missing; run `python -m nflmodel.data` for injury features")
        g["home_injury"] = g["away_injury"] = 0.0
        g["injury_known"] = 0
        return g
    inj = pd.read_csv(path)[["season", "week", "team", "injury_load"]]
    for side in ("home", "away"):
        g = g.merge(inj.rename(columns={"team": f"{side}_team", "injury_load": f"{side}_injury"}),
                    on=["season", "week", f"{side}_team"], how="left")
    g["injury_known"] = (g.home_injury.notna() | g.away_injury.notna()).astype(int)
    g[["home_injury", "away_injury"]] = g[["home_injury", "away_injury"]].fillna(0.0)
    return g


def _attach_weather(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["outdoors"] = g.roof.isin(["outdoors", "open"]).astype(int)
    temp = g.temp.fillna(DEFAULT_TEMP).where(g.outdoors == 1, 68.0)
    wind = g.wind.fillna(DEFAULT_WIND).where(g.outdoors == 1, 0.0)
    g["temp_f"], g["wind_mph"] = temp, wind
    g["high_wind"] = np.clip(wind - 10, 0, None) / 10      # 0 below 10 mph, +1 per extra 10 mph
    g["cold"] = np.clip(45 - temp, 0, None) / 10           # 0 above 45F, +1 per 10 degrees colder

    # "Dome teams": home stadium is indoor (by the most common roof of their home games that season).
    home_roof = (g.assign(indoor=~g.roof.isin(["outdoors", "open"]))
                 .groupby(["season", "home_team"]).indoor.mean() > 0.5)
    g["away_dome_team"] = [int(home_roof.get((s, t), False)) for s, t in zip(g.season, g.away_team)]
    g["home_dome_team"] = [int(home_roof.get((s, t), False)) for s, t in zip(g.season, g.home_team)]
    # Dome team playing outdoors in the cold: positive favors home.
    g["dome_team_cold"] = (g.away_dome_team - g.home_dome_team) * g.cold * g.outdoors
    return g


def _mov_mult(mov: float, winner_elo_diff: float) -> float:
    return math.log(abs(mov) + 1) * 2.2 / (winner_elo_diff * 0.001 + 2.2)


def build_features(g: pd.DataFrame, p: EloParams = EloParams(), ewm_alpha: float = 0.15,
                   epa_alpha: float = 0.12) -> pd.DataFrame:
    """Walk through games chronologically, recording pre-game state, then updating on the result."""
    epa = _load_epa()
    elo: dict[str, float] = {}
    form: dict[str, float] = {}           # EWMA of margin vs Elo expectation
    # Opponent-adjusted EWMA ratings, relative to league average (0 = average).
    off_epa: dict[str, float] = {}        # offensive EPA/play
    def_epa: dict[str, float] = {}        # EPA/play allowed (lower is better)
    off_pass: dict[str, float] = {}
    def_pass: dict[str, float] = {}
    pts_for: dict[str, float] = {}        # points scored / allowed, EWMA
    pts_against: dict[str, float] = {}
    plays: dict[str, float] = {}          # pace: offensive plays per game
    last_season: dict[str, int] = {}
    qb_hist: dict[str, list[str]] = {}    # recent starters per team
    league_epa = 0.0                      # running league-average EPA/play (drifts upward over eras)
    league_pts = 21.0

    rows = []
    for r in g.itertuples(index=False):
        h, a, s = r.home_team, r.away_team, r.season
        for t in (h, a):
            if t not in elo:
                elo[t], form[t] = p.mean, 0.0
                off_epa[t] = def_epa[t] = off_pass[t] = def_pass[t] = 0.0
                pts_for[t] = pts_against[t] = league_pts
                plays[t] = 60.0
            if last_season.get(t, s) != s:   # offseason regression toward average
                elo[t] = elo[t] * (1 - p.revert) + p.mean * p.revert
                form[t] *= 0.5
                for d in (off_epa, def_epa, off_pass, def_pass):
                    d[t] *= 0.6
                pts_for[t] = 0.6 * pts_for[t] + 0.4 * league_pts
                pts_against[t] = 0.6 * pts_against[t] + 0.4 * league_pts
            last_season[t] = s

        def qb_change(team, qb):
            hist = qb_hist.get(team, [])
            if not isinstance(qb, str) or len(hist) < 3:
                return 0
            recent = hist[-8:]
            # Most frequent recent starter; ties go to the most recent one (deterministic).
            regular = max(reversed(recent), key=recent.count)
            return int(qb != regular)

        hq, aq = qb_change(h, r.home_qb_id), qb_change(a, r.away_qb_id)
        hfa = 0.0 if r.neutral else p.hfa
        elo_diff = elo[h] - elo[a] + hfa - p.qb_penalty * (hq - aq)

        rows.append(dict(
            elo_home=elo[h], elo_away=elo[a],
            elo_spread=elo_diff / 25.0,           # Elo diff in points
            form_diff=form[h] - form[a],
            rest_diff=np.clip((r.home_rest or 7) - (r.away_rest or 7), -7, 7),
            home_qb_change=hq, away_qb_change=aq,
            # Net EPA/play edge: (home off - home def allowed) - (away off - away def allowed)
            epa_diff=(off_epa[h] - def_epa[h]) - (off_epa[a] - def_epa[a]),
            pass_epa_diff=(off_pass[h] - def_pass[h]) - (off_pass[a] - def_pass[a]),
            home_off_epa=off_epa[h], home_def_epa=def_epa[h],
            away_off_epa=off_epa[a], away_def_epa=def_epa[a],
            # Totals inputs: expected scoring from both sides' offense vs the other's defense
            epa_total=off_epa[h] + def_epa[a] + off_epa[a] + def_epa[h],
            pts_total=(pts_for[h] + pts_against[a] + pts_for[a] + pts_against[h]) / 2,
            pace=plays[h] + plays[a],
        ))

        if r.played:
            mov = r.result
            exp_h = 1 / (1 + 10 ** (-elo_diff / 400))
            actual = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
            mult = _mov_mult(mov, elo_diff if mov > 0 else -elo_diff) if mov != 0 else 1.0
            shift = p.k * mult * (actual - exp_h)
            elo[h] += shift
            elo[a] -= shift
            # Form: margin relative to what Elo expected, smoothed.
            surprise = mov - elo_diff / 25.0
            form[h] = (1 - ewm_alpha) * form[h] + ewm_alpha * surprise
            form[a] = (1 - ewm_alpha) * form[a] - ewm_alpha * surprise
            for t, qb in ((h, r.home_qb_id), (a, r.away_qb_id)):
                if isinstance(qb, str):
                    qb_hist.setdefault(t, []).append(qb)

            for t, o, pf, pa in ((h, a, r.home_score, r.away_score), (a, h, r.away_score, r.home_score)):
                pts_for[t] += ewm_alpha * (pf - pts_for[t])
                pts_against[t] += ewm_alpha * (pa - pts_against[t])
                league_pts += 0.002 * (pf - league_pts)

            eh, ea = epa.get((r.game_id, h)), epa.get((r.game_id, a))
            if eh is not None and ea is not None:
                # Opponent adjustment: credit an offense for EPA above what the defense usually allows.
                pre = {k: dict(o=off_epa[k], d=def_epa[k], op=off_pass[k], dp=def_pass[k]) for k in (h, a)}
                for t, o, et, eo in ((h, a, eh, ea), (a, h, ea, eh)):
                    if pd.notna(et.off_epa):
                        off_epa[t] += epa_alpha * ((et.off_epa - league_epa - pre[o]["d"]) - off_epa[t])
                    if pd.notna(et.def_epa):
                        def_epa[t] += epa_alpha * ((et.def_epa - league_epa - pre[o]["o"]) - def_epa[t])
                    if pd.notna(et.off_pass_epa):
                        off_pass[t] += epa_alpha * ((et.off_pass_epa - league_epa - pre[o]["dp"]) - off_pass[t])
                    if pd.notna(et.def_pass_epa):
                        def_pass[t] += epa_alpha * ((et.def_pass_epa - league_epa - pre[o]["op"]) - def_pass[t])
                    if pd.notna(et.off_plays):
                        plays[t] += epa_alpha * (et.off_plays - plays[t])
                for et in (eh, ea):
                    if pd.notna(et.off_epa):
                        league_epa += 0.004 * (et.off_epa - league_epa)

    df = pd.concat([g, pd.DataFrame(rows, index=g.index)], axis=1)
    df = _attach_injuries(df)
    df["injury_diff"] = df.home_injury - df.away_injury
    df = _attach_weather(df)
    df["wind_x_spread"] = df.elo_spread * df.high_wind   # wind compresses expected margins
    return df


# Margin (spread / moneyline) model inputs.
FEATURES = ["elo_spread", "form_diff", "epa_diff", "pass_epa_diff", "injury_diff", "rest_diff",
            "home_qb_change", "away_qb_change", "div_game", "playoff", "wind_x_spread", "dome_team_cold"]

# Total-points model inputs.
TOTAL_FEATURES = ["pts_total", "epa_total", "pace", "high_wind", "cold", "outdoors",
                  "home_injury", "away_injury", "home_qb_change", "away_qb_change", "playoff"]
