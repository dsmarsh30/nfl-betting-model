"""Download and cache the extra inputs: play-by-play EPA, injury reports, and weather forecasts.

    python -m nflmodel.data            # build/refresh all caches (first run downloads ~1.5 GB of pbp)
    python -m nflmodel.data --season 2026   # refresh one season only

Caches written to data/: team_epa.csv (one row per team per game), injury_load.csv (one row per
team per week). Raw downloads are processed one season at a time and deleted."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import urllib.request

import numpy as np
import pandas as pd

RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def _download(url: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".parquet")
    os.close(fd)
    urllib.request.urlretrieve(url, path)
    return path


def _read_release(kind: str, season: int, columns=None) -> pd.DataFrame | None:
    names = {"pbp": f"play_by_play_{season}", "injuries": f"injuries_{season}",
             "snap_counts": f"snap_counts_{season}", "stats_player": f"stats_player_week_{season}"}
    try:
        path = _download(f"{RELEASES}/{kind}/{names[kind]}.parquet")
    except Exception as e:  # season not published yet, etc.
        print(f"  skip {kind} {season}: {e}")
        return None
    try:
        return pd.read_parquet(path, columns=columns)
    finally:
        os.remove(path)


def _upsert(path: str, new: pd.DataFrame, season: int):
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[old.season != season], new])
    new.sort_values(list(new.columns[:3])).to_csv(path, index=False)


# ---------------------------------------------------------------- EPA

PBP_COLS = ["game_id", "season", "week", "posteam", "defteam", "epa", "success", "pass", "rush", "wp"]


def team_epa_for_season(season: int) -> pd.DataFrame | None:
    p = _read_release("pbp", season, PBP_COLS)
    if p is None:
        return None
    p = p[(p["pass"] == 1) | (p["rush"] == 1)].dropna(subset=["epa", "posteam", "defteam"])
    # Drop garbage time: plays where the game is all but decided.
    p = p[p.wp.between(0.05, 0.95)]
    p["pass_epa"] = np.where(p["pass"] == 1, p.epa, np.nan)
    p["rush_epa"] = np.where(p["rush"] == 1, p.epa, np.nan)
    agg = dict(plays=("epa", "size"), epa=("epa", "mean"), success=("success", "mean"),
               pass_epa=("pass_epa", "mean"), rush_epa=("rush_epa", "mean"))
    off = p.groupby(["season", "game_id", "posteam"]).agg(**agg).add_prefix("off_")
    dfn = p.groupby(["season", "game_id", "defteam"]).agg(**agg).add_prefix("def_")
    off.index.names = dfn.index.names = ["season", "game_id", "team"]
    out = off.join(dfn, how="outer").reset_index()
    out["team"] = out.team.replace(FRANCHISE)
    return out


# ---------------------------------------------------------------- injuries

# Rough value of a full-time starter by position, relative to each other. QBs are excluded: QB
# changes are handled separately from the listed starting QB.
POS_WEIGHT = {"T": 0.6, "G": 0.5, "C": 0.5, "OL": 0.5, "OT": 0.6, "OG": 0.5,
              "WR": 0.8, "TE": 0.5, "RB": 0.4, "FB": 0.1,
              "DE": 0.8, "EDGE": 0.8, "OLB": 0.6, "DT": 0.5, "NT": 0.4, "DL": 0.6,
              "LB": 0.5, "ILB": 0.5, "MLB": 0.5, "CB": 0.8, "DB": 0.6, "S": 0.6, "SS": 0.6, "FS": 0.6,
              "K": 0.0, "P": 0.0, "LS": 0.0}
STATUS_WEIGHT = {"Out": 1.0, "Doubtful": 0.8, "Questionable": 0.25}


def _norm(name: pd.Series) -> pd.Series:
    return (name.str.lower().str.replace(r"[^a-z ]", "", regex=True)
            .str.replace(r"\s+(jr|sr|ii|iii|iv|v)$", "", regex=True).str.strip())


def injury_load_for_season(season: int) -> pd.DataFrame | None:
    """For each team-week, the sum over players listed Out/Doubtful/Questionable of
    status weight x position weight x the player's average snap share over the team's previous
    4 games. Players already missing for weeks have ~0 recent snaps, so only new absences count
    (long-term absences already show up in the team's EPA and Elo)."""
    inj = _read_release("injuries", season)
    snaps = _read_release("snap_counts", season)
    if inj is None or snaps is None:
        return None
    snaps["share"] = snaps[["offense_pct", "defense_pct"]].max(axis=1)
    snaps["key"] = _norm(snaps.player)
    snaps["team"] = snaps.team.replace(FRANCHISE)
    inj["team"] = inj.team.replace(FRANCHISE)
    inj["key"] = _norm(inj.full_name)

    rows = []
    for (team, week), rep in inj.groupby(["team", "week"]):
        prior = snaps[(snaps.team == team) & (snaps.week < week)]
        games = sorted(prior.week.unique())[-4:]
        if not games:
            continue
        recent = prior[prior.week.isin(games)].groupby("key").share.sum() / len(games)
        rep = rep[rep.report_status.isin(STATUS_WEIGHT)]
        rep = rep[rep.position != "QB"]
        val = (rep.report_status.map(STATUS_WEIGHT) * rep.position.map(POS_WEIGHT).fillna(0.3)
               * rep.key.map(recent).fillna(0)).sum()
        rows.append(dict(season=season, week=int(week), team=team, injury_load=round(float(val), 3),
                         players_out=int((rep.report_status == "Out").sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- weather

# Home stadium coordinates (lat, lon) by nflverse stadium_id, for forecasts of upcoming games.
STADIUMS = {
    "ATL97": (33.755, -84.401), "BAL00": (39.278, -76.623), "BOS00": (42.091, -71.264),
    "BUF00": (42.774, -78.787), "BUF01": (42.774, -78.787), "CAR00": (35.226, -80.853),
    "CHI98": (41.862, -87.617), "CIN00": (39.095, -84.516), "CLE00": (41.506, -81.700),
    "DAL00": (32.748, -97.093), "DEN00": (39.744, -105.020), "DET00": (42.340, -83.046),
    "GNB00": (44.501, -88.062), "HOU00": (29.685, -95.411), "IND00": (39.760, -86.164),
    "JAX00": (30.324, -81.637), "KAN00": (39.049, -94.484), "LAX01": (33.953, -118.339),
    "MIA00": (25.958, -80.239), "MIN01": (44.974, -93.258), "NAS00": (36.166, -86.771),
    "NOR00": (29.951, -90.081), "NYC01": (40.814, -74.074), "PHI00": (39.901, -75.168),
    "PHO00": (33.528, -112.263), "PIT00": (40.447, -80.016), "SEA00": (47.595, -122.332),
    "SFO01": (37.403, -121.970), "TAM00": (27.976, -82.503), "VEG00": (36.091, -115.184),
    "WAS00": (38.908, -76.864),
}


def _open_meteo(locs: list[tuple[float, float]], start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    """Hourly temperature (F) and wind (mph) for several locations in one request (Open-Meteo:
    free, no key, ~16-day horizon). Times are US/Eastern to match nflverse kickoff times."""
    url = ("https://api.open-meteo.com/v1/forecast?"
           f"latitude={','.join(str(l[0]) for l in locs)}&longitude={','.join(str(l[1]) for l in locs)}"
           "&hourly=temperature_2m,wind_speed_10m&temperature_unit=fahrenheit&wind_speed_unit=mph"
           f"&timezone=America/New_York&start_date={start:%Y-%m-%d}&end_date={end:%Y-%m-%d}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                res = json.load(r)
            return res if isinstance(res, list) else [res]
        except Exception as e:
            err = e
            time.sleep(2 ** attempt)
    print(f"  weather forecast failed ({err})")
    return []


def fill_forecasts(g: pd.DataFrame, horizon_days: int = 15) -> pd.DataFrame:
    """Fill temp/wind for unplayed outdoor games within the forecast horizon."""
    g = g.copy()
    today = pd.Timestamp.now().normalize()
    todo = g[g.result.isna() & ~g.roof.isin(["dome", "closed"]) & g.roof.notna() & g.temp.isna()
             & (g.gameday >= today) & (g.gameday <= today + pd.Timedelta(days=horizon_days))]
    todo = todo[todo.stadium_id.isin(STADIUMS)]
    if todo.empty:
        return g
    sids = sorted(todo.stadium_id.unique())
    res = _open_meteo([STADIUMS[s] for s in sids], todo.gameday.min(), todo.gameday.max())
    if len(res) != len(sids):
        return g
    hourly = {s: pd.Series(r["hourly"]["temperature_2m"], index=pd.to_datetime(r["hourly"]["time"])).to_frame("temp")
              .assign(wind=r["hourly"]["wind_speed_10m"]) for s, r in zip(sids, res)}
    for i, r in todo.iterrows():
        kick = pd.Timestamp(f"{r.gameday:%Y-%m-%d} {r.gametime if isinstance(r.gametime, str) else '13:00'}")
        h = hourly[r.stadium_id]
        row = h.iloc[h.index.get_indexer([kick], method="nearest")[0]]
        g.loc[i, ["temp", "wind"]] = [float(row.temp), float(row.wind)]
        g.loc[i, "weather_source"] = "forecast"
    return g


# ---------------------------------------------------------------- player stats (props)

PLAYER_COLS = ["player_id", "player_display_name", "position", "season", "week", "season_type", "game_id",
               "team", "opponent_team", "completions", "attempts", "passing_yards", "passing_tds",
               "passing_interceptions", "carries", "rushing_yards", "rushing_tds", "receptions", "targets",
               "receiving_yards", "receiving_tds", "target_share"]


def player_stats_for_season(season: int) -> pd.DataFrame | None:
    d = _read_release("stats_player", season, PLAYER_COLS)
    if d is None:
        return None
    d = d[d.position.isin(["QB", "RB", "WR", "TE", "FB"])].copy()
    d["team"] = d.team.replace(FRANCHISE)
    d["opponent_team"] = d.opponent_team.replace(FRANCHISE)
    d = d.rename(columns={"player_display_name": "player"})
    return d[["season", "week", "player_id"] + [c for c in d.columns if c not in ("season", "week", "player_id")]]


def player_injury_status(season: int) -> pd.DataFrame | None:
    """Latest injury-report status per player for each week (to drop players ruled Out)."""
    inj = _read_release("injuries", season)
    if inj is None:
        return None
    inj["team"] = inj.team.replace(FRANCHISE)
    return inj[["season", "week", "team", "gsis_id", "full_name", "position", "report_status"]]


# ---------------------------------------------------------------- CLI

def refresh(seasons, epa=True, injuries=True, players=True):
    os.makedirs(DATA, exist_ok=True)
    for s in seasons:
        if players and s >= 2010:
            print(f"player stats {s}...", flush=True)
            d = player_stats_for_season(s)
            if d is not None and len(d):
                _upsert(os.path.join(DATA, "player_week.csv"), d, s)
        if epa:
            print(f"EPA {s}...", flush=True)
            d = team_epa_for_season(s)
            if d is not None and len(d):
                _upsert(os.path.join(DATA, "team_epa.csv"), d, s)
        if injuries and s >= 2012:   # snap counts start in 2012
            print(f"injuries {s}...", flush=True)
            d = injury_load_for_season(s)
            if d is not None and len(d):
                _upsert(os.path.join(DATA, "injury_load.csv"), d, s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, nargs="*")
    ap.add_argument("--no-epa", action="store_true")
    ap.add_argument("--no-injuries", action="store_true")
    ap.add_argument("--no-players", action="store_true")
    a = ap.parse_args()
    seasons = a.season or list(range(1999, pd.Timestamp.now().year + 1))
    refresh(seasons, epa=not a.no_epa, injuries=not a.no_injuries, players=not a.no_players)
