"""Player prop projections: yards, attempts, receptions, touchdowns.

Each stat is projected from the player's own recent production (exponentially weighted, so recent
games count more), adjusted for:
  - game script: the team's implied points from the betting spread and total,
  - the opponent: how much of this stat the defense has allowed to the position, vs league average,
  - weather: wind and cold for outdoor games,
  - home/away.
The adjustments enter as interactions with the player's baseline, so a 10% softer defense moves a
100-yard receiver more than a 20-yard one. Coefficients are fit by ridge regression, walk-forward by
season. Over/under probabilities come from the model's historical errors (scaled by the size of
the projection); touchdowns use a Poisson distribution."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .features import DATA

ALPHA = 0.25  # weight on the most recent game in player averages

# prop -> (stat column, positions, usage column, minimum baseline usage to be prop-relevant)
PROPS = {
    "pass_yds":    ("passing_yards", ["QB"], "attempts", 15),
    "pass_att":    ("attempts", ["QB"], "attempts", 15),
    "completions": ("completions", ["QB"], "attempts", 15),
    "pass_tds":    ("passing_tds", ["QB"], "attempts", 15),
    "rush_yds":    ("rushing_yards", ["QB", "RB", "WR"], "carries", 4),
    "rush_att":    ("carries", ["QB", "RB", "WR"], "carries", 4),
    "receptions":  ("receptions", ["RB", "WR", "TE"], "targets", 2.5),
    "rec_yds":     ("receiving_yards", ["RB", "WR", "TE"], "targets", 2.5),
    "anytime_td":  ("scrimmage_tds", ["QB", "RB", "WR", "TE"], "touches", 3),
}
COUNT_PROPS = {"pass_tds", "anytime_td"}   # Poisson
PROP_NAMES = {"pass_yds": "Pass yds", "pass_att": "Pass att", "completions": "Completions",
              "pass_tds": "Pass TDs", "rush_yds": "Rush yds", "rush_att": "Rush att",
              "receptions": "Receptions", "rec_yds": "Rec yds", "anytime_td": "Anytime TD"}
STAT_COLS = sorted({v[0] for v in PROPS.values()} | {"targets", "touches"})


def load_player_weeks() -> pd.DataFrame:
    path = os.path.join(DATA, "player_week.csv")
    if not os.path.exists(path):
        raise SystemExit("data/player_week.csv missing: run `python -m nflmodel.data` first")
    p = pd.read_csv(path)
    p["position"] = p.position.replace({"FB": "RB"})
    p["scrimmage_tds"] = p.rushing_tds + p.receiving_tds
    p["touches"] = p.carries + p.receptions
    return p


def add_upcoming_rows(p: pd.DataFrame, games: pd.DataFrame, season: int, week: int,
                      injuries: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add stat-less rows for players expected to play in an unplayed week: anyone who appeared for
    the team in its last 3 games, minus players listed Out/Doubtful. For QBs, only the listed
    starter in games.csv."""
    wk = games[(games.season == season) & (games.week == week)]
    recent = p[(p.season == season) & (p.week < week)]
    rows = []
    out_ids = set()
    if injuries is not None and len(injuries):
        cur = injuries[(injuries.season == season) & (injuries.week == week)]
        out_ids = set(cur[cur.report_status.isin(["Out", "Doubtful"])].gsis_id)
    for g in wk.itertuples():
        for team, opp, qb in ((g.home_team, g.away_team, g.home_qb_id), (g.away_team, g.home_team, g.away_qb_id)):
            tr = recent[recent.team == team]
            last3 = sorted(tr.week.unique())[-3:]
            cands = tr[tr.week.isin(last3)].drop_duplicates("player_id", keep="last")
            for c in cands.itertuples():
                if c.player_id in out_ids:
                    continue
                if c.position == "QB" and isinstance(qb, str) and c.player_id != qb:
                    continue
                rows.append(dict(season=season, week=week, player_id=c.player_id, player=c.player,
                                 position=c.position, season_type="REG", game_id=g.game_id,
                                 team=team, opponent_team=opp))
            # A listed starting QB who hasn't played for this team recently (e.g. returning from injury)
            if isinstance(qb, str) and qb not in set(cands.player_id) and qb not in out_ids:
                hist = p[p.player_id == qb]
                if len(hist):
                    h = hist.iloc[-1]
                    rows.append(dict(season=season, week=week, player_id=qb, player=h.player, position="QB",
                                     season_type="REG", game_id=g.game_id, team=team, opponent_team=opp))
    return pd.concat([p, pd.DataFrame(rows)], ignore_index=True)


def build_prop_features(p: pd.DataFrame, gf: pd.DataFrame) -> pd.DataFrame:
    """p: player-game rows (stats NaN for unplayed games). gf: output of build_features (game rows)."""
    g = gf[["game_id", "gameday", "home_team", "away_team", "spread_line", "total_line",
            "high_wind", "cold", "outdoors"]]
    p = p.merge(g, on="game_id", how="inner")
    p["home"] = (p.team == p.home_team).astype(int)
    # Implied team points from the market: (total + team's expected margin) / 2
    margin = np.where(p.home == 1, p.spread_line, -p.spread_line)
    p["implied_pts"] = ((p.total_line + margin) / 2).fillna(22.0)
    p = p.sort_values(["gameday", "game_id", "player_id"]).reset_index(drop=True)

    # Player baselines from prior games only (vectorized; NaN stats = upcoming games, skipped).
    grp = p.groupby("player_id", sort=False)
    for c in STAT_COLS + ["implied_pts"]:
        e = grp[c].ewm(alpha=ALPHA, ignore_na=True).mean().reset_index(level=0, drop=True).sort_index()
        p[f"ewm_{c}"] = e.groupby(p.player_id).shift(1)
    p = p.rename(columns={"ewm_implied_pts": "ewm_implied"})
    keys = [p.player_id, p.season]
    cnt = p[STAT_COLS[0]].notna().astype(int)
    prior_n = cnt.groupby(keys).cumsum() - cnt
    for c in STAT_COLS:
        filled = p[c].fillna(0)
        p[f"szn_{c}"] = (filled.groupby(keys).cumsum() - filled) / prior_n.replace(0, np.nan)
    p["n_prior"] = cnt.groupby(p.player_id).cumsum() - cnt

    # Defense: amount of each stat allowed to each position per game, EWMA, relative to league.
    played = p[p[STAT_COLS[0]].notna()]
    allowed = played.groupby(["game_id", "gameday", "opponent_team", "position"])[STAT_COLS].sum().reset_index()
    upcoming = p[p[STAT_COLS[0]].isna()][["game_id", "gameday", "opponent_team", "position"]].drop_duplicates()
    allowed = pd.concat([allowed, upcoming], ignore_index=True).sort_values("gameday").reset_index(drop=True)
    dg = allowed.groupby(["opponent_team", "position"], sort=False)
    allowed = allowed.reset_index(drop=True)
    for c in STAT_COLS:
        e = dg[c].ewm(alpha=0.15, ignore_na=True).mean().reset_index(level=[0, 1], drop=True).sort_index()
        allowed[f"def_{c}"] = e.groupby([allowed.opponent_team, allowed.position]).shift(1)
        league = allowed.groupby("position")[f"def_{c}"].transform(lambda s: s.rolling(200, min_periods=20).mean())
        allowed[f"opp_{c}"] = (allowed[f"def_{c}"] / league).clip(0.5, 1.6).fillna(1.0)
    p = p.merge(allowed[["game_id", "opponent_team", "position"] + [f"opp_{c}" for c in STAT_COLS]],
                on=["game_id", "opponent_team", "position"], how="left")
    return p


def _design(p: pd.DataFrame, prop: str) -> pd.DataFrame:
    stat = PROPS[prop][0]
    base = p[f"ewm_{stat}"]
    szn = p[f"szn_{stat}"].fillna(base)
    script = (p.implied_pts / p.ewm_implied.fillna(p.implied_pts) - 1).clip(-0.5, 0.5)
    opp = p[f"opp_{stat}"].fillna(1.0) - 1
    return pd.DataFrame({
        "base": base, "szn": szn,
        "base_x_script": base * script,
        "base_x_opp": base * opp,
        "base_x_wind": base * p.high_wind,
        "base_x_cold": base * p.cold,
        "base_x_home": base * (p.home - 0.5),
        "implied_pts": p.implied_pts,
        "rookieish": base * (p.n_prior < 6),
    }, index=p.index)


def _eligible(p: pd.DataFrame, prop: str) -> pd.Series:
    stat, positions, usage, min_use = PROPS[prop]
    return p.position.isin(positions) & (p[f"ewm_{usage}"] >= min_use) & (p.n_prior >= 2) & p[f"ewm_{stat}"].notna()


def _fit_predict(p, prop, train, test, key):
    stat = PROPS[prop][0]
    X = _design(p, prop)
    m = Ridge(alpha=1.0).fit(X[train], p.loc[train, stat])
    fit = np.clip(m.predict(X[train]), 0.05, None)
    _RESID[key] = np.sort((p.loc[train, stat].values - fit) / np.sqrt(fit))  # errors scale with sqrt(mean)
    d = p.loc[test, ["season", "week", "game_id", "player_id", "player", "position", "team",
                     "opponent_team", "gameday", stat, f"ewm_{stat}"]].copy()
    d = d.rename(columns={stat: "actual", f"ewm_{stat}": "baseline"})
    d["prop"], d["pred"], d["resid_key"] = prop, np.clip(m.predict(X[test]), 0.05, None), key
    return d


def walk_forward_props(p: pd.DataFrame, first_test_season: int, min_train_season: int = 2011) -> pd.DataFrame:
    """Projections for every eligible player-game in seasons >= first_test_season, each season
    predicted by a model trained only on earlier seasons."""
    out = []
    for prop in PROPS:
        stat = PROPS[prop][0]
        elig = _eligible(p, prop)
        for season in sorted(p.loc[p.season >= first_test_season, "season"].unique()):
            tr = elig & (p.season >= min_train_season) & (p.season < season) & p[stat].notna()
            te = elig & (p.season == season) & p[stat].notna()
            if tr.sum() >= 500 and te.sum():
                out.append(_fit_predict(p, prop, tr, te, f"{prop}:{season}"))
    return pd.concat(out, ignore_index=True)


_RESID: dict[str, np.ndarray] = {}


def prob_over(row_pred: np.ndarray, line: np.ndarray, prop: str, resid_key: np.ndarray):
    """P(over), P(push) for each projection."""
    row_pred, line = np.asarray(row_pred, float), np.asarray(line, float)
    if prop in COUNT_PROPS:
        from scipy.stats import poisson
        k = np.floor(line)
        p_over = 1 - poisson.cdf(k, row_pred)
        p_push = np.where(np.isclose(line, k), poisson.pmf(k, row_pred), 0.0)
        return p_over, p_push
    p_over, p_push = np.empty(len(line)), np.zeros(len(line))
    for i, (mu, L, key) in enumerate(zip(row_pred, line, resid_key)):
        z = _RESID[key]
        s = np.sqrt(mu)
        whole = np.isclose(L, round(L))
        hi = (L + 0.5 - mu) / s if whole else (L - mu) / s
        lo = (L - 0.5 - mu) / s if whole else hi
        n = len(z)
        p_over[i] = 1 - np.searchsorted(z, hi, side="right") / n
        p_push[i] = (np.searchsorted(z, hi, side="right") - np.searchsorted(z, lo, side="right")) / n
    return p_over, p_push


def project(season: int, week: int, gf: pd.DataFrame, games: pd.DataFrame,
            injuries: pd.DataFrame | None = None, min_train_season: int = 2011) -> pd.DataFrame:
    """Projections for one week, from models trained on every earlier game."""
    p = load_player_weeks()
    p = p[~((p.season == season) & (p.week >= week))]
    p = add_upcoming_rows(p, games, season, week, injuries)
    p = build_prop_features(p, gf)
    before = (p.season < season) | ((p.season == season) & (p.week < week))
    target = (p.season == season) & (p.week == week)
    out = []
    for prop in PROPS:
        elig = _eligible(p, prop)
        tr = elig & before & (p.season >= min_train_season) & p[PROPS[prop][0]].notna()
        te = elig & target
        if te.sum():
            out.append(_fit_predict(p, prop, tr, te, f"{prop}:live"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def proxy_line(baseline):
    """Stand-in for a sportsbook line when testing calibration (no free history of prop lines):
    the player's recent average, rounded to a half point."""
    return np.floor(np.asarray(baseline, float)) + 0.5


def raw_prob_over(r: pd.DataFrame, line) -> np.ndarray:
    out = np.empty(len(r))
    for prop in r.prop.unique():
        m = (r.prop == prop).values
        out[m] = prob_over(r.pred.values[m], np.asarray(line)[m], prop, r.resid_key.values[m])[0]
    return out


def fit_shrink(hist: pd.DataFrame) -> dict:
    """How far to pull probabilities toward 50%, per prop: p' = 0.5 + k (p - 0.5), with k the
    least-squares slope of (went over - 0.5) on (p - 0.5) over past out-of-sample projections.
    k = 1 means already calibrated; the raw model is overconfident at the extremes (k < 1)."""
    line = proxy_line(hist.baseline)
    po = raw_prob_over(hist, line) - 0.5
    y = (hist.actual.values > line).astype(float) - 0.5
    ks = {}
    for prop in hist.prop.unique():
        m = (hist.prop == prop).values
        ks[prop] = float(np.clip((po[m] * y[m]).sum() / (po[m] ** 2).sum(), 0, 1))
    return ks


def over_under(r: pd.DataFrame, line, shrink: dict):
    """Calibrated P(over), P(under), P(push) for rows of projections at the given lines."""
    line = np.asarray(line, float)
    po, pp = np.empty(len(r)), np.empty(len(r))
    for prop in r.prop.unique():
        m = (r.prop == prop).values
        a, b = prob_over(r.pred.values[m], line[m], prop, r.resid_key.values[m])
        k = shrink.get(prop, 1.0)
        mid = 0.5 * (1 - b)            # over/under split evenly after removing pushes
        po[m] = mid + k * (a - mid)
        pp[m] = b
    return po, 1 - po - pp, pp


def median_projection(r: pd.DataFrame) -> np.ndarray:
    """Median outcome: closer to where books set lines for skewed stats like yards."""
    out = r.pred.values.copy()
    for key in r.resid_key.unique():
        m = (r.resid_key == key).values
        prop = key.split(":")[0]
        if prop not in COUNT_PROPS:
            out[m] = r.pred.values[m] + np.median(_RESID[key]) * np.sqrt(r.pred.values[m])
    return out
