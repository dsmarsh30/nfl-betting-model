"""Margin and total-points models, market blending, probabilities, and bet evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge

from .features import FEATURES, TOTAL_FEATURES

# target column, betting line column, feature list
TARGETS = {
    "margin": ("result", "spread_line", FEATURES),
    "total": ("total", "total_line", TOTAL_FEATURES),
}


def american_to_decimal(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds > 0, 1 + odds / 100, 1 + 100 / np.abs(odds))


def _fit(train: pd.DataFrame, target: str, feats: list[str]):
    m = Ridge(alpha=1.0).fit(train[feats], train[target])
    sigma = float(np.std(train[target] - m.predict(train[feats])))
    return m, sigma


def walk_forward(df: pd.DataFrame, first_test_season: int, min_train_season: int = 2002) -> pd.DataFrame:
    """For each season >= first_test_season, train on all earlier completed seasons and predict it.
    The first seasons are skipped for training while Elo ratings warm up."""
    out = []
    for season in sorted(df.loc[df.season >= first_test_season, "season"].unique()):
        train = df[(df.season >= min_train_season) & (df.season < season) & df.played]
        test = df[df.season == season].copy()
        for name, (target, _, feats) in TARGETS.items():
            m, sigma = _fit(train, target, feats)
            test[f"pred_{name}"] = m.predict(test[feats])
            test[f"sigma_{name}"] = sigma
        out.append(test)
    return add_probabilities(pd.concat(out))


def coefficients(df: pd.DataFrame, through_season: int, min_train_season: int = 2002) -> dict:
    """Fitted coefficients (on games through `through_season`), for inspection."""
    train = df[(df.season >= min_train_season) & (df.season <= through_season) & df.played]
    out = {}
    for name, (target, _, feats) in TARGETS.items():
        m, _ = _fit(train, target, feats)
        out[name] = dict(zip(feats, m.coef_))
    return out


def blend_with_market(preds: pd.DataFrame, min_history_season: int = 2005) -> pd.DataFrame:
    """Shrink each model toward its betting line by how much its disagreements have historically
    been worth. For each season, regress (actual - line) on (model - line) using only earlier
    seasons' out-of-sample predictions; the slope w (clipped to [0, 1]) is the trust in the model.
    final = line + w * (model - line)."""
    d = preds.copy()
    keep = pd.Series(False, index=d.index)
    for name, (target, line, _) in TARGETS.items():
        d[f"raw_{name}"] = d[f"pred_{name}"]
        d[f"weight_{name}"] = np.nan
        for season in sorted(d.season.unique()):
            hist = d[(d.season < season) & (d.season >= min_history_season) & d.played & d[line].notna()]
            if len(hist) < 500:
                continue
            x = hist[f"raw_{name}"] - hist[line]
            y = hist[target] - hist[line]
            w = float(np.clip((x * y).sum() / (x * x).sum(), 0, 1))
            cur = d.season == season
            keep |= cur
            d.loc[cur, f"weight_{name}"] = w
            has_line = cur & d[line].notna()
            d.loc[has_line, f"pred_{name}"] = d[line] + w * (d[f"raw_{name}"] - d[line])
            d.loc[cur, f"sigma_{name}"] = float((y - w * x).std())
            if name == "margin":
                # Map margin -> win probability with a logistic fit on history (better calibrated
                # than the normal tail for heavy favorites / long-shot moneylines).
                dec = hist[hist.result != 0]
                lr = LogisticRegression(C=1e6).fit(dec[["spread_line"]], (dec.result > 0).astype(int))
                d.loc[cur, "win_a"], d.loc[cur, "win_b"] = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    d["model_weight"] = d["weight_margin"]
    return add_probabilities(d[keep])


def _beat_line_probs(line, pred, sigma):
    """P(actual > line), P(actual == line) under a normal around `pred`, with a continuity
    correction for whole-number lines (pushes)."""
    line, pred = np.asarray(line, float), np.asarray(pred, float)
    whole = np.isclose(line, np.round(line))
    upper = np.where(whole, line + 0.5, line)
    lower = np.where(whole, line - 0.5, line)
    p_over = 1 - norm.cdf((upper - pred) / sigma)
    p_push = norm.cdf((upper - pred) / sigma) - norm.cdf((lower - pred) / sigma)
    return p_over, p_push


def _ev_kelly(p_win, p_push, american):
    dec = american_to_decimal(american)
    p_loss = 1 - p_win - p_push
    ev = p_win * (dec - 1) - p_loss
    return ev, np.clip(ev / (dec - 1), 0, None)


def add_probabilities(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    m, sm = d.pred_margin, d.sigma_margin
    if "win_b" in d:
        d["p_home_win"] = 1 / (1 + np.exp(-(d.win_a + d.win_b * m)))
    else:
        d["p_home_win"] = 1 - norm.cdf(-m / sm)
    d["p_home_cover"], d["p_push"] = _beat_line_probs(d.spread_line, m, sm)
    d["p_away_cover"] = 1 - d.p_home_cover - d.p_push
    d["p_over"], d["p_total_push"] = _beat_line_probs(d.total_line, d.pred_total, d.sigma_total)
    d["p_under"] = 1 - d.p_over - d.p_total_push

    # Expected value per 1 unit staked, and full-Kelly fraction, at the posted prices.
    for side in ("home", "away"):
        d[f"ev_{side}_spread"], d[f"kelly_{side}_spread"] = _ev_kelly(
            d[f"p_{side}_cover"], d.p_push, d[f"{side}_spread_odds"].fillna(-110))
        pw = d.p_home_win if side == "home" else 1 - d.p_home_win
        d[f"ev_{side}_ml"], d[f"kelly_{side}_ml"] = _ev_kelly(pw, 0.0, d[f"{side}_moneyline"])
    for side in ("over", "under"):
        d[f"ev_{side}_total"], d[f"kelly_{side}_total"] = _ev_kelly(
            d[f"p_{side}"], d.p_total_push, d[f"{side}_odds"].fillna(-110))
    return d


MARKETS = {  # market -> (side A, side B, price column template)
    "spread": ("home", "away", "{}_spread_odds"),
    "ml": ("home", "away", "{}_moneyline"),
    "total": ("over", "under", "{}_odds"),
}


def pick_bets(d: pd.DataFrame, market: str, min_ev: float, max_ev: float = 1.0) -> pd.DataFrame:
    """One bet per game on the side with higher EV, if that EV is in [min_ev, max_ev).
    Returns rows with side, ev, kelly, odds and (for played games) profit per unit."""
    a, b_, price = MARKETS[market]
    ev_a, ev_b = d[f"ev_{a}_{market}"], d[f"ev_{b_}_{market}"]
    side = np.where(ev_a >= ev_b, a, b_)
    ev = np.maximum(ev_a, ev_b)
    line_col = "total_line" if market == "total" else "spread_line"
    keep = (ev >= min_ev) & (ev < max_ev) & d[price.format(a)].notna() & d[line_col].notna()
    b = d.loc[keep].copy()
    b["side"], b["ev"] = side[keep], ev[keep]
    b["kelly"] = np.where(b.side == a, b[f"kelly_{a}_{market}"], b[f"kelly_{b_}_{market}"])
    b["odds"] = np.where(b.side == a, b[price.format(a)], b[price.format(b_)])
    if market == "spread" and len(b):
        b["odds"] = b["odds"].fillna(-110)
    b["team"] = np.where(b.side == "home", b.home_team, np.where(b.side == "away", b.away_team, b.side.str.title()))
    dec = american_to_decimal(b.odds)

    if market == "spread":
        diff = np.where(b.side == "home", b.result - b.spread_line, b.spread_line - b.result)
    elif market == "total":
        diff = np.where(b.side == "over", b.total - b.total_line, b.total_line - b.total)
    else:
        diff = np.where(b.side == "home", b.result, -b.result)
    b["profit"] = np.where(diff > 0, dec - 1, np.where(diff < 0, -1.0, 0.0))
    b.loc[~b.played, "profit"] = np.nan
    return b
