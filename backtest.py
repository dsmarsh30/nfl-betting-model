"""Out-of-sample backtest against historical closing lines.

Elo hyperparameters are tuned only on 2002-2011; betting results are reported on 2012+ seasons,
which the tuning never saw. Each test season's models are trained only on earlier seasons, and
the market-blend weights use only earlier seasons' out-of-sample predictions."""
import itertools
import sys

import numpy as np

from nflmodel import model as M
from nflmodel.features import FEATURES, TOTAL_FEATURES, EloParams, build_features, load_games

TUNE = (2002, 2011)
TEST_START = 2012

# The original feature set (no EPA, injuries or weather), for comparison.
BASE_FEATURES = ["elo_spread", "form_diff", "rest_diff", "home_qb_change", "away_qb_change", "div_game", "playoff"]
BASE_TOTAL_FEATURES = ["pts_total", "playoff"]


def tune_elo(g):
    best = None
    for k, hfa, qb in itertools.product([16, 20, 24], [40, 55, 65], [0, 40, 80]):
        df = build_features(g, EloParams(k=k, hfa=hfa, qb_penalty=qb))
        t = df[df.season.between(*TUNE) & df.played]
        mae = np.mean(np.abs(t.result - t.elo_spread))
        if best is None or mae < best[0]:
            best = (mae, EloParams(k=k, hfa=hfa, qb_penalty=qb))
    return best[1]


def run(df, margin_feats, total_feats):
    M.TARGETS["margin"] = ("result", "spread_line", margin_feats)
    M.TARGETS["total"] = ("total", "total_line", total_feats)
    raw = M.walk_forward(df, 2003)
    blended = M.blend_with_market(raw)
    return raw[raw.season >= TEST_START], blended[blended.season >= TEST_START]


def summarize(b):
    played = b[b.profit.notna()]
    n = len(played)
    if n == 0:
        return dict(bets=0)
    wins, losses = (played.profit > 0).sum(), (played.profit < 0).sum()
    roi = played.profit.mean()
    se = played.profit.std() / np.sqrt(n)
    return dict(bets=n, win_pct=round(100 * wins / max(wins + losses, 1), 1),
                units=round(played.profit.sum(), 1), roi_pct=round(100 * roi, 2), se_pct=round(100 * se, 1))


def main(out=sys.stdout):
    p = lambda *a: print(*a, file=out)
    g = load_games()
    params = tune_elo(g)
    df = build_features(g, params)

    base_raw, base = run(df, BASE_FEATURES, BASE_TOTAL_FEATURES)
    raw, preds = run(df, FEATURES, TOTAL_FEATURES)
    t = preds[preds.played]
    tr = raw[raw.played]
    tb, tbr = base[base.played], base_raw[base_raw.played]

    p(f"# NFL model backtest ({TEST_START}-{int(t.season.max())}, out of sample)\n")
    p(f"Tuned Elo: K={params.k}, home field={params.hfa} Elo pts, new-QB penalty={params.qb_penalty}\n")

    p("## Accuracy: original features vs + EPA, injuries, weather\n")
    mae = lambda d, pred, act, line: np.mean(np.abs(d[act] - d[pred]))[()] if d[line].notna().all() else \
        np.mean(np.abs(d[d[line].notna()][act] - d[d[line].notna()][pred]))
    p("| | Original raw | New raw | Original blended | New blended | Closing line |\n|---|---|---|---|---|---|")
    p(f"| Margin MAE (pts) | {mae(tbr,'pred_margin','result','spread_line'):.2f} | {mae(tr,'pred_margin','result','spread_line'):.2f} | "
      f"{mae(tb,'pred_margin','result','spread_line'):.2f} | {mae(t,'pred_margin','result','spread_line'):.2f} | "
      f"{mae(t,'spread_line','result','spread_line'):.2f} |")
    p(f"| Total MAE (pts) | {mae(tbr,'pred_total','total','total_line'):.2f} | {mae(tr,'pred_total','total','total_line'):.2f} | "
      f"{mae(tb,'pred_total','total','total_line'):.2f} | {mae(t,'pred_total','total','total_line'):.2f} | "
      f"{mae(t,'total_line','total','total_line'):.2f} |")
    brier = lambda d: np.mean((d.p_home_win - (d.result > 0)) ** 2)
    p(f"| Win-prob Brier | {brier(tbr):.4f} | {brier(tr):.4f} | {brier(tb):.4f} | {brier(t):.4f} | — |\n")

    p("Trust in model vs market (0 = ignore model, 1 = ignore market), average over test seasons:\n")
    p("| | Original | New |\n|---|---|---|")
    for name in ("margin", "total"):
        p(f"| {name} | {base[f'weight_{name}'].mean():.2f} | {preds[f'weight_{name}'].mean():.2f} |")
    p("")

    coefs = M.coefficients(df, int(df[df.played].season.max()))
    p("## What the models learned (coefficients, all seasons)\n")
    p("| Margin feature | Points per unit | | Total feature | Points per unit |\n|---|---|---|---|---|")
    mc, tc = list(coefs["margin"].items()), list(coefs["total"].items())
    for i in range(max(len(mc), len(tc))):
        a = f"{mc[i][0]} | {mc[i][1]:+.2f}" if i < len(mc) else " | "
        b = f"{tc[i][0]} | {tc[i][1]:+.2f}" if i < len(tc) else " | "
        p(f"| {a} | | {b} |")
    p("")

    names = {"spread": "Spread", "ml": "Moneyline", "total": "Totals (over/under)"}
    for market in ("spread", "ml", "total"):
        p(f"## {names[market]}: bets by minimum edge\n")
        p("| Min EV | Orig. blended bets | ROI % | New blended bets | Win % | Units | ROI % ± 1 SE |\n|---|---|---|---|---|---|---|")
        for thr in (0.0, 0.01, 0.02, 0.04, 0.06):
            o, s = summarize(M.pick_bets(tb, market, thr)), summarize(M.pick_bets(t, market, thr))
            p(f"| {thr:.0%} | {o['bets']} | {o.get('roi_pct','-')} | {s['bets']} | {s.get('win_pct','-')} | "
              f"{s.get('units','-')} | {s.get('roi_pct','-')} ± {s.get('se_pct','-')} |")
        p("")
    p("New raw model (no market blend), all bets with EV ≥ 2%: " + ", ".join(
        f"{names[m]} {summarize(M.pick_bets(tr, m, 0.02)).get('roi_pct')}% ROI" for m in ("spread", "ml", "total")) + "\n")

    p("## Totals at ≥2% EV, windy (15+ mph) vs other outdoor games\n")
    b = M.pick_bets(t, "total", 0.02)
    for label, grp in (("Wind 15+ mph", b[(b.outdoors == 1) & (b.wind_mph >= 15)]),
                       ("Other outdoor", b[(b.outdoors == 1) & (b.wind_mph < 15)]),
                       ("Indoor", b[b.outdoors == 0])):
        s = summarize(grp)
        p(f"- {label}: {s['bets']} bets, {s.get('win_pct','-')}% wins, ROI {s.get('roi_pct','-')}% ± {s.get('se_pct','-')}")
    p("\n## By season (new blended model, ≥2% EV)\n")
    p("| Season | Spread units | ML units | Totals units |\n|---|---|---|---|")
    bets = {m: M.pick_bets(t, m, 0.02) for m in ("spread", "ml", "total")}
    for s in sorted(t.season.unique()):
        p(f"| {s} | " + " | ".join(f"{bets[m][bets[m].season == s].profit.sum():+.1f}" for m in bets) + " |")
    p("\nBreak-even at -110 is 52.4% wins. ROI ± 1 SE: a result within about 2 SE of zero is "
      "indistinguishable from luck.")
    return preds, params


if __name__ == "__main__":
    main()
