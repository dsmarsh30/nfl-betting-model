# NFL betting model

An NFL model for **spreads, moneylines, totals and player props**. It combines Elo ratings, opponent-adjusted
EPA from play-by-play, injury reports weighted by snap counts, and game-day weather. It blends
its estimates with the betting line, flags bets with positive expected value, and sizes them with
fractional Kelly. It's tested out of sample against 15 seasons of closing lines.

## Quick start

```bash
pip install -r requirements.txt
python -m nflmodel.data              # one-time: build EPA + injury caches (~2 min, streams ~1.5 GB)
python predict.py --refresh          # update this season's data, fetch weather, show this week's picks
python backtest.py > BACKTEST.md     # re-tune and re-run the historical test
python backtest_props.py > PROPS_BACKTEST.md
```

For player props:

```bash
python props.py                      # projections for every relevant player this week
python props.py --template           # writes props_lines.csv; fill in your book's lines
python props.py --lines props_lines.csv --bankroll 1000   # flags +EV props with stakes
python props.py --player "Josh Allen"
```

Injury reports come out Wednesday to Friday, so run `predict.py --refresh` again late in the week.
Weather forecasts reach about 15 days out.

`predict.py` options: `--min-ev 0.02`, `--bankroll 1000`, `--kelly 0.25` (quarter Kelly),
`--max-stake 0.03`, `--season/--week`, `--no-weather`, and `--odds my_odds.csv` to use your own
sportsbook's prices. The odds CSV has columns `away_team,home_team` (or `game_id`), plus any of
`spread_line,home_spread_odds,away_spread_odds,home_moneyline,away_moneyline,total_line,over_odds,under_odds`.
`spread_line` follows the nflverse sign convention: it is the home team's expected margin, so
**+3 means the home team is favored by 3**.

## Weekly top 10 and record

```bash
python picks.py --refresh            # grade last week, then make/show this week's top 10
python picks.py --record             # record by category
python picks.py --prop-lines props_lines.csv   # let player props compete for the top 10
python picks.py --replace            # re-pick games that haven't kicked off (after injury news)
```

**Only Friday picks count** (after Sunday teams post injury statuses). On any other day,
`picks.py` shows a preview that isn't recorded (`--official` overrides). Once the Friday picks
exist, later runs that week show them. Games that kicked off before the picks are made (Thursday
night) are never picked.

The top 10 are the highest-EV bets across spreads, moneylines, totals and (with your lines)
player props. A spread and a moneyline on the same team count as one bet. "Edges" over 15% are
skipped, because they almost always mean the model is missing news. Picks are saved to
`picks/ledger.csv` with the line and price at the moment they were made. Running again in the
same week shows the same picks, so the record can't be cherry-picked. Each run grades finished
games and prints wins, losses, pushes and units for each category. A prop on a player who doesn't
play is graded as a push (void).

## How it works

1. **Data** (`nflmodel/data.py`), all free:
   - nflverse `games.csv`: scores, closing lines, rest days, starting QBs, and recorded temperature and wind.
   - nflverse play-by-play (1999+): reduced to EPA per play for each team's offense and defense in
     each game, overall and passing, with garbage time (win probability under 5% or over 95%) excluded.
   - nflverse injury reports (2009+) and snap counts (2012+): each team-week's **injury load** is
     the sum over players listed Out, Doubtful or Questionable of status weight × position weight ×
     the player's snap share over the previous 4 games. A player who has been out for weeks has
     no recent snaps, so only *new* absences count. Long-term absences already show up in the
     team's EPA. QBs are left out because QB changes are handled separately.
   - Open-Meteo forecasts (no key needed) for upcoming outdoor games. Past games use the weather
     recorded in `games.csv`.
2. **Ratings** (`nflmodel/features.py`): margin-of-victory Elo with home field and a penalty for a
   new QB, plus running averages of opponent-adjusted offensive and defensive EPA/play, points
   for and against, and pace. Every rating moves partway back to average each offseason.
3. **Margin model**: a ridge regression on Elo spread, EPA edge, passing EPA edge, injury load
   difference, recent form, rest, QB changes, division game, playoff, wind × spread, and a dome
   team playing outdoors in the cold.
4. **Totals model**: a regression on expected points, combined EPA, pace, wind over 10 mph, cold
   below 45°F, outdoors, injury loads, QB changes and playoff.
5. **Market blend**: each season the model checks how much its past disagreements with the line
   were worth, using earlier seasons only. It then trusts its own estimate by that amount:
   `final = line + w × (model − line)`.
6. **Probabilities & EV**: a normal distribution around the blended number gives cover and
   over/under probabilities, with pushes handled. A logistic fit gives win probability. EV and
   Kelly stakes use the posted prices.

## Player props (`nflmodel/props.py`, `props.py`)

Props covered: passing yards, attempts, completions, passing TDs, rushing yards, rushing
attempts, receptions, receiving yards, and anytime TD.

- **Data:** nflverse weekly player stats (2010+), plus this week's injury report. Players listed
  Out or Doubtful are dropped, and only the listed starting QB gets QB props.
- **Projection:** each prop starts from the player's recent production, with recent games
  weighted more heavily. It's then adjusted for game script (the team's implied points from the
  spread and total), how much of that stat the opponent allows to the position, wind, cold, and
  home/away. The adjustments scale with the player's baseline, so a soft defense moves a WR1 more
  than a WR4. Coefficients are fit by ridge regression, walk-forward by season.
- **Probabilities:** over/under chances come from the model's historical errors, which keeps the
  skew in yardage stats. They're then pulled slightly toward 50% to fix overconfidence. TD props
  use a Poisson distribution. The table shows medians, because books set yardage lines near the
  median, which sits below the average.
- **Lines:** there's no free source of prop odds, so you enter your book's lines in a CSV
  (`--template` pre-fills every player and prop). The output gives the model's probability, fair
  odds, EV and a stake for each one.

**Results (see PROPS_BACKTEST.md):** projections beat a player's recent average by 1–3% on every
prop, and probabilities are close to calibrated (2015–2026, out of sample). Betting profit
**can't be tested**, because there's no free history of prop lines. Prop markets are generally
considered softer than spreads, but limits are low. Treat a big edge as a reason to check the
news, not as free money.

## Honest results (see BACKTEST.md)

What the new data added:
- **Totals improved clearly.** Raw total-points error dropped from 10.84 to 10.69 points. The
  amount the blend trusts the totals model compared with the line rose from 0.14 to 0.34. Wind is
  the biggest weather effect: about −3.8 points per 10 mph above 10 mph.
- **Spreads barely moved.** Most of what EPA captures, Elo and the market already know. Margin
  error stayed at 10.24 points (closing line: 9.94). The learned effects are sensible: a new
  starter-level absence moves the line about 1 point, and dome teams playing in the cold lose
  about 0.8 points per 10°F below 45°F. Wind does not shrink margins.
- **Betting edge: none you can tell apart from luck.** Blended results at ≥2% EV, 2012–2026:
  spreads +0.5% ROI (±3.4), moneylines −0.6% (±3.9), totals −2.7% (±2.6). Some thresholds look
  better, but the noise is too large to call any of them an edge.

The model is good at estimating games, about as well as a decent public model. It doesn't beat
closing lines, which are the sharpest prices available. The realistic use is to bet early lines
or shop for the best price with `--odds`, before the market absorbs injury and weather news.
