# NFL model backtest (2012-2026, out of sample)

Tuned Elo: K=16, home field=65 Elo pts, new-QB penalty=40

## Accuracy: original features vs + EPA, injuries, weather

| | Original raw | New raw | Original blended | New blended | Closing line |
|---|---|---|---|---|---|
| Margin MAE (pts) | 10.23 | 10.24 | 9.95 | 9.95 | 9.94 |
| Total MAE (pts) | 10.84 | 10.69 | 10.52 | 10.52 | 10.51 |
| Win-prob Brier | 0.2187 | 0.2189 | 0.2112 | 0.2112 | — |

Trust in model vs market (0 = ignore model, 1 = ignore market), average over test seasons:

| | Original | New |
|---|---|---|
| margin | 0.12 | 0.14 |
| total | 0.14 | 0.34 |

## What the models learned (coefficients, all seasons)

| Margin feature | Points per unit | | Total feature | Points per unit |
|---|---|---|---|---|
| elo_spread | +0.91 | | pts_total | +0.56 |
| form_diff | +0.20 | | epa_total | +12.69 |
| epa_diff | +7.84 | | pace | +0.04 |
| pass_epa_diff | -4.51 | | high_wind | -3.84 |
| injury_diff | -1.10 | | cold | -0.42 |
| rest_diff | +0.20 | | outdoors | -1.89 |
| home_qb_change | -1.10 | | home_injury | +0.78 |
| away_qb_change | +0.67 | | away_injury | +0.15 |
| div_game | -0.82 | | home_qb_change | -2.35 |
| playoff | +0.73 | | away_qb_change | -1.34 |
| wind_x_spread | +0.01 | | playoff | +1.30 |
| dome_team_cold | +0.81 | |  |  |

## Spread: bets by minimum edge

| Min EV | Orig. blended bets | ROI % | New blended bets | Win % | Units | ROI % ± 1 SE |
|---|---|---|---|---|---|---|
| 0% | 1690 | 1.34 | 1836 | 49.7 | 1.4 | 0.07 ± 2.3 |
| 1% | 1168 | -0.26 | 1287 | 50.4 | 27.6 | 2.15 ± 2.8 |
| 2% | 779 | 2.36 | 900 | 49.3 | 4.7 | 0.53 ± 3.4 |
| 4% | 356 | 1.82 | 402 | 49.5 | 9.0 | 2.23 ± 5.1 |
| 6% | 141 | 8.78 | 183 | 50.8 | 11.2 | 6.12 ± 7.7 |

## Moneyline: bets by minimum edge

| Min EV | Orig. blended bets | ROI % | New blended bets | Win % | Units | ROI % ± 1 SE |
|---|---|---|---|---|---|---|
| 0% | 2001 | -0.58 | 2002 | 46.5 | -16.7 | -0.84 ± 2.7 |
| 1% | 1512 | 0.49 | 1513 | 44.1 | 4.8 | 0.31 ± 3.3 |
| 2% | 1134 | 0.33 | 1176 | 41.6 | -7.0 | -0.59 ± 3.9 |
| 4% | 634 | 4.58 | 683 | 39.3 | 26.5 | 3.88 ± 5.5 |
| 6% | 340 | 3.16 | 370 | 33.2 | -14.1 | -3.82 ± 7.8 |

## Totals (over/under): bets by minimum edge

| Min EV | Orig. blended bets | ROI % | New blended bets | Win % | Units | ROI % ± 1 SE |
|---|---|---|---|---|---|---|
| 0% | 1451 | -4.7 | 2233 | 50.7 | -8.0 | -0.36 ± 2.1 |
| 1% | 958 | -5.96 | 1786 | 49.2 | -56.3 | -3.15 ± 2.3 |
| 2% | 631 | -4.4 | 1426 | 49.4 | -38.0 | -2.67 ± 2.6 |
| 4% | 237 | 4.0 | 863 | 50.7 | 1.3 | 0.15 ± 3.4 |
| 6% | 82 | 12.34 | 488 | 51.3 | 8.4 | 1.72 ± 4.5 |

New raw model (no market blend), all bets with EV ≥ 2%: Spread -2.13% ROI, Moneyline -2.46% ROI, Totals (over/under) -0.29% ROI

## Totals at ≥2% EV, windy (15+ mph) vs other outdoor games

- Wind 15+ mph: 152 bets, 47.0% wins, ROI -7.4% ± 7.9
- Other outdoor: 917 bets, 49.7% wins, ROI -1.91% ± 3.3
- Indoor: 357 bets, 49.6% wins, ROI -2.6% ± 5.2

## By season (new blended model, ≥2% EV)

| Season | Spread units | ML units | Totals units |
|---|---|---|---|
| 2012 | +2.4 | -11.5 | +7.5 |
| 2013 | +6.1 | -13.4 | +11.2 |
| 2014 | +5.0 | -8.4 | -5.6 |
| 2015 | +8.7 | +23.4 | +1.7 |
| 2016 | +7.5 | +4.8 | -3.9 |
| 2017 | -2.4 | -7.5 | -15.9 |
| 2018 | +10.3 | +2.2 | -13.1 |
| 2019 | -7.1 | -5.0 | -3.4 |
| 2020 | -6.1 | -8.6 | +2.3 |
| 2021 | -5.3 | +0.4 | -15.1 |
| 2022 | -10.1 | -2.2 | +3.9 |
| 2023 | -3.9 | +11.8 | -7.4 |
| 2024 | +4.8 | +1.5 | +1.6 |
| 2025 | -0.9 | -3.3 | +7.0 |
| 2026 | -4.0 | +8.9 | -8.9 |

Break-even at -110 is 52.4% wins. ROI ± 1 SE: a result within about 2 SE of zero is indistinguishable from luck.
