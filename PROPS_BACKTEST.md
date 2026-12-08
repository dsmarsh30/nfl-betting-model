# Player prop projections: out-of-sample test (2015-2026)

No free history of sportsbook prop lines exists, so this checks accuracy and calibration, not betting profit.

## Accuracy (mean absolute error)

| Prop | Player-games | Model | Recent average | Improvement |
|---|---|---|---|---|
| Completions | 7,152 | 5.42 | 5.55 | 2.5% |
| Pass att | 7,152 | 7.97 | 8.19 | 2.6% |
| Pass yds | 7,152 | 65.96 | 67.82 | 2.8% |
| Rec yds | 36,231 | 23.37 | 23.70 | 1.4% |
| Receptions | 36,231 | 1.67 | 1.69 | 1.4% |
| Rush att | 14,811 | 4.05 | 4.09 | 1.0% |
| Rush yds | 14,811 | 23.90 | 24.33 | 1.8% |

Touchdown props, scored as probability of at least one (Brier score, lower is better):

| Prop | Model | Recent average |
|---|---|---|
| Anytime TD | 0.1911 | 0.2022 |
| Pass TDs (2+) | 0.2281 | 0.2370 |

## Calibration of over/under probabilities

When the model says X% chance of the over, how often did it go over? (stand-in lines)

| Prop | Brier (raw) | Brier (calibrated) | Brier (always 50%) | <35% | 35-45% | 45-55% | 55-65% | >65% |
|---|---|---|---|---|---|---|---|---|
| Anytime TD | 0.1873 | 0.1873 | 0.2500 | 24→24 (n=28241) | 39→39 (n=4942) | 47→49 (n=533) | — | — |
| Completions | 0.2423 | 0.2422 | 0.2500 | 31→30 (n=266) | 41→39 (n=1756) | 50→51 (n=3069) | 59→59 (n=1248) | 70→65 (n=267) |
| Pass att | 0.2433 | 0.2431 | 0.2500 | 31→31 (n=204) | 41→38 (n=1458) | 50→49 (n=3226) | 59→58 (n=1404) | 70→63 (n=314) |
| Pass TDs | 0.2342 | 0.2340 | 0.2500 | 30→28 (n=1439) | 40→41 (n=1986) | 50→53 (n=1664) | 60→58 (n=922) | 69→61 (n=595) |
| Pass yds | 0.2430 | 0.2430 | 0.2500 | 31→28 (n=145) | 42→37 (n=1739) | 50→51 (n=3263) | 59→58 (n=1168) | 70→58 (n=291) |
| Rec yds | 0.2399 | 0.2399 | 0.2500 | 32→34 (n=4404) | 40→40 (n=19382) | 48→44 (n=9410) | 57→54 (n=182) | — |
| Receptions | 0.2395 | 0.2395 | 0.2500 | 32→33 (n=4877) | 40→40 (n=15476) | 49→48 (n=9960) | 58→55 (n=2926) | 68→68 (n=139) |
| Rush att | 0.2434 | 0.2434 | 0.2500 | 33→32 (n=555) | 41→42 (n=7996) | 48→45 (n=5034) | 57→55 (n=118) | — |
| Rush yds | 0.2388 | 0.2388 | 0.2500 | 31→32 (n=2680) | 40→41 (n=7536) | 48→44 (n=3451) | 56→50 (n=36) | — |

Cells read predicted→actual over %. Calibrated probabilities are pulled toward 50% by a factor fit on earlier seasons:

Anytime TD 1.00, Completions 0.92, Pass att 0.84, Pass TDs 0.89, Pass yds 0.95, Rec yds 0.95, Receptions 0.98, Rush att 0.92, Rush yds 0.95

## Caveats

- Sportsbook lines are sharper than a player's recent average, so real edges will be smaller than the calibration table suggests.
- Players who didn't record a stat in a game are missing from nflverse's weekly stats, and projections can't see role changes that weren't announced (a new starter, a player leaving mid-game).
- Prop limits are low and books cut bettors who win, so even a real edge is hard to scale.
