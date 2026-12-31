# OceanIQ: when will a ship reach port?

Predicts arrivals at **Los Angeles/Long Beach** from public ship-tracking data (AIS). Every hour, for each cargo ship or tanker at sea within 1,000 km, it answers two questions:

1. **Will it enter the port area within 48 hours?**
2. **If so, in how many hours?**

Public AIS files have no destination field, so the models must work it out from how each ship moves.

[![Map of ships off California with American Endurance selected. The panel predicts arrival in about 31.9 hours, on 27 July at 22:55 UTC.](docs/screenshots/map-prediction.png)](https://harshith-star.github.io/OceanIQ/)

*Map page: blue ships are expected within 48 hours. The panel shows the prediction for the selected ship.*

**[Open the live site](https://harshith-star.github.io/OceanIQ/)**, a historical replay of July 2025.

## Key results

One final test on two weeks the models had never seen (13–26 July 2025), run once with everything frozen beforehand.

| Question | Measure | Simple baseline | Model |
|---|---|---|---|
| Hours until entry | Average error (MAE) | 6.0 h | **3.6 h** (Random Forest) |
| | Median error | 3.2 h | **1.7 h** |
| Enters within 48 h? | Precision | 58% | **80%** (XGBoost) |
| | Recall | 87% | **95%** |

Both gains are clear: the 95% interval for the MAE improvement is 1.9 to 2.9 hours, and for F1 it is 0.14 to 0.20.

**How to read these numbers**
- **Time error covers only ships that really entered within 48 hours.** False alarms have no arrival time, so they are not in it.
- **Arrival scores give every trip equal weight**, however many hours it was visible. Counting each trip the model ever said "yes" to, 165 of 277 (60%) entered within 48 hours of a "yes".

![Average error by distance, model against baseline](charts/error_by_distance.png)

![Precision and recall, model against course rule](charts/arrival_precision_recall.png)

## How it works

```mermaid
flowchart LR
    A["NOAA AIS files<br/>59 days, 539M rows"] --> B["Keep cargo ships and tankers<br/>100 m+, within 1,000 km"]
    B --> C["Clean<br/>duplicates, impossible jumps"]
    C --> D["Build trips<br/>arrived / did not / unknown"]
    D --> E["One point per hour<br/>features from past messages only"]
    E --> F["XGBoost<br/>enters within 48 h?"]
    E --> G["Random Forest<br/>hours until entry"]
```

- **Port area:** fixed from official coordinates (33 CFR 167.501 and 110.214), not drawn from the data.
- **Features:** distance, speed and its recent changes, course compared with the port direction, time stopped, ship size, ships waiting nearby and more.
- **No future data:** tests change and delete later messages, and check that no earlier feature moves.

## Data split

| Set | Weeks (2025) | Trips | Used for |
|---|---|---|---|
| Training | 1–5 (1 June – 5 July) | 1,547 | Fitting, and tuning with every ship kept in one fold |
| Validation | 6 (6–12 July) | 336 | One comparison of the tuned models |
| Test | 7–8 (13–26 July) | 742 | One final test |

Trips are split by start week, and no trip is in two sets. Three extra days (27–29 July) only show how late trips ended.

## Models vs baselines

Final test. The time rows cover 165 trips that entered within 48 hours; the arrival rows cover 716 trips with a known outcome.

| Hours until entry | MAE | Median error | Within 1 h | Within 3 h |
|---|---|---|---|---|
| Training median by distance | 5.99 | 3.20 | 18% | 48% |
| Distance ÷ speed under 250 km, median beyond | 5.80 | 2.89 | 29% | 51% |
| **Random Forest** | **3.61** | **1.71** | **36%** | **66%** |

| Enters within 48 h? | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Course rule (heading within 30° of port) | 58% | 87% | 0.70 | – |
| **XGBoost** | **80%** | **95%** | **0.87** | 0.93 |

For ships never seen in training, the models also beat the baselines: MAE 3.7 h against 5.7 h, and F1 0.85 against 0.69.

## What drives the predictions (SHAP)

![Top SHAP features](charts/shap_top_features.png)

Distance and speed drive the time estimate; heading towards port drives the arrival decision.

This analysis was done on validation, using the model that scored best in training cross-validation for each question. Those are XGBoost for time and Random Forest for arrival, **the other way round from the final models**, which were close to them in accuracy.

## Limitations

- **Summer only:** eight weeks at one port. Storms, other seasons and heavy congestion are untested.
- **False alarms:** 40% of the trips it flagged did not enter within 48 hours of a "yes".
- **Stops on the way:** the biggest errors, over 36 hours, came from ships that stopped at another port or waited offshore first.
- **Stopped ships:** the time improvement is not proven for them.
- **Very close to port:** within 50 km, distance ÷ speed has a slightly better median error (0.18 h against 0.26 h).
- **Time got harder:** MAE rose from 3.0 h on validation to 3.6 h on test.
- **Not live:** NOAA publishes this data months later, after some corrections.

## Website

A historical replay of the test weeks (never live), built with React, TypeScript, Vite and Leaflet. It has a map page and a results page, and reads only saved files, so it needs no server or keys.

![The same ship after "Show what happened": it really arrived on 27 July at 22:34 UTC. A dashed line shows its track up to 26 July, 23:00 UTC, when the replay ends.](docs/screenshots/map-outcome.png)

*What happened next: this prediction was 21 minutes too late. This is one example; the average test error is 3.6 hours.*

<img src="docs/screenshots/results.png" width="600" alt="Results page with the main scores, a table of the model against two baselines, and bar charts of error by distance, precision and recall.">

*Results page: the main scores, and the models against simple baselines.*

<img src="docs/screenshots/phone.png" width="260" alt="Map page on a phone, with the time slider above the map of ships.">

*The map page on a phone.*

To run it on your computer:

```
cd frontend
npm ci
npm run dev
npm test
```

`export_web.py` writes the saved files from the frozen models and stops if their scores differ from the final test. Map tiles: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.

## Setup

Built with Python 3.14 on Windows. On macOS or Linux, use `.venv/bin/python`.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover tests
```

To rebuild everything, run these in order. The download is 16 GB in total, but each raw file is deleted after filtering. It took about 85 minutes.

| Step | Command (after `.venv\Scripts\python`) |
|---|---|
| Download and filter | `download.py` |
| Clean and build trips | `trips.py` |
| Features and baselines | `features.py`, then `baselines.py` |
| Train, then validate once | `train.py`, then `evaluate.py` |
| Freeze (first delete the `freeze.json` in this repo, which records my run) | `freeze.py` |
| Final test, once | `features.py test`, then `final_test.py` |
| Charts and website files | `charts.py`, then `export_web.py` |

All settings are in `config.toml`. `choose_limits.py` shows how the gap limits were chosen, and `feasibility/` holds the first 3-day study. Data and trained models are not in the repository.

## Data credit

Vessel positions: [NOAA Office for Coastal Management, MarineCadastre.gov](https://hub.marinecadastre.gov/pages/vesseltraffic), from the U.S. Coast Guard's Nationwide AIS. NOAA's [AIS repository](https://github.com/ocm-marinecadastre/ais-vessel-traffic) states CC0 1.0 (public domain). This project is not affiliated with or endorsed by NOAA or the Coast Guard, and must not be used for navigation.
