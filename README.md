# Fremont Bridge Bicycle Traffic Analysis & Time Series Forecasting

**Data Science Campus Drive Assignment**  
Exploratory Data Analysis (Task 1) and 7-Day Daily Time Series Forecasting (Task 2) on Seattle's Fremont Bridge hourly counter dataset (**January 1, 2023 – November 30, 2026**).

---

## Repository Structure

```text
fremont-bridge-time-series-forecasting/
│
├── data/
│   └── bicycle_counts.csv            # Raw dataset downloaded from Seattle Open Data Portal
│
├── notebooks/
│   ├── task1_eda.ipynb               # Task 1: EDA, missing-value & outage audit, visualizations
│   └── task2_forecasting.ipynb       # Task 2: Preprocessing, features, CV, forecasting
│
├── reports/
│   ├── figures/                      # High-res Matplotlib/Seaborn PNGs saved by notebooks
│   ├── task1_insights.pdf            # 2-page Task 1 insights & missing-value report
│   └── task2_forecasting_report.pdf  # 2-page Task 2 technical forecasting report
│
├── predictions/
│   └── forecast.csv                  # Final 7-day forecast (Dec 1 – Dec 7, 2026)
│
├── scripts/
│   └── generate_reports.py           # Dynamic ReportLab PDF generator (no LLM API)
│
├── README.md
└── requirements.txt
```

---

## Dataset Source

- **Portal:** City of Seattle Open Data Portal (`65db-xm6k` — Fremont Bridge Counter)
- **Direct Download:** https://cos-data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD
- **Study Period:** `2023-01-01 00:00` to `2026-11-30 23:00` (`34,320` hourly rows / `1,430` days)
- **Columns:** `Date`, `Total`, `West sidewalk`, `East sidewalk`

---

## Key Highlights

### Task 1 — Exploratory Data Analysis (`notebooks/task1_eda.ipynb`)
- **Complete audit:** `0` duplicate rows, `0` duplicate timestamps, `0` missing hourly timestamps. Cleaned comma-formatted strings in raw `Total` (`'1,071'`, etc.) and confirmed `Total == West + East` with `0.0` discrepancy.
- **Missing-value & silent outage handling (no blind zero-filling):**
  - `4` DST spring-forward non-existent local hours (`02:00` on Mar 2023–2026) → verified across **14/14 years (2013–2026)** in the raw CSV as `NaN` placeholders confirming Seattle wall-clock time → set to `0`.
  - `11` explicit `NaN` outage hours on **Apr 18, 2023 (`00:00–10:00`)** → imputed via same-weekday/hour median (preserving the morning commute peak unlike linear interpolation).
  - `133` **likely silent sensor outage hours** on **Nov 13–18, 2026** (identified through an unusually long consecutive-zero period across weekday and peak commuting hours, followed by an abrupt recovery) → re-flagged as `NaN` and imputed via same-weekday/hour median.
  - `352` genuine overnight/holiday zero hours kept as `0`.
- **Major findings:**
  - Mean daily crossings: **`2,842.3`** (median `2,726.5`); weekday traffic is **`+54.0%` higher** than weekends (`3,159.2` vs. `2,051.2`).
  - Clear bimodal weekday commute peaks (**8 AM: `370.6`**, **5 PM: `420.6`**) vs. unimodal weekend midday leisure peak (**2 PM: `190.1`**).
  - Strong seasonality: Summer averages **`2.33×`** Winter (`3,917.9` vs. `1,678.4`/day).
  - **July 1, 2025 sidewalk reversal:** East sidewalk share jumped overnight from `34.3%` to `69.4%` while `Total` remained continuous (`4,762 → 4,679`) — reinforcing why Task 2 uses `Total` only.
  - **2026 growth shift:** Jan–Nov 2026 averaged **`3,585.2`/day** (**`+22.0% YoY`** vs. 2025's `2,938.6`).

### Task 2 — Daily Forecasting (`notebooks/task2_forecasting.ipynb`)
- **Strict leakage prevention:** Uses **only** `Date` and `Total`; imputes outages strictly using **past-only** matching weekday/hour medians; excludes imputed outage days from model fitting and scoring; uses **horizon-safe lags (`≥ 7 days prior`)** so every feature for `Dec 1–7` is known on `Nov 30`.
- **Chronological walk-forward CV (`Dec 2025 – Nov 2026`, 26 × 7-day origins, `179` observed days):**

| Model | Training Window | MAE | RMSE | vs. Seasonal Naive (MAE) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor ★** | **365 days (1 yr)** | **567.4** | **759.3** | **-23.6%** |
| Random Forest Regressor | 730 days (2 yr) | 598.0 | 799.6 | -19.5% |
| 4-Week Same-DOW Median | 28d lags | 608.8 | 820.9 | -18.0% |
| Random Forest Regressor | Full history | 608.9 | 809.0 | -18.0% |
| Ridge Regression | 365 days (1 yr) | 610.2 | 811.8 | -17.8% |
| Random Forest Regressor | 180 days (6 mo) | 628.8 | 819.4 | -15.3% |
| Seasonal Naive (`lag_7`) | Baseline | 742.7 | 1,001.6 | Baseline |

- **Historical post-Thanksgiving analogue (`Dec 1–7, 2025`):** Random Forest (`365d`) cut MAE from **`534.4`** (Seasonal Naive) to **`317.2`** (**`-40.6%`**).
- **Final Forecast (`predictions/forecast.csv`):**

| Date | Day | RF (365d) Forecast | Seasonal Naive (`lag_7`) | 4W Median | Ridge (365d) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 2026-12-01 | Tuesday | 2,056 | 2,417 | 3,118 | 2,592 |
| 2026-12-02 | Wednesday | 2,275 | 1,577 | 3,556 | 2,703 |
| 2026-12-03 | Thursday | 2,583 | 765 | 3,832 | 2,514 |
| 2026-12-04 | Friday | 2,083 | 1,047 | 2,460 | 1,951 |
| 2026-12-05 | Saturday | 1,648 | 1,987 | 2,120 | 1,475 |
| 2026-12-06 | Sunday | 1,452 | 1,202 | 1,729 | 1,241 |
| 2026-12-07 | Monday | 2,185 | 1,777 | 2,716 | 2,544 |
| **Total (Avg)** | **7 days** | **14,282 (2,040/day)** | **10,772 (1,539/day)** | **19,531 (2,790/day)** | **15,020 (2,146/day)** |

*(Seasonal Naive collapses on Dec 3–4 because `lag_7` points to Thanksgiving Nov 26 and Black Friday Nov 27.)*

---

## How to Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run both notebooks from the repository root (populates reports/figures/ & predictions/forecast.csv)
jupyter nbconvert --to notebook --execute --inplace notebooks/task1_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/task2_forecasting.ipynb

# 3. Dynamically regenerate both 2-page PDF reports (pure Python + ReportLab, no LLM API)
python scripts/generate_reports.py
```

Or open the notebooks directly in **VS Code** using the Jupyter extension, run all cells, and then run `python scripts/generate_reports.py` from the repository root terminal.

> **Note:** `scripts/generate_reports.py` calculates all statistics, tables, KPIs, validation metrics, and feature importances directly from `data/bicycle_counts.csv`, verifies element-by-element parity with `predictions/forecast.csv`, and embeds the saved charts from `reports/figures/`. No LLM API or external network call is used.

---

## Optional Stretch Task — Hourly Forecasting (168 Hours, Dec 1–7, 2026)

Kept strictly separate from Tasks 1 & 2 (existing `predictions/forecast.csv` and both main-task PDF reports are **unchanged**):

- **Notebook:** `notebooks/stretch_hourly_forecasting.ipynb`
- **Predictions CSV:** `predictions/hourly_forecast.csv` (`168` hourly rows: `2026-12-01 00:00` – `2026-12-07 23:00`)
- **Report PDF:** `reports/stretch_hourly_forecasting_report.pdf` (2-page dynamic ReportLab report)
- **Generator Script:** `scripts/generate_stretch_report.py` (no LLM API; verifies exact parity with `hourly_forecast.csv`)
- **Hourly Figures:** `reports/figures/stretch_*.png` (`4` charts)

**Key Results (`13 × 168h` chronological walk-forward CV, `Dec 2025 – Nov 2026`, `n = 2,184` observed hours):**
- **Hourly Random Forest (`365d`):** **MAE `28.21` / RMSE `48.81`** (`-27.0%` MAE / `-25.8%` RMSE vs. Hourly Seasonal Naive `lag_168`: `38.63` / `65.81`).
- **4-Week Same-DOW-Hour Median:** **MAE `28.83` / RMSE `48.62`** (essentially ties RF on RMSE and slightly leads on the single `Dec 1–7, 2025` post-Thanksgiving week: `11.64` vs. `12.01`).
- **Cross-check vs. Task 2 Daily Forecast:** Hourly Seasonal Naive sums to **`10,772`** (exact match with Task 2 `lag_7`); Hourly RF sums to **`15,790`** (`+10.6%` vs. Task 2 daily RF `14,282`).

To reproduce the optional stretch task from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/stretch_hourly_forecasting.ipynb
python scripts/generate_stretch_report.py
```
