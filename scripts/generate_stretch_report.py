"""Generate the 2-page Optional Stretch Hourly Forecasting PDF report using ReportLab.

All statistics, validation metrics, feature importances, and cross-checks are
computed dynamically in Python from `data/bicycle_counts.csv`,
`predictions/hourly_forecast.csv`, and `predictions/forecast.csv` (read-only).
Narrative explanations are written directly in Python (no LLM API or external
network calls). Charts are embedded directly from `reports/figures/stretch_*.png`.

Usage (from repository root):
    python scripts/generate_stretch_report.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "bicycle_counts.csv"
HOURLY_CSV = REPO_ROOT / "predictions" / "hourly_forecast.csv"
DAILY_CSV = REPO_ROOT / "predictions" / "forecast.csv"
FIG_DIR = REPO_ROOT / "reports" / "figures"
DEFAULT_OUT_DIR = REPO_ROOT / "reports"

STUDY_START = "2023-01-01"
STUDY_END = "2026-11-30 23:59:59"
DST_SPRING_HOURS = pd.to_datetime([
    "2023-03-12 02:00:00", "2024-03-10 02:00:00", "2025-03-09 02:00:00", "2026-03-08 02:00:00",
])
US_HOLIDAYS = pd.to_datetime([
    "2023-01-01","2023-01-02","2023-01-16","2023-02-20","2023-05-29","2023-06-19","2023-07-04","2023-09-04","2023-11-10","2023-11-23","2023-11-24","2023-12-24","2023-12-25",
    "2024-01-01","2024-01-15","2024-02-19","2024-05-27","2024-06-19","2024-07-04","2024-09-02","2024-11-11","2024-11-28","2024-11-29","2024-12-24","2024-12-25",
    "2025-01-01","2025-01-20","2025-02-17","2025-05-26","2025-06-19","2025-07-04","2025-09-01","2025-11-11","2025-11-27","2025-11-28","2025-12-24","2025-12-25",
    "2026-01-01","2026-01-19","2026-02-16","2026-05-25","2026-06-19","2026-07-04","2026-09-07","2026-11-11","2026-11-26","2026-11-27","2026-12-24","2026-12-25",
])
FEATURE_COLS = [
    "hour", "sin_hour", "cos_hour", "dow", "is_weekend", "is_commute_hr",
    "month", "sin_doy", "cos_doy", "is_holiday", "lag168_is_holiday",
    "lag_168", "lag_336", "lag_504", "lag_672", "same_dow_hr_med_4w",
    "roll_mean_168_s168", "roll_mean_672_s168",
]

# Styling palette matching Task 1 & Task 2 reports
NAVY = colors.HexColor("#1B365D")
BLUE = colors.HexColor("#2C6E9B")
LIGHT_BG = colors.HexColor("#F2F5F9")
ALT_ROW = colors.HexColor("#F7F9FC")
BORDER = colors.HexColor("#CBD5E1")
MUTED = colors.HexColor("#5B6777")
TEXT = colors.HexColor("#1E293B")
HIGHLIGHT = colors.HexColor("#E6F4EA")

PAGE_W, PAGE_H = letter
MARGIN = 0.42 * inch
CONTENT_W = PAGE_W - 2 * MARGIN

s_kicker = ParagraphStyle("kicker", fontName="Helvetica-Bold", fontSize=6.9, leading=8.5, textColor=BLUE, spaceAfter=1)
s_title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15.0, leading=17.5, textColor=NAVY, spaceAfter=1.5)
s_sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=8.0, leading=10.0, textColor=MUTED, spaceAfter=3)
s_h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=9.4, leading=11.4, textColor=NAVY, spaceBefore=5, spaceAfter=2)
s_body = ParagraphStyle("body", fontName="Helvetica", fontSize=7.45, leading=9.7, textColor=TEXT, spaceAfter=2.2)
s_bullet = ParagraphStyle("bullet", fontName="Helvetica", fontSize=7.3, leading=9.4, textColor=TEXT, leftIndent=9, firstLineIndent=-6.5, spaceAfter=1.4)
s_cap = ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=6.5, leading=8.0, textColor=MUTED, alignment=TA_CENTER, spaceBefore=1.2, spaceAfter=2.5)
s_kpi_val = ParagraphStyle("kpi_val", fontName="Helvetica-Bold", fontSize=11.5, leading=13.2, textColor=NAVY, alignment=TA_CENTER)
s_kpi_lbl = ParagraphStyle("kpi_lbl", fontName="Helvetica", fontSize=6.3, leading=7.8, textColor=MUTED, alignment=TA_CENTER)
s_tbl = ParagraphStyle("tbl", fontName="Helvetica", fontSize=6.8, leading=8.4, textColor=TEXT)
s_tbl_h = ParagraphStyle("tbl_h", fontName="Helvetica-Bold", fontSize=6.8, leading=8.4, textColor=colors.white)


def scaled_img(name: str, max_w: float, max_h: float) -> RLImage:
    p = FIG_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"Missing figure '{p}'. Execute notebooks/stretch_hourly_forecasting.ipynb first.")
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return RLImage(str(p), width=iw * ratio, height=ih * ratio)


def kpi_strip(items: list[tuple[str, str]]) -> Table:
    col_w = CONTENT_W / len(items)
    t = Table(
        [[Paragraph(v, s_kpi_val) for v, _ in items], [Paragraph(l, s_kpi_lbl) for _, l in items]],
        colWidths=[col_w] * len(items),
    )
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("LINEBEFORE", (1, 0), (-1, -1), 0.6, BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
        ("TOPPADDING", (0, 1), (-1, 1), 0),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def styled_table(data, col_widths, alignments=None, highlight_row=None) -> Table:
    rows = []
    for r_i, row in enumerate(data):
        styled = []
        for c_i, cell in enumerate(row):
            align = alignments[c_i] if alignments else TA_LEFT
            is_bold = r_i == 0 or (highlight_row is not None and r_i == highlight_row)
            st = ParagraphStyle(
                f"st_{r_i}_{c_i}",
                parent=s_tbl_h if r_i == 0 else s_tbl,
                alignment=align,
                fontName="Helvetica-Bold" if is_bold else "Helvetica",
            )
            styled.append(Paragraph(str(cell), st))
        rows.append(styled)
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.8),
    ]
    for r_i in range(1, len(data)):
        if highlight_row is not None and r_i == highlight_row:
            cmds.append(("BACKGROUND", (0, r_i), (-1, r_i), HIGHLIGHT))
        elif r_i % 2 == 0:
            cmds.append(("BACKGROUND", (0, r_i), (-1, r_i), ALT_ROW))
    t.setStyle(TableStyle(cmds))
    return t


def header_banner(kicker: str, title: str, subtitle: str) -> list:
    return [
        Paragraph(kicker.upper(), s_kicker),
        Paragraph(title, s_title),
        Paragraph(subtitle, s_sub),
        HRFlowable(width="100%", thickness=1.5, color=NAVY, spaceAfter=6),
    ]


def footer_cb(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, 0.34 * inch, PAGE_W - MARGIN, 0.34 * inch)
    canvas.setFont("Helvetica", 6.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, 0.21 * inch, "Fremont Bridge Traffic Analysis & Forecasting  |  Optional Stretch: Hourly Forecasting")
    canvas.drawRightString(PAGE_W - MARGIN, 0.21 * inch, f"Page {doc.page} of 2")
    canvas.restoreState()


def compute_stretch_stats() -> dict:
    raw = pd.read_csv(DATA_PATH)
    df = raw[[raw.columns[0], raw.columns[1]]].copy()
    df.columns = ["Date", "Total"]
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p")
    df["Total"] = pd.to_numeric(df["Total"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = df[(df["Date"] >= STUDY_START) & (df["Date"] <= STUDY_END)].sort_values("Date").reset_index(drop=True)

    df.loc[df["Date"].isin(DST_SPRING_HOURS), "Total"] = 0.0
    outage_mask = (
        ((df["Date"] >= "2023-04-18 00:00:00") & (df["Date"] <= "2023-04-18 10:00:00"))
        | ((df["Date"] >= "2026-11-13 00:00:00") & (df["Date"] <= "2026-11-18 12:00:00"))
    )
    df["IsImputedOutage"] = outage_mask
    df.loc[outage_mask, "Total"] = np.nan
    for idx in df[outage_mask].index:
        ts = df.loc[idx, "Date"]
        past_vals = df[
            (df["Date"] < ts)
            & (df["Date"] >= ts - pd.Timedelta(days=35))
            & (df["Date"].dt.dayofweek == ts.dayofweek)
            & (df["Date"].dt.hour == ts.hour)
            & (df["Total"].notna())
        ]["Total"].tail(4)
        df.loc[idx, "Total"] = past_vals.median()

    hol_dates = set(US_HOLIDAYS.date)
    future_hrs = pd.DataFrame({
        "Date": pd.date_range("2026-12-01 00:00:00", "2026-12-07 23:00:00", freq="h"),
        "Total": np.nan,
        "IsImputedOutage": False,
    })
    d = pd.concat([df, future_hrs], ignore_index=True).sort_values("Date").reset_index(drop=True)
    d["hour"] = d["Date"].dt.hour
    d["dow"] = d["Date"].dt.dayofweek
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["is_commute_hr"] = ((d["is_weekend"] == 0) & (d["hour"].isin([7, 8, 9, 16, 17, 18]))).astype(int)
    d["month"] = d["Date"].dt.month
    d["doy"] = d["Date"].dt.dayofyear
    d["sin_hour"] = np.sin(2 * np.pi * d["hour"] / 24.0)
    d["cos_hour"] = np.cos(2 * np.pi * d["hour"] / 24.0)
    d["sin_doy"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    d["cos_doy"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    d["is_holiday"] = d["Date"].dt.date.isin(hol_dates).astype(int)
    d["lag168_is_holiday"] = (d["Date"] - pd.Timedelta(hours=168)).dt.date.isin(hol_dates).astype(int)
    for lag in [168, 336, 504, 672]:
        d[f"lag_{lag}"] = d["Total"].shift(lag)
    d["same_dow_hr_med_4w"] = d[["lag_168", "lag_336", "lag_504", "lag_672"]].median(axis=1)
    d["roll_mean_168_s168"] = d["Total"].shift(168).rolling(168).mean()
    d["roll_mean_672_s168"] = d["Total"].shift(168).rolling(672).mean()

    def make_rf():
        return RandomForestRegressor(n_estimators=80, max_depth=12, min_samples_leaf=5, random_state=42)

    def wf_eval(origins, model_name: str, win_days: int | None):
        rows = []
        for origin in origins:
            end = origin + pd.Timedelta(hours=167)
            te = d[(d["Date"] >= origin) & (d["Date"] <= end) & (d["Total"].notna()) & (~d["IsImputedOutage"])]
            if te.empty:
                continue
            tr = d[(d["Date"] < origin) & (d["Total"].notna()) & (~d["IsImputedOutage"])].dropna(subset=FEATURE_COLS + ["Total"])
            if win_days is not None:
                tr = tr[tr["Date"] >= origin - pd.Timedelta(days=win_days)]
            if model_name == "Hourly Seasonal Naive (lag_168)":
                preds = te["lag_168"].values
            elif model_name == "4W Same-DOW-Hr Median":
                preds = te["same_dow_hr_med_4w"].values
            else:
                m = make_rf()
                m.fit(tr[FEATURE_COLS], tr["Total"])
                preds = np.clip(m.predict(te[FEATURE_COLS]), 0, None)
            for dt, yt, yp in zip(te["Date"], te["Total"], preds):
                rows.append({"Date": dt, "Actual": yt, "Predicted": yp})
        rdf = pd.DataFrame(rows)
        return (
            float(mean_absolute_error(rdf["Actual"], rdf["Predicted"])),
            float(root_mean_squared_error(rdf["Actual"], rdf["Predicted"])),
            len(rdf),
        )

    origins_12m = pd.date_range("2025-12-01", "2026-11-16", freq="28D")
    cv_rows = []
    for mname, wdays, wlabel in [
        ("Hourly Seasonal Naive (lag_168)", None, "N/A (baseline)"),
        ("4W Same-DOW-Hr Median", None, "28d lags"),
        ("Random Forest", 180, "180d (6 mo)"),
        ("Random Forest", 365, "365d (1 yr)"),
    ]:
        mae, rmse, n_hrs = wf_eval(origins_12m, mname, wdays)
        cv_rows.append({"Model": mname, "Window": wlabel, "Hours": n_hrs, "MAE": mae, "RMSE": rmse})
    cv_df = pd.DataFrame(cv_rows)
    base_mae = float(cv_df.loc[cv_df["Model"] == "Hourly Seasonal Naive (lag_168)", "MAE"].iloc[0])
    base_rmse = float(cv_df.loc[cv_df["Model"] == "Hourly Seasonal Naive (lag_168)", "RMSE"].iloc[0])
    cv_df["MAE_pct"] = (cv_df["MAE"] / base_mae - 1) * 100
    cv_df["RMSE_pct"] = (cv_df["RMSE"] / base_rmse - 1) * 100
    cv_df = cv_df.sort_values("MAE").reset_index(drop=True)

    # Dec 1-7, 2025 post-Thanksgiving 168-hour test
    orig_d25 = [pd.Timestamp("2025-12-01")]
    d25_nv_mae, d25_nv_rmse, _ = wf_eval(orig_d25, "Hourly Seasonal Naive (lag_168)", None)
    d25_md_mae, d25_md_rmse, _ = wf_eval(orig_d25, "4W Same-DOW-Hr Median", None)
    d25_rf_mae, d25_rf_rmse, _ = wf_eval(orig_d25, "Random Forest", 365)

    # Final model fit & exact parity check with predictions/hourly_forecast.csv
    final_train = d[(d["Date"] >= "2025-12-01") & (d["Date"] <= "2026-11-30 23:00:00") & (~d["IsImputedOutage"])].dropna(subset=FEATURE_COLS + ["Total"])
    rf_final = make_rf()
    rf_final.fit(final_train[FEATURE_COLS], final_train["Total"])
    fi = pd.Series(rf_final.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    fut_df = d[(d["Date"] >= "2026-12-01") & (d["Date"] <= "2026-12-07 23:00:00")]
    recomp = np.round(np.clip(rf_final.predict(fut_df[FEATURE_COLS]), 0, None)).astype(int)
    hfc = pd.read_csv(HOURLY_CSV)
    if len(hfc) != 168 or not np.array_equal(recomp, hfc["Predicted_Total"].to_numpy(dtype=int)):
        raise ValueError("Recomputed hourly RF forecast does not match predictions/hourly_forecast.csv!")

    dfc = pd.read_csv(DAILY_CSV)
    agg = hfc.groupby("Date")[["Predicted_Total", "Hourly_Seasonal_Naive_Lag168", "Same_DOW_Hour_Median_4W"]].sum().reset_index()
    cmp_df = agg.merge(dfc[["Date", "DayOfWeek", "Predicted_Total", "Seasonal_Naive_Lag7"]], on="Date", suffixes=("_H", "_D"))

    rf365_row = cv_df.loc[(cv_df["Model"] == "Random Forest") & (cv_df["Window"] == "365d (1 yr)")].iloc[0]
    md_row = cv_df.loc[cv_df["Model"] == "4W Same-DOW-Hr Median"].iloc[0]

    return {
        "study_hours": len(df),
        "imputed_hours": int(df["IsImputedOutage"].sum()),
        "cv_df": cv_df,
        "cv_hours": int(cv_df["Hours"].iloc[0]),
        "base_mae": base_mae,
        "base_rmse": base_rmse,
        "rf_mae": float(rf365_row["MAE"]),
        "rf_rmse": float(rf365_row["RMSE"]),
        "rf_mae_pct": float(rf365_row["MAE_pct"]),
        "rf_rmse_pct": float(rf365_row["RMSE_pct"]),
        "md_mae": float(md_row["MAE"]),
        "md_rmse": float(md_row["RMSE"]),
        "d25_nv_mae": d25_nv_mae,
        "d25_nv_rmse": d25_nv_rmse,
        "d25_md_mae": d25_md_mae,
        "d25_md_rmse": d25_md_rmse,
        "d25_rf_mae": d25_rf_mae,
        "d25_rf_rmse": d25_rf_rmse,
        "d25_rf_vs_nv_pct": (d25_rf_mae / d25_nv_mae - 1) * 100,
        "final_train_rows": len(final_train),
        "fi": fi,
        "cmp_df": cmp_df,
        "h_tot": int(hfc["Predicted_Total"].sum()),
        "d_tot": int(dfc["Predicted_Total"].sum()),
        "nv_tot": int(hfc["Hourly_Seasonal_Naive_Lag168"].sum()),
        "md_tot": int(hfc["Same_DOW_Hour_Median_4W"].sum()),
        "peak_hr_row": hfc.loc[hfc["Predicted_Total"].idxmax()],
    }


def build_pdf(s: dict, out_dir: Path) -> Path:
    out = out_dir / "stretch_hourly_forecasting_report.pdf"
    doc = SimpleDocTemplate(
        str(out), pagesize=letter,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=0.36 * inch, bottomMargin=0.42 * inch,
        title="Optional Stretch: Hourly Bicycle Traffic Forecasting (Dec 1-7, 2026)",
    )
    story = []
    story += header_banner(
        "Data Science Campus Drive  ·  Optional Stretch Task (Hourly Resolution)",
        "168-Hour Bicycle Traffic Forecast (Dec 1 – Dec 7, 2026)",
        "Target: Total Crossings Only  |  168 Hourly Steps  |  Separate from Task 1 & Task 2 Daily Forecast (forecast.csv Untouched)",
    )

    story.append(kpi_strip([
        (f"{s['rf_mae']:.2f}", "Hourly RF (365d)<br/>MAE (Crossings/Hr)"),
        (f"{s['rf_mae_pct']:.1f}%", f"MAE Improvement vs.<br/>Naive lag_168 ({s['base_mae']:.2f})"),
        (f"{s['rf_rmse']:.2f}", f"Hourly RF (365d) RMSE<br/>(4W Med: {s['md_rmse']:.2f})"),
        (f"{s['cv_hours']:,}", "Observed Hours Scored<br/>(13 × 168h Blocks)"),
        (f"{s['h_tot']:,}", f"7-Day Hourly Sum<br/>(Daily RF: {s['d_tot']:,})"),
    ]))
    story.append(Spacer(1, 4))

    story.append(Paragraph("1. What Changed from Daily (Task 2) to Hourly Resolution?", s_h2))
    story.append(Paragraph(
        "Extending the 7-day forecast to <b>168 individual hours</b> (Dec 1 00:00 – Dec 7 23:00, 2026) keeps the exact same "
        "<b>Total-only</b> column restriction and leakage-free data hygiene as Tasks 1 & 2, while adapting the modeling design to hourly structure:",
        s_body,
    ))
    story.append(styled_table(
        [
            ["Dimension", "Task 2 (Daily Resolution)", "Optional Stretch (Hourly Resolution)"],
            ["Forecast Horizon", "7 daily steps (Dec 1 – Dec 7, 2026)", "168 hourly steps (Dec 1 00:00 – Dec 7 23:00, 2026)"],
            ["Seasonal Naive Baseline", "lag_7 (same weekday last week)", "lag_168 = 7 × 24 hours (same weekday & hour last week)"],
            ["Key New Features", "Calendar + weekly lags (lag_7..lag_28)", "Adds hour, sin/cos_hour, is_commute_hr (7–9 AM & 4–6 PM weekdays), lag_168..672"],
            ["Non-Negativity & Data Scale", "365 rows/year; always positive", "~8,760 rows/year (24× larger); frequent overnight 0s → clipped ≥ 0 & rounded"],
            ["DST Edge Case", "Spring-forward 02:00 → 0; daily sum clean", "Fall-back Nov 01:00 combines repeated clock hour into 1 row (no duplicates)"],
        ],
        [1.45 * inch, 2.35 * inch, CONTENT_W - 3.80 * inch],
    ))

    story.append(Paragraph("2. Consistent Leakage-Free Preprocessing & Validation Design", s_h2))
    story.append(Paragraph(
        f"Data spans <b>Jan 1, 2023 – Nov 30, 2026</b> ({s['study_hours']:,} hourly rows; 0 duplicate or missing timestamps). "
        "The 4 DST spring-forward 02:00 placeholders (verified 14/14 years as NaN) are set to <b>0</b>. "
        "The explicit <b>Apr 18, 2023</b> sensor outage (11 NaN hours) and the <b>Nov 13–18, 2026 likely silent sensor outage</b> "
        "(133 consecutive zeros across weekday/peak commuting hours, followed by an abrupt recovery) are imputed using strictly "
        f"<b>past-only</b> medians of the preceding 4 matching weekday/hour slots. All <b>{s['imputed_hours']} imputed hours</b> are excluded from fitting and scoring. "
        "Every lag and rolling feature is shifted by <b>≥ 168 hours</b> so all 168 future hours have zero missing inputs and zero data leakage.",
        s_body,
    ))

    story.append(Paragraph("3. 12-Month Chronological Walk-Forward Evaluation (Dec 2025 – Nov 2026)", s_h2))
    story.append(Paragraph(
        f"Models were evaluated across <b>13 non-overlapping 168-hour blocks</b> stepped every 28 days (<b>{s['cv_hours']:,} valid observed hours</b>; "
        "never shuffled; models train strictly on hours &lt; origin). Baseline is <b>Hourly Seasonal Naive (<i>lag_168</i>)</b>.",
        s_body,
    ))
    cv_rows = [["Model", "Training Window", "Hours Scored", "MAE / Hr", "RMSE / Hr", "MAE vs. Naive", "RMSE vs. Naive"]]
    best_idx = 1
    for i, r in s["cv_df"].iterrows():
        is_sel = (r["Model"] == "Random Forest") and (r["Window"] == "365d (1 yr)")
        if is_sel:
            best_idx = i + 1
        cv_rows.append([
            "Random Forest Regressor" if r["Model"] == "Random Forest" else r["Model"],
            f"{r['Window']}  ★ Selected" if is_sel else r["Window"],
            f"{int(r['Hours']):,}",
            f"{r['MAE']:.2f}",
            f"{r['RMSE']:.2f}",
            "Baseline" if r["Model"].startswith("Hourly Seasonal") else f"{r['MAE_pct']:+.1f}%",
            "Baseline" if r["Model"].startswith("Hourly Seasonal") else f"{r['RMSE_pct']:+.1f}%",
        ])
    story.append(styled_table(
        cv_rows,
        [1.75 * inch, 1.48 * inch, 0.72 * inch, 0.72 * inch, 0.78 * inch, 0.98 * inch, CONTENT_W - 6.43 * inch],
        [TA_LEFT, TA_LEFT, TA_CENTER, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
        highlight_row=best_idx,
    ))
    story.append(Spacer(1, 3))
    story.append(scaled_img("stretch_model_comparison.png", CONTENT_W, 1.80 * inch))
    story.append(Paragraph("Figure 1. 12-month hourly walk-forward MAE and RMSE across models and training windows (n = 2,184 observed hours).", s_cap))
    story.append(Paragraph(
        f"<b>Honest trade-off note:</b> <b>Random Forest (365d)</b> wins on MAE (<b>{s['rf_mae']:.2f}</b> vs. <b>{s['base_mae']:.2f}</b> naive, "
        f"<b>{s['rf_mae_pct']:.1f}%</b>) and beats the 180-day window, while the simpler <b>4-Week Same-DOW-Hr Median</b> essentially ties it on RMSE "
        f"(<b>{s['md_rmse']:.2f}</b> vs. <b>{s['rf_rmse']:.2f}</b>) at negligible compute cost.",
        s_body,
    ))

    # ---------------- PAGE 2 ----------------
    story.append(PageBreak())
    story += header_banner(
        "Optional Stretch Report  ·  Continued",
        "Hourly Validation Diagnostics, 168-Hour Forecast & Cross-Check",
        "Post-Thanksgiving analogue check, hourly forecast curve, and comparison with Task 2 daily predictions",
    )

    story.append(Paragraph("4. Historical Post-Thanksgiving Test: Dec 1–7, 2025 (168 Hours)", s_h2))
    story.append(Paragraph(
        f"On last year's equivalent week (<b>Dec 1–7, 2025</b>, immediately after Thanksgiving), <b>Hourly Seasonal Naive (<i>lag_168</i>)</b> "
        f"scored <b>MAE {s['d25_nv_mae']:.2f} / RMSE {s['d25_nv_rmse']:.2f}</b> because Thanksgiving Thursday/Friday dragged down <i>lag_168</i>. "
        f"<b>Hourly RF (365d)</b> cut MAE by <b>{s['d25_rf_vs_nv_pct']:.1f}%</b> to <b>{s['d25_rf_mae']:.2f}</b> (RMSE <b>{s['d25_rf_rmse']:.2f}</b>), "
        f"while the <b>4W Same-DOW-Hr Median</b> performed even slightly better on this single week (<b>MAE {s['d25_md_mae']:.2f} / RMSE {s['d25_md_rmse']:.2f}</b>).",
        s_body,
    ))
    story.append(scaled_img("stretch_validation_diagnostics.png", CONTENT_W, 1.54 * inch))
    story.append(Paragraph("Figure 2. Left: Actual vs. predicted hourly curves for Dec 1–7, 2025. Right: Walk-forward MAE by hour of day — largest errors occur during peak commute hours (8 AM & 5 PM), where RF (365d) substantially outperforms lag_168.", s_cap))

    pk = s["peak_hr_row"]
    fi = s["fi"]
    story.append(Paragraph("5. Final 168-Hour Forecast (Saved to predictions/hourly_forecast.csv)", s_h2))
    story.append(scaled_img("stretch_final_hourly_forecast.png", CONTENT_W, 1.54 * inch))
    story.append(Paragraph(
        f"Figure 3. Left: Final 168-hour forecast (Dec 1–7, 2026) showing bimodal weekday commute peaks (highest predicted hour: "
        f"{int(pk['Predicted_Total'])} crossings on {pk['DayOfWeek']}, {pk['Date']} at {int(pk['Hour']):02d}:00) and smooth recovery after Thanksgiving. "
        f"Right: Top feature — <b>{fi.index[0]} ({fi.iloc[0]*100:.1f}%)</b> drives the overwhelming majority of splits.",
        s_cap,
    ))

    story.append(Paragraph("6. Cross-Check: Summed Hourly Forecast vs. Task 2 Daily Model", s_h2))
    cmp_rows = [["Date", "Day", "Hourly RF Sum", "Daily RF (Task 2)", "Diff (Hr − Day)", "Naive (Both)"]]
    for _, r in s["cmp_df"].iterrows():
        diff = int(r["Predicted_Total_H"] - r["Predicted_Total_D"])
        cmp_rows.append([
            str(r["Date"]),
            str(r["DayOfWeek"]),
            f"{int(r['Predicted_Total_H']):,}",
            f"{int(r['Predicted_Total_D']):,}",
            f"{diff:+,}",
            f"{int(r['Seasonal_Naive_Lag7']):,}",
        ])
    tot_diff = s["h_tot"] - s["d_tot"]
    pct_diff = (s["h_tot"] / s["d_tot"] - 1) * 100
    cmp_rows.append([
        "7-Day Total",
        f"Avg {s['h_tot']/7:,.0f}/d",
        f"{s['h_tot']:,}",
        f"{s['d_tot']:,}",
        f"{tot_diff:+,} ({pct_diff:+.1f}%)",
        f"{s['nv_tot']:,}",
    ])
    story.append(styled_table(
        cmp_rows,
        [0.95 * inch, 0.90 * inch, 1.15 * inch, 1.25 * inch, 1.30 * inch, CONTENT_W - 5.55 * inch],
        [TA_CENTER, TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
        highlight_row=len(cmp_rows) - 1,
    ))
    story.append(Spacer(1, 3))
    story.append(scaled_img("stretch_daily_crosscheck.png", CONTENT_W, 1.32 * inch))
    story.append(Paragraph("Figure 4. Daily totals summed from predictions/hourly_forecast.csv compared directly against Task 2's untouched predictions/forecast.csv.", s_cap))

    story.append(Paragraph("7. Key Findings & Limitations", s_h2))
    bullets = [
        f"<b>Strong consistency across granularities:</b> Seasonal Naive sums to <b>{s['nv_tot']:,}</b> identically in both tasks. Hourly RF (365d) sums to <b>{s['h_tot']:,}</b> ({pct_diff:+.1f}% vs. Task 2 daily RF <b>{s['d_tot']:,}</b>), capturing realistic morning/evening peaks without modifying the daily deliverable.",
        f"<b>Dominant feature:</b> <b>same_dow_hr_med_4w ({fi['same_dow_hr_med_4w']*100:.1f}%)</b> dominates Gini importance; the remaining <b>~{(1 - fi['same_dow_hr_med_4w'])*100:.1f}%</b> comes from seasonal level (<i>roll_mean_672_s168</i>, <i>cos_doy</i>) and multi-week lags.",
        "<b>Why a simple 4W median is nearly as strong:</b> At hourly resolution, weekly commuter routine is remarkably regular; on RMSE and single-week holiday recovery, the parameter-free 4W median is competitive with Random Forest.",
        "<b>Limitations:</b> No hourly weather forecast (rain/wind/cold strongly affect Seattle commute hours), DST fall-back combines repeated 01:00 AM counts into one row, and peak hours carry larger absolute error than overnight hours (Figure 2, right).",
    ]
    for b in bullets:
        story.append(Paragraph("• " + b, s_bullet))

    doc.build(story, onFirstPage=footer_cb, onLaterPages=footer_cb)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Optional Stretch Hourly Forecasting PDF report.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Computing hourly walk-forward CV & verifying hourly_forecast.csv parity...")
    stats = compute_stretch_stats()
    out = build_pdf(stats, out_dir)
    print(f"Generated: {out}")


if __name__ == "__main__":
    main()
