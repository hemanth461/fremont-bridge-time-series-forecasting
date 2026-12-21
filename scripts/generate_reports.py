"""Generate Task 1 and Task 2 two-page PDF reports using ReportLab.

All statistics, metrics, tables, and forecast values are computed dynamically
from `data/bicycle_counts.csv` and `predictions/forecast.csv` using Pandas,
NumPy, and Scikit-learn. Narrative explanations are written directly in Python
(no LLM API or external network calls). Charts are embedded directly from
`reports/figures/` as saved by the executed Jupyter notebooks.

Usage (from repository root):
    python scripts/generate_reports.py
    python scripts/generate_reports.py --output-dir path/to/preview_dir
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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------
# Repository-relative paths (portable across machines)
# ------------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "bicycle_counts.csv"
PRED_PATH = REPO_ROOT / "predictions" / "forecast.csv"
FIG_DIR = REPO_ROOT / "reports" / "figures"
DEFAULT_OUT_DIR = REPO_ROOT / "reports"

# Shared constants matching notebooks/task1_eda.ipynb & task2_forecasting.ipynb
STUDY_START = "2023-01-01"
STUDY_END = "2026-11-30 23:59:59"
DST_SPRING_HOURS = pd.to_datetime([
    "2023-03-12 02:00:00",
    "2024-03-10 02:00:00",
    "2025-03-09 02:00:00",
    "2026-03-08 02:00:00",
])
US_HOLIDAYS = pd.to_datetime([
    # 2023
    "2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19",
    "2023-07-04", "2023-09-04", "2023-11-10", "2023-11-23", "2023-11-24", "2023-12-24", "2023-12-25",
    # 2024
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19",
    "2024-07-04", "2024-09-02", "2024-11-11", "2024-11-28", "2024-11-29", "2024-12-24", "2024-12-25",
    # 2025
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19",
    "2025-07-04", "2025-09-01", "2025-11-11", "2025-11-27", "2025-11-28", "2025-12-24", "2025-12-25",
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19",
    "2026-07-04", "2026-09-07", "2026-11-11", "2026-11-26", "2026-11-27", "2026-12-24", "2026-12-25",
])
FEATURE_COLS = [
    "dow", "is_weekend", "month", "sin_doy", "cos_doy",
    "is_holiday", "lag7_is_holiday",
    "lag_7", "lag_14", "lag_21", "lag_28",
    "same_dow_med_4w", "roll_mean_7_s7", "roll_mean_28_s7", "roll_std_28_s7",
]

# ------------------------------------------------------------------------------
# Visual styling palette & ReportLab styles
# ------------------------------------------------------------------------------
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
s_note = ParagraphStyle("note", parent=s_body, fontSize=7.1, textColor=MUTED, spaceAfter=2.5)
s_bullet = ParagraphStyle("bullet", fontName="Helvetica", fontSize=7.3, leading=9.4, textColor=TEXT, leftIndent=9, firstLineIndent=-6.5, spaceAfter=1.4)
s_cap = ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=6.5, leading=8.0, textColor=MUTED, alignment=TA_CENTER, spaceBefore=1.2, spaceAfter=2.5)
s_kpi_val = ParagraphStyle("kpi_val", fontName="Helvetica-Bold", fontSize=11.5, leading=13.2, textColor=NAVY, alignment=TA_CENTER)
s_kpi_lbl = ParagraphStyle("kpi_lbl", fontName="Helvetica", fontSize=6.3, leading=7.8, textColor=MUTED, alignment=TA_CENTER)
s_tbl = ParagraphStyle("tbl", fontName="Helvetica", fontSize=6.8, leading=8.4, textColor=TEXT)
s_tbl_h = ParagraphStyle("tbl_h", fontName="Helvetica-Bold", fontSize=6.8, leading=8.4, textColor=colors.white)


def scaled_img(name: str, max_w: float, max_h: float) -> RLImage:
    p = FIG_DIR / name
    if not p.exists():
        raise FileNotFoundError(
            f"Missing figure '{p}'. Run both notebooks first to populate reports/figures/."
        )
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return RLImage(str(p), width=iw * ratio, height=ih * ratio)


def kpi_strip(items: list[tuple[str, str]]) -> Table:
    col_w = CONTENT_W / len(items)
    vals = [Paragraph(v, s_kpi_val) for v, _ in items]
    lbls = [Paragraph(l, s_kpi_lbl) for _, l in items]
    t = Table([vals, lbls], colWidths=[col_w] * len(items))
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


def styled_table(
    data: list[list[str]],
    col_widths: list[float],
    alignments: list[int] | None = None,
    highlight_row: int | None = None,
) -> Table:
    rows = []
    for r_i, row in enumerate(data):
        styled = []
        for c_i, cell in enumerate(row):
            align = alignments[c_i] if alignments else TA_LEFT
            is_bold = r_i == 0 or (highlight_row is not None and r_i == highlight_row)
            st = ParagraphStyle(
                f"t_{r_i}_{c_i}",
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


def footer_cb(doc_label: str):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN, 0.34 * inch, PAGE_W - MARGIN, 0.34 * inch)
        canvas.setFont("Helvetica", 6.8)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN, 0.21 * inch, f"Fremont Bridge Traffic Analysis & Forecasting  |  {doc_label}")
        canvas.drawRightString(PAGE_W - MARGIN, 0.21 * inch, f"Page {doc.page} of 2")
        canvas.restoreState()
    return draw


# ------------------------------------------------------------------------------
# Task 1 Dynamic Calculations (mirrors notebooks/task1_eda.ipynb)
# ------------------------------------------------------------------------------
def compute_task1_stats() -> dict:
    df_raw = pd.read_csv(DATA_PATH)
    date_col, total_col, west_col, east_col = df_raw.columns

    non_plain = df_raw[total_col].dropna()[
        ~df_raw[total_col].dropna().astype(str).str.match(r"^\d+(\.\d+)?$")
    ]

    df_all = df_raw.copy()
    df_all["Date"] = pd.to_datetime(df_all[date_col], format="%m/%d/%Y %I:%M:%S %p")
    df_all["Total"] = pd.to_numeric(df_all[total_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df_all["West"] = pd.to_numeric(df_all[west_col], errors="coerce")
    df_all["East"] = pd.to_numeric(df_all[east_col], errors="coerce")

    # 14-year DST spring-forward verification (2013-2026)
    dst_confirmed = 0
    for yr in range(2013, 2027):
        mar = pd.date_range(f"{yr}-03-01", f"{yr}-03-14", freq="D")
        target_ts = mar[mar.dayofweek == 6][1] + pd.Timedelta(hours=2)
        m = df_all[df_all["Date"] == target_ts]
        if len(m) == 1 and bool(m["Total"].isna().iloc[0]):
            dst_confirmed += 1

    df = (
        df_all[(df_all["Date"] >= STUDY_START) & (df_all["Date"] <= STUDY_END)][["Date", "Total", "West", "East"]]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    expected_hours = pd.date_range(STUDY_START, STUDY_END, freq="h")
    missing_ts = len(expected_hours.difference(pd.DatetimeIndex(df["Date"].unique())))
    valid = df[["Total", "West", "East"]].dropna()
    sum_mismatch = int(((valid["Total"] - (valid["West"] + valid["East"])).abs() > 0).sum())

    # Outage detection counts
    total_zeros_raw = int((df["Total"] == 0).sum())
    apr_outage_mask = (df["Date"] >= "2023-04-18 00:00:00") & (df["Date"] <= "2023-04-18 10:00:00")
    nov_outage_mask = (df["Date"] >= "2026-11-13 00:00:00") & (df["Date"] <= "2026-11-18 12:00:00")
    dst_mask = df["Date"].isin(DST_SPRING_HOURS)

    # Sensitivity check on Apr 18, 2023
    apr18_zero_sum = float(df[df["Date"].dt.date == pd.Timestamp("2023-04-18").date()]["Total"].sum())
    lin_tmp = df.copy()
    lin_tmp["Total"] = lin_tmp["Total"].interpolate(method="linear")
    apr18_lin_sum = float(lin_tmp[lin_tmp["Date"].dt.date == pd.Timestamp("2023-04-18").date()]["Total"].sum())

    # Apply Task 1 cleaning strategy
    df_clean = df.copy()
    df_clean.loc[dst_mask, ["Total", "West", "East"]] = 0.0

    apr_ref = df_clean[
        (df_clean["Date"] >= "2023-03-21")
        & (df_clean["Date"] <= "2023-05-16")
        & (df_clean["Date"].dt.dayofweek == 1)
        & (df_clean["Date"].dt.date != pd.Timestamp("2023-04-18").date())
    ]
    apr_med = apr_ref.groupby(apr_ref["Date"].dt.hour)[["West", "East"]].median()
    for idx in df_clean[apr_outage_mask].index:
        hr = df_clean.loc[idx, "Date"].hour
        df_clean.loc[idx, "West"] = apr_med.loc[hr, "West"]
        df_clean.loc[idx, "East"] = apr_med.loc[hr, "East"]
        df_clean.loc[idx, "Total"] = df_clean.loc[idx, "West"] + df_clean.loc[idx, "East"]

    nov_ref = df_clean[
        (df_clean["Date"] >= "2026-10-16")
        & (df_clean["Date"] <= STUDY_END)
        & (~nov_outage_mask)
        & (~df_clean["Date"].dt.date.isin([pd.Timestamp("2026-11-26").date(), pd.Timestamp("2026-11-27").date()]))
    ]
    nov_med = nov_ref.groupby([nov_ref["Date"].dt.dayofweek, nov_ref["Date"].dt.hour])[["West", "East"]].median()
    for idx in df_clean[nov_outage_mask].index:
        dow = df_clean.loc[idx, "Date"].dayofweek
        hr = df_clean.loc[idx, "Date"].hour
        df_clean.loc[idx, "West"] = nov_med.loc[(dow, hr), "West"]
        df_clean.loc[idx, "East"] = nov_med.loc[(dow, hr), "East"]
        df_clean.loc[idx, "Total"] = df_clean.loc[idx, "West"] + df_clean.loc[idx, "East"]

    apr18_imp_sum = float(df_clean[df_clean["Date"].dt.date == pd.Timestamp("2023-04-18").date()]["Total"].sum())

    # Aggregate daily
    df_clean["Day"] = df_clean["Date"].dt.floor("D")
    daily = df_clean.groupby("Day")[["Total", "West", "East"]].sum().reset_index().rename(columns={"Day": "Date"})
    daily["Year"] = daily["Date"].dt.year
    daily["Month"] = daily["Date"].dt.month
    daily["MonthName"] = daily["Date"].dt.strftime("%b")
    daily["DOW"] = daily["Date"].dt.dayofweek
    daily["DayName"] = daily["Date"].dt.day_name()
    daily["IsWeekend"] = daily["DOW"] >= 5
    season_map = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
    daily["Season"] = daily["Month"].map(season_map)

    yoy_means = daily[daily["Month"] <= 11].groupby("Year")["Total"].mean()
    yoy_pct = yoy_means.pct_change() * 100

    wk_mean = float(daily[~daily["IsWeekend"]]["Total"].mean())
    we_mean = float(daily[daily["IsWeekend"]]["Total"].mean())
    dow_mean = daily.groupby("DayName")["Total"].mean()

    df_clean["Hour"] = df_clean["Date"].dt.hour
    df_clean["DayType"] = np.where(df_clean["Date"].dt.dayofweek >= 5, "Weekend", "Weekday")
    hp = df_clean.groupby(["DayType", "Hour"])["Total"].mean().unstack(0)

    season_means = daily.groupby("Season")["Total"].mean()
    month_means = daily.groupby("MonthName")["Total"].mean()

    q1, q3 = daily["Total"].quantile(0.25), daily["Total"].quantile(0.75)
    high_fence = float(q3 + 1.5 * (q3 - q1))
    top_day = daily.loc[daily["Total"].idxmax()]
    top_hour = df_clean.loc[df_clean["Total"].idxmax()]
    lowest_days = daily.nsmallest(3, "Total").reset_index(drop=True)

    # June 30 -> July 1, 2025 sidewalk reversal
    jun30 = daily[daily["Date"] == "2025-06-30"].iloc[0]
    jul01 = daily[daily["Date"] == "2025-07-01"].iloc[0]
    pre_shift = daily[daily["Date"] < "2025-07-01"]
    post_2026 = daily[daily["Year"] == 2026]

    nov25_mean = float(daily[(daily["Year"] == 2025) & (daily["Month"] == 11)]["Total"].mean())
    nov26_mean = float(daily[(daily["Year"] == 2026) & (daily["Month"] == 11)]["Total"].mean())

    tg_thu_26 = float(daily[daily["Date"] == "2026-11-26"]["Total"].iloc[0])
    tg_fri_26 = float(daily[daily["Date"] == "2026-11-27"]["Total"].iloc[0])

    return {
        "raw_rows": len(df_raw),
        "raw_min": df_all["Date"].min().strftime("%b %d, %Y").replace(" 0", " "),
        "raw_max": df_all["Date"].max().strftime("%b %d, %Y").replace(" 0", " "),
        "non_plain_count": len(non_plain),
        "non_plain_sample": str(non_plain.iloc[0]),
        "study_hours": len(df),
        "study_days": len(daily),
        "dup_rows": int(df.duplicated().sum()),
        "dup_ts": int(df["Date"].duplicated().sum()),
        "missing_ts": missing_ts,
        "non_null_rows": len(valid),
        "sum_mismatch": sum_mismatch,
        "dst_confirmed": dst_confirmed,
        "dst_hours": int(dst_mask.sum()),
        "apr_hours": int(apr_outage_mask.sum()),
        "nov_hours": int(nov_outage_mask.sum()),
        "other_zero_hours": total_zeros_raw - int(nov_outage_mask.sum()),
        "apr18_zero_sum": apr18_zero_sum,
        "apr18_lin_sum": apr18_lin_sum,
        "apr18_imp_sum": apr18_imp_sum,
        "nov12_22": int(df[df["Date"] == "2026-11-12 22:00:00"]["Total"].iloc[0]),
        "nov12_23": int(df[df["Date"] == "2026-11-12 23:00:00"]["Total"].iloc[0]),
        "nov18_13": int(df[df["Date"] == "2026-11-18 13:00:00"]["Total"].iloc[0]),
        "nov18_14": int(df[df["Date"] == "2026-11-18 14:00:00"]["Total"].iloc[0]),
        "mean_daily": float(daily["Total"].mean()),
        "median_daily": float(daily["Total"].median()),
        "q1_daily": float(q1),
        "q3_daily": float(q3),
        "high_fence": high_fence,
        "top_day_val": float(top_day["Total"]),
        "top_day_str": top_day["Date"].strftime("%A, %B %d, %Y").replace(" 0", " "),
        "top_hour_val": float(top_hour["Total"]),
        "top_hour_str": top_hour["Date"].strftime("%a, %b %d, %Y at %H:%M").replace(" 0", " "),
        "lowest_days": lowest_days,
        "yoy_means": yoy_means,
        "yoy_pct": yoy_pct,
        "wk_mean": wk_mean,
        "we_mean": we_mean,
        "wk_vs_we_pct": (wk_mean / we_mean - 1) * 100,
        "dow_mean": dow_mean,
        "wk_h8": float(hp.loc[8, "Weekday"]),
        "wk_h17": float(hp.loc[17, "Weekday"]),
        "we_h14": float(hp.loc[14, "Weekend"]),
        "summer_mean": float(season_means["Summer"]),
        "winter_mean": float(season_means["Winter"]),
        "summer_winter_ratio": float(season_means["Summer"] / season_means["Winter"]),
        "jul_mean": float(month_means["Jul"]),
        "dec_mean": float(month_means["Dec"]),
        "jun30_total": float(jun30["Total"]),
        "jun30_east_pct": float(jun30["East"] / jun30["Total"] * 100),
        "jul01_total": float(jul01["Total"]),
        "jul01_east_pct": float(jul01["East"] / jul01["Total"] * 100),
        "pre_east_min": float((pre_shift.groupby(pre_shift["Date"].dt.to_period("M"))["East"].sum() / pre_shift.groupby(pre_shift["Date"].dt.to_period("M"))["Total"].sum() * 100).min()),
        "pre_east_max": float((pre_shift.groupby(pre_shift["Date"].dt.to_period("M"))["East"].sum() / pre_shift.groupby(pre_shift["Date"].dt.to_period("M"))["Total"].sum() * 100).max()),
        "east_2026_min": float((post_2026.groupby(post_2026["Date"].dt.to_period("M"))["East"].sum() / post_2026.groupby(post_2026["Date"].dt.to_period("M"))["Total"].sum() * 100).min()),
        "east_2026_max": float((post_2026.groupby(post_2026["Date"].dt.to_period("M"))["East"].sum() / post_2026.groupby(post_2026["Date"].dt.to_period("M"))["Total"].sum() * 100).max()),
        "nov25_mean": nov25_mean,
        "nov26_mean": nov26_mean,
        "tg_thu_26": tg_thu_26,
        "tg_fri_26": tg_fri_26,
    }


# ------------------------------------------------------------------------------
# Task 2 Dynamic Calculations (mirrors notebooks/task2_forecasting.ipynb)
# ------------------------------------------------------------------------------
def compute_task2_stats() -> dict:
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
    outage_days = set(df.loc[outage_mask, "Date"].dt.floor("D").unique())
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

    daily = df.groupby(df["Date"].dt.floor("D"))["Total"].sum().reset_index()
    daily["IsOutageDay"] = daily["Date"].isin(outage_days)

    future_dates = pd.DataFrame({
        "Date": pd.date_range("2026-12-01", "2026-12-07", freq="D"),
        "Total": np.nan,
        "IsOutageDay": False,
    })
    d = pd.concat([daily, future_dates], ignore_index=True).sort_values("Date").reset_index(drop=True)
    d["dow"] = d["Date"].dt.dayofweek
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    d["month"] = d["Date"].dt.month
    d["doy"] = d["Date"].dt.dayofyear
    d["sin_doy"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    d["cos_doy"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    d["is_holiday"] = d["Date"].isin(US_HOLIDAYS).astype(int)
    d["lag7_is_holiday"] = (d["Date"] - pd.Timedelta(days=7)).isin(US_HOLIDAYS).astype(int)
    for lag in [7, 14, 21, 28]:
        d[f"lag_{lag}"] = d["Total"].shift(lag)
    d["same_dow_med_4w"] = d[["lag_7", "lag_14", "lag_21", "lag_28"]].median(axis=1)
    d["roll_mean_7_s7"] = d["Total"].shift(7).rolling(7).mean()
    d["roll_mean_28_s7"] = d["Total"].shift(7).rolling(28).mean()
    d["roll_std_28_s7"] = d["Total"].shift(7).rolling(28).std()

    def make_model(name: str):
        if name == "Random Forest":
            return RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=3, random_state=42)
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))

    def walk_forward_eval(origins, model_name: str, window_days: int | None):
        rows = []
        for origin in origins:
            test_df = d[
                (d["Date"] >= origin)
                & (d["Date"] <= origin + pd.Timedelta(days=6))
                & (d["Total"].notna())
                & (~d["IsOutageDay"])
            ]
            if test_df.empty:
                continue
            train_df = d[(d["Date"] < origin) & (d["Total"].notna()) & (~d["IsOutageDay"])].dropna(subset=FEATURE_COLS + ["Total"])
            if window_days is not None:
                train_df = train_df[train_df["Date"] >= origin - pd.Timedelta(days=window_days)]
            if model_name == "Seasonal Naive (lag_7)":
                preds = test_df["lag_7"].values
            elif model_name == "4W Same-DOW Median":
                preds = test_df["same_dow_med_4w"].values
            else:
                m = make_model(model_name)
                m.fit(train_df[FEATURE_COLS], train_df["Total"])
                preds = m.predict(test_df[FEATURE_COLS])
            for dt, yt, yp in zip(test_df["Date"], test_df["Total"], preds):
                rows.append({"Date": dt, "Actual": yt, "Predicted": yp})
        rdf = pd.DataFrame(rows)
        return (
            float(mean_absolute_error(rdf["Actual"], rdf["Predicted"])),
            float(root_mean_squared_error(rdf["Actual"], rdf["Predicted"])),
            len(rdf),
            rdf,
        )

    origins_12m = pd.date_range("2025-12-01", "2026-11-23", freq="14D")
    configs = [
        ("Seasonal Naive (lag_7)", None, "N/A (baseline)"),
        ("4W Same-DOW Median", None, "28d lags (simple stat.)"),
        ("Random Forest", 180, "180d (6 mo)"),
        ("Random Forest", 365, "365d (1 yr)"),
        ("Random Forest", 730, "730d (2 yr)"),
        ("Random Forest", None, "Full history (Jan 2023+)"),
        ("Ridge", 365, "365d (1 yr)"),
        ("Ridge", 730, "730d (2 yr)"),
    ]
    cv_rows = []
    for mname, wdays, wlabel in configs:
        mae, rmse, n_days, _ = walk_forward_eval(origins_12m, mname, wdays)
        cv_rows.append({"Model": mname, "Window": wlabel, "Days": n_days, "MAE": mae, "RMSE": rmse})
    cv_df = pd.DataFrame(cv_rows)
    naive_mae = float(cv_df.loc[cv_df["Model"] == "Seasonal Naive (lag_7)", "MAE"].iloc[0])
    naive_rmse = float(cv_df.loc[cv_df["Model"] == "Seasonal Naive (lag_7)", "RMSE"].iloc[0])
    cv_df["MAE_pct"] = (cv_df["MAE"] / naive_mae - 1) * 100
    cv_df["RMSE_pct"] = (cv_df["RMSE"] / naive_rmse - 1) * 100
    cv_df = cv_df.sort_values("MAE").reset_index(drop=True)

    # Dec 1-7, 2025 historical analogue
    dec25_origin = [pd.Timestamp("2025-12-01")]
    d25_nv_mae, d25_nv_rmse, _, d25_nv = walk_forward_eval(dec25_origin, "Seasonal Naive (lag_7)", None)
    d25_rf_mae, d25_rf_rmse, _, d25_rf = walk_forward_eval(dec25_origin, "Random Forest", 365)
    d25_rg_mae, _, _, _ = walk_forward_eval(dec25_origin, "Ridge", 365)
    d25_md_mae, _, _, _ = walk_forward_eval(dec25_origin, "4W Same-DOW Median", None)

    dec4_actual = float(d25_nv.loc[d25_nv["Date"] == "2025-12-04", "Actual"].iloc[0])
    dec4_naive = float(d25_nv.loc[d25_nv["Date"] == "2025-12-04", "Predicted"].iloc[0])
    dec4_rf = float(d25_rf.loc[d25_rf["Date"] == "2025-12-04", "Predicted"].iloc[0])

    # Final model trained strictly on Dec 1, 2025 - Nov 30, 2026 (valid observed days)
    final_train = d[(d["Date"] >= "2025-12-01") & (d["Date"] <= "2026-11-30") & (~d["IsOutageDay"])].dropna(subset=FEATURE_COLS + ["Total"])
    rf_final = make_model("Random Forest")
    rf_final.fit(final_train[FEATURE_COLS], final_train["Total"])
    fi = pd.Series(rf_final.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    # Recompute forecast and verify exact agreement with saved predictions/forecast.csv
    future_df = d[(d["Date"] >= "2026-12-01") & (d["Date"] <= "2026-12-07")]
    recomp_rf = np.round(rf_final.predict(future_df[FEATURE_COLS])).astype(int)
    fc_csv = pd.read_csv(PRED_PATH)
    if not np.array_equal(recomp_rf, fc_csv["Predicted_Total"].to_numpy(dtype=int)):
        raise ValueError(
            f"Recomputed RF forecast {recomp_rf.tolist()} does not match "
            f"predictions/forecast.csv {fc_csv['Predicted_Total'].tolist()}!"
        )

    # Historical Nov -> Dec seasonal drops (2023-2025)
    m_avg = daily.groupby([daily["Date"].dt.year, daily["Date"].dt.month])["Total"].mean()
    dec_drops = [(m_avg[(yr, 12)] / m_avg[(yr, 11)] - 1) * 100 for yr in [2023, 2024, 2025]]

    # Nov 2026 mean (cleaned) for sanity check
    nov26_avg = float(daily[(daily["Date"] >= "2026-11-01") & (daily["Date"] <= "2026-11-30")]["Total"].mean())
    tg_thu = float(daily[daily["Date"] == "2026-11-26"]["Total"].iloc[0])
    tg_fri = float(daily[daily["Date"] == "2026-11-27"]["Total"].iloc[0])

    return {
        "daily_rows": len(daily),
        "outage_days_count": len(outage_days),
        "cv_df": cv_df,
        "naive_mae": naive_mae,
        "naive_rmse": naive_rmse,
        "rf365_mae": float(cv_df.loc[(cv_df["Model"] == "Random Forest") & (cv_df["Window"] == "365d (1 yr)"), "MAE"].iloc[0]),
        "rf365_rmse": float(cv_df.loc[(cv_df["Model"] == "Random Forest") & (cv_df["Window"] == "365d (1 yr)"), "RMSE"].iloc[0]),
        "rf365_mae_pct": float(cv_df.loc[(cv_df["Model"] == "Random Forest") & (cv_df["Window"] == "365d (1 yr)"), "MAE_pct"].iloc[0]),
        "rf365_rmse_pct": float(cv_df.loc[(cv_df["Model"] == "Random Forest") & (cv_df["Window"] == "365d (1 yr)"), "RMSE_pct"].iloc[0]),
        "cv_days": int(cv_df["Days"].iloc[0]),
        "d25_nv_mae": d25_nv_mae,
        "d25_nv_rmse": d25_nv_rmse,
        "d25_rf_mae": d25_rf_mae,
        "d25_rf_rmse": d25_rf_rmse,
        "d25_rf_vs_nv_pct": (d25_rf_mae / d25_nv_mae - 1) * 100,
        "d25_rg_mae": d25_rg_mae,
        "d25_md_mae": d25_md_mae,
        "dec4_actual": dec4_actual,
        "dec4_naive": dec4_naive,
        "dec4_rf": dec4_rf,
        "final_train_rows": len(final_train),
        "fi": fi,
        "forecast_df": fc_csv,
        "dec_drop_min": abs(max(dec_drops)),
        "dec_drop_max": abs(min(dec_drops)),
        "nov26_avg": nov26_avg,
        "tg_thu": tg_thu,
        "tg_fri": tg_fri,
    }


# ------------------------------------------------------------------------------
# Report 1: Task 1 Insights & Missing-Value Report (2 pages)
# ------------------------------------------------------------------------------
def build_task1_pdf(t1: dict, out_dir: Path) -> Path:
    out = out_dir / "task1_insights.pdf"
    doc = SimpleDocTemplate(
        str(out), pagesize=letter,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=0.36 * inch, bottomMargin=0.42 * inch,
        title="Task 1: Fremont Bridge Bicycle Traffic — EDA & Insights",
    )
    story = []
    story += header_banner(
        "Data Science Campus Drive  ·  Task 1 Insights Report",
        "Fremont Bridge Bicycle Traffic: Exploratory Data Analysis",
        f"Study Period: January 1, 2023 – November 30, 2026  |  {t1['study_hours']:,} Hourly Readings ({t1['study_days']:,} Days)  |  Seattle Open Data Portal",
    )

    yoy26 = t1["yoy_pct"].loc[2026]
    story.append(kpi_strip([
        (f"{t1['mean_daily']:,.0f} / day", f"Mean Daily Crossings<br/>(Median: {t1['median_daily']:,.0f})"),
        (f"+{t1['wk_vs_we_pct']:.1f}%", f"Weekday vs. Weekend<br/>({t1['wk_mean']:,.0f} vs. {t1['we_mean']:,.0f} / day)"),
        (f"{t1['summer_winter_ratio']:.2f}x", f"Summer vs. Winter<br/>({t1['summer_mean']:,.0f} vs. {t1['winter_mean']:,.0f} / day)"),
        (f"{yoy26:+.1f}% YoY", f"Jan–Nov 2026 vs. 2025<br/>({t1['yoy_means'].loc[2026]:,.0f} vs. {t1['yoy_means'].loc[2025]:,.0f} / day)"),
        (f"{t1['apr_hours'] + t1['nov_hours']} hrs", f"Flagged Outage Period<br/>({t1['apr_hours']} NaN + {t1['nov_hours']} likely silent 0s)"),
    ]))
    story.append(Spacer(1, 4))

    story.append(Paragraph("1. Dataset Overview & Data Quality Audit", s_h2))
    story.append(Paragraph(
        f"The raw City of Seattle CSV contains <b>{t1['raw_rows']:,} hourly records</b> ({t1['raw_min']} – {t1['raw_max']}) with four columns: "
        "<b>Date</b>, <b>Total</b>, <b>West sidewalk</b>, and <b>East sidewalk</b>. Filtering to the study period "
        f"(<b>Jan 1, 2023 – Nov 30, 2026</b>) yields exactly <b>{t1['study_hours']:,} hourly rows</b> with <b>{t1['dup_rows']} duplicate rows</b>, "
        f"<b>{t1['dup_ts']} duplicate timestamps</b>, and <b>{t1['missing_ts']} missing timestamps</b> on a complete hourly calendar grid. "
        f"The raw <i>Total</i> column loaded as text because {t1['non_plain_count']} historical pre-2023 counts exceeded 999 and included thousands commas "
        f"(e.g., '{t1['non_plain_sample']}'); after stripping commas and converting to numeric, <b>Total = West + East</b> matches with {t1['sum_mismatch']} discrepancies "
        f"across all {t1['non_null_rows']:,} non-null rows.",
        s_body,
    ))

    story.append(Paragraph("2. Missing-Value Investigation & Handling Strategy (No Blind Zero-Filling)", s_h2))
    story.append(Paragraph(
        "Checking only <i>NaN</i> counts misses likely silent sensor outages logged as zeros. Combining explicit <i>NaN</i> inspection with "
        "consecutive-zero run detection revealed <b>four distinct categories</b> requiring tailored treatment:",
        s_body,
    ))
    story.append(styled_table(
        [
            ["Issue Detected", "Window / Timestamps", "Hours", "Handling Strategy", "Rationale"],
            [
                "DST spring-forward\n(non-existent hour)",
                "Mar 12 2023, Mar 10 2024,\nMar 9 2025, Mar 8 2026 (02:00)",
                str(t1["dst_hours"]),
                "Set to 0",
                f"Confirmed {t1['dst_confirmed']}/14 years (2013–2026) store 02:00 as NaN placeholder; hour never occurred.",
            ],
            [
                "Explicit NaN outage\n(sensor offline)",
                "Apr 18, 2023\n(00:00 – 10:00, Tue)",
                str(t1["apr_hours"]),
                "Same-weekday/hour median\n(±4 surrounding Tuesdays)",
                f"Preserves AM commute peak; zeroing gives {t1['apr18_zero_sum']:,.0f} & linear interp. gives {t1['apr18_lin_sum']:,.0f} vs. {t1['apr18_imp_sum']:,.0f} imputed.",
            ],
            [
                "Likely silent outage\n(logged as 0, not NaN)",
                "Nov 13, 2026 00:00 –\nNov 18, 2026 12:00",
                str(t1["nov_hours"]),
                "Re-flag NaN; impute using\nvalid Oct–Nov 2026 medians",
                f"Unusually long zero run across weekday/peak commute hours; abrupt drop ({t1['nov12_22']}→{t1['nov12_23']}) & recovery ({t1['nov18_13']}→{t1['nov18_14']}).",
            ],
            [
                "Overnight & holiday\nzero-count hours",
                "Mostly 00:00–05:00 &\nThanksgiving/Christmas nights",
                str(t1["other_zero_hours"]),
                "Keep as 0",
                "Genuine low-traffic hours (early morning or winter holiday overnights), not outages.",
            ],
        ],
        [1.22 * inch, 1.56 * inch, 0.44 * inch, 1.62 * inch, CONTENT_W - 4.84 * inch],
        [TA_LEFT, TA_LEFT, TA_CENTER, TA_LEFT, TA_LEFT],
    ))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        "<i>Fall-back DST note:</i> November clock-repeat Sundays show no duplicate 01:00 rows; the repeated hour is summed into the single 01:00 row. "
        "For Task 2 forecasting, outages are imputed strictly with <b>past-only</b> medians to prevent future data leakage.",
        s_note,
    ))
    story.append(scaled_img("t1_missing_treatment.png", CONTENT_W, 1.85 * inch))
    story.append(Paragraph(
        f"Figure 1. Left: On Tuesday, Apr 18, 2023, linear interpolation misses the 8 AM commute peak; same-weekday/hour median restores it. "
        f"Right: Detecting and imputing the likely silent {t1['nov_hours']}-hour sensor outage (Nov 13–18, 2026 — prolonged consecutive zeros across weekday/peak commuting hours, followed by an abrupt recovery) prevents severe distortion before Dec 2026.",
        s_cap,
    ))

    low0 = t1["lowest_days"].iloc[0]
    story.append(Paragraph("3. Daily Traffic Trend & Year-over-Year Growth", s_h2))
    story.append(Paragraph(
        f"Across all {t1['study_days']:,} days, daily crossings averaged <b>{t1['mean_daily']:,.1f}</b> (median <b>{t1['median_daily']:,.1f}</b>; "
        f"IQR <b>{t1['q1_daily']:,.0f} – {t1['q3_daily']:,.0f}</b>), ranging from <b>{low0['Total']:,.0f}</b> ({low0['Date'].strftime('%b %d, %Y').replace(' 0', ' ')}) "
        f"to <b>{t1['top_day_val']:,.0f}</b> ({t1['top_day_str']} — the lone high IQR outlier above {t1['high_fence']:,.0f}). "
        "Because 2026 ends in November, apples-to-apples <b>Jan–Nov means</b> show accelerating growth: "
        f"<b>{t1['yoy_means'].loc[2023]:,.1f}</b> (2023) → <b>{t1['yoy_means'].loc[2024]:,.1f}</b> (2024, {t1['yoy_pct'].loc[2024]:+.1f}%) → "
        f"<b>{t1['yoy_means'].loc[2025]:,.1f}</b> (2025, {t1['yoy_pct'].loc[2025]:+.1f}%) → <b>{t1['yoy_means'].loc[2026]:,.1f}</b> (2026, <b>{yoy26:+.1f}%</b>). "
        "Seattle's open-data feed is now titled the <i>Combined Bicycle and Scooter Counter</i>, consistent with rising total counts.",
        s_body,
    ))
    story.append(scaled_img("t1_daily_timeseries.png", CONTENT_W, 1.85 * inch))
    story.append(Paragraph("Figure 2. Daily Total crossings with 30-day rolling average (Jan 2023 – Nov 2026). Strong annual seasonality and a clear upward level shift in 2026 are visible.", s_cap))

    # ---------------- PAGE 2 ----------------
    story.append(PageBreak())
    story += header_banner(
        "Task 1 Insights Report  ·  Continued",
        "Temporal Patterns, Structural Shift & Unusual Observations",
        "Understanding commuting behavior, seasonality, and data shifts that directly inform Task 2 forecasting",
    )

    story.append(Paragraph("4. Major Structural Shift: July 1, 2025 Sidewalk Reversal", s_h2))
    story.append(Paragraph(
        f"Inspecting individual sidewalks uncovered a sharp overnight reversal: from Jan 2023 through <b>June 30, 2025</b>, "
        f"East sidewalk consistently carried <b>{t1['pre_east_min']:.0f}–{t1['pre_east_max']:.0f}%</b> of monthly crossings (West carried the majority). "
        f"On <b>July 1, 2025</b>, East jumped overnight from <b>{t1['jun30_east_pct']:.1f}%</b> to <b>{t1['jul01_east_pct']:.1f}%</b> while Total stayed smooth "
        f"(<b>{t1['jun30_total']:,.0f} → {t1['jul01_total']:,.0f}</b>), strongly indicating a sidewalk reassignment or sensor-channel swap. "
        f"In 2026, East stabilized at <b>{t1['east_2026_min']:.0f}–{t1['east_2026_max']:.0f}%</b>. "
        "<b>Implication:</b> Modeling only the combined <b>Total</b> column (as required in Task 2) cleanly eliminates this discontinuity.",
        s_body,
    ))
    story.append(scaled_img("t1_sidewalk_shift.png", CONTENT_W, 1.78 * inch))
    story.append(Paragraph("Figure 3. Monthly average daily counts by sidewalk (top) and East sidewalk share (bottom). The abrupt July 1, 2025 reversal leaves Total unaffected.", s_cap))

    story.append(Paragraph("5. Weekday vs. Weekend & Hourly Commute Signature", s_h2))
    story.append(scaled_img("t1_weekday_weekend.png", CONTENT_W, 1.38 * inch))
    story.append(Paragraph("Figure 4. Mean daily crossings by day of week with 95% CI (left) and Weekday vs. Weekend distribution (right).", s_cap))
    story.append(scaled_img("t1_hourly_patterns.png", CONTENT_W, 1.44 * inch))
    story.append(Paragraph(
        f"Figure 5. Weekday bimodal commute peaks (8 AM: {t1['wk_h8']:.1f}; 5 PM: {t1['wk_h17']:.1f}) vs. Weekend midday leisure peak "
        f"(2 PM: {t1['we_h14']:.1f}), plus Day × Hour intensity heatmap.",
        s_cap,
    ))

    story.append(Paragraph("6. Monthly & Seasonal Trends", s_h2))
    story.append(scaled_img("t1_monthly_seasonal.png", CONTENT_W, 1.42 * inch))
    story.append(Paragraph(
        f"Figure 6. Monthly mean daily crossings by year (left) and Year × Month heatmap (right). "
        f"Peak: July ({t1['jul_mean']:,.0f}/day); trough: December ({t1['dec_mean']:,.0f}/day, 2023–2025).",
        s_cap,
    ))

    low1, low2 = t1["lowest_days"].iloc[1], t1["lowest_days"].iloc[2]
    dm = t1["dow_mean"]
    story.append(Paragraph("7. Key Unusual Observations & Implications for Task 2", s_h2))
    bullets = [
        f"<b>Midweek commuter core:</b> Tue–Thu average <b>{dm['Thursday']:,.0f} – {dm['Tuesday']:,.0f}</b>/day (Wed: {dm['Wednesday']:,.0f}), well above Monday (<b>{dm['Monday']:,.0f}</b>), Friday (<b>{dm['Friday']:,.0f}</b>), Saturday (<b>{dm['Saturday']:,.0f}</b>), and Sunday (<b>{dm['Sunday']:,.0f}</b>). Weekday traffic is <b>{t1['wk_vs_we_pct']:.1f}% higher</b> than weekend traffic.",
        f"<b>Extreme highs & lows:</b> Top single hour reached <b>{t1['top_hour_val']:,.0f}</b> crossings ({t1['top_hour_str']}); top day was <b>{t1['top_day_val']:,.0f}</b> ({t1['top_day_str']}). Lowest days are winter holidays/storms: {low0['Date'].strftime('%b %d, %Y')} (<b>{low0['Total']:,.0f}</b>), {low1['Date'].strftime('%b %d, %Y')} (<b>{low1['Total']:,.0f}</b>), and {low2['Date'].strftime('%b %d, %Y')} (<b>{low2['Total']:,.0f}</b>).",
        f"<b>Thanksgiving distortion directly hits Dec 3–4, 2026:</b> In 2026, Thanksgiving (<b>Nov 26: {t1['tg_thu_26']:,.0f}</b>) and Black Friday (<b>Nov 27: {t1['tg_fri_26']:,.0f}</b>) dropped sharply—meaning a Seasonal Naive (<i>lag_7</i>) baseline under-predicts Dec 3–4.",
        f"<b>2026 level shift informs training window:</b> Every single month in 2026 outperformed 2023–2025 (e.g., Nov 2026 mean <b>{t1['nov26_mean']:,.0f}</b> vs. Nov 2025 <b>{t1['nov25_mean']:,.0f}</b>), motivating recent-window validation (e.g., 365 days vs. full history) in Task 2.",
    ]
    for b in bullets:
        story.append(Paragraph("• " + b, s_bullet))

    doc.build(story, onFirstPage=footer_cb("Task 1: Exploratory Data Analysis"), onLaterPages=footer_cb("Task 1: Exploratory Data Analysis"))
    return out


# ------------------------------------------------------------------------------
# Report 2: Task 2 Technical Forecasting Report (2 pages)
# ------------------------------------------------------------------------------
def build_task2_pdf(t1: dict, t2: dict, out_dir: Path) -> Path:
    out = out_dir / "task2_forecasting_report.pdf"
    doc = SimpleDocTemplate(
        str(out), pagesize=letter,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=0.36 * inch, bottomMargin=0.42 * inch,
        title="Task 2: Fremont Bridge Daily Traffic Forecasting Report",
    )
    fc = t2["forecast_df"]
    rf_tot = int(fc["Predicted_Total"].sum())
    rf_avg = float(fc["Predicted_Total"].mean())
    nv_tot = int(fc["Seasonal_Naive_Lag7"].sum())
    nv_avg = float(fc["Seasonal_Naive_Lag7"].mean())
    md_tot = int(fc["Same_DOW_Median_4W"].sum())
    md_avg = float(fc["Same_DOW_Median_4W"].mean())
    rg_tot = int(fc["Ridge_365d_Benchmark"].sum())
    rg_avg = float(fc["Ridge_365d_Benchmark"].mean())

    story = []
    story += header_banner(
        "Data Science Campus Drive  ·  Task 2 Technical Forecasting Report",
        "7-Day Daily Bicycle Traffic Forecast (Dec 1 – Dec 7, 2026)",
        "Target: Total Crossings Only  |  Model: Random Forest Regressor (365-Day Window)  |  Chronological Walk-Forward CV",
    )

    story.append(kpi_strip([
        (f"{t2['rf365_mae']:.1f}", "RF (365d) Walk-Forward<br/>MAE (Crossings/Day)"),
        (f"{t2['rf365_mae_pct']:.1f}%", f"MAE Improvement vs.<br/>Seasonal Naive ({t2['naive_mae']:.1f})"),
        (f"{t2['rf365_rmse']:.1f}", f"RF (365d) Walk-Forward<br/>RMSE (vs. {t2['naive_rmse']:,.1f})"),
        ("365 Days", "Optimal Training Window<br/>(Full Cycle, 2025–26 Level)"),
        (f"{rf_tot:,}", f"Forecasted 7-Day Total<br/>(Avg: {rf_avg:,.0f} / day)"),
    ]))
    story.append(Spacer(1, 4))

    story.append(Paragraph("1. Problem Setup & Leakage-Free Preprocessing", s_h2))
    story.append(Paragraph(
        "<b>Objective:</b> Forecast daily <b>Total</b> bicycle crossings for <b>December 1–7, 2026</b> using <b>only the Total column</b> "
        "(West and East sidewalks discarded immediately on load to comply with instructions and avoid the July 2025 sidewalk reversal). "
        f"Data spans <b>Jan 1, 2023 – Nov 30, 2026</b> ({t1['study_hours']:,} hourly rows aggregated to <b>{t2['daily_rows']:,} daily totals</b>).",
        s_body,
    ))
    story.append(Paragraph(
        f"<b>Strict Leakage Prevention:</b> (1) The {t1['dst_hours']} DST spring-forward hours (Mar 2023–2026, 02:00) are set to <b>0</b>. "
        f"(2) The explicit <b>Apr 18, 2023</b> sensor outage ({t1['apr_hours']} NaN hours) and the <b>Nov 13–18, 2026</b> likely silent sensor outage ({t1['nov_hours']} consecutive zeros across weekday and peak commuting hours, followed by an abrupt recovery) are imputed "
        "using the median of the <b>preceding 4 valid matching weekday/hour slots</b> (strictly past-only). "
        f"(3) All {t2['outage_days_count']} partially/fully imputed outage days are <b>flagged and excluded from model fitting and MAE/RMSE scoring</b> "
        "so validation reflects only genuine observations.",
        s_body,
    ))

    story.append(Paragraph("2. Feature Engineering (Horizon-Safe ≥ 7 Days Prior)", s_h2))
    story.append(Paragraph(
        "Because actual counts for Dec 1–6 are unknown when forecasting Dec 2–7 from Nov 30, we deliberately <b>avoid <i>lag_1</i></b> "
        "and build strictly horizon-safe features known at least <b>7 days ahead</b> (zero missing features and zero recursive error compounding):",
        s_body,
    ))
    story.append(styled_table(
        [
            ["Feature Group", "Features Included", "Purpose & Leakage Guarantee"],
            ["Same-Weekday Lags", "lag_7, lag_14, lag_21, lag_28", "Captures strong weekly commute rhythm; every lag is ≥ 7 days before target."],
            ["Robust Level & Trend", "same_dow_med_4w, roll_mean_7_s7,\nroll_mean_28_s7, roll_std_28_s7", "4-week median resists single-week holiday/weather dips; rolling stats computed on Total shifted by 7 days."],
            ["Calendar & Seasonality", "dow, is_weekend, month, sin_doy, cos_doy", "Deterministic future dates; cyclical encoding smoothly links Dec 31 to Jan 1."],
            ["Holiday Indicators", "is_holiday, lag7_is_holiday", "Flags major US holidays today & 7 days prior (Nov 26–27 Thanksgiving affects Dec 3–4 lag_7)."],
        ],
        [1.35 * inch, 2.25 * inch, CONTENT_W - 3.60 * inch],
    ))

    story.append(Paragraph("3. Validation Strategy, Model Comparison & Training Window Justification", s_h2))
    story.append(Paragraph(
        "Time series data was <b>never shuffled</b>. All models were evaluated via <b>chronological walk-forward 7-day validation</b> across the "
        f"most recent 12 months (<b>Dec 2025 – Nov 2026</b>; 26 origins stepped every 14 days; <b>{t2['cv_days']} valid observed days</b>). "
        "At each origin <i>t</i>, models train strictly on dates &lt; <i>t</i>. Baseline is <b>Seasonal Naive (<i>lag_7</i>)</b>.",
        s_body,
    ))

    cv_table_rows = [["Model", "Training Window", "Days Scored", "MAE", "RMSE", "MAE vs. Naive", "RMSE vs. Naive"]]
    best_idx = 1
    for i, r in t2["cv_df"].iterrows():
        is_sel = (r["Model"] == "Random Forest") and (r["Window"] == "365d (1 yr)")
        win_lbl = f"{r['Window']}  ★ Selected" if is_sel else r["Window"]
        mae_vs = "Baseline" if r["Model"] == "Seasonal Naive (lag_7)" else f"{r['MAE_pct']:+.1f}%"
        rmse_vs = "Baseline" if r["Model"] == "Seasonal Naive (lag_7)" else f"{r['RMSE_pct']:+.1f}%"
        if is_sel:
            best_idx = i + 1
        cv_table_rows.append([
            "Random Forest Regressor" if r["Model"] == "Random Forest" else ("Ridge Regression" if r["Model"] == "Ridge" else r["Model"]),
            win_lbl,
            str(int(r["Days"])),
            f"{r['MAE']:,.1f}",
            f"{r['RMSE']:,.1f}",
            mae_vs,
            rmse_vs,
        ])
    story.append(styled_table(
        cv_table_rows,
        [1.75 * inch, 1.48 * inch, 0.72 * inch, 0.72 * inch, 0.78 * inch, 0.98 * inch, CONTENT_W - 6.43 * inch],
        [TA_LEFT, TA_LEFT, TA_CENTER, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
        highlight_row=best_idx,
    ))
    story.append(Spacer(1, 3))
    story.append(scaled_img("t2_model_window_comparison.png", CONTENT_W, 1.78 * inch))
    story.append(Paragraph("Figure 1. 12-month chronological walk-forward MAE and RMSE across models and training windows. Random Forest with a 365-day window ranks #1 on both metrics.", s_cap))
    story.append(Paragraph(
        f"<b>Why 365 days wins:</b> A <b>180-day</b> window is too short to observe a full annual seasonal cycle, whereas <b>730-day</b> and "
        f"<b>Full-history</b> windows include lower-volume 2023–2024 traffic (before 2026's {t1['yoy_pct'].loc[2026]:+.1f}% YoY jump identified in Task 1). "
        "A <b>365-day rolling window</b> balances complete seasonal coverage with recency.",
        s_body,
    ))

    # ---------------- PAGE 2 ----------------
    story.append(PageBreak())
    story += header_banner(
        "Task 2 Technical Forecasting Report  ·  Continued",
        "Validation Diagnostics, Feature Importance & Final Predictions",
        "Out-of-sample post-Thanksgiving check and final December 1 – December 7, 2026 forecast",
    )

    story.append(Paragraph("4. Historical Analogue Check: Dec 1–7, 2025 (Post-Thanksgiving Week)", s_h2))
    story.append(Paragraph(
        f"Forecasting early December carries a sharp holiday quirk: <b>Thanksgiving (Thu Nov 26: {t2['tg_thu']:,.0f})</b> and <b>Black Friday (Fri Nov 27: {t2['tg_fri']:,.0f})</b> "
        "depress <i>lag_7</i> for Dec 3–4, 2026. Evaluating strictly out-of-sample on last year's equivalent week (<b>Dec 1–7, 2025</b>) "
        f"demonstrates how our horizon-safe features avoid that collapse: <b>Seasonal Naive MAE = {t2['d25_nv_mae']:.1f} (RMSE {t2['d25_nv_rmse']:.1f})</b> vs. "
        f"<b>Random Forest (365d) MAE = {t2['d25_rf_mae']:.1f} (RMSE {t2['d25_rf_rmse']:.1f}, {t2['d25_rf_vs_nv_pct']:.1f}% MAE)</b>, "
        f"Ridge (365d) MAE = {t2['d25_rg_mae']:.1f}, and 4W Median MAE = {t2['d25_md_mae']:.1f}.",
        s_body,
    ))
    story.append(scaled_img("t2_validation_diagnostics.png", CONTENT_W, 1.30 * inch))
    story.append(Paragraph(
        f"Figure 2. Left: Dec 1–7, 2025 post-Thanksgiving test—Seasonal Naive crashes on Dec 4 ({t2['dec4_naive']:,.0f} vs. {t2['dec4_actual']:,.0f} actual) "
        f"while RF (365d) stays accurate ({t2['dec4_rf']:,.0f}). Right: Full 12-month walk-forward out-of-sample fit.",
        s_cap,
    ))

    fi = t2["fi"]
    story.append(Paragraph("5. Final Model Feature Importance (365-Day Window: Dec 1, 2025 – Nov 30, 2026)", s_h2))
    fi_row = Table(
        [[
            scaled_img("t2_feature_importance.png", 3.65 * inch, 1.28 * inch),
            Paragraph(
                f"<b>Final Training Set:</b> {t2['final_train_rows']} valid observed days (Dec 1, 2025 – Nov 30, 2026; 6 imputed Nov 13–18 days excluded).<br/><br/>"
                "<b>Model Config:</b> <i>RandomForestRegressor</i> (n_estimators=120, max_depth=8, min_samples_leaf=3, random_state=42).<br/><br/>"
                "<b>Top Drivers:</b><br/>"
                f"• <b>same_dow_med_4w ({fi['same_dow_med_4w']*100:.1f}%)</b>: Primary level + day-of-week anchor; naturally resists single-day holidays.<br/>"
                f"• <b>cos_doy ({fi['cos_doy']*100:.1f}%)</b>: Smooth annual summer-to-winter cycle.<br/>"
                f"• <b>lag_21 ({fi['lag_21']*100:.1f}%), lag_7 ({fi['lag_7']*100:.1f}%), lag_28 ({fi['lag_28']*100:.1f}%)</b>: Multi-week same-weekday persistence.<br/><br/>"
                "<i>Note:</i> <b>lag7_is_holiday</b> has minimal tree importance because few days/year follow a holiday; robustness comes mainly from <b>same_dow_med_4w</b>.",
                ParagraphStyle("fi_txt", parent=s_body, fontSize=7.0, leading=9.0),
            ),
        ]],
        colWidths=[4.25 * inch, CONTENT_W - 4.25 * inch],
    )
    fi_row.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(fi_row)
    story.append(Spacer(1, 2))

    notes_map = {
        "2026-12-01": "Normal prior Tue",
        "2026-12-02": "Pre-holiday taper in lag_7",
        "2026-12-03": "lag_7 = Thanksgiving!",
        "2026-12-04": "lag_7 = Black Friday!",
        "2026-12-05": "Weekend leisure",
        "2026-12-06": "Weekend trough",
        "2026-12-07": "Post-holiday weekday",
    }
    fc_rows = [["Date", "Day of Week", "RF (365d) Forecast ★", "Seasonal Naive (lag_7)", "4W Same-DOW Median", "Ridge (365d) Benchmark", "Notes"]]
    for _, r in fc.iterrows():
        fc_rows.append([
            str(r["Date"]),
            str(r["DayOfWeek"]),
            f"{int(r['Predicted_Total']):,}",
            f"{int(r['Seasonal_Naive_Lag7']):,}",
            f"{int(r['Same_DOW_Median_4W']):,}",
            f"{int(r['Ridge_365d_Benchmark']):,}",
            notes_map.get(str(r["Date"]), ""),
        ])
    pct_vs_nov = (rf_avg / t2["nov26_avg"] - 1) * 100
    fc_rows.append([
        "Total / Avg",
        "7 Days",
        f"{rf_tot:,}  ({rf_avg:,.0f}/day)",
        f"{nv_tot:,}  ({nv_avg:,.0f}/day)",
        f"{md_tot:,}  ({md_avg:,.0f}/day)",
        f"{rg_tot:,}  ({rg_avg:,.0f}/day)",
        f"Sanity check: {pct_vs_nov:+.0f}% vs Nov",
    ])

    story.append(Paragraph("6. Final 7-Day Forecast: December 1 – December 7, 2026 (Saved to predictions/forecast.csv)", s_h2))
    story.append(styled_table(
        fc_rows,
        [0.86 * inch, 0.85 * inch, 1.18 * inch, 1.15 * inch, 1.12 * inch, 1.16 * inch, CONTENT_W - 6.32 * inch],
        [TA_CENTER, TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT],
        highlight_row=len(fc_rows) - 1,
    ))
    story.append(Spacer(1, 3))
    story.append(scaled_img("t2_final_forecast.png", CONTENT_W, 1.24 * inch))
    story.append(Paragraph(
        f"Figure 3. Cleaned Nov 2026 actuals (with past-only imputed Nov 13–18 days from the likely silent outage highlighted) transitioning into the Dec 1–7, 2026 RF (365d) forecast "
        f"with ±1 empirical CV RMSE band (±{t2['rf365_rmse']:.0f}). Compare with Seasonal Naive (dashed red), which drops artificially on Dec 3–4.",
        s_cap,
    ))

    drop20 = t2["nov26_avg"] * 0.80
    story.append(Paragraph("7. Sanity Check, Limitations & Future Work", s_h2))
    bullets = [
        f"<b>Historical sanity check:</b> In 2023–2025, December averaged {t2['dec_drop_min']:.0f}%–{t2['dec_drop_max']:.0f}% lower than November. Applying a 20% drop to Nov 2026's cleaned mean (<b>{t2['nov26_avg']:,.0f}/day</b>) yields <b>~{drop20:,.0f}/day</b>—closely matching RF (365d)'s <b>{rf_avg:,.0f}/day</b> (and Ridge 365d's <b>{rg_avg:,.0f}/day</b>), whereas 4W Median ({md_avg:,.0f}/day) lags seasonal cooling.",
        f"<b>Primary limitation (no weather data):</b> Using only the <i>Total</i> column omits rain, temperature, wind, and ice forecasts. In Seattle winters, major storms can swing actual daily crossings by ±30–50% relative to lag-based predictions (captured broadly by the ±{t2['rf365_rmse']:.0f} RMSE band).",
        "<b>Next step (optional hourly extension):</b> Disaggregate to hourly forecasting using <i>hour</i>, <i>lag_24</i>, <i>lag_168</i>, commute-hour flags, and separate weekday/weekend curves—handling Seattle DST transitions explicitly.",
    ]
    for b in bullets:
        story.append(Paragraph("• " + b, s_bullet))

    doc.build(story, onFirstPage=footer_cb("Task 2: Time Series Forecasting"), onLaterPages=footer_cb("Task 2: Time Series Forecasting"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamically generate Task 1 and Task 2 PDF reports.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination folder for generated PDFs (default: reports/).",
    )
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Computing Task 1 statistics from:", DATA_PATH.relative_to(REPO_ROOT))
    t1 = compute_task1_stats()
    print("Computing Task 2 validation metrics & verifying forecast CSV...")
    t2 = compute_task2_stats()

    p1 = build_task1_pdf(t1, out_dir)
    p2 = build_task2_pdf(t1, t2, out_dir)
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")


if __name__ == "__main__":
    main()
