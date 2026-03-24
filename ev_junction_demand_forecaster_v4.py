
import io
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# =========================
# PAGE SETUP
# =========================
st.set_page_config(
    page_title="EV Junction Demand Forecaster",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.0rem; padding-bottom: 1.0rem; max-width: 1450px;}
h1, h2, h3 {letter-spacing: -0.02em;}
.eq-card {
    padding: 1rem 1.1rem;
    border-radius: 18px;
    border: 1px solid rgba(120,120,120,0.16);
    background: rgba(248,249,251,0.94);
    margin-bottom: 0.9rem;
}
.summary-card {
    padding: 1rem 1.1rem;
    border-radius: 18px;
    border: 1px solid rgba(120,120,120,0.16);
    background: linear-gradient(135deg, rgba(245,248,252,1), rgba(237,243,250,1));
    margin-bottom: 1rem;
}
.small-note {font-size: 0.92rem; color: #666;}
.eq-title {font-weight: 700; font-size: 1.05rem; margin-bottom: 0.25rem;}
div[data-testid="stMetric"] {
    background: rgba(248,249,252,0.95);
    border: 1px solid rgba(120,120,120,0.12);
    padding: 0.8rem 1rem;
    border-radius: 16px;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ EV Junction Demand Forecaster")
st.caption("Traffic forecasting, demand calculations, and hourly profiles in one polished app.")


# =========================
# CONFIG / DEFAULTS
# =========================
YEAR_COL = "year"
POINT_COL_CANDIDATES = ["count_point", "count_poin"]

COLUMN_RENAMES = {
    "pedal_cycl": "pedal_cycles",
    "two_wheele": "two_wheeled_motor_vehicles",
    "cars_and_t": "cars_and_taxis",
    "buses_and_": "buses_and_coaches",
    "all_motor_": "all_motor_vehicles",
    "HGVs_2_rig": "HGVs_2_rigid_axle",
    "HGVs_3_rig": "HGVs_3_rigid_axle",
    "HGVs_4_or_": "HGVs_4_or_more_rigid_axle",
    "HGVs_3_or_": "HGVs_3_or_more_rigid_axle",
    "HGVs_5_art": "HGVs_5_articulated_axle",
    "HGVs_6_art": "HGVs_6_articulated_axle",
}

VEHICLE_COLS = [
    "two_wheeled_motor_vehicles",
    "cars_and_taxis",
    "buses_and_coaches",
    "LGVs",
    "all_HGVs",
    "all_motor_vehicles",
]

DISPLAY_VEHICLES = {
    "cars_and_taxis": "Cars and taxis",
    "LGVs": "LGVs",
    "all_HGVs": "HGVs",
    "two_wheeled_motor_vehicles": "Two wheeled motor vehicles",
    "buses_and_coaches": "Buses and coaches",
    "all_motor_vehicles": "All motor vehicles",
}

DEFAULT_EXCLUDE_POINTS = [77149, 89121, 92033, 92034, 92035, 941051, 997460]
DEFAULT_DROP_YEARS = [2020, 2021]

DEFAULT_HOURLY_PROFILE = [
    0.62, 0.51, 0.51, 0.51, 0.82, 2.56, 6.67, 8.21, 7.69, 6.15, 5.13, 4.92,
    4.92, 5.13, 5.95, 6.97, 7.69, 7.99, 5.64, 4.10, 3.08, 2.05, 1.33, 0.82
]

DEFAULT_DAILY_KM = {
    "Buses and coaches": 23.8262603411,
    "Cars and taxis": 12.8355835374,
    "Two wheeled motor vehicles": 3.7688428191,
    "LGVs": 20.7608085533,
    "HGVs": 52.8909088578,
}
DEFAULT_KWH_PER_KM = {
    "Buses and coaches": 1.025,
    "Cars and taxis": 0.200,
    "Two wheeled motor vehicles": 0.065,
    "LGVs": 0.250,
    "HGVs": 1.475,
}
DEFAULT_EV_SHARE = {
    "Buses and coaches": 100.0,
    "Cars and taxis": 100.0,
    "Two wheeled motor vehicles": 100.0,
    "LGVs": 100.0,
    "HGVs": 100.0,
}
DEFAULT_S_PUBLIC = 0.30
DEFAULT_S_ENROUTE = 0.70
DEFAULT_E_SESSION = 27.0


# =========================
# HELPERS
# =========================
def nice_vehicle_name(col: str) -> str:
    return DISPLAY_VEHICLES.get(col, col.replace("_", " ").strip().title())


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = out.columns.str.strip()
    out = out.rename(columns=COLUMN_RENAMES)
    return out


def get_point_col(df: pd.DataFrame) -> str:
    for c in POINT_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"None of {POINT_COL_CANDIDATES} found. Columns found: {list(df.columns)}")


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(uploaded_file)
    elif suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(uploaded_file)
    else:
        raise ValueError("Please upload CSV or Excel.")
    return standardise_columns(df)


def _t_critical_2sided(df: int, ci_level: float) -> float:
    try:
        from scipy.stats import t
        alpha = 1.0 - ci_level
        return float(t.ppf(1.0 - alpha / 2.0, df))
    except Exception:
        return 1.645 if abs(ci_level - 0.90) < 1e-9 else 1.96


def linear_fit_with_ci(years: np.ndarray, y: np.ndarray, x_pred: np.ndarray, ci_level: float):
    x = years.astype(float)
    yy = y.astype(float)
    n = len(x)

    b, a = np.polyfit(x, yy, 1)
    pred = a + b * x_pred.astype(float)

    y_hat = a + b * x
    ss_res = float(np.sum((yy - y_hat) ** 2))
    ss_tot = float(np.sum((yy - float(np.mean(yy))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    if n < 3:
        return pred, np.full_like(pred, np.nan), np.full_like(pred, np.nan), float(a), float(b), float(r2)

    dfree = n - 2
    s2 = ss_res / dfree
    s = np.sqrt(s2)

    xbar = float(np.mean(x))
    sxx = float(np.sum((x - xbar) ** 2))
    if sxx <= 0:
        return pred, np.full_like(pred, np.nan), np.full_like(pred, np.nan), float(a), float(b), float(r2)

    x0 = x_pred.astype(float)
    se_mean = s * np.sqrt((1.0 / n) + ((x0 - xbar) ** 2) / sxx)
    tcrit = _t_critical_2sided(dfree, ci_level)
    ci_low = pred - tcrit * se_mean
    ci_high = pred + tcrit * se_mean
    return pred, ci_low, ci_high, float(a), float(b), float(r2)


def build_piecewise_projection(
    future_years: np.ndarray,
    pred_lin: np.ndarray,
    ci_low_lin: np.ndarray,
    ci_high_lin: np.ndarray,
    pivot_year: int,
    target_year: int,
    growth_total: float,
):
    years = future_years.astype(int)
    pred = pred_lin.copy()
    ci_low = ci_low_lin.copy()
    ci_high = ci_high_lin.copy()

    pivot_pred = float(pred_lin[years == pivot_year][0])
    pivot_low = float(ci_low_lin[years == pivot_year][0]) if np.isfinite(ci_low_lin[years == pivot_year][0]) else np.nan
    pivot_high = float(ci_high_lin[years == pivot_year][0]) if np.isfinite(ci_high_lin[years == pivot_year][0]) else np.nan

    after_mask = years > pivot_year
    if np.any(after_mask):
        denom = float(target_year - pivot_year)
        factor = 1.0 + growth_total * ((years[after_mask] - pivot_year) / denom)
        pred[after_mask] = pivot_pred * factor
        if np.isfinite(pivot_low) and np.isfinite(pivot_high):
            ci_low[after_mask] = pivot_low * factor
            ci_high[after_mask] = pivot_high * factor
        else:
            ci_low[after_mask] = np.nan
            ci_high[after_mask] = np.nan

    pred = np.clip(pred, 0, None)
    ci_low = np.clip(ci_low, 0, None)
    ci_high = np.clip(ci_high, 0, None)
    return pred, ci_low, ci_high


def mask_ci_before_year(future_years: np.ndarray, ci_low: np.ndarray, ci_high: np.ndarray, start_year: int):
    years = future_years.astype(int)
    ci_low2 = ci_low.copy()
    ci_high2 = ci_high.copy()
    ci_low2[years < start_year] = np.nan
    ci_high2[years < start_year] = np.nan
    return ci_low2, ci_high2


def make_vehicle_plot(
    point_id: str,
    vehicle_col: str,
    df_all: pd.DataFrame,
    df_fit: pd.DataFrame,
    future_years: np.ndarray,
    pred: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
    pivot_year: int,
    target_year: int,
    ci_level: float,
):
    x_hist = df_all[YEAR_COL].to_numpy()
    y_hist = df_all[vehicle_col].to_numpy()
    x_fit = df_fit[YEAR_COL].to_numpy().astype(float)
    y_fit = df_fit[vehicle_col].to_numpy().astype(float)

    years_int = future_years.astype(int)
    proj_pivot = int(round(float(pred[years_int == pivot_year][0])))
    proj_target = int(round(float(pred[years_int == target_year][0])))

    low_target = float(ci_low[years_int == target_year][0]) if np.isfinite(ci_low[years_int == target_year][0]) else np.nan
    high_target = float(ci_high[years_int == target_year][0]) if np.isfinite(ci_high[years_int == target_year][0]) else np.nan

    last_obs_year = int(df_all[YEAR_COL].max()) if len(df_all) else int(future_years.min())

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(x_hist, y_hist, marker="o", label="Historical")
    ax.scatter(x_fit, y_fit, marker="o", alpha=0.6, label="Used for fit")

    solid_mask = years_int <= last_obs_year
    dashed_mask = years_int >= last_obs_year

    solid_line, = ax.plot(
        future_years[solid_mask],
        pred[solid_mask],
        linewidth=2,
        linestyle="-",
        label="Projection",
    )
    ax.plot(
        future_years[dashed_mask],
        pred[dashed_mask],
        linewidth=2,
        linestyle="--",
        color=solid_line.get_color(),
        label="_nolegend_",
    )

    if np.any(np.isfinite(ci_low)) and np.any(np.isfinite(ci_high)):
        ax.fill_between(future_years, ci_low, ci_high, alpha=0.2, label=f"{int(ci_level*100)}% CI")

    ax.axvline(pivot_year, linestyle="--", linewidth=1)
    ax.axvline(target_year, linestyle="--", linewidth=1)

    text = f"Projected {pivot_year}: {proj_pivot:,}\nProjected {target_year}: {proj_target:,}"
    if np.isfinite(low_target) and np.isfinite(high_target):
        text += f"\n{int(ci_level*100)}% CI ({target_year}): {int(round(low_target)):,} – {int(round(high_target)):,}"

    ax.text(
        0.97, 0.06, text, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=10, bbox=dict(boxstyle="round", facecolor="white", alpha=0.95, edgecolor="black")
    )

    ax.set_title(f"{nice_vehicle_name(vehicle_col)} — Point {point_id}")
    ax.set_xlabel("Year")
    ax.set_ylabel("AADF count")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.95)
    fig.tight_layout()
    return fig


def run_forecast_pipeline(
    df: pd.DataFrame,
    excluded_points: List[str],
    drop_years: List[int],
    pivot_year: int,
    target_year: int,
    growth_total: float,
    ci_level: float,
):
    point_col = get_point_col(df)
    df = df.copy()
    df.columns = df.columns.str.strip()

    missing = [c for c in [YEAR_COL, point_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    vehicle_cols = [c for c in VEHICLE_COLS if c in df.columns]
    if not vehicle_cols:
        raise ValueError(f"No expected vehicle columns found. Found columns include: {list(df.columns)}")

    df = df.sort_values([point_col, YEAR_COL]).reset_index(drop=True)
    master_rows = []
    point_tables = {}
    plots = {}

    for point_id_raw, g in df.groupby(point_col, sort=True):
        point_id = str(point_id_raw)
        if point_id in excluded_points:
            continue

        g = g.sort_values(YEAR_COL).reset_index(drop=True)
        years_min = int(g[YEAR_COL].min())
        future_years = np.arange(years_min, target_year + 1)
        df_fit_all = g[~g[YEAR_COL].isin(drop_years)].copy()

        summary_rows = []

        for vcol in vehicle_cols:
            df_all_v = g[[YEAR_COL, vcol]].dropna()
            df_fit_v = df_fit_all[[YEAR_COL, vcol]].dropna()
            projection_start_year = int(df_all_v[YEAR_COL].max()) + 1 if not df_all_v.empty else years_min

            if len(df_fit_v) < 2:
                row = {
                    "point_id": point_id,
                    "vehicle": vcol,
                    "n_fit_points": int(len(df_fit_v)),
                    "projected_2025": np.nan,
                    "projected_2060": np.nan,
                    "ci_low_2060": np.nan,
                    "ci_high_2060": np.nan,
                    "note": "Not enough data to fit."
                }
                summary_rows.append(row)
                master_rows.append(row)
                continue

            pred_lin, ci_low_lin, ci_high_lin, a, b, r2 = linear_fit_with_ci(
                df_fit_v[YEAR_COL].to_numpy(),
                df_fit_v[vcol].to_numpy(),
                future_years,
                ci_level,
            )

            pred, ci_low, ci_high = build_piecewise_projection(
                future_years, pred_lin, ci_low_lin, ci_high_lin, pivot_year, target_year, growth_total
            )

            ci_low, ci_high = mask_ci_before_year(future_years, ci_low, ci_high, projection_start_year)

            years_int = future_years.astype(int)
            proj_pivot = int(round(float(pred[years_int == pivot_year][0])))
            proj_target = int(round(float(pred[years_int == target_year][0])))
            low_target = float(ci_low[years_int == target_year][0]) if np.isfinite(ci_low[years_int == target_year][0]) else np.nan
            high_target = float(ci_high[years_int == target_year][0]) if np.isfinite(ci_high[years_int == target_year][0]) else np.nan

            row = {
                "point_id": point_id,
                "vehicle": vcol,
                "n_fit_points": int(len(df_fit_v)),
                "fit_years_excluded": ",".join(map(str, drop_years)),
                "pivot_year": pivot_year,
                "target_year": target_year,
                "growth_total": growth_total,
                "ci_level": ci_level,
                "intercept_a": a,
                "slope_b_per_year": b,
                "r2": r2,
                "projected_2025": proj_pivot,
                "projected_2060": proj_target,
                "ci_low_2060": int(round(low_target)) if np.isfinite(low_target) else np.nan,
                "ci_high_2060": int(round(high_target)) if np.isfinite(high_target) else np.nan,
                "note": ""
            }
            summary_rows.append(row)
            master_rows.append(row)

            fig = make_vehicle_plot(
                point_id, vcol, df_all_v, df_fit_v, future_years, pred, ci_low, ci_high,
                pivot_year, target_year, ci_level
            )
            plots[(point_id, vcol)] = fig

        point_tables[point_id] = pd.DataFrame(summary_rows)

    master_df = pd.DataFrame(master_rows)

    ok = master_df[master_df["note"].fillna("") == ""].copy()
    avg_df = pd.DataFrame()
    if not ok.empty:
        avg_df = (
            ok.groupby("vehicle", as_index=False)
              .agg(
                  n_points=("point_id", "nunique"),
                  avg_projected_2025=("projected_2025", "mean"),
                  avg_projected_2060=("projected_2060", "mean"),
                  avg_ci_low_2060=("ci_low_2060", "mean"),
                  avg_ci_high_2060=("ci_high_2060", "mean"),
              )
        )
        for c in ["avg_projected_2025", "avg_projected_2060", "avg_ci_low_2060", "avg_ci_high_2060"]:
            avg_df[c] = avg_df[c].round(0)

    return point_tables, master_df, avg_df, plots


def build_excel_download(point_tables: Dict[str, pd.DataFrame], master_df: pd.DataFrame, avg_df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        master_df.to_excel(writer, index=False, sheet_name="master_summary")
        if not avg_df.empty:
            avg_df.to_excel(writer, index=False, sheet_name="vehicle_averages")
        for point_id, table in list(point_tables.items())[:25]:
            table.to_excel(writer, index=False, sheet_name=f"point_{str(point_id)[:24]}")
    return output.getvalue()


def compute_theoretical_energy(assumptions_df: pd.DataFrame) -> pd.DataFrame:
    out = assumptions_df.copy()
    out["E_theoretical (kWh/day)"] = out["Daily km"] * out["Consumption (kWh/km)"]
    return out


def compute_charging_probabilities(assumptions_df: pd.DataFrame, s_public: float, s_enroute: float, e_session: float):
    out = assumptions_df.copy()
    s_site = s_public * s_enroute
    out["S_site"] = s_site
    out["Charging probability"] = (s_site * out["E_theoretical (kWh/day)"]) / e_session
    out["Charging probability (%)"] = 100.0 * out["Charging probability"]
    return out, s_site


def compute_demand_tables(traffic_df: pd.DataFrame, assumptions_df: pd.DataFrame):
    rows = []
    for _, row in assumptions_df.iterrows():
        vclass = row["Vehicle class"]
        traffic_row = traffic_df[traffic_df["Vehicle class"] == vclass]
        if traffic_row.empty:
            continue

        for scenario in ["Lower", "Center", "Upper"]:
            nveh = float(traffic_row[f"{scenario} (veh/day)"].iloc[0])
            ev_share = row["EV share (%)"] / 100.0
            cp = row["Charging probability"]
            et = row["E_theoretical (kWh/day)"]
            ejunction_day = nveh * ev_share * cp * et
            rows.append({
                "Vehicle class": vclass,
                "Scenario": scenario,
                "N vehicles (veh/day)": nveh,
                "EV share (%)": row["EV share (%)"],
                "Charging probability (%)": row["Charging probability (%)"],
                "E theoretical (kWh/day)": et,
                "E junction (kWh/day)": ejunction_day,
                "E junction (kWh/year)": ejunction_day * 365.0,
            })

    demand_df = pd.DataFrame(rows)
    total_df = (
        demand_df.groupby("Scenario", as_index=False)
        .agg(
            **{
                "Daily demand (kWh/day)": ("E junction (kWh/day)", "sum"),
                "Annual demand (kWh/year)": ("E junction (kWh/year)", "sum"),
            }
        )
    )
    return demand_df, total_df


def hourly_profile_table(total_df: pd.DataFrame, hourly_percentages: List[float]):
    hp = np.array(hourly_percentages, dtype=float)
    hp = hp / hp.sum()

    rows = []
    scenario_map = {
        "Center": "Energy - Center profile (MWh)",
        "Lower": "Energy - Lower profile (MWh)",
        "Upper": "Energy - Upper profile (MWh)",
    }

    for hour in range(24):
        row = {"Hour": hour, "% of Daily Traffic": hp[hour] * 100.0}
        for _, total_row in total_df.iterrows():
            scenario = total_row["Scenario"]
            daily_kwh = total_row["Daily demand (kWh/day)"]
            row[scenario_map[scenario]] = daily_kwh * hp[hour] / 1000.0
        rows.append(row)

    return pd.DataFrame(rows)


def default_assumptions_table():
    return pd.DataFrame({
        "Vehicle class": ["Buses and coaches", "Cars and taxis", "Two wheeled motor vehicles", "LGVs", "HGVs"],
        "Daily km": [DEFAULT_DAILY_KM["Buses and coaches"], DEFAULT_DAILY_KM["Cars and taxis"], DEFAULT_DAILY_KM["Two wheeled motor vehicles"], DEFAULT_DAILY_KM["LGVs"], DEFAULT_DAILY_KM["HGVs"]],
        "Consumption (kWh/km)": [DEFAULT_KWH_PER_KM["Buses and coaches"], DEFAULT_KWH_PER_KM["Cars and taxis"], DEFAULT_KWH_PER_KM["Two wheeled motor vehicles"], DEFAULT_KWH_PER_KM["LGVs"], DEFAULT_KWH_PER_KM["HGVs"]],
        "EV share (%)": [DEFAULT_EV_SHARE["Buses and coaches"], DEFAULT_EV_SHARE["Cars and taxis"], DEFAULT_EV_SHARE["Two wheeled motor vehicles"], DEFAULT_EV_SHARE["LGVs"], DEFAULT_EV_SHARE["HGVs"]],
    })


def build_demand_inputs(avg_df: pd.DataFrame) -> pd.DataFrame:
    vehicle_mapping = {
        "cars_and_taxis": "Cars and taxis",
        "LGVs": "LGVs",
        "all_HGVs": "HGVs",
        "two_wheeled_motor_vehicles": "Two wheeled motor vehicles",
        "buses_and_coaches": "Buses and coaches",
    }

    demand_vehicles = avg_df[avg_df["vehicle"].isin(vehicle_mapping.keys())].copy()
    demand_vehicles["Vehicle class"] = demand_vehicles["vehicle"].map(vehicle_mapping)

    traffic_df = demand_vehicles.rename(columns={
        "avg_projected_2060": "Center (veh/day)",
        "avg_ci_low_2060": "Lower (veh/day)",
        "avg_ci_high_2060": "Upper (veh/day)"
    })[["Vehicle class", "Center (veh/day)", "Lower (veh/day)", "Upper (veh/day)"]]

    ordered = ["Buses and coaches", "Cars and taxis", "Two wheeled motor vehicles", "LGVs", "HGVs"]
    traffic_df["Vehicle class"] = pd.Categorical(traffic_df["Vehicle class"], categories=ordered, ordered=True)
    traffic_df = traffic_df.sort_values("Vehicle class").reset_index(drop=True)
    return traffic_df


def summary_text_forecast(master_df: pd.DataFrame, avg_df: pd.DataFrame, target_year: int) -> str:
    valid = master_df[master_df["note"].fillna("") == ""]
    n_points = valid["point_id"].nunique() if not valid.empty else 0

    focus = avg_df[avg_df["vehicle"].isin(["cars_and_taxis", "LGVs", "all_HGVs"])]
    if focus.empty:
        return f"This tab summarises point-level forecasts to {target_year} using the uploaded filtered traffic data."

    focus = focus.copy()
    focus["label"] = focus["vehicle"].map(DISPLAY_VEHICLES)
    focus["value"] = focus["avg_projected_2060"].astype(float)
    top = focus.sort_values("value", ascending=False).iloc[0]
    return (
        f"The traffic forecast is based on {n_points} included monitoring points and projects flows to {target_year}. "
        f"Among the main demand-relevant classes, {top['label']} show the largest average projected 2060 flow "
        f"at about {top['value']:,.0f} vehicles/day."
    )


def summary_text_demand(total_df: pd.DataFrame, demand_df: pd.DataFrame) -> str:
    if total_df.empty or demand_df.empty:
        return "This tab summarises the final junction demand and hourly energy profiles using the chosen assumptions."

    center_row = total_df[total_df["Scenario"] == "Center"]
    if center_row.empty:
        return "This tab summarises the final junction demand and hourly energy profiles using the chosen assumptions."

    center_daily = float(center_row["Daily demand (kWh/day)"].iloc[0])
    center_annual = float(center_row["Annual demand (kWh/year)"].iloc[0])

    center_demand = demand_df[demand_df["Scenario"] == "Center"].copy()
    if center_demand.empty:
        return f"The central scenario gives about {center_daily:,.0f} kWh/day and {center_annual:,.0f} kWh/year."

    top = center_demand.sort_values("E junction (kWh/day)", ascending=False).iloc[0]
    return (
        f"Under the central scenario, the junction demand is about {center_daily:,.0f} kWh/day "
        f"({center_annual:,.0f} kWh/year). The largest contribution comes from {top['Vehicle class']}, "
        f"which dominates the central daily energy demand."
    )


# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.header("Forecast run")
    uploaded_data = st.file_uploader(
        "Upload filtered traffic data",
        type=["csv", "xlsx", "xls"],
        help="Upload the filtered DfT counts dataset used for the point forecasts."
    )

    excluded_points_text = st.text_input("Excluded points", value=",".join(map(str, DEFAULT_EXCLUDE_POINTS)))
    drop_years_text = st.text_input("Years excluded from fitting", value=",".join(map(str, DEFAULT_DROP_YEARS)))
    pivot_year = st.number_input("Pivot year", value=2025, step=1)
    target_year = st.number_input("Target year", value=2060, step=1)
    growth_total = st.number_input("Total growth from pivot to target", value=0.27, step=0.01, format="%.2f")
    ci_level = st.slider("Confidence interval level", min_value=0.80, max_value=0.99, value=0.90, step=0.01)

    run_button = st.button("Run forecast", use_container_width=True)


# =========================
# SESSION STATE
# =========================
for key, default in {
    "forecast_ran": False,
    "point_tables": {},
    "master_df": pd.DataFrame(),
    "avg_df": pd.DataFrame(),
    "plots": {},
    "raw_df": pd.DataFrame(),
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# =========================
# RUN FORECAST
# =========================
if uploaded_data is not None and run_button:
    try:
        df_input = read_uploaded_table(uploaded_data)
        excluded_points = [x.strip() for x in excluded_points_text.split(",") if x.strip()]
        drop_years = [int(x.strip()) for x in drop_years_text.split(",") if x.strip()]

        point_tables, master_df, avg_df, plots = run_forecast_pipeline(
            df_input, excluded_points, drop_years, int(pivot_year), int(target_year), float(growth_total), float(ci_level)
        )

        st.session_state.point_tables = point_tables
        st.session_state.master_df = master_df
        st.session_state.avg_df = avg_df
        st.session_state.plots = plots
        st.session_state.raw_df = df_input
        st.session_state.forecast_ran = True

    except Exception as e:
        st.error(f"Could not run forecast: {e}")


# =========================
# TABS
# =========================
tab1, tab2, tab3 = st.tabs(["⚙️ Inputs & Assumptions", "📈 Traffic Forecast", "⚡ Demand Results"])

with tab3:
    if not st.session_state.forecast_ran:
        st.info("Upload your filtered dataset in the sidebar and click **Run forecast**.")
    else:
        master_df = st.session_state.master_df
        avg_df = st.session_state.avg_df
        point_tables = st.session_state.point_tables
        plots = st.session_state.plots

        st.markdown(f'<div class="summary-card"><b>Key findings.</b> {summary_text_forecast(master_df, avg_df, int(target_year))}</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Included points", int(master_df["point_id"].nunique()))
        c2.metric("Vehicle rows analysed", int((master_df["note"].fillna("") == "").sum()))
        c3.metric("Target year", int(target_year))

        st.markdown("### Average forecast by vehicle type")
        if not avg_df.empty:
            avg_show = avg_df.copy()
            avg_show["vehicle"] = avg_show["vehicle"].map(lambda x: DISPLAY_VEHICLES.get(x, x))
            st.dataframe(avg_show, use_container_width=True, height=240)
        else:
            st.warning("No average forecast table available.")

        st.markdown("### Point plots")
        col_left, col_right = st.columns([1, 2])

        available_points = sorted(point_tables.keys(), key=lambda x: str(x))
        selected_point = col_left.selectbox("Select monitoring point", available_points)

        point_vehicle_rows = point_tables[selected_point]
        available_vcols = point_vehicle_rows["vehicle"].tolist()
        selected_vehicle = col_left.selectbox(
            "Select vehicle type",
            available_vcols,
            format_func=lambda x: DISPLAY_VEHICLES.get(x, nice_vehicle_name(x))
        )

        fig = plots.get((selected_point, selected_vehicle))
        if fig is not None:
            col_right.pyplot(fig, use_container_width=True)

        st.markdown("### Forecast summary table")
        st.dataframe(master_df, use_container_width=True, height=300)

        st.markdown("### Table for selected point")
        st.dataframe(point_tables[selected_point], use_container_width=True, height=260)

        excel_bytes = build_excel_download(point_tables, master_df, avg_df)
        st.download_button(
            "⬇️ Download forecast tables (Excel)",
            data=excel_bytes,
            file_name="forecast_outputs.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

with tab2:
    if not st.session_state.forecast_ran:
        st.info("Run the traffic forecast first. The demand results tab uses the 2060 forecast outputs.")
    else:
        avg_df = st.session_state.avg_df.copy()

        if avg_df.empty:
            st.warning("No valid forecast averages are available.")
        else:
            traffic_df = build_demand_inputs(avg_df)

            base_assumptions = default_assumptions_table()

            energy_editor = st.session_state.get("energy_inputs_editor", base_assumptions[["Vehicle class", "Daily km", "Consumption (kWh/km)"]].copy())
            if isinstance(energy_editor, pd.DataFrame):
                theoretical_df = compute_theoretical_energy(energy_editor.copy())
            else:
                theoretical_df = compute_theoretical_energy(base_assumptions[["Vehicle class", "Daily km", "Consumption (kWh/km)"]].copy())

            s_public = float(st.session_state.get("s_public_input", DEFAULT_S_PUBLIC))
            s_enroute = float(st.session_state.get("s_enroute_input", DEFAULT_S_ENROUTE))
            e_session = float(st.session_state.get("e_session_input", DEFAULT_E_SESSION))

            cp_df, s_site = compute_charging_probabilities(theoretical_df.copy(), s_public, s_enroute, e_session)

            ev_share_editor = st.session_state.get("ev_share_editor", base_assumptions[["Vehicle class", "EV share (%)"]].copy())
            if isinstance(ev_share_editor, pd.DataFrame):
                full_assumptions = cp_df.merge(ev_share_editor, on="Vehicle class", how="left")
            else:
                full_assumptions = cp_df.merge(base_assumptions[["Vehicle class", "EV share (%)"]], on="Vehicle class", how="left")

            demand_df, total_df = compute_demand_tables(traffic_df, full_assumptions)

            hourly_editor = st.session_state.get(
                "hourly_profile_editor",
                pd.DataFrame({"Hour": list(range(24)), "% of Daily Traffic": DEFAULT_HOURLY_PROFILE})
            )
            hourly_list = hourly_editor["% of Daily Traffic"].tolist() if isinstance(hourly_editor, pd.DataFrame) else DEFAULT_HOURLY_PROFILE
            hourly_df = hourly_profile_table(total_df, hourly_list)

            st.markdown(f'<div class="summary-card"><b>Key findings.</b> {summary_text_demand(total_df, demand_df)}</div>', unsafe_allow_html=True)

            cA, cB, cC = st.columns(3)
            if "Center" in total_df["Scenario"].values:
                center_daily = float(total_df.loc[total_df["Scenario"] == "Center", "Daily demand (kWh/day)"].iloc[0])
                center_annual = float(total_df.loc[total_df["Scenario"] == "Center", "Annual demand (kWh/year)"].iloc[0])
                peak_hour_idx = int(hourly_df["Energy - Center profile (MWh)"].idxmax()) if "Energy - Center profile (MWh)" in hourly_df.columns else 0
                peak_hour = int(hourly_df.loc[peak_hour_idx, "Hour"]) if not hourly_df.empty else 0
                cA.metric("Central daily demand", f"{center_daily:,.0f} kWh/day")
                cB.metric("Central annual demand", f"{center_annual:,.0f} kWh/year")
                cC.metric("Peak central hour", f"{peak_hour}:00")

            st.markdown("### Demand by vehicle class and scenario")
            st.dataframe(demand_df, use_container_width=True, height=300)

            st.markdown("### Total demand at the junction")
            st.dataframe(total_df, use_container_width=True, height=160)

            st.markdown("### Hourly energy profile")
            st.dataframe(hourly_df, use_container_width=True, height=320)

            fig1, ax1 = plt.subplots(figsize=(10, 5))
            x = np.arange(24)
            for col in ["Energy - Lower profile (MWh)", "Energy - Center profile (MWh)", "Energy - Upper profile (MWh)"]:
                if col in hourly_df.columns:
                    ax1.plot(x, hourly_df[col], linewidth=2, label=col.replace("Energy - ", "").replace(" profile (MWh)", ""))
            ax1.set_xlabel("Hour")
            ax1.set_ylabel("Energy (MWh)")
            ax1.set_title("Hourly energy demand profiles")
            ax1.grid(True, alpha=0.25)
            ax1.legend()
            fig1.tight_layout()
            st.pyplot(fig1, use_container_width=True)

            out_buffer = io.BytesIO()
            with pd.ExcelWriter(out_buffer, engine="openpyxl") as writer:
                theoretical_df.to_excel(writer, index=False, sheet_name="theoretical_energy")
                full_assumptions.to_excel(writer, index=False, sheet_name="charging_probability")
                traffic_df.to_excel(writer, index=False, sheet_name="traffic_inputs")
                demand_df.to_excel(writer, index=False, sheet_name="demand_by_vehicle")
                total_df.to_excel(writer, index=False, sheet_name="total_demand")
                hourly_df.to_excel(writer, index=False, sheet_name="hourly_profile")

            st.download_button(
                "⬇️ Download demand outputs (Excel)",
                data=out_buffer.getvalue(),
                file_name="demand_outputs.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

with tab1:
    st.markdown('<div class="summary-card"><b>Inputs.</b> All editable forecast and demand assumptions are grouped here.</div>', unsafe_allow_html=True)

    st.markdown("### Demand-side assumptions")

    st.markdown('<div class="eq-card"><div class="eq-title">1) Vehicle theoretical energy demand</div>'
                'E<sub>theoretical</sub> = daily km × kWh/km</div>', unsafe_allow_html=True)
    base_assumptions = default_assumptions_table()
    edited_energy = st.data_editor(
        base_assumptions[["Vehicle class", "Daily km", "Consumption (kWh/km)"]],
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        key="energy_inputs_editor"
    )

    st.markdown('<div class="eq-card"><div class="eq-title">2) Site charging share</div>'
                'S<sub>site</sub> = S<sub>public</sub> × S<sub>en-route</sub></div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    st.session_state["s_public_input"] = s1.number_input("S_public", min_value=0.0, max_value=1.0, value=DEFAULT_S_PUBLIC, step=0.01, format="%.2f")
    st.session_state["s_enroute_input"] = s2.number_input("S_en-route", min_value=0.0, max_value=1.0, value=DEFAULT_S_ENROUTE, step=0.01, format="%.2f")
    st.session_state["e_session_input"] = s3.number_input("E_session (kWh/session)", min_value=0.1, value=DEFAULT_E_SESSION, step=1.0)

    st.markdown('<div class="eq-card"><div class="eq-title">3) EV fleet share</div>'
                'Set the EV share used in the final demand equation for each vehicle class.</div>', unsafe_allow_html=True)
    ev_share_df = base_assumptions[["Vehicle class", "EV share (%)"]]
    st.data_editor(
        ev_share_df,
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        key="ev_share_editor"
    )

    st.markdown('<div class="eq-card"><div class="eq-title">4) Hourly profile</div>'
                'The daily total demand is distributed across 24 hours using this percentage profile.</div>', unsafe_allow_html=True)
    hourly_defaults_df = pd.DataFrame({
        "Hour": list(range(24)),
        "% of Daily Traffic": DEFAULT_HOURLY_PROFILE
    })
    st.data_editor(
        hourly_defaults_df,
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        key="hourly_profile_editor"
    )

    st.markdown("### Forecast-side assumptions")
    fc1, fc2, fc3 = st.columns(3)
    fc1.info(f"Excluded points: {excluded_points_text}")
    fc2.info(f"Excluded fit years: {drop_years_text}")
    fc3.info(f"Growth from {int(pivot_year)} to {int(target_year)}: {growth_total:.2f}")

st.markdown(
    '<p class="small-note">This version fixes the truncated DfT column names, keeps HGV demand based on all_HGVs, moves editable inputs into a dedicated tab, and adds a short findings summary at the top of each results tab.</p>',
    unsafe_allow_html=True
)
