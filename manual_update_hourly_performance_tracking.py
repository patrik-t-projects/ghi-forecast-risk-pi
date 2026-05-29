import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    REPORTS_DIR,
    GHI_THRESHOLD,
    MIN_SAMPLES,
    NONNEGATIVE_WEIGHTS,
    QUANTILE,
    RISK_WINDOW,
    TOP_QUANTILE,
    TOP_RISK_PENALTY_WEIGHT,
    USE_RANK_FEATURES,
)
from GHI_forecast_risk_Fit_Performance import build_risk_feature_dataframe
from GHI_forecast_risk_functions import compute_future_quantile_error_band, fit_risk_score_from_features


MODEL = "ICON1"
START_DATE = globals().get("START_DATE", "2026-05-04")
END_DATE = globals().get("END_DATE", "2026-05-15")
HIST_START_DATE = "2026-03-21"
risk_window = RISK_WINDOW
quantile = QUANTILE
min_samples = MIN_SAMPLES

REPORT_DATA_PATH = REPORTS_DIR / f"GHI_forecast_risk_report_data_{MODEL}.csv"


def clean_float(value):
    if pd.isna(value):
        return None
    return float(value)


def performance_percent_and_rank_rmse(error, risk):
    tmp = pd.DataFrame({"error": error, "risk": risk}).replace([np.inf, -np.inf], np.nan).dropna()
    tmp = tmp[tmp["risk"] != 0].copy()

    if len(tmp) < 3:
        return np.nan, np.nan

    x_error = tmp["error"].abs()
    y_risk = tmp["risk"].abs()

    if x_error.nunique() < 2 or y_risk.nunique() < 2:
        return np.nan, np.nan

    error_rank = x_error.rank(method="average", pct=True)
    risk_rank = y_risk.rank(method="average", pct=True)
    rank_rmse = np.sqrt(((risk_rank - error_rank) ** 2).mean())
    kendall_tau = y_risk.corr(x_error, method="kendall")

    return 100 * (kendall_tau + 1) / 2, 100 * rank_rmse


def upsert_report_data_csv(path, new_rows):
    new_df = pd.DataFrame(new_rows)

    if new_df.empty:
        return pd.read_csv(path) if path.exists() else new_df

    if path.exists():
        old_df = pd.read_csv(path)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df.copy()

    combined = combined.drop_duplicates(
        subset=["row_type", "Datetime UTC", "model"],
        keep="last",
    )
    combined = combined.sort_values(["row_type", "Datetime UTC", "model"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)

    if "Datetime UTC" in combined.columns:
        combined["Datetime UTC"] = pd.to_datetime(combined["Datetime UTC"], utc=True)

    return combined


def load_report_data_csv(path):
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)

    if "Datetime UTC" in df.columns:
        df["Datetime UTC"] = pd.to_datetime(df["Datetime UTC"], utc=True)

    return df


def remove_performance_rows_in_backfill_window(path, start_date, end_date):
    if not path.exists():
        return 0

    df = pd.read_csv(path)

    if df.empty or "Datetime UTC" not in df.columns:
        return 0

    dt = pd.to_datetime(df["Datetime UTC"], utc=True)
    start_dt = pd.to_datetime(start_date, utc=True)
    end_dt = pd.to_datetime(end_date, utc=True)
    row_type = df["row_type"] if "row_type" in df.columns else pd.Series("", index=df.index)
    model = df["model"] if "model" in df.columns else pd.Series("", index=df.index)

    remove_mask = (
        model.eq(MODEL)
        & row_type.isin(["historical_performance", "yesterday_ordering_performance"])
        & (dt >= start_dt)
        & (dt <= end_dt)
    )

    removed = int(remove_mask.sum())

    if removed > 0:
        df = df.loc[~remove_mask].copy()
        df.to_csv(path, index=False)

    return removed


def load_source_data():
    df_rad = pd.read_csv(DATA_DIR / "station_radiation_CH_interp_year_2026.csv", sep=";")
    df_metrics = pd.read_csv(DATA_DIR / "station_metrics_CH_interp_year_2026.csv", sep=";")

    df_rad["Datetime UTC"] = pd.to_datetime(df_rad["Datetime"], utc=True)
    df_rad = df_rad.drop(columns="Datetime")

    df_metrics["Datetime UTC"] = pd.to_datetime(df_metrics["Datetime"], utc=True)
    df_metrics = df_metrics.drop(columns="Datetime")

    return df_rad, df_metrics


def predict_percentile_risk(df_features_target, df_features_hist, fit_result):
    output_col = fit_result["output_col"]
    feature_cols = fit_result["feature_cols"]
    model_info = fit_result["hourly_model_info"]
    weights = np.asarray(model_info["weights"], dtype=float)

    x_hist = df_features_hist[feature_cols].copy()

    if fit_result.get("use_rank_features", False):
        x_hist = x_hist.rank(method="average", pct=True)

    hist_raw_risk = x_hist.values @ weights

    if "intercept" in model_info:
        hist_raw_risk += float(model_info["intercept"])

    hist_raw_risk = np.sort(hist_raw_risk[np.isfinite(hist_raw_risk)])

    x_target = df_features_target[feature_cols].copy()

    if fit_result.get("use_rank_features", False):
        x_target_ranked = x_target.copy()

        for col in feature_cols:
            hist_values = df_features_hist[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            hist_values = np.sort(hist_values)
            target_values = x_target[col].to_numpy(dtype=float)

            x_target_ranked[col] = [
                np.searchsorted(hist_values, val, side="right") / len(hist_values)
                if len(hist_values) > 0 and np.isfinite(val)
                else np.nan
                for val in target_values
            ]

        x_target = x_target_ranked

    target_raw_risk = x_target.values @ weights

    if "intercept" in model_info:
        target_raw_risk += float(model_info["intercept"])

    if len(hist_raw_risk) == 0:
        return pd.Series(np.nan, index=df_features_target.index)

    return pd.Series(
        [
            100 * np.searchsorted(hist_raw_risk, val, side="right") / len(hist_raw_risk)
            if np.isfinite(val)
            else np.nan
            for val in target_raw_risk
        ],
        index=df_features_target.index,
    )


def build_features(df_rad, df_metrics, start_dt, end_dt):
    df_rad_window = df_rad[
        (df_rad["Datetime UTC"] >= start_dt)
        & (df_rad["Datetime UTC"] < end_dt)
    ].copy()
    df_metrics_window = df_metrics[
        (df_metrics["Datetime UTC"] >= start_dt)
        & (df_metrics["Datetime UTC"] < end_dt)
    ].copy()

    return build_risk_feature_dataframe(
        df_rad=df_rad_window,
        df_metrics=df_metrics_window,
        model=MODEL,
        start_date=start_dt.strftime("%Y-%m-%d"),
        end_date=end_dt.strftime("%Y-%m-%d"),
        ghi_threshold=GHI_THRESHOLD,
        target_horizons=(0,),
    )


def rows_for_day(df_rad, df_metrics, target_day):
    target_start = pd.Timestamp(target_day).tz_convert("UTC")
    target_end = target_start + pd.Timedelta(days=1)
    hist_start = pd.to_datetime(HIST_START_DATE, utc=True)

    df_features_hist, feature_info = build_features(df_rad, df_metrics, hist_start, target_start)

    fit_result, plot_context = fit_risk_score_from_features(
        df_features=df_features_hist,
        feature_cols=feature_info["feature_cols"],
        metric_cols=feature_info["metric_cols"],
        model=feature_info["model"],
        start_date=feature_info["start_date"],
        end_date=feature_info["end_date"],
        ghi_threshold=feature_info["ghi_threshold"],
        figsize=(10, 5),
        horizon_colors=feature_info["horizon_colors"],
        use_rank_features=USE_RANK_FEATURES,
        nonnegative_weights=NONNEGATIVE_WEIGHTS,
        verbose=False,
        top_risk_penalty_weight=TOP_RISK_PENALTY_WEIGHT,
        top_quantile=TOP_QUANTILE,
    )

    df_features_target, _ = build_features(df_rad, df_metrics, target_start, target_end)

    error_col = f"MeteoSwiss - {MODEL}_d0"
    hourly_output_col = fit_result["output_col"]
    hourly_abs_error_col = f"abs {error_col}"

    df_rad_hist_error = df_rad[
        (df_rad["Datetime UTC"] >= hist_start)
        & (df_rad["Datetime UTC"] < target_start)
    ].copy()
    df_rad_hist_error[error_col] = df_rad_hist_error["MeteoSwiss stations"] - df_rad_hist_error[f"{MODEL} prev day 0"]

    df_features_target = compute_future_quantile_error_band(
        df_error_hist=df_rad_hist_error,
        df_features_hist=df_features_hist,
        df_features_future=df_features_target,
        fit_result=fit_result,
        error_col=error_col,
        risk_window=risk_window,
        quantile=quantile,
        min_samples=min_samples,
        smooth=True,
        enforce_monotonic=True,
    )
    df_features_target[hourly_output_col] = predict_percentile_risk(
        df_features_target,
        df_features_hist,
        fit_result,
    )

    feature_cols = fit_result["feature_cols"]

    df_target_actual = df_features_target[["Datetime UTC", hourly_output_col, "q95_error_band"] + feature_cols].merge(
        df_rad[
            (df_rad["Datetime UTC"] >= target_start)
            & (df_rad["Datetime UTC"] < target_end)
        ][["Datetime UTC", "MeteoSwiss stations", f"{MODEL} prev day 0", f"{MODEL} prev day 1", f"{MODEL} prev day 2", f"{MODEL} prev day 3"]],
        on="Datetime UTC",
        how="left",
    )
    df_target_actual[hourly_abs_error_col] = (
        df_target_actual["MeteoSwiss stations"] - df_target_actual[f"{MODEL} prev day 0"]
    ).abs()

    df_fit_hist = plot_context["df_fit"].copy()
    df_fit_hist[hourly_abs_error_col] = df_fit_hist[error_col].abs()
    tmp_hourly = df_fit_hist.dropna(subset=[hourly_abs_error_col, hourly_output_col]).copy()
    historical_performance_percent, historical_rank_rmse = performance_percent_and_rank_rmse(
        tmp_hourly[hourly_abs_error_col],
        tmp_hourly[hourly_output_col],
    )

    rows = []

    for _, row in df_target_actual.iterrows():
        q95_lower = (
            max(0, row[f"{MODEL} prev day 0"] - row["q95_error_band"])
            if pd.notna(row[f"{MODEL} prev day 0"]) and pd.notna(row["q95_error_band"])
            else np.nan
        )
        q95_upper = (
            row[f"{MODEL} prev day 0"] + row["q95_error_band"]
            if pd.notna(row[f"{MODEL} prev day 0"]) and pd.notna(row["q95_error_band"])
            else np.nan
        )

        out = {
            "row_type": "ghi",
            "Datetime UTC": pd.Timestamp(row["Datetime UTC"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": MODEL,
            "MeteoSwiss stations": clean_float(row["MeteoSwiss stations"]),
            f"{MODEL} prev day 0": clean_float(row[f"{MODEL} prev day 0"]),
            f"{MODEL} prev day 1": clean_float(row[f"{MODEL} prev day 1"]),
            f"{MODEL} prev day 2": clean_float(row[f"{MODEL} prev day 2"]),
            f"{MODEL} prev day 3": clean_float(row[f"{MODEL} prev day 3"]),
            "q95_error_band": clean_float(row["q95_error_band"]),
            "q95_lower": clean_float(q95_lower),
            "q95_upper": clean_float(q95_upper),
        }

        for d in range(4):
            prev_col = f"{MODEL} prev day {d}"
            out[f"MeteoSwiss - {MODEL}_d{d}"] = (
                clean_float(row["MeteoSwiss stations"] - row[prev_col])
                if pd.notna(row["MeteoSwiss stations"]) and pd.notna(row[prev_col])
                else None
            )

        rows.append(out)

        prediction_out = {
            "row_type": "hourly_prediction",
            "Datetime UTC": pd.Timestamp(row["Datetime UTC"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": MODEL,
            "predicted_hourly_risk_score": clean_float(row[hourly_output_col]),
            "q95_error_band": clean_float(row["q95_error_band"]),
            "hourly_error_q95_left": 0.0,
            "hourly_error_q95_mid": clean_float(0.5 * row["q95_error_band"]),
            "hourly_error_q95_right": clean_float(row["q95_error_band"]),
            "actual_abs_hourly_forecast_error": clean_float(row[hourly_abs_error_col]),
            "actual_y_predicted_risk_score": clean_float(row[hourly_output_col]),
        }

        for col in feature_cols:
            prediction_out[col] = clean_float(row[col])

        rows.append(prediction_out)

    rows.append(
        {
            "row_type": "historical_performance",
            "Datetime UTC": target_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": MODEL,
            "kendall_tau_percent": clean_float(historical_performance_percent),
            "rank_rmse_percent": clean_float(historical_rank_rmse),
            "n_hours": int(len(tmp_hourly)),
        }
    )

    return rows


def yesterday_ordering_performance_row(df_rad, df_report, target_day):
    if df_report.empty:
        return None

    target_start = pd.Timestamp(target_day).tz_convert("UTC")
    target_end = target_start + pd.Timedelta(days=1)
    error_col = f"actual_abs_hourly_forecast_error"

    prediction_rows = df_report[
        (df_report["row_type"] == "hourly_prediction")
        & (df_report["model"] == MODEL)
        & (df_report["Datetime UTC"] >= target_start)
        & (df_report["Datetime UTC"] < target_end)
    ][["Datetime UTC", "predicted_hourly_risk_score"]].copy()

    if prediction_rows.empty:
        return None

    actual_rows = df_rad[
        (df_rad["Datetime UTC"] >= target_start)
        & (df_rad["Datetime UTC"] < target_end)
    ][["Datetime UTC", "MeteoSwiss stations", f"{MODEL} prev day 0"]].copy()
    actual_rows[error_col] = (actual_rows["MeteoSwiss stations"] - actual_rows[f"{MODEL} prev day 0"]).abs()

    tmp = prediction_rows.merge(
        actual_rows[["Datetime UTC", error_col]],
        on="Datetime UTC",
        how="inner",
    ).dropna(subset=["predicted_hourly_risk_score", error_col])

    tau = tmp[error_col].corr(tmp["predicted_hourly_risk_score"], method="kendall") if (
        len(tmp) >= 3
        and tmp[error_col].nunique() > 1
        and tmp["predicted_hourly_risk_score"].nunique() > 1
    ) else np.nan

    return {
        "row_type": "yesterday_ordering_performance",
        "Datetime UTC": target_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": MODEL,
        "kendall_tau_percent": clean_float(100 * tau),
        "n_hours": int(len(tmp)),
    }


def main():
    df_rad, df_metrics = load_source_data()

    start_dt = pd.to_datetime(START_DATE, utc=True)
    end_dt = pd.to_datetime(END_DATE, utc=True)
    measured_days = (
        df_rad.loc[
            (df_rad["Datetime UTC"] >= start_dt)
            & (df_rad["Datetime UTC"] <= end_dt + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
            & df_rad["MeteoSwiss stations"].notna(),
            "Datetime UTC",
        ]
        .dt.floor("D")
        .drop_duplicates()
        .sort_values()
    )

    skipped = []
    saved_rows = 0
    removed_rows = remove_performance_rows_in_backfill_window(REPORT_DATA_PATH, START_DATE, END_DATE)

    for day_index, target_day in enumerate(measured_days):
        try:
            rows = rows_for_day(df_rad, df_metrics, target_day)
            df_report = upsert_report_data_csv(REPORT_DATA_PATH, rows)
            saved_rows += len(rows)

            if day_index > 0:
                ordering_row = yesterday_ordering_performance_row(df_rad, df_report, target_day)

                if ordering_row is not None:
                    df_report = upsert_report_data_csv(REPORT_DATA_PATH, [ordering_row])
                    saved_rows += 1

            print(f"{target_day.strftime('%Y-%m-%d')}: saved {len(rows)} prediction/history row(s)")
        except Exception as exc:
            skipped.append((target_day.strftime("%Y-%m-%d"), str(exc)))
            print(f"{target_day.strftime('%Y-%m-%d')}: skipped ({exc})")

    df_report = load_report_data_csv(REPORT_DATA_PATH)

    print(f"Saved/updated {saved_rows} row(s) to {REPORT_DATA_PATH}")
    print(f"Removed {removed_rows} old performance row(s) from {START_DATE} through {END_DATE}.")
    print(f"Report CSV now has {len(df_report)} row(s).")

    if skipped:
        print("Skipped days:")
        for day, reason in skipped:
            print(f"  {day}: {reason}")


if __name__ == "__main__":
    main()
