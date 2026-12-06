#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 14:04:19 2026
@author: jaanajurvansuu

Prepare daily water-quality predictors and infection outcomes.

Reads raw water measurements, fish-removal records and forward-GAM results.
Calculates daily water-quality means and four bottom-turbidity time-of-day
means. Uses recorded infection outcomes on logbook days and adjusted GAM
density on unrecorded days. GAM probabilities are converted to binary labels
at 0.5. Outcomes are marked observed, forward_gam or unavailable.

Water data are not imputed here. Fit the imputer within each training period.
The low-density rule affects density, not the probability-based label.

Inputs:
    WaterAnalysisRawData.csv
    SaprolengiaInfections24_25.csv
    forward_gam_28_splines_5_lambda/forward_gam_daily.csv

Output:
    combined_analysis_output/prepared_daily_data.csv

The output is overwritten when rerun. Exclude GAM outcome columns from
water-quality predictors in later scripts.
"""
from pathlib import Path
import numpy as np
import pandas as pd

# Settings
DATA_FOLDER = Path.home() / "saprolegnia-infection-ml-2025-main"
OUT = DATA_FOLDER / "combined_analysis_output"
GAM_FILE = DATA_FOLDER / "forward_gam_lambda" / "forward_gam_daily.csv"
START_DATE = "2024-03-20"
END_DATE = "2025-08-31"
GAM_PROBABILITY_THRESHOLD = 0.5
OUT.mkdir(parents=True, exist_ok=True)

# 1. Aggregate raw water-quality measurements
raw = pd.read_csv(DATA_FOLDER / "WaterAnalysisRawData.csv", parse_dates=["Timestamp"])
raw = raw.dropna(subset=["Timestamp"]).sort_values("Timestamp")
raw["period"] = pd.cut(
    raw["Timestamp"].dt.hour, bins=[0, 6, 12, 18, 24],
    labels=["night", "morning", "afternoon", "evening"], right=False,
)
turbidity_column = "turbidity_bottom_FTUeq"
daily_columns = [
    column for column in raw.select_dtypes(include="number").columns
    if column != turbidity_column
]
water = raw.groupby(pd.Grouper(key="Timestamp", freq="D"))[daily_columns].mean()
turbidity = (
    raw.groupby(
        [pd.Grouper(key="Timestamp", freq="D"), "period"], observed=True
    )[turbidity_column]
    .mean().unstack()
    .reindex(columns=["night", "morning", "afternoon", "evening"])
)
turbidity.columns = [f"{turbidity_column}_{period}" for period in turbidity.columns]
water = water.join(turbidity).reset_index()
water = water[
    (water["Timestamp"] >= pd.Timestamp(START_DATE))
    & (water["Timestamp"] <= pd.Timestamp(END_DATE))
]

# 2. Read walk-forward GAM results
gam = pd.read_csv(GAM_FILE, parse_dates=["Timestamp"])
if gam.empty:
    raise ValueError("The forward-GAM file is empty.")
if gam["Timestamp"].duplicated().any():
    raise ValueError("Duplicate dates in the forward-GAM data.")
required_gam_columns = ["Timestamp", "gam_density_adjusted", "gam_probability"]
missing = [column for column in required_gam_columns if column not in gam.columns]
if missing:
    raise ValueError(f"Missing forward-GAM columns: {missing}")
gam = gam[required_gam_columns].copy()
gam = gam.rename(columns={"gam_density_adjusted": "gam_density"})
gam["gam_density"] = pd.to_numeric(gam["gam_density"], errors="coerce")
gam["gam_probability"] = pd.to_numeric(gam["gam_probability"], errors="coerce")

# 3. Read and aggregate fish-removal records
records = pd.read_csv(
    DATA_FOLDER / "SaprolengiaInfections24_25.csv", parse_dates=["Timestamp"]
)
records = records.dropna(subset=["Timestamp"]).copy()
records["Timestamp"] = records["Timestamp"].dt.normalize()
records["Removed"] = pd.to_numeric(records["Removed"], errors="coerce")
records["Volume"] = pd.to_numeric(records["Volume"], errors="coerce")
if records["Removed"].isna().any():
    raise ValueError("Missing or non-numeric Removed values.")
daily_records = (
    records.groupby("Timestamp")
    .agg(
        removed=("Removed", "sum"),
        volume=("Volume", lambda x: x.sum(min_count=1)),
    )
    .reset_index()
)

# 4. Combine water data, GAM results and records
result = (
    water.merge(gam, on="Timestamp", how="left", validate="one_to_one")
    .merge(daily_records, on="Timestamp", how="left", validate="one_to_one")
)
observed = result["removed"].notna()
unrecorded = ~observed

# Recorded presence and density
result["observed_presence"] = np.where(
    observed, (result["removed"] > 0).astype(float), np.nan
)
result["observed_density"] = (
    result["removed"] / result["volume"].where(result["volume"] > 0)
).where(observed)
zero_days = observed & result["removed"].eq(0)
result.loc[zero_days, "observed_density"] = 0.0

# 5. Construct combined outcomes
result["combined_density"] = result["observed_density"]
result.loc[unrecorded, "combined_density"] = result.loc[unrecorded, "gam_density"]

result["combined_presence"] = result["observed_presence"]
estimated = unrecorded & result["gam_probability"].notna()
result.loc[estimated, "combined_presence"] = (
    result.loc[estimated, "gam_probability"] >= GAM_PROBABILITY_THRESHOLD
).astype(float)

result["outcome_source"] = np.select(
    [observed, estimated],
    ["observed", "forward_gam"],
    default="unavailable",
)

# 6. Save and report
output_file = OUT / "prepared_daily_data.csv"
result.to_csv(output_file, index=False)
print("Saved:", output_file)
print("\nOutcome source counts:")
print(result["outcome_source"].value_counts().to_string())
print("\nCombined positive and negative labels:")
print(result["combined_presence"].value_counts(dropna=False).to_string())
print("\nGAM probability threshold:", GAM_PROBABILITY_THRESHOLD)
print("No water-data imputation has been applied.")
