"""Reproduce the river data summaries from the raw EPD snapshot."""

import csv

import pandas as pd

from .download_data import RAW_DIR, YEARS, csv_name


METADATA = ["Water Control Zone", "River", "Station", "Dates", "Sample No"]
TARGET = "𝐸. 𝑐𝑜𝑙𝑖  (counts/100mL)"
FAECAL_COLIFORMS = "Faecal Coliforms (counts/100mL)"
FLOW = "Flow (m³/s)"
DO_SATURATION = "Dissolved Oxygen (%saturation)"
SALINITY = "Salinity (psu)"
SPLITS = {"Train": (2015, 2022), "Validation": (2023, 2023), "Test": (2024, 2025)}
CLASSES = ["<=1000", ">1000 to <=10000", ">10000", "Unassigned"]
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"


def load_snapshot(years=YEARS):
    """Read source tokens verbatim and check row width, header and sampling year."""
    frames = []
    expected_header = None
    for year in years:
        path = RAW_DIR / csv_name(year)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader)
            rows = list(reader)
        if expected_header is None:
            expected_header = header
        if (header != expected_header or header[:5] != METADATA or len(set(header)) != 56
                or len(header) != 56 or TARGET not in header or FAECAL_COLIFORMS not in header):
            raise ValueError(f"Unexpected CSV header in {path.name}")
        if not rows or any(len(row) != len(header) for row in rows):
            raise ValueError(f"Empty CSV or unexpected row width in {path.name}")
        frame = pd.DataFrame(rows, columns=header)
        if frame[METADATA].isin(["", "null"]).any().any():
            raise ValueError(f"Missing metadata in {path.name}")
        if not frame["Dates"].str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all():
            raise ValueError(f"Non-ISO sampling date in {path.name}")
        dates = pd.to_datetime(frame["Dates"], format="%Y-%m-%d", errors="raise")
        if not dates.dt.year.eq(year).all():
            raise ValueError(f"Sampling date disagrees with file year in {path.name}")
        frames.append(frame.assign(year=dates.dt.year, month=dates.dt.month))
    return pd.concat(frames, ignore_index=True), expected_header


def inspect_measurements(raw):
    """Identify missing, numeric and strictly left-censored source values."""
    tokens = raw.apply(lambda column: column.str.strip())
    missing = tokens.isin(["", "null"])
    left = tokens.apply(lambda column: column.str.fullmatch(f"<{NUMBER}"))
    exact = tokens.apply(lambda column: column.str.fullmatch(NUMBER))
    unexpected = ~(missing | left | exact)
    if unexpected.any().any():
        examples = tokens.where(unexpected).stack().value_counts().head(10).to_dict()
        raise ValueError(f"Unrecognized measurement tokens: {examples}")
    numbers = tokens.apply(lambda column: pd.to_numeric(column.str.removeprefix("<"), errors="coerce"))
    if numbers.isna().ne(missing).any().any():
        raise ValueError("One or more numeric measurement tokens could not be parsed")
    return missing, left, numbers


def audit_labels(values, left):
    """Count proposed classes, assigning censored counts only when the upper bound suffices."""
    labels = pd.Series("Unassigned", index=values.index)
    exact = ~left & values.ge(0)
    labels.loc[(exact & values.le(1000)) | (left & values.gt(0) & values.le(1000))] = CLASSES[0]
    labels.loc[exact & values.gt(1000) & values.le(10000)] = CLASSES[1]
    labels.loc[exact & values.gt(10000)] = CLASSES[2]
    return labels


def print_coverage(frame, header):
    """Summarize chronology, station reuse and candidate duplicate keys."""
    print(f"Schema: {len(header)} common columns, {len(header) - len(METADATA)} measurements")
    for column in METADATA:
        print(f"{column}: {frame[column].nunique():,} distinct values")
    print(f"Sample No values: {sorted(frame['Sample No'].unique())}")
    print(f"Extra copies of exact rows: {frame.duplicated(header).sum():,}")
    print(f"Extra rows sharing Station/Dates: {frame.duplicated(['Station', 'Dates']).sum():,}")
    print(f"Extra rows sharing Station/year/month: {frame.duplicated(['Station', 'year', 'month']).sum():,}")
    for column in ["River", "Water Control Zone"]:
        print(f"Station codes mapping to more than one {column}: "
              f"{frame.groupby('Station')[column].nunique().gt(1).sum()}")
    in_train = frame["year"].le(SPLITS["Train"][1])
    later_stations = set(frame.loc[~in_train, "Station"]) - set(frame.loc[in_train, "Station"])
    print("Later stations absent from training:")
    print(frame.loc[frame["Station"].isin(later_stations)].groupby(["year", "Station", "River"]).size())
    print("\nMonthly row counts:")
    print(pd.crosstab(frame["year"], frame["month"]).to_string())


def print_targets(frame, raw, missing, left, numbers, masks):
    """Report coverage and class support under the proposed target rule."""
    labels = audit_labels(numbers[TARGET], left[TARGET])
    coverage = frame.groupby("year").agg(
        Rows=("Dates", "size"), First=("Dates", "min"), Last=("Dates", "max"), Stations=("Station", "nunique")
    )
    print("\nYearly coverage and class counts:")
    print(coverage.join(pd.crosstab(frame["year"], labels).reindex(columns=CLASSES, fill_value=0)).to_string())
    print("\nSplit class counts and percentages of labeled rows:")
    for name, mask in masks.items():
        counts = labels[mask].value_counts().reindex(CLASSES, fill_value=0)
        percentages = counts.iloc[:3] / counts.iloc[:3].sum() * 100
        print(f"{name}: {counts.to_dict()}, {percentages.round(2).to_dict()}%, "
              f"censored {raw.loc[mask & left[TARGET], TARGET].value_counts().to_dict()}")
    exact = numbers.loc[~(left[TARGET] | missing[TARGET]), TARGET]
    print(f"Exact E. coli range: {exact.min():g}–{exact.max():g}")
    print(f"Exact counts at the cutoffs: {exact[exact.isin([1000, 10000])].value_counts().to_dict()}")
    print(f"Missing E. coli: {missing[TARGET].sum()}")


def print_predictor_quality(frame, raw, missing, left, numbers, masks):
    """Report missing and censored rates plus training-only feature diagnostics."""
    print(f"\nMeasurement cells: {raw.size:,}, exact {raw.size - missing.sum().sum() - left.sum().sum():,}, "
          f"left-censored {left.sum().sum():,}, missing {missing.sum().sum():,}")
    print(f"Missing tokens: {raw.where(missing).stack().value_counts().to_dict()}")
    print(f"Negative exact measurements: {(numbers.lt(0) & ~left).sum().sum()}")
    print("\nMissing counts and percent left-censored (against all rows in each split):")
    table = {}
    for name, mask in masks.items():
        table[f"{name} missing (n)"] = missing.loc[mask].sum()
        table[f"{name} < (%)"] = left.loc[mask].mean().mul(100).round(2)
    print(pd.DataFrame(table).to_string())
    print("\nMissing cells by year and field:")
    print(missing.loc[:, missing.any()].groupby(frame["year"]).sum().to_string())
    for column in raw:
        limits = raw.loc[left[column], column].value_counts()
        if len(limits) > 1:
            print(f"Multiple reported bounds in {column}: {limits.to_dict()}")

    train = masks["Train"]
    flow_by_station = missing.loc[train, FLOW].groupby(frame.loc[train, "Station"]).all()
    print(f"\nTraining stations with no Flow measurements: {flow_by_station.sum()}/{len(flow_by_station)}")
    exact = numbers.loc[train].mask(left.loc[train])
    for x, y in [(DO_SATURATION, "Dissolved Oxygen (mg/L)"), (SALINITY, "Conductivity (μS/cm)")]:
        print(f"Training Pearson r between {x} and {y}: {exact[x].corr(exact[y]):.3f}")
    keep = missing.loc[train].mean().le(0.40) & left.loc[train].mean().le(0.50)
    excluded = [TARGET, FAECAL_COLIFORMS, FLOW, DO_SATURATION, SALINITY]
    features = [column for column in raw if keep[column] and column not in excluded]
    print(f"\nRecommended features ({len(features)}):")
    print("\n".join(features))
    print(f"Rows with missing values among these features: {missing[features].any(axis=1).sum():,}")


def main():
    """Print reproducible evidence for the data quality report."""
    frame, header = load_snapshot()
    raw = frame[header[len(METADATA):]]
    missing, left, numbers = inspect_measurements(raw)
    masks = {name: frame["year"].between(first, last) for name, (first, last) in SPLITS.items()}
    print_coverage(frame, header)
    print_targets(frame, raw, missing, left, numbers, masks)
    print_predictor_quality(frame, raw, missing, left, numbers, masks)


if __name__ == "__main__":
    main()
