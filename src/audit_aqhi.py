"""Count usable AQHI forecast windows for the 2022–2024 study."""

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "air_quality"
YEARS = (2022, 2023, 2024)
ZONE = "Asia/Hong_Kong"
ROADSIDE = {"Causeway Bay", "Central", "Mong Kok"}
BANDS = (0, 1, 2)
MISSING_TOKENS = {"", "-", "*", "-*"}
VALID = re.compile(r"(?:[1-9]|10\+?)\*?\Z")


def parse(path):
    """Read hourly rows and keep the source tokens for data quality counts."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(row for row in reader if row[:2] == ["Date", "Hour"])
        entries = []
        day = None
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{path.name}: unexpected row length after the header")
            if row[0]:
                day = pd.Timestamp(row[0], tz=ZONE)
            if row[1] == "Daily Max":
                continue
            hour = int(row[1])
            if not 1 <= hour <= 24 or day is None or day.strftime("%Y%m") != path.name[:6]:
                raise ValueError(f"{path.name}: invalid date/hour {day}, {hour}")
            entries.append([day + pd.Timedelta(hours=hour), *map(str.strip, row[2:])])
    return pd.DataFrame(entries, columns=["timestamp", *header[2:]]).set_index(
        "timestamp", verify_integrity=True
    ).sort_index()


def split(year):
    full = pd.date_range(f"{year}-01-01 01:00", f"{year + 1}-01-01", freq="h", tz=ZONE)
    months = [parse(RAW / f"{year}{month:02d}_Eng.csv") for month in range(1, 13)]
    if not all(month.columns.equals(months[0].columns) for month in months):
        raise ValueError(f"{year}: inconsistent station headers")
    raw = pd.concat(months, verify_integrity=True)
    if not raw.index.difference(full).empty:
        raise ValueError(f"{year}: timestamps outside the reporting year")
    absent = full.difference(raw.index)
    print(f"{year}: {len(raw)} of {len(full)} hourly rows, {len(raw.columns)} station columns")
    if len(absent):
        print("Absent timestamp range", absent.min(), absent.max())
    token_counts = Counter(raw.to_numpy().ravel())
    unrecognized = {token for token in token_counts if token not in MISSING_TOKENS and not VALID.fullmatch(token)}
    if unrecognized:
        raise ValueError(f"{year}: unrecognized AQHI tokens {unrecognized}")
    starred = sum(count for token, count in token_counts.items() if VALID.fullmatch(token) and token.endswith("*"))
    print("Missing tokens", {token: token_counts[token] for token in sorted(MISSING_TOKENS)},
          f"numeric substitutions={starred}, valid direct={raw.size - starred - sum(token_counts[t] for t in MISSING_TOKENS)}")
    values = raw.replace("10+", "11").apply(pd.to_numeric, errors="coerce")
    print("Rows without any direct reading", int(values.isna().all(axis=1).sum()))
    return values.reindex(full)


def summarize(wide, stations, target):
    """Count the timestamp windows without fitting preprocessing or any model."""
    current = wide[target]
    future = current.shift(-6)
    month = (wide.index - pd.Timedelta(hours=1)).month
    width = 24 * len(stations)
    row_counts = wide[stations].notna().sum(axis=1)
    observed = row_counts.rolling(24).sum()
    # AQHI is based on the last three hours of pollutant data. Give the first
    # AQHI lag two extra hours so even its underlying measurements stay within the block.
    bounds = pd.Series(False, index=wide.index)
    bounds.iloc[25:-6] = True
    available = bounds & current.notna() & future.notna()
    eligible = available & observed.ge(np.ceil(0.90 * width))
    complete = available & observed.eq(width)
    target_class = pd.cut(future, [0, 3, 6, 11], labels=BANDS)
    for name, mask in {"valid_targets": available, "eligible": eligible, "complete": complete}.items():
        print(name, int(mask.sum()), target_class[mask].value_counts().reindex(BANDS, fill_value=0).tolist())
    print("structural", int(bounds.sum()), "days with 7+",
          int(target_class[eligible & (target_class == 2)].index.normalize().nunique()))
    print("eligible range", wide.index[eligible][[0, -1]].tolist())
    print("eligible by month", eligible.groupby(month).sum().tolist())
    print("missing percent in eligible predictors", float((1 - observed[eligible].mean()/width)*100))
    if wide.index[0].year == 2022:
        lags = [wide[stations].shift(lag).loc[eligible] for lag in range(24)]
        print("train lag cols with >1 unique observed value",
              int(sum(matrix.nunique().gt(1).sum() for matrix in lags)))


def main():
    """Verify the archive snapshot and print coverage and window counts."""
    paths = [RAW / f"{year}{month:02d}_Eng.csv" for year in YEARS for month in range(1, 13)]
    snapshot = hashlib.sha256()
    for path in paths:
        snapshot.update(path.name.encode("utf-8"))
        snapshot.update(path.read_bytes())
    print("2022–2024 CSV snapshot SHA-256", snapshot.hexdigest())
    blocks = [split(year) for year in YEARS]
    train = blocks[0]
    coverage = pd.DataFrame({year: wide.notna().mean() for year, wide in zip(YEARS, blocks)})
    coverage["min_train_month"] = train.notna().groupby((train.index - pd.Timedelta(hours=1)).month).mean().min()
    coverage["train_7+"] = train.ge(7).sum()
    print(coverage.round(5).to_string())
    station_mask = (coverage[2022] >= 0.95) & (coverage["min_train_month"] >= 0.80)
    stations = coverage[station_mask].index.tolist()
    # Select an ambient target using training coverage and rare-class support.
    general = coverage[station_mask & ~coverage.index.isin(ROADSIDE)]
    target = general["train_7+"].idxmax()
    print("Selected station panel:", stations, "columns", 24 * len(stations), "target", target)
    for wide in blocks:
        print("Reporting year", wide.index[0].year)
        summarize(wide, stations, target)


if __name__ == "__main__":
    main()
