"""Turn a sales csv that someone uploads into one clean number per day."""
import csv
import io
import re

import pandas as pd

DATE_NAMES = {"date", "day", "ds", "order date", "sale date", "sales date", "transaction date"}
UNIT_NAMES = {"units", "sales", "quantity", "qty", "demand", "y", "units sold", "value", "amount", "total"}


def _pick(header, names, what):
    found = [i for i, h in enumerate(header) if h in names]
    if len(found) != 1:
        raise ValueError(f"I could not tell which column holds the {what}. "
                         f"Name the two columns 'date' and 'units'.")
    return found[0]


def _numbers(text):
    clean = text.str.replace(r"[$€£\s]", "", regex=True)
    grouped = clean.str.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?")  # 1,234 but not 1,5
    return pd.to_numeric(clean.where(~grouped, clean.str.replace(",", "")), errors="coerce")


def _dates(text):
    """Read the dates in whichever single format fits every row."""
    options = []
    for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%m/%d/%y", "%d/%m/%y",
                "%d.%m.%Y", "%d-%m-%Y", "%m-%d-%Y"]:
        d = pd.to_datetime(text, format=fmt, errors="coerce")
        if d.notna().all():
            options.append(d)
    if not options:
        return None
    # 03/04/2024 can be March or April. The right reading leaves the fewest missing days.
    return min(options, key=lambda d: (d.max() - d.min()).days + 1 - d.nunique())


def read(data):
    """Return (units by day, list of notes about what was changed). Raises ValueError with advice."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    first = text.split("\n", 1)[0]
    sep = max(",;\t", key=first.count)
    try:
        rows = [r for r in csv.reader(io.StringIO(text), delimiter=sep) if any(c.strip() for c in r)]
    except csv.Error:
        raise ValueError("This does not look like a csv file.")
    if len(rows) < 2:
        raise ValueError("The file has no rows of sales.")
    header = [h.strip().lower().replace("_", " ") for h in rows[0]]
    at = _pick(header, DATE_NAMES, "date"), _pick(header, UNIT_NAMES, "units sold")
    short = [i for i, r in enumerate(rows[1:], 2) if len(r) <= max(at)]
    if short:
        raise ValueError(f"Row {short[0]} has too few columns.")
    dates, units = (pd.Series([r[i].strip() for r in rows[1:]]) for i in at)
    # A time after the date is fine: keep the date.
    dates = dates.map(lambda v: re.split(r"[T ]", v)[0])
    parsed, numbers = _dates(dates), _numbers(units)
    if parsed is None:
        odd = dates[pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce").isna()].index[0]
        raise ValueError(f"I could not read every date, for example '{dates[odd][:30]}' in row {odd + 2}. "
                         f"Write dates like 2024-03-31.")
    if numbers.isna().any() or not numbers.abs().lt(1e12).all():
        bad = numbers.index[~numbers.abs().lt(1e12)][0]
        raise ValueError(f"'{units[bad][:30]}' in row {bad + 2} is not a number I can use.")

    notes = []
    daily = numbers.groupby(parsed).sum().sort_index()
    if len(daily) < len(numbers):
        notes.append(f"{len(numbers):,} rows were added up into {len(daily):,} days.")
    if (daily < 0).any():
        raise ValueError(f"Sales on {daily.index[daily < 0][0]:%Y-%m-%d} are below zero.")
    if (daily.index[-1] - daily.index[0]).days > 365 * 50:
        raise ValueError("The dates span more than 50 years. Please check the date column.")
    full = daily.asfreq("D")
    gaps = int(full.isna().sum())
    if gaps:
        notes.append(f"{gaps:,} days were not in the file. They are stored as zero, which means closed.")
    full = full.fillna(0.0)
    full.index.name, full.name = "date", "units"
    return full, notes
