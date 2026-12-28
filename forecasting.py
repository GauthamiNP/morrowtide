"""Models and backtest helpers for the 30-day food-demand forecast.

Every model has the same signature: model(history, future_days) -> array of forecast units.
`history` is a daily Series that ends the day before the forecast starts, so a model can never
see the days it is scored on.
"""
import logging
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
from dateutil.easter import easter

warnings.filterwarnings("ignore")
for name in ["cmdstanpy", "prophet"]:
    logging.getLogger(name).setLevel(logging.ERROR)

HORIZON = 30
AVERAGE = "Average of the three"
MEMBERS = ("ARIMA", "Prophet", "LSTM")
ARIMA_ORDER = (2, 1, 1)
# Holidays whose dates are known years ahead. NBA finals dates are in the raw calendar too, but
# nobody knows in advance when the finals end, so they are left out.
HOLIDAYS = ["Thanksgiving", "NewYear", "Easter", "Mother's day", "Father's day", "Halloween",
            "LaborDay", "MemorialDay", "IndependenceDay", "VeteransDay", "SuperBowl"]


# Days of the month when each state pays SNAP food benefits.
SNAP_DAYS = {"CA": range(1, 11), "TX": (1, 3, 5, 6, 7, 9, 11, 12, 13, 15),
             "WI": (2, 3, 5, 6, 8, 9, 11, 12, 14, 15)}


def holiday_dates(year):
    """Date of every holiday in HOLIDAYS for one year."""
    def nth(month, weekday, n):  # n-th weekday of a month; Monday = 0
        first = pd.Timestamp(year, month, 1)
        return first + pd.Timedelta(days=(weekday - first.dayofweek) % 7 + 7 * (n - 1))

    may31 = pd.Timestamp(year, 5, 31)
    return {"Thanksgiving": nth(11, 3, 4), "NewYear": pd.Timestamp(year, 1, 1),
            "Easter": pd.Timestamp(easter(year)), "Mother's day": nth(5, 6, 2),
            "Father's day": nth(6, 6, 3), "Halloween": pd.Timestamp(year, 10, 31),
            "LaborDay": nth(9, 0, 1), "MemorialDay": may31 - pd.Timedelta(days=may31.dayofweek),
            "IndependenceDay": pd.Timestamp(year, 7, 4), "VeteransDay": pd.Timestamp(year, 11, 11),
            # The NFL season grew by a week in 2021, which moved the game to the second Sunday.
            "SuperBowl": nth(2, 6, 1 if year <= 2021 else 2)}


def make_calendar(first_day, last_day, us=True):
    """Everything the models may know about a day in advance, for any range of dates.

    us=False leaves out US holidays and SNAP days, for sales made elsewhere.
    """
    days = pd.date_range(first_day, last_day, name="date")
    cal = pd.DataFrame({f"snap_{s}": days.day.isin(list(d)).astype(float)
                        for s, d in SNAP_DAYS.items()}, index=days)
    # One year either side, so that days near New Year see the holidays around them.
    dates = {y: holiday_dates(y) for y in range(days[0].year - 1, days[-1].year + 2)}
    for h in HOLIDAYS:
        cal[h] = days.isin([d[h] for d in dates.values()]).astype(float)
    for lag in [-3, -2, -1, 1, 2, 3]:  # shopping shifts around Thanksgiving
        shifted = [d["Thanksgiving"] + pd.Timedelta(days=lag) for d in dates.values()]
        cal[f"Thanksgiving{lag:+d}"] = days.isin(shifted).astype(float)
    md = cal.index.strftime("%m-%d")
    for d in ["12-22", "12-23", "12-24", "12-26", "12-31"]:
        cal[d] = (md == d).astype(float)
    # Pay-cycle: food sales rise early in the month and sag in the middle.
    pos = (cal.index.day - 1) / cal.index.days_in_month
    for k in range(1, 4):
        cal[f"month_sin{k}"] = np.sin(2 * np.pi * k * pos)
        cal[f"month_cos{k}"] = np.cos(2 * np.pi * k * pos)
    if not us:
        cal = cal.drop(columns=[c for c in cal if c.startswith(("snap_", *HOLIDAYS))])
    return cal


def closures(y):
    """Which days the business is regularly shut, judged from its own sales history."""
    recent = y[-56:]
    weekdays = [d for d in range(7) if (recent[recent.index.dayofweek == d] == 0).mean() >= 0.75]
    christmas = y[(y.index.month == 12) & (y.index.day == 25) & ~np.isin(y.index.dayofweek, weekdays)]
    shut = len(christmas) > 0 and christmas.iloc[-1] < 0.05 * y[y > 0].median()
    return weekdays, shut


def is_closed(days, shut):
    weekdays, christmas = shut
    return np.isin(days.dayofweek, weekdays) | (christmas & (days.month == 12) & (days.day == 25))


def load(path="foods_daily.csv"):
    """Return (units, calendar) from a csv with `date` and `units`, one row per day.

    The calendar runs HORIZON days past the last sale, to cover the forecast.
    """
    units = (pd.read_csv(path, parse_dates=["date"]).set_index("date")["units"].dropna()
             .asfreq("D"))
    if units.isna().any():
        raise ValueError(f"No sales for {units.index[units.isna()][0]:%Y-%m-%d}: days must not have gaps")
    return units, make_calendar(units.index[0], units.index[-1] + pd.Timedelta(days=HORIZON))


def _design(cal, days, harmonics=4):
    """Calendar features + weekday dummies + smooth yearly cycle."""
    x = cal.loc[days].copy()
    for d in range(6):
        x[f"dow{d}"] = (x.index.dayofweek == d).astype(float)
    t = (x.index - pd.Timestamp("2011-01-01")).days.values / 365.25
    for k in range(1, harmonics + 1):
        x[f"sin{k}"], x[f"cos{k}"] = np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)
    return x


def _log_history(y):
    """Log of sales. A day with no sales counts as closed: missing, rather than zero demand."""
    return np.log(y.where((y > 0) & ~is_closed(y.index, closures(y))))


def make_models(cal, arima_order=ARIMA_ORDER):
    def finish(y, values, days):
        out = pd.Series(np.asarray(values, float), index=days)
        out[is_closed(days, closures(y))] = 0.0
        return out

    def last_week(y, days):
        return finish(y, np.resize(y.values[-7:], len(days)), days)

    def weekday_average(y, days):
        return finish(y, np.resize(y.values[-28:].reshape(4, 7).mean(0), len(days)), days)

    def arima(y, days):
        fit = fit_arima(y, cal, arima_order)
        known = [c for c in fit.model.exog_names if c in _design(cal, days)]
        return finish(y, np.exp(fit.forecast(len(days), exog=_design(cal, days)[known])), days)

    def prophet(y, days):
        from prophet import Prophet
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        x = cal.copy()
        x.columns = names = [f"x{i}" for i in range(len(x.columns))]
        for n in names:
            m.add_regressor(n, standardize=False)
        train = x.loc[y.index].assign(ds=y.index, y=_log_history(y))
        m.fit(train, seed=0)
        return finish(y, np.exp(m.predict(x.loc[days].assign(ds=days))["yhat"]), days)

    def lstm(y, days, seeds=(0, 1, 2)):
        return finish(y, np.exp(_lstm_log_forecast(y, cal, days, seeds)), days)

    return {"Last week repeated": last_week, "4-week weekday average": weekday_average,
            "ARIMA": arima, "Prophet": prophet, "LSTM": lstm}


def fit_arima(y, cal, order):
    """Regression on the calendar with seasonal ARIMA errors (weekly season)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    x = _design(cal, y.index)
    x = x.loc[:, x.nunique() > 1]  # a holiday that never occurred yet has no effect to estimate
    return SARIMAX(_log_history(y), exog=x, order=order,
                   seasonal_order=(1, 0, 0, 7)).fit(disp=False, maxiter=600)


def _lstm_log_forecast(y, cal, days, seeds, lookback=56):
    """Encoder-decoder LSTM: reads 56 days of sales, then writes 30 days given their calendar.

    Each window is centred on its own last-28-day average, so the network learns the shape of
    the next month relative to the current level instead of the level itself.
    """
    import keras
    from keras import layers
    keras.config.disable_interactive_logging()
    h = len(days)
    ly = _log_history(y).interpolate().bfill().values
    f = _design(cal, y.index.append(days), harmonics=2).values.astype("float32")
    starts = np.arange(lookback, len(ly) - h + 1)
    level = np.array([ly[s - 28:s].mean() for s in starts])
    scale = np.std(ly[-365:] - pd.Series(ly).rolling(28).mean().values[-365:])

    def encoder_input(s, lev):
        return np.column_stack([(ly[s - lookback:s] - lev) / scale, f[s - lookback:s]])

    enc = np.stack([encoder_input(s, l) for s, l in zip(starts, level)]).astype("float32")
    dec = np.stack([f[s:s + h] for s in starts])
    target = np.stack([(ly[s:s + h] - l) / scale for s, l in zip(starts, level)]).astype("float32")
    n, last = len(ly), ly[-28:].mean()
    enc_new, dec_new = encoder_input(n, last)[None].astype("float32"), f[n:n + h][None]
    preds = []
    for seed in seeds:
        keras.utils.set_random_seed(seed)
        a, b = layers.Input(enc.shape[1:]), layers.Input(dec.shape[1:])
        _, *state = layers.LSTM(32, return_state=True)(a)
        z = layers.LSTM(32, return_sequences=True)(b, initial_state=state)
        z = layers.Dense(1)(layers.Dropout(0.1)(z))
        net = keras.Model([a, b], layers.Reshape((h,))(z))
        net.compile(keras.optimizers.Adam(3e-3), "mae")
        net.fit([enc, dec], target, epochs=25, batch_size=64, verbose=0)
        preds.append(net.predict([enc_new, dec_new], verbose=0)[0])
    return np.mean(preds, axis=0) * scale + last


def arima_check(order, before, path="foods_daily.csv"):
    """AIC of one ARIMA order, using only sales before the given date."""
    y, cal = load(path)
    r = fit_arima(y[y.index < before], cal, order)
    return {"order": str(order), "AIC": r.aic, "converged": r.mle_retvals["converged"]}


def _one(units, us, order, name, origin):
    days = pd.date_range(origin, periods=HORIZON)
    history = units[units.index < days[0]]
    cal = make_calendar(units.index[0], days[-1], us)
    pred = make_models(cal, order)[name](history, days)
    return pd.DataFrame({"origin": days[0], "step": range(1, HORIZON + 1), "date": days,
                         "model": name, "forecast": pred.values,
                         "actual": units.reindex(days).values})


def run(units, origins, names, us=True, order=ARIMA_ORDER, n_jobs=None):
    """Forecast 30 days from every origin with every model, in parallel."""
    from joblib import Parallel, delayed
    # Slow models first, so the workers finish together.
    jobs = [(n, o) for n in sorted(names, key=lambda n: n not in ("LSTM", "ARIMA"))
            for o in origins]
    n_jobs = n_jobs or int(os.environ.get("MORROWTIDE_WORKERS", min(4, os.cpu_count() or 1)))
    out = Parallel(n_jobs=n_jobs, inner_max_num_threads=1)(
        delayed(_one)(units, us, order, n, o) for n, o in jobs)
    return pd.concat(out, ignore_index=True)


def add_average(results, members=MEMBERS, name=AVERAGE):
    keys = ["origin", "step", "date", "actual"]
    avg = (results[results["model"].isin(members)].groupby(keys, dropna=False)["forecast"]
           .mean().reset_index().assign(model=name))
    return pd.concat([results, avg], ignore_index=True)


def score(results, by=("model",)):
    """WAPE = total absolute error / total units. Bias = net over- or under-forecast."""
    r = results.assign(err=results["forecast"] - results["actual"])
    r["abs"], r["sq"] = r["err"].abs(), r["err"] ** 2
    g = r.groupby(list(by))
    return pd.DataFrame({"WAPE %": 100 * g["abs"].sum() / g["actual"].sum(),
                         "Bias %": 100 * g["err"].sum() / g["actual"].sum(),
                         "RMSE units": np.sqrt(g["sq"].mean())})


def error_band(results, model, level=0.8):
    """(low, high) ratios to multiply a forecast by, so that `level` of real days fall inside.

    A model tends to be off in the same direction for a whole month, so its days are not
    independent. The range therefore adds two kinds of past error: how far whole test months
    were off, and how far single days were off within their month. Student's t makes it wider
    when there are few test months to learn from.
    """
    from scipy.stats import t
    r = results[(results["model"] == model) & (results["actual"] > 0) & (results["forecast"] > 0)]
    err = np.log(r["actual"] / r["forecast"])
    months = err.groupby(r["origin"])
    level_of_month = months.mean()
    n = len(level_of_month)
    if n < 2:
        raise ValueError("The range needs at least two past tests of this model.")
    spread = np.sqrt(level_of_month.var() * (1 + 1 / n) + (err - months.transform("mean")).var())
    half = t.ppf((1 + level) / 2, n - 1) * spread
    return float(np.exp(err.mean() - half)), float(np.exp(err.mean() + half))


def coverage(results, model, first=4):
    """Share of real days inside the range, for each test month, using only the months before it."""
    r = results[(results["model"] == model) & (results["actual"] > 0) & (results["forecast"] > 0)]
    origins = sorted(r["origin"].unique())
    out = {}
    for i in range(first, len(origins)):
        low, high = error_band(r[r["origin"] < origins[i]], model)
        month = r[r["origin"] == origins[i]]
        out[origins[i]] = (month["actual"] / month["forecast"]).between(low, high).mean()
    return pd.Series(out)


SIMPLE_RULES = ("Last week repeated", "4-week weekday average")
MIN_DAYS = 365 + 3 * HORIZON  # a year to learn from, then three tests


def test_periods(units, most=6):
    """First days of the last back-to-back 30-day tests that leave a year of sales before them."""
    n = min(most, (len(units) - 365) // HORIZON)
    end = units.index[-1] + pd.Timedelta(days=1)
    return [end - pd.Timedelta(days=HORIZON * k) for k in range(n, 0, -1)]


def test_model(units, model=AVERAGE, us=True):
    """Test one model, next to the two simple rules, on past days of these sales."""
    names = MEMBERS if model == AVERAGE else (model,)
    out = run(units, test_periods(units), dict.fromkeys([*names, *SIMPLE_RULES]), us)
    return add_average(out) if model == AVERAGE else out


def forecast(units, model=AVERAGE, days=HORIZON, us=True):
    """Forecast the days right after `units` ends, with one model or the average of three."""
    ahead = pd.date_range(units.index[-1] + pd.Timedelta(days=1), periods=days, name="date")
    models = make_models(make_calendar(units.index[0], ahead[-1], us))
    names = MEMBERS if model == AVERAGE else (model,)
    return pd.concat([models[n](units, ahead) for n in names], axis=1).mean(axis=1)
