from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import forecasting as F

ROOT = Path(__file__).parent.parent


def test_calendar_rules_match_the_published_calendar(raw):
    """The rules must reproduce every holiday and SNAP day in the original data."""
    cal = F.make_calendar(raw.index[0], raw.index[-1])
    for h in F.HOLIDAYS:
        expected = (raw["event_name_1"] == h) | (raw["event_name_2"] == h)
        assert (cal[h] == expected).all(), h
    for s in ["snap_CA", "snap_TX", "snap_WI"]:
        assert (cal[s] == raw[s]).all(), s


def test_calendar_works_for_later_years():
    cal = F.make_calendar("2024-01-01", "2024-12-31")
    day = lambda h: f"{cal.index[cal[h] == 1][0]:%m-%d}"
    assert day("Thanksgiving") == "11-28"
    assert day("Easter") == "03-31"
    assert day("SuperBowl") == "02-11"
    assert day("MemorialDay") == "05-27"


def test_calendar_does_not_depend_on_its_range():
    whole = F.make_calendar("2015-01-01", "2016-12-31")
    part = F.make_calendar("2015-11-27", "2015-12-26")  # starts the day after Thanksgiving
    pd.testing.assert_frame_equal(part, whole.loc[part.index], check_freq=False)


def test_load_rejects_a_missing_day(tmp_path):
    f = tmp_path / "gap.csv"
    f.write_text("date,units\n2020-01-01,5\n2020-01-03,6\n")
    with pytest.raises(ValueError, match="2020-01-02"):
        F.load(f)


def test_simple_rules(units):
    week = F.forecast(units, "Last week repeated", 14)
    assert list(week) == list(units[-7:]) * 2
    avg = F.forecast(units, "4-week weekday average", 1)
    assert avg.iloc[0] == pytest.approx(units.iloc[[-28, -21, -14, -7]].mean())


@pytest.mark.parametrize("model", ["ARIMA", "Prophet", "LSTM"])
def test_models_give_sensible_forecasts(units, model):
    recent = units[-500:]
    out = F.forecast(recent, model, 10)
    assert out.index[0] == recent.index[-1] + pd.Timedelta(days=1)
    assert len(out) == 10 and np.isfinite(out).all()
    assert out.between(recent[-60:].min() * 0.5, recent[-60:].max() * 1.5).all()


def test_christmas_is_zero(units):
    out = F.forecast(units[:"2015-12-20"], "Prophet", 10)
    assert out["2015-12-25"] == 0
    assert (out.drop(pd.Timestamp("2015-12-25")) > 1000).all()


def test_average_is_the_mean_of_the_three(units, monkeypatch):
    fake = lambda v: lambda y, days: pd.Series(float(v), index=days)
    monkeypatch.setattr(F, "make_models", lambda cal: {"ARIMA": fake(1), "Prophet": fake(2), "LSTM": fake(6)})
    assert (F.forecast(units, F.AVERAGE, 3) == 3).all()


def test_backtest_never_sees_the_days_it_is_scored_on(units):
    """Changing sales after the start date must not change the forecast."""
    results = []
    for factor in [1, 100]:
        changed = units.copy()
        changed["2016-04-23":] *= factor
        results.append(F._one(changed, True, F.ARIMA_ORDER, "Prophet", "2016-04-23"))
    assert (results[1]["actual"] == results[0]["actual"] * 100).all()
    np.testing.assert_allclose(results[0]["forecast"], results[1]["forecast"])


def test_score():
    r = pd.DataFrame({"model": "m", "actual": [100.0, 300.0], "forecast": [110.0, 260.0]})
    s = F.score(r).loc["m"]
    assert s["WAPE %"] == pytest.approx(12.5)   # (10 + 40) / 400
    assert s["Bias %"] == pytest.approx(-7.5)   # (10 - 40) / 400
    assert s["RMSE units"] == pytest.approx(np.sqrt(850))


def fake_tests(rng, months, month_sd, day_sd):
    return pd.concat([pd.DataFrame({
        "model": "m", "origin": k, "forecast": 100.0,
        "actual": 100 * np.exp(rng.normal(0, month_sd) + rng.normal(0, day_sd, 30))})
        for k in range(months)])


def test_error_band_holds_80_percent_when_whole_months_are_off():
    """The case that broke the first version: errors that move together within a month."""
    rng, inside = np.random.default_rng(0), []
    for _ in range(300):
        t = fake_tests(rng, 13, month_sd=0.05, day_sd=0.03)
        low, high = F.error_band(t[t["origin"] < 12], "m")
        inside.append((t[t["origin"] == 12]["actual"] / 100).between(low, high).mean())
    assert 0.77 < np.mean(inside) < 0.86


def test_error_band_ignores_closed_days_and_needs_two_tests():
    t = fake_tests(np.random.default_rng(1), 3, 0.05, 0.03)
    closed = pd.DataFrame({"model": "m", "origin": [0, 1], "forecast": [0.0, 0.0], "actual": [0.0, 9.0]})
    assert F.error_band(pd.concat([t, closed]), "m") == F.error_band(t, "m")
    with pytest.raises(ValueError, match="two past tests"):
        F.error_band(t[t["origin"] == 0], "m")


def test_range_held_on_past_months_of_the_sample():
    tests = pd.concat([pd.read_csv(ROOT / f) for f in ["backtest_results.csv", "holdout_results.csv"]])
    assert 0.75 < F.coverage(tests, F.AVERAGE).mean() < 0.9


def shop(days=900, start="2022-01-03"):
    """A small invented shop: busy Saturdays, shut on Sundays."""
    index = pd.date_range(start, periods=days, name="date")
    rng = np.random.default_rng(0)
    units = pd.Series(rng.poisson(np.where(index.dayofweek == 5, 30, 12)).astype(float), index, name="units")
    units[index.dayofweek == 6] = 0
    return units


@pytest.mark.parametrize("model", ["ARIMA", "Prophet"])
@pytest.mark.parametrize("us", [True, False])
def test_other_shops_with_a_closed_weekday(model, us):
    out = F.forecast(shop(500), model, 14, us)
    sunday = out.index.dayofweek == 6
    assert (out[sunday] == 0).all() and out[~sunday].between(5, 50).all()
    assert out[out.index.dayofweek == 5].mean() > 1.5 * out[out.index.dayofweek == 2].mean()


def test_christmas_stays_open_if_it_was_open():
    units = shop()
    assert units["2023-12-25"] > 0
    assert F.forecast(units[:"2023-12-20"], "Prophet", 10)["2023-12-25"] > 0
    assert F.forecast(shop()[:"2022-12-20"], "Prophet", 10)["2022-12-25"] == 0  # a Sunday


def test_past_periods_leave_a_year_to_learn_from():
    starts = F.test_periods(shop(F.MIN_DAYS))
    assert len(starts) == 3
    assert starts[0] == pd.Timestamp("2022-01-03") + pd.Timedelta(days=365)
    assert len(F.test_periods(shop(900))) == 6
