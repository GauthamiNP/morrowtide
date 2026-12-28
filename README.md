# Morrowtide

*Forecast tomorrow. Plan smarter today.*

**Can we predict the next 30 days of demand based on historical data?**

Morrowtide forecasts daily food sales for ten Walmart stores. It compares ARIMA, Prophet and an LSTM neural network on past months, and averages the three. You can also upload your own sales and forecast those. It has a dashboard, an API, a small database and tests, and runs on your own computer or on a free web host.

![The Morrowtide dashboard](dashboard.png)

## Results

The forecast for 23 May to 21 June 2016 is about **945,000 units**, with the busiest day on Sunday 12 June.

Each model was tested on 12 past 30-day periods, always trained only on earlier days. The miss is the total error as a share of total sales (WAPE).

| Model | Miss over 12 test months | Miss in the final 30-day test |
|---|---|---|
| **Average of the three** (chosen) | **4.6%** | 6.1% |
| LSTM | 4.9% | 7.9% |
| ARIMA | 5.1% | 5.0% |
| Prophet | 5.7% | 5.8% |
| Weekday average of the last 4 weeks | 9.0% | 7.8% |
| Last week repeated | 10.1% | 9.0% |

The average was chosen on the 12 test months, before looking at the final test. In that final test it ran low on every day, so the new forecast may run low too.

## Quick start

You need Python 3.12, 3.13 or 3.14. In a terminal, inside this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:8000>. The first start creates the database. Press Ctrl+C in the terminal to stop.

On an Intel Mac, TensorFlow is not available, so the LSTM and the average cannot be run there. ARIMA and Prophet work.

## Dashboard

- **Forecast:** pick a model and press **Run forecast**. Prophet takes seconds. The average of the three takes a minute or more, and longer the first time on your own sales.
- **7, 14 or 30 days:** the buttons change the chart, the figures, the table and the download.
- **Download:** saves the forecast as a csv for Excel or Google Sheets.
- **Upload your sales:** see below.
- **Add a day of sales**, or correct one. The next forecast uses it.
- **Saved forecasts:** go back to any earlier one.

## Use your own sales

Press **Upload your sales** and choose a csv like this:

```
date,units
2024-01-01,120
2024-01-02,98
```

- It needs **at least 15 months** of daily sales; two years or more is better, so the models can learn the seasons.
- Several rows for one day are added up, so a list of single orders works too. Other columns are ignored.
- A day that is missing or has zero sales counts as **closed**, not as a day nobody wanted to buy.
- It suits things that sell almost every day. If more than a fifth of open days have no sales, it asks for a larger group of products.
- Untick the US box if your sales are elsewhere, so that US holidays are left out.

The first forecast with a model tests it on up to six past months of *your* sales. The dashboard then shows how far off it was, next to two simple rules. If a simple rule wins, trust that instead. Your file stays on your computer.

## API

Start it with `python app.py`. You can try every call in the browser at <http://127.0.0.1:8000/docs>.

| Call | What it does |
|---|---|
| `GET /api/datasets` | The sample (id 1) and your uploads |
| `POST /api/datasets?name=...&us=true` | Upload a csv |
| `DELETE /api/datasets/{id}` | Delete an upload with its forecasts |
| `GET /api/sales?days=60` | The most recent sales |
| `POST /api/sales` | Add or correct days; a skipped day is refused |
| `POST /api/tests` | Test a model on past months |
| `POST /api/forecasts` | Run a model on the stored sales now, and save the result |
| `GET /api/forecasts` | All saved forecasts |
| `GET /api/forecasts/latest`, `/api/forecasts/{id}` | One forecast, day by day |
| `GET /api/forecasts/{id}/csv?days=7` | The same as a csv file |
| `GET /api/scores` | Test results for each model |
| `GET /api/check` | The latest 30-day test, day by day |
| `GET /api/health` | Whether it is running |

Add `?dataset=2` to read an upload instead of the sample.

```bash
curl -X POST http://127.0.0.1:8000/api/sales \
  -H "Content-Type: application/json" \
  -d '[{"date": "2016-05-23", "units": 27500}]'

curl -X POST http://127.0.0.1:8000/api/forecasts \
  -H "Content-Type: application/json" \
  -d '{"dataset": 1, "model": "prophet", "days": 30}'

curl -X POST "http://127.0.0.1:8000/api/datasets?name=My%20shop" \
  -H "Content-Type: text/csv" --data-binary @my_sales.csv
```

`model` is `average`, `arima`, `prophet`, `lstm`, `weekday-average` or `last-week`. `days` goes up to 30, because that is what was tested.

The API has no login and only listens on your own computer. Do not open it to others as it is; use the online version below.

## Database

`morrowtide.db` is a SQLite file, so there is no server to install. It is made from the csv files and is not part of the repository.

| Table | Holds |
|---|---|
| `datasets` | The sample and each upload |
| `sales` | Units sold per day |
| `runs` | Each saved forecast: when, which model, and the last day of sales it saw |
| `forecasts` | The days of each run, with the 80% range |
| `tests` | Forecasts of past days next to the real sales |

`python database.py` shows what is stored. `python database.py --reset` starts again from the csv files, which deletes your uploads, sales you added and forecasts you saved. A database from the first version is upgraded on the next start, and the old file is kept as `morrowtide.db.bak`.

## Put it online

`render.yaml` sets up an online version on [Render](https://render.com)'s free plan. After this file is in your repository, open `https://render.com/deploy?repo=https://github.com/GauthamiNP/morrowtide`, sign in and approve.

It differs from the version on your computer, because the address is public and the server is small (512 MB of memory and a tenth of a processor):

- **Each visitor has their own data.** Uploads, added sales and new forecasts go into a private copy, tied to a cookie in that browser.
- **Nothing is kept for long.** The server sleeps after 15 quiet minutes and forgets all visitors' data. Waking up takes about a minute.
- **Only Prophet can be run.** The saved ARIMA, LSTM and average forecasts of the sample can still be viewed.
- Uploads are limited to 2 MB and five per visitor.

The setting behind this is `MORROWTIDE_ONLINE=1`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

They take about a minute. They check, among other things, that the holiday rules match the original calendar, that a model never sees the days it is scored on, that the 80% range holds, that messy csv files are read correctly or refused with a clear message, and that new sales change the next forecast. GitHub runs them on every push (`.github/workflows/tests.yml`).

## How it works

1. **Data.** All food items sold per day, 29 January 2011 to 22 May 2016. The stores close on 25 December, so that day is treated as a closure and not as weak demand.
2. **What the models know in advance.** Weekday, US holidays, the days SNAP food benefits are paid, and the position in the month.
3. **Models.** ARIMA(2,1,1) with a weekly term, Prophet, and an LSTM that reads 56 days and writes the next 30.
4. **80% range.** Built from how far whole test months were off, plus how far single days were off within their month. Checked on nine past months, each time using only the months before, it held 83% of days on average. The first version of this project ignored the whole-month part and held 69%. Single months still vary: the range held between 62% and 100% of days.

`morrowtide.ipynb` walks through all of this with charts. Open it on GitHub, or run it with `jupyter notebook morrowtide.ipynb`.

## Files

| File | Purpose |
|---|---|
| `morrowtide.ipynb` | The analysis, step by step |
| `forecasting.py` | Calendar rules, models and scoring |
| `run_all.py` | Tests every model and makes the forecast (about 5 minutes on 4 cores) |
| `database.py` | The SQLite database |
| `read_csv.py` | Reads and checks uploaded files |
| `app.py` | The API, which also serves the dashboard |
| `render.yaml`, `requirements-online.txt` | Settings for the online version |
| `dashboard/` | The dashboard page and its chart library, [D3](https://d3js.org) |
| `tests/` | Automated tests |
| `prepare_data.py` | Rebuilds `foods_daily.csv` from the source |
| `foods_daily.csv` | The daily sales |
| `*_results.csv`, `morrowtide_forecast.*`, `dashboard.png` | Saved results |

## Limits

- The sample is one total for ten stores. Single stores or products are much noisier, so expect larger misses.
- The new 80% range was designed after its first version failed the final test, so only new sales can prove it.
- Prices, promotions and weather are not included.
- The sample data ends in May 2016, so this shows the method and is not a forecast for today.

## Data source

The M5 Forecasting competition data (Walmart), from [this copy on Hugging Face](https://huggingface.co/datasets/kashif/M5). Check the source's terms before you use the data commercially.
