"""Morrowtide's API and dashboard.

    python app.py      then open http://127.0.0.1:8000 (dashboard) or /docs (try the API)

It listens on this computer only and has no login. With MORROWTIDE_ONLINE=1 it can be put on the
internet: each visitor then gets a private copy of the data, and only the fast models can be run.
"""
import os
import re
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import date
from enum import Enum
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders
from starlette.requests import cookie_parser

import database as db
import forecasting as F
import read_csv


class Model(str, Enum):
    average = "average"
    arima = "arima"
    prophet = "prophet"
    lstm = "lstm"
    weekday_average = "weekday-average"
    last_week = "last-week"


NAMES = {Model.average: F.AVERAGE, Model.arima: "ARIMA", Model.prophet: "Prophet",
         Model.lstm: "LSTM", Model.weekday_average: "4-week weekday average",
         Model.last_week: "Last week repeated"}


class Sale(BaseModel):
    date: date
    units: float = Field(ge=0, le=10**12, allow_inf_nan=False)


class ModelRequest(BaseModel):
    dataset: int = db.SAMPLE
    model: Model = Model.average


class ForecastRequest(ModelRequest):
    days: int = Field(F.HORIZON, ge=1, le=F.HORIZON, description="The models were tested up to 30 days")


@asynccontextmanager
async def lifespan(_):
    db.ensure()
    yield


app = FastAPI(title="Morrowtide", version="1.0.0", lifespan=lifespan,
              description="Forecasts daily demand for the next 30 days from past sales.")
one_at_a_time = threading.Lock()  # a forecast uses every core, so a second one has to wait

ONLINE = db.ONLINE
# A free server has 512 MB of memory and a tenth of a processor. TensorFlow does not fit, and one
# ARIMA fit would take minutes.
FAST = {Model.prophet, Model.weekday_average, Model.last_week}
MAX_MB = 2 if ONLINE else 20
MAX_UPLOADS = 5  # per visitor, online only


class PrivateCopies:
    """Online, give each browser a random cookie, and serve it from its own copy of the database."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        cookies = cookie_parser(dict(scope["headers"]).get(b"cookie", b"").decode("latin-1"))
        known = cookies.get("visitor", "")
        visitor = known if re.fullmatch(r"[0-9a-f]{32}", known) else secrets.token_hex(16)

        async def send_with_cookie(message):
            if message["type"] == "http.response.start" and visitor != known:
                MutableHeaders(scope=message).append(
                    "Set-Cookie", f"visitor={visitor}; Path=/; HttpOnly; Secure; SameSite=Lax")
            await send(message)

        changes = scope["method"] not in ("GET", "HEAD", "OPTIONS")
        token = db.VISITOR.set(db.visitor_path(visitor, make=changes))
        try:
            await self.app(scope, receive, send_with_cookie)
        finally:
            db.VISITOR.reset(token)


if ONLINE:
    app.add_middleware(PrivateCopies)
Dataset = Annotated[int, Query(description="1 is the Walmart sample")]


def find_dataset(con, dataset):
    for d in db.get_datasets(con):
        if d["id"] == dataset:
            return d
    raise HTTPException(404, "There is no dataset with that id.")


@app.get("/api/health")
def health():
    with db.connect() as con:
        return {"status": "ok", "datasets": len(db.get_datasets(con)), "online": ONLINE}


@app.get("/api/datasets")
def datasets():
    with db.connect() as con:
        return db.get_datasets(con)


@app.post("/api/datasets", status_code=201, openapi_extra={"requestBody": {
    "required": True, "content": {"text/csv": {"schema": {"type": "string"}}}}})
async def upload(request: Request, name: Annotated[str, Query(min_length=1, max_length=80)],
                 us: Annotated[bool, Query(description="Use US holidays")] = True):
    """Send a csv with a date and a units column as the request body. It becomes a new dataset."""
    if request.headers.get("content-type", "").split(";")[0] != "text/csv":
        raise HTTPException(415, "Send the file with the header Content-Type: text/csv.")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_MB * 1_000_000:
            raise HTTPException(413, f"The file is larger than {MAX_MB} MB. Add the sales up by day first.")
    return await run_in_threadpool(store_upload, bytes(data), name.strip() or "My sales", us)


def store_upload(data, name, us):
    try:
        units, notes = read_csv.read(data)
        if len(units) < F.MIN_DAYS:
            raise ValueError(f"The file covers {len(units)} days. Morrowtide needs at least "
                             f"{F.MIN_DAYS} (15 months): a year to learn from and three months to test on.")
        shut = F.is_closed(units.index, F.closures(units))
        if (units[~shut] == 0).mean() > 0.2:
            raise ValueError("More than a fifth of the open days have no sales. These models need "
                             "something that sells almost every day, so try a larger group of products.")
    except ValueError as e:
        raise HTTPException(422, str(e))
    with db.connect() as con:
        if ONLINE and len(db.get_datasets(con)) > MAX_UPLOADS:
            raise HTTPException(409, f"You can keep {MAX_UPLOADS} uploads here. Delete one first.")
        return {**find_dataset(con, db.add_dataset(con, name, units, us)), "notes": notes}


@app.delete("/api/datasets/{dataset}", status_code=204)
def remove_dataset(dataset: int):
    """Delete an uploaded dataset with its forecasts."""
    if dataset == db.SAMPLE:
        raise HTTPException(409, "The sample cannot be deleted.")
    with db.connect() as con:
        find_dataset(con, dataset)
        db.delete_dataset(con, dataset)


@app.get("/api/sales")
def sales(dataset: Dataset = db.SAMPLE, days: Annotated[int, Query(ge=1, le=100_000)] = 60):
    """The most recent days of sales, oldest first."""
    with db.connect() as con:
        find_dataset(con, dataset)
        rows = con.execute(
            "SELECT * FROM (SELECT date, units FROM sales WHERE dataset_id = ? ORDER BY date DESC "
            "LIMIT ?) ORDER BY date", (dataset, days)).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/sales")
def add_sales(rows: Annotated[list[Sale], Field(min_length=1, max_length=10_000)],
              dataset: Dataset = db.SAMPLE):
    """Add new days, or correct days that are already there. Days must not be skipped."""
    try:
        with db.connect() as con:
            find_dataset(con, dataset)
            db.save_sales(con, dataset, [(r.date, r.units) for r in rows])
            return find_dataset(con, dataset)
    except ValueError as e:
        raise HTTPException(422, str(e))


def check_model(model):
    if ONLINE and model not in FAST:
        raise HTTPException(503, f"{NAMES[model]} is too heavy for this free server. "
                                 "Run Morrowtide on your own computer to use it.")


def with_models(work, *args):
    """Run slow model work, one request at a time, and explain a missing TensorFlow."""
    if not one_at_a_time.acquire(timeout=20 if ONLINE else -1):
        raise HTTPException(503, "Someone else is running a forecast. Please try again in a minute.")
    try:
        return work(*args)
    except ModuleNotFoundError as e:
        if e.name not in ("keras", "tensorflow"):
            raise
        raise HTTPException(503, "This model needs TensorFlow, which is not installed here. "
                                 "ARIMA and Prophet work without it.")
    finally:
        one_at_a_time.release()


@app.post("/api/tests")
def test_model(request: ModelRequest):
    """Test a model on past months of a dataset. A new forecast does this by itself the first time."""
    check_model(request.model)
    name = NAMES[request.model]
    with db.connect() as con:
        us, units = find_dataset(con, request.dataset)["us"], db.get_units(con, request.dataset)
    results = with_models(F.test_model, units, name, us)
    with db.connect() as con:
        find_dataset(con, request.dataset)  # it may have been deleted meanwhile
        db.save_tests(con, request.dataset, results)
    return scores(request.dataset)


@app.post("/api/forecasts", status_code=201)
def run_forecast(request: ForecastRequest):
    """Fit the model to all sales stored now, forecast the days that follow, and save the result.

    The 80% range comes from past tests, so a model without any on this dataset is tested first.
    """
    check_model(request.model)
    name = NAMES[request.model]
    with db.connect() as con:
        us, units = find_dataset(con, request.dataset)["us"], db.get_units(con, request.dataset)
        tested = (db.get_tests(con, request.dataset)["model"] == name).any()
    if not tested:
        test_model(request)
    result = with_models(F.forecast, units, name, request.days, us)
    with db.connect() as con:
        find_dataset(con, request.dataset)
        return db.get_run(con, db.save_run(con, request.dataset, name, result))


@app.get("/api/forecasts")
def forecasts(dataset: Dataset = db.SAMPLE):
    """Every saved forecast of a dataset, newest first, without its days."""
    with db.connect() as con:
        find_dataset(con, dataset)
        return db.get_runs(con, dataset)


def find_run(run_id):
    with db.connect() as con:
        run = db.get_run(con, run_id)
    if run is None:
        raise HTTPException(404, "There is no forecast with that id.")
    return run


@app.get("/api/forecasts/latest")
def latest_forecast(dataset: Dataset = db.SAMPLE):
    runs = forecasts(dataset)
    if not runs:
        raise HTTPException(404, "This dataset has no forecast yet.")
    return find_run(runs[0]["id"])


@app.get("/api/forecasts/{run_id}")
def one_forecast(run_id: int):
    return find_run(run_id)


@app.get("/api/forecasts/{run_id}/csv")
def download(run_id: int, days: Annotated[int, Query(ge=1, le=F.HORIZON)] = F.HORIZON):
    """The forecast as a csv file, for Excel or Google Sheets."""
    table = pd.DataFrame(find_run(run_id)["days"][:days])
    table.insert(1, "weekday", pd.to_datetime(table["date"]).dt.day_name())
    table = table.rename(columns={"low": "low_80", "high": "high_80"})
    name = f"morrowtide_forecast_{run_id}_{len(table)}_days.csv"
    return Response(table.to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/scores")
def scores(dataset: Dataset = db.SAMPLE):
    """Each model's error on past days it had not seen. Lower wape_percent is better."""
    with db.connect() as con:
        find_dataset(con, dataset)
        tests = db.get_tests(con, dataset)
    if tests.empty:
        return []
    table = F.score(tests, ("period", "model"))
    table["months"] = tests.groupby(["period", "model"])["origin"].nunique()
    table = table.reset_index().sort_values("WAPE %")
    table.columns = ["period", "model", "wape_percent", "bias_percent", "rmse_units", "months"]
    return table.round(3).to_dict("records")


@app.get("/api/check")
def check(dataset: Dataset = db.SAMPLE, model: Model = Model.average):
    """One model's latest 30-day test, day by day, next to the real sales."""
    with db.connect() as con:
        find_dataset(con, dataset)
        t = db.get_tests(con, dataset)
    t = t[(t["period"] == "check") & (t["model"] == NAMES[model])]
    return t[["date", "actual", "forecast"]].round(1).to_dict("records")


app.mount("/", StaticFiles(directory=db.HERE / "dashboard", html=True))

if __name__ == "__main__":
    import uvicorn
    if ONLINE:
        uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
    else:
        print("Dashboard: http://127.0.0.1:8000    API: http://127.0.0.1:8000/docs")
        uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
