"""Shared code for the national daily models (ARIMA, SARIMA, Prophet).

Notebooks 04, 05 and 06 and scripts/rebuild_benchmark.py all import from here, so the model that is
validated is always the model that is shipped.

Every choice (orders, log scale, Prophet set-up) is made on TRAINING days only: parameters are fitted on
the days before the validation period, then scored on rolling 16-day forecasts through the last 336
training days. The test window is never used to choose anything.

    python scripts/national_models.py            # run the selection, write reports/national_model_selection.csv
"""
from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
SELECTION_CSV = REPORTS / "national_model_selection.csv"
CHOICE_JSON = REPORTS / "national_models.json"

HORIZON = 16          # the business horizon: the Kaggle task forecasts 16 days
N_ORIGINS = 21        # 21 x 16 = 336 days
TRAIN_SHARE = 0.8
RAW_SCALE = 1e5       # raw sales are divided by this so the optimiser sees parameters of similar size

# (order, seasonal_order). The first entry of each list is the order shipped before this selection existed.
ARIMA_CANDIDATES = [((4, 1, 0), None), ((7, 1, 0), None), ((2, 1, 2), None), ((7, 1, 1), None)]
SARIMA_CANDIDATES = [
    ((2, 1, 2), (1, 1, 1, 7)), ((4, 1, 0), (2, 1, 0, 7)), ((0, 1, 1), (0, 1, 1, 7)),
    ((1, 1, 1), (0, 1, 1, 7)), ((2, 1, 1), (0, 1, 1, 7)), ((1, 0, 1), (0, 1, 1, 7)),
]
# (growth, yearly Fourier pairs) added to the log models: a seasonal difference alone knows neither.
SARIMA_EXTRAS = [
    dict(order=(1, 0, 1), seasonal_order=(0, 1, 1, 7), log=True, growth=True),
    dict(order=(1, 0, 1), seasonal_order=(0, 1, 1, 7), log=True, growth=True, yearly=3),
]
# Each Prophet variant changes one thing compared with the line above it.
PROPHET_VARIANTS = {
    "basic additive": dict(mode="additive", closures=False, holidays=False),
    "+ closure dates": dict(mode="additive", closures=True, holidays=False),
    "+ multiplicative seasonality": dict(mode="multiplicative", closures=True, holidays=False),
    "+ named national holidays": dict(mode="multiplicative", closures=True, holidays=True),
}


# ------------------------------------------------------------------------------- data
def load_national() -> pd.Series:
    """National sales per calendar day. 25 December has no rows (stores closed), so it is a true 0."""
    df = pd.read_csv(DATA / "train.csv", usecols=["date", "sales"], parse_dates=["date"],
                     dtype={"sales": "float32"})
    daily = df.astype({"sales": "float64"}).groupby("date")["sales"].sum()
    return daily.asfreq("D").fillna(0.0)


def split(y: pd.Series) -> tuple[pd.Series, pd.Series]:
    n = int(len(y) * TRAIN_SHARE)
    return y.iloc[:n], y.iloc[n:]


def closure_flags(index: pd.DatetimeIndex) -> pd.DataFrame:
    """One flag per closure date: 25 December is a full closure, on 1 January almost no store opens."""
    return pd.DataFrame({
        "closed_25dec": ((index.month == 12) & (index.day == 25)).astype(float),
        "closed_1jan": ((index.month == 1) & (index.day == 1)).astype(float),
    }, index=index)


def zero_when_closed(f: pd.DataFrame) -> pd.DataFrame:
    """Every store is closed on 25 December, so no model needs to guess: the forecast is 0."""
    f = f.copy()
    f.loc[closure_flags(f.index)["closed_25dec"] == 1, :] = 0.0
    return f


def rolling_origins(y: pd.Series, first: int, horizon: int = HORIZON) -> list[int]:
    """Positions of the first forecast day of every complete, non-overlapping block from `first` on."""
    return list(range(first, len(y) - horizon + 1, horizon))


# ---------------------------------------------------------------------------- (S)ARIMA
class SarimaForecaster:
    """SARIMAX with closure flags, fitted on log sales or on sales divided by a constant."""

    def __init__(self, order, seasonal_order=None, log=True, growth=False, yearly=0, mean=False):
        self.growth, self.yearly = growth, yearly
        self.mean = mean  # log models only: forecast the mean of sales, not the median (M82)
        self.order, self.seasonal_order, self.log = tuple(order), tuple(seasonal_order or (0, 0, 0, 0)), log

    def _exog(self, index):
        x = closure_flags(index)
        angle = 2 * np.pi * index.dayofyear.to_numpy() / 365.25
        for k in range(1, self.yearly + 1):
            x[f"year_sin_{k}"], x[f"year_cos_{k}"] = np.sin(k * angle), np.cos(k * angle)
        return x

    def _to_model(self, y):
        return np.log1p(y) if self.log else y / RAW_SCALE

    def _to_units(self, v):
        return np.clip(np.expm1(v) if self.log else v * RAW_SCALE, 0, None)

    def point(self, prediction) -> np.ndarray:
        """Point forecast in units. Undoing a log gives the median; adding half the variance first gives the mean."""
        centre = np.asarray(prediction.predicted_mean)
        if self.log and self.mean:
            centre = centre + np.asarray(prediction.var_pred_mean) / 2
        return self._to_units(centre)

    def fit(self, y: pd.Series, maxiter: int = 500) -> "SarimaForecaster":
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(self._to_model(y), exog=self._exog(y.index), order=self.order,
                            seasonal_order=self.seasonal_order, trend="c" if self.growth else "n",
                            enforce_stationarity=True, enforce_invertibility=True)
            self.result = model.fit(disp=False, maxiter=maxiter)
        # "converged" is only the optimiser's opinion: also check that it left its starting point.
        moved = np.abs(np.asarray(self.result.params) - np.asarray(model.start_params))
        self.converged = bool(self.result.mle_retvals.get("converged")) and bool((moved > 1e-8).all())
        return self

    def update(self, y_new: pd.Series) -> "SarimaForecaster":
        """Same parameters, state brought up to date with newly observed days."""
        out = SarimaForecaster(self.order, self.seasonal_order, self.log, self.growth, self.yearly, self.mean)
        out.result = self.result.append(self._to_model(y_new), exog=self._exog(y_new.index), refit=False)
        out.converged = self.converged
        return out

    def forecast(self, index: pd.DatetimeIndex, alpha: float = 0.05) -> pd.DataFrame:
        fc = self.result.get_forecast(steps=len(index), exog=self._exog(index))
        ci = np.asarray(fc.conf_int(alpha=alpha))
        return zero_when_closed(pd.DataFrame({
            "predicted": self.point(fc),
            "lower_ci": self._to_units(ci[:, 0]),
            "upper_ci": self._to_units(ci[:, 1]),
        }, index=index))

    def one_step(self, y_new: pd.Series) -> pd.Series:
        """One-day-ahead forecasts for `y_new`: each day is predicted from the real sales up to the day before."""
        p = self.update(y_new).result.get_prediction(start=y_new.index[0], end=y_new.index[-1])
        return zero_when_closed(pd.DataFrame({"p": self.point(p)}, index=y_new.index))["p"]

    def label(self) -> str:
        name = str(self.order).replace(" ", "")
        if any(self.seasonal_order):
            p, d, q, s = self.seasonal_order
            extra = " + growth" * self.growth + " + yearly" * bool(self.yearly)
            return f"SARIMA {name}({p},{d},{q})[{s}]{extra}"
        return f"ARIMA {name}"


def rolling_sarima(y: pd.Series, first: int, order, seasonal_order, log, growth=False, yearly=0, mean=False) -> pd.DataFrame:
    """Parameters fitted once before `first`; the state is updated with real sales before every origin."""
    model = SarimaForecaster(order, seasonal_order, log, growth, yearly, mean).fit(y.iloc[:first])
    rows, at = [], first
    for o in rolling_origins(y, first):
        if o > at:
            model, at = model.update(y.iloc[at:o]), o
        rows.append(_block(y, o, model.forecast(y.index[o:o + HORIZON])["predicted"]))
    out = pd.concat(rows, ignore_index=True)
    out.attrs.update(aic=float(model.result.aic), converged=model.converged)
    return out


# ------------------------------------------------------------------------------ Prophet
def prophet_holidays(closures: bool, holidays: bool) -> pd.DataFrame | None:
    """Closure dates as their own effects, and national holidays named by description.

    Transferred holidays (normal working days), make-up work days, and regional or local holidays are
    left out: they do not describe a national day off.
    """
    frames = []
    if closures:
        years = range(2013, 2018)
        for name, md in (("closed_25dec", "12-25"), ("closed_1jan", "01-01")):
            frames.append(pd.DataFrame({"ds": pd.to_datetime([f"{y}-{md}" for y in years]), "holiday": name}))
    if holidays:
        h = pd.read_csv(DATA / "holidays_events.csv", parse_dates=["date"])
        h = h[(h["locale"] == "National") & (~h["transferred"].astype(bool))
              & (h["type"].isin(["Holiday", "Transfer", "Bridge", "Additional"]))]
        name = (h["description"].str.replace(r"^(Traslado|Puente)\s+", "", regex=True)
                .str.replace(r"[+-]\d+$", "", regex=True).str.strip())
        h = pd.DataFrame({"ds": h["date"], "holiday": name + np.where(h["type"] == "Additional", " (eve)", "")})
        md = h["ds"].dt.strftime("%m-%d")
        frames.append(h[~md.isin(["12-25", "01-01"])].drop_duplicates(["ds", "holiday"]))
    return pd.concat(frames, ignore_index=True) if frames else None


def fit_prophet(y: pd.Series, mode: str, closures: bool, holidays: bool, yearly: bool = True):
    from prophet import Prophet
    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("cmdstanpy").disabled = True
    m = Prophet(holidays=prophet_holidays(closures, holidays), yearly_seasonality=yearly, weekly_seasonality=True,
                seasonality_mode=mode, interval_width=0.95)
    m.fit(pd.DataFrame({"ds": y.index, "y": y.to_numpy()}), seed=42)
    return m


def forecast_prophet(m, index: pd.DatetimeIndex) -> pd.DataFrame:
    np.random.seed(42)
    f = m.predict(pd.DataFrame({"ds": index}))
    return zero_when_closed(pd.DataFrame({"predicted": f["yhat"].clip(lower=0).to_numpy(),
                         "lower_ci": f["yhat_lower"].clip(lower=0).to_numpy(),
                         "upper_ci": f["yhat_upper"].clip(lower=0).to_numpy()}, index=index))


def rolling_prophet(y: pd.Series, first: int, **variant) -> pd.DataFrame:
    """Prophet has no state to update, so it is refitted before every origin."""
    return pd.concat([
        _block(y, o, forecast_prophet(fit_prophet(y.iloc[:o], **variant), y.index[o:o + HORIZON])["predicted"])
        for o in rolling_origins(y, first)
    ], ignore_index=True)


def without_closures(y: pd.Series) -> pd.Series:
    """Sales with 25 December and 1 January replaced by the same weekday one week earlier.

    LightGBM's lags follow the same rule, so the simple baselines get it too (M93). 1 January looks back at 25 December.
    """
    out = y.copy()
    for i in np.flatnonzero(closure_flags(y.index).sum(axis=1).to_numpy()):
        if i >= 7:
            out.iloc[i] = out.iloc[i - 7]
    return out


def rolling_seasonal_naive(y: pd.Series, first: int) -> pd.DataFrame:
    """Repeats the last observed week over the 16 days. A closed day in that week is replaced (see `without_closures`)."""
    seen = without_closures(y)
    return pd.concat([
        _block(y, o, pd.Series(seen.iloc[o - 7:o].to_numpy()[np.arange(HORIZON) % 7]))
        for o in rolling_origins(y, first)
    ], ignore_index=True)


def one_step_seasonal_naive(y: pd.Series, first: int) -> pd.Series:
    """The same weekday last week, for every day from `first` on."""
    return zero_when_closed(without_closures(y).shift(7).iloc[first:].to_frame("p"))["p"]


def one_step_weekday_average(y: pd.Series, first: int, weeks: int = 4) -> pd.Series:
    """Mean of the same weekday in the last `weeks` weeks, for every day from `first` on. Closure days are left out."""
    seen = y.where(closure_flags(y.index).sum(axis=1) == 0)
    mean = pd.concat([seen.shift(7 * w) for w in range(1, weeks + 1)], axis=1).mean(axis=1)
    return zero_when_closed(mean.iloc[first:].to_frame("p"))["p"]


def rolling_weekday_average(y: pd.Series, first: int, weeks: int = 4) -> pd.DataFrame:
    """Average of the same weekday over the last `weeks` weeks, so one odd week cannot spoil the whole forecast.

    Closure days (25 December, 1 January) are left out of the average.
    """
    seen = y.where(closure_flags(y.index).sum(axis=1) == 0)
    return pd.concat([
        _block(y, o, np.nanmean(seen.iloc[o - 7 * weeks:o].to_numpy().reshape(weeks, 7), axis=0)[np.arange(HORIZON) % 7])
        for o in rolling_origins(y, first)
    ], ignore_index=True)


# ------------------------------------------------------------------------------ scoring
def _block(y: pd.Series, o: int, predicted) -> pd.DataFrame:
    """One 16-day forecast. The 25 December rule applies to every model, the seasonal naive included."""
    days = y.index[o:o + HORIZON]
    predicted = zero_when_closed(pd.DataFrame({"predicted": np.asarray(predicted, dtype=float)}, index=days))
    return pd.DataFrame({
        "origin": y.index[o - 1], "date": days, "horizon": np.arange(1, HORIZON + 1),
        "actual": y.iloc[o:o + HORIZON].to_numpy(), "predicted": predicted["predicted"].to_numpy(),
    })


def score(f: pd.DataFrame) -> dict:
    err = f["predicted"] - f["actual"]
    return {"MAE": float(err.abs().mean()), "bias": float(err.mean()),
            "WMAPE": float(err.abs().sum() / f["actual"].sum() * 100)}


def _run(job):
    kind, label, kwargs = job
    y, _ = split(load_national())
    first = len(y) - N_ORIGINS * HORIZON
    if kind == "prophet":
        f = rolling_prophet(y, first, **kwargs)
    else:
        f = rolling_sarima(y, first, **kwargs)
    return {"family": kind, "model": label, **{k: round(v, 2) for k, v in score(f).items()},
            "converged": f.attrs.get("converged", True), "config": json.dumps(kwargs)}


def select(workers: int = 4) -> pd.DataFrame:
    """Score every candidate on rolling 16-day forecasts inside the training data."""
    jobs = []
    for kind, candidates in (("arima", ARIMA_CANDIDATES), ("sarima", SARIMA_CANDIDATES)):
        for order, seasonal in candidates:
            for log in (False, True):
                label = SarimaForecaster(order, seasonal, log).label() + (" log" if log else " raw")
                config = dict(order=order, seasonal_order=seasonal, log=log)
                jobs.append((kind, label, config))
                if log:  # the same model, forecasting the mean instead of the median (M82)
                    jobs.append((kind, label + "+mean", config | {"mean": True}))
    for kwargs in SARIMA_EXTRAS:
        label = SarimaForecaster(**kwargs).label() + " log"
        jobs += [("sarima", label, kwargs), ("sarima", label + "+mean", kwargs | {"mean": True})]
    jobs += [("prophet", f"Prophet {name}", v) for name, v in PROPHET_VARIANTS.items()]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_run, jobs))
    y, _ = split(load_national())
    naive = score(rolling_seasonal_naive(y, len(y) - N_ORIGINS * HORIZON))
    rows.append({"family": "baseline", "model": "Seasonal naive", **{k: round(v, 2) for k, v in naive.items()},
                 "converged": True, "config": "{}"})
    table = pd.DataFrame(rows).sort_values(["family", "MAE"]).reset_index(drop=True)
    table["chosen"] = False
    for kind in ("arima", "sarima", "prophet"):
        ok = table[(table["family"] == kind) & table["converged"]]
        table.loc[ok["MAE"].idxmin(), "chosen"] = True
    return table


def load_choice() -> dict:
    """The configuration chosen by the selection, keyed by arima / sarima / prophet."""
    return json.loads(CHOICE_JSON.read_text(encoding="utf-8"))


# ------------------------------------------------------------- the chosen models, evaluated
def fit_chosen(kind: str, y: pd.Series, **changes):
    """Fit the selected configuration of `kind` on `y`. Returns (model, forecast function)."""
    cfg = {k: v for k, v in load_choice()[kind].items() if k != "label"} | changes
    if kind == "prophet":
        m = fit_prophet(y, **cfg)
        return m, lambda index: forecast_prophet(m, index)
    m = SarimaForecaster(**cfg).fit(y)
    return m, m.forecast


def rolling_chosen(kind: str, y: pd.Series, first: int) -> pd.DataFrame:
    if kind == "seasonal_naive":
        return rolling_seasonal_naive(y, first)
    cfg = {k: v for k, v in load_choice()[kind].items() if k != "label"}
    return rolling_prophet(y, first, **cfg) if kind == "prophet" else rolling_sarima(y, first, **cfg)


def error_quantiles(f: pd.DataFrame, level: float = 0.95) -> tuple[float, float]:
    """Quantiles of actual / predicted over past rolling forecasts, closure days left out."""
    open_days = closure_flags(pd.DatetimeIndex(f["date"])).sum(axis=1).to_numpy() == 0
    ratio = (f["actual"] / f["predicted"])[open_days]
    return float(ratio.quantile((1 - level) / 2)), float(ratio.quantile((1 + level) / 2))


def evaluate_rolling(kind: str) -> pd.DataFrame:
    """Rolling 16-day test forecasts. The 95% interval comes from the same model's errors on training days."""
    y = load_national()
    train, _ = split(y)
    past = rolling_chosen(kind, train, len(train) - N_ORIGINS * HORIZON)
    low, high = error_quantiles(past)
    f = rolling_chosen(kind, y, len(train))
    return f.assign(lower_ci=f["predicted"] * low, upper_ci=f["predicted"] * high)


def coverage(f: pd.DataFrame) -> float:
    return float(f["actual"].between(f["lower_ci"], f["upper_ci"]).mean() * 100)


def main() -> None:
    table = select(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
    table.to_csv(SELECTION_CSV, index=False)
    choice = {r["family"]: {"label": r["model"], **json.loads(r["config"])}
              for _, r in table[table["chosen"]].iterrows()}
    CHOICE_JSON.write_text(json.dumps(choice, indent=2), encoding="utf-8")
    print(table.drop(columns="config").to_string(index=False))


if __name__ == "__main__":
    main()
