"""
Test whether SARIMA's lead over Prophet and ARIMA on the 338-day window is statistically real.

Reads the forecasts that notebooks 04-06 write to `reports/` and prints, for each model, the bias and the
interval coverage, plus a Diebold-Mariano test on absolute errors (Newey-West variance, three lag choices).

Run from the repo root:  python scripts/compare_multistep_models.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def diebold_mariano(err_a: np.ndarray, err_b: np.ndarray, lags: int) -> tuple[float, float]:
    d = np.abs(err_a) - np.abs(err_b)
    n, c = len(d), d - d.mean()
    var = c @ c / n + 2 * sum((1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    stat = d.mean() / np.sqrt(var / n)
    return stat, 2 * norm.sf(abs(stat))


def main() -> None:
    frames = {m: pd.read_csv(REPORTS / f"{m}_forecast.csv", parse_dates=["date"]).set_index("date")
              for m in ("sarima", "prophet", "arima")}
    errors = {m: (f["predicted"] - f["actual"]) for m, f in frames.items()}
    for m, f in frames.items():
        inside = f["actual"].between(f["lower_ci"], f["upper_ci"]).mean()
        print(f"{m:8} MAE {errors[m].abs().mean():>10,.0f}   bias {errors[m].mean():>+10,.0f}   interval coverage {inside:.1%}")
    for other in ("prophet", "arima"):
        for lags in (7, 14, 28):
            stat, p = diebold_mariano(errors["sarima"].values, errors[other].reindex(errors["sarima"].index).values, lags)
            print(f"SARIMA vs {other:8} lags={lags:<3} DM {stat:+.2f}   p = {p:.4f}")


if __name__ == "__main__":
    main()
