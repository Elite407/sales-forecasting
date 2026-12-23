"""
Test which differences between the models are statistically real, on both test set-ups.

1. Rolling 16-day forecasts: a paired t-test on the error of each of the 21 forecasts.
2. One 338-day forecast: bias, interval coverage, and a Diebold-Mariano test on absolute errors
   (Newey-West variance, three lag choices).

Reads only files that notebooks 04-06 and rebuild_benchmark.py write to `reports/`.

Run from the repo root:  python scripts/compare_multistep_models.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, ttest_rel

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def diebold_mariano(err_a: np.ndarray, err_b: np.ndarray, lags: int) -> tuple[float, float]:
    d = np.abs(err_a) - np.abs(err_b)
    n, c = len(d), d - d.mean()
    var = c @ c / n + 2 * sum((1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    stat = d.mean() / np.sqrt(var / n)
    return stat, 2 * norm.sf(abs(stat))


def compare_rolling() -> None:
    err = {}
    for m in ("sarima", "prophet", "lgbm", "arima"):
        f = pd.read_csv(REPORTS / f"{m}_rolling16.csv", parse_dates=["origin", "date"])
        err[m] = (f["predicted"] - f["actual"]).abs().groupby(f["origin"]).mean()
    err = pd.DataFrame(err)
    print(f"Rolling 16-day forecasts ({len(err)}), mean MAE:", err.mean().round().astype(int).to_dict())
    models = list(err.mean().sort_values().index)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            print(f"  {a:8} vs {b:8} better in {(err[a] < err[b]).sum():>2} of {len(err)}   p = {ttest_rel(err[a], err[b]).pvalue:.4f}")
    print()


def main() -> None:
    compare_rolling()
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
