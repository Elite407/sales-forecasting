"""How much does the headline error move when the training data changes a little?

Removing the days of shut stores (0.4% of the training rows, M92) moved LightGBM's 16-day error by about 10%.
Is that the effect of the rule, or would any small change do it? The same model is trained again several times,
each time without a different random 0.4% of the rows, with and without the shut-store rule. The test year is
only used to describe the spread. Nothing is chosen here.

    python scripts/check_model_stability.py [runs]     # needs data/clean_merged.csv; about 20 minutes on Colab
"""
from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import national_models as nm
import rebuild_benchmark as rb
import store_level_benchmark as sb

H = nm.HORIZON
SHARE = 0.004


def main(runs: int = 5) -> None:
    dates, sales, exog = rb.panel_to_arrays(rb.build_dense_panel())
    closed, launched = exog["is_closed"] == 1, np.cumsum(sales > 0, axis=1) > 0
    real_shut = exog["is_shut"]
    first = int(len(dates) * nm.TRAIN_SHARE)
    origins = [first + H * i for i in range(nm.N_ORIGINS)]
    actual = np.stack([sales[:, o:o + H] for o in origins])
    trees = lgb.Booster(model_file=str(rb.MODELS / "lgbm_model.txt")).num_trees()
    rows = []
    for rule in (True, False):
        exog["is_shut"] = real_shut if rule else np.zeros_like(real_shut)
        hist = rb.histories(sales, closed, launched, exog["is_shut"] == 1)
        X, y = sb.recursive_training_rows(sales, launched, *hist, exog, range(28, first))
        for run in range(runs):
            keep = np.random.default_rng(run).random(len(y)) >= SHARE
            model = lgb.train(sb.PARAMS, lgb.Dataset(X[keep], label=y[keep], feature_name=rb.MODEL_FEATURES), num_boost_round=trees)
            p = []
            for o in origins:
                mask = np.zeros(len(dates), dtype=bool)
                mask[o:o + H] = True
                p.append(rb.forecast_series(model, dates, sales, exog, mask, recursive=True).to_numpy())
            p = np.stack(p)
            rows.append({"shut_store_rule": rule, "run": run, "WMAPE": round(sb.wmape(actual, p), 4),
                         "National_MAE": round(float(np.abs(p.sum(axis=1) - actual.sum(axis=1)).mean()), 2)})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(rb.REPORTS / "model_stability.csv", index=False)
        del X, y
    table = pd.DataFrame(rows).groupby("shut_store_rule")[["National_MAE", "WMAPE"]].agg(["mean", "min", "max"]).round(2)
    print(table.to_string())
    print(json.dumps({"trees": trees, "removed_share_of_rows": SHARE, "runs": runs}))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
