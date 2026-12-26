"""Two rules about the data, tested on TRAINING days before anything is retrained. (M92, M96)

* Shut stores: nine stores were completely shut for days or months. Their zeros are not demand. With the rule, shut
  days are left out of training, and the lags use the last normal weeks instead (rebuild_benchmark.histories).
* Early promotions: no row has a promotion before April 2014. Are those zeros real, or was nothing recorded? The
  alternative treats them as missing, which LightGBM can handle.

LightGBM is trained on the days before the last 336 training days and scored on 21 rolling 16-day forecasts through
them. The test year is never read. The promotion rule with the lower error per store and family wins. The shut-store
rule corrects the data, so it is always used; the table shows what it does to the error.

    python scripts/check_data_rules.py     # needs data/clean_merged.csv; run it on Colab
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

import family_choice as fc
import national_models as nm
import rebuild_benchmark as rb
import store_level_benchmark as sb

H = nm.HORIZON


def main() -> None:
    rows, by_origin = [], {}
    for unknown_promos in (False, True):
        dates, sales, exog = rb.panel_to_arrays(rb.build_dense_panel(unknown_promos=unknown_promos))
        real_shut = exog["is_shut"]
        closed, launched = exog["is_closed"] == 1, np.cumsum(sales > 0, axis=1) > 0
        first = int(len(dates) * nm.TRAIN_SHARE)
        start = first - nm.N_ORIGINS * H
        origins = list(range(start, first, H))
        actual = np.stack([sales[:, o:o + H] for o in origins])
        for shut_rule in ((False, True) if not unknown_promos else (True,)):
            exog["is_shut"] = real_shut if shut_rule else np.zeros_like(real_shut)
            hist = rb.histories(sales, closed, launched, exog["is_shut"] == 1)
            model = fc.fit_before(start, sales, launched, *hist, exog)
            p = fc.forecasts(model, dates, sales, exog, closed, origins)["lightgbm"]
            key = (shut_rule, unknown_promos)
            by_origin[key] = np.abs(p - actual).mean(axis=(1, 2))
            rows.append({"shut_store_rule": shut_rule, "promotions_before_april_2014": "missing" if unknown_promos else "zero",
                         "trees": model.num_trees(), "WMAPE": round(sb.wmape(actual, p), 4),
                         "Bias_%": round(float((p - actual).sum() / actual.sum() * 100), 4),
                         "National_MAE": round(float(np.abs(p.sum(axis=1) - actual.sum(axis=1)).mean()), 2)})
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(rb.REPORTS / "data_rules_check.csv", index=False)

    def paired(a, b):
        d = by_origin[a] - by_origin[b]
        return {"better_forecasts": int((d < 0).sum()), "of": len(d), "p": round(float(ttest_1samp(d, 0).pvalue), 4)}

    ruled = table[table["shut_store_rule"]].set_index("promotions_before_april_2014")["WMAPE"]
    result = {"promo_missing_before_start": bool(ruled["missing"] < ruled["zero"]), "promo_start": rb.PROMO_START,
              "checked_on": [str(pd.Timestamp(dates[start]).date()), str(pd.Timestamp(dates[first - 1]).date())],
              "missing_against_zero": paired((True, True), (True, False)),
              "shut_rule_against_none": paired((True, False), (False, False))}
    rb.DATA_RULES.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
