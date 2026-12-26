import functools
import inspect
import re

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from .families import match_family
from ..data_loader import benchmark_summary, load_comparison, load_json_artifact, load_rolling, top_two_sentence
from ..config import MODEL_FEATURES, FEATURE_LABELS, FAMILY_NAMES, PROPHET_SUMMARY_PATH, STORES_PATH

def _resolve_family_code(family):
    """Normalize family input to integer family code (0-32), or None when it is unknown or ambiguous."""
    try:
        return None if family is None else match_family(family)[0]
    except ValueError:
        return None


def _resolves_family(fn):
    """Resolve `family` once for every tool: unknown or ambiguous names are errors, replacements get a note."""
    @functools.wraps(fn)
    def wrapper(**kwargs):
        note = None
        if kwargs.get("family") is not None:
            try:
                kwargs["family"], note = match_family(kwargs["family"])
            except ValueError as exc:
                return {"error": str(exc)}
        result = fn(**kwargs)
        if note:
            result["note"] = " ".join(filter(None, [note, result.get("note")]))
        return result
    return wrapper


def _has_history(rows):
    """The model learned from young series with some empty lags, but it needs at least one past day of sales."""
    return rows["sales_lag_1"].notna()

def _parse_safe_date(value):
    """Parse YYYY-MM-DD date safely without raising unhandled exceptions."""
    if value is None:
        return None, None
    try:
        parsed = pd.to_datetime(str(value).strip(), errors="raise")
        return parsed, None
    except Exception:
        return None, f"Invalid date '{value}'. Expected YYYY-MM-DD format."

GENAI_KNOWLEDGE_BASE = [
    "On April 16, 2016, a 7.8-magnitude earthquake struck Ecuador near Pedernales. "
    "Relief efforts in the following weeks led people to donate water and other "
    "essential goods, which significantly affected supermarket sales nationally "
    "for several weeks after the earthquake (a measured +17-45% lift in GROCERY I, BEVERAGES and CLEANING over the pre-quake baseline).",

    "Ecuador's economy is oil-dependent and WTI oil prices collapsed from over "
    "$100/barrel in mid-2014 to under $30/barrel by early 2016, straining "
    "government spending. Sales in this dataset still grew over that period, and weekly changes in oil prices and "
    "sales are almost unrelated (correlation about 0.01), so oil does not drive sales in the short run.",

    "Holidays in this dataset are typed as Local, Regional, or National in scope, "
    "and some are 'transferred' to a different date than their traditional one, or "
    "marked as a 'Bridge' day added to extend a holiday, or a 'Work Day' that makes "
    "up for a bridge day elsewhere — the transferred date is the one that actually "
    "affects sales, not the traditional date.",

    "Public sector wages in Ecuador are paid on the 15th and on the last day of "
    "each month (the 'quincena' paydays). The two are followed by very different days: national sales are about 28% higher "
    "on the 1st than mid-month and fade back over the next days, but only about 7% higher on the 16th. The data cannot say how much of the "
    "rise on the 1st is wages and how much is people shopping at the start of a month.",

    "Ecuador has used the US dollar as its official currency since 2000, so sales "
    "figures in this dataset are not affected by local currency devaluation risk "
    "the way some other Latin American retail datasets can be.",

    "The 'onpromotion' signal indicates how many items in a product family were "
    "on promotion on a given day; they raise the LightGBM forecast, but less than "
    "the 7-day rolling average of sales and yesterday's sales do.",

    "December is the strongest seasonal period in this dataset across most "
    "product families, especially GROCERY I, BEVERAGES, and LIQUOR/WINE/BEER, "
    "consistent with Christmas and New Year retail demand. ",

    "Rows flagged `is_anomaly = 1` in this pipeline are statistical outliers found by an Isolation Forest, not confirmed "
    "data errors. Sales and promotions are both compared with the same store and family's own previous 28 days, so a flag means "
    "unusual for that series, not a big product family. Series that sell again after 28 empty days are flagged by a simple rule.",

    "Back-to-school shopping season in Ecuador falls at different times in "
    "different regions — around April-May on the coast and around August-"
    "September in the highlands — which can show up as regional demand bumps "
    "in school/office supplies that a national-only model would smooth over.",

    "The interactive demo dataset bundled in the dashboard covers July 17, 2017 "
    "to August 15, 2017 across 54 stores and 33 product families (53,460 rows). "
    "Historical baseline training covers 2013-2017.",

    "Corporación Favorita operates 54 stores across 22 Ecuadorian cities, grouped into 5 store "
    "types (A, B, C, D, E) and 17 distinct operational clusters. The nine Type A stores have the "
    "highest sales per store: six are in Quito, and Ambato, Guayaquil and Manta have one each.",

    "The top selling product families in the network are GROCERY I, BEVERAGES, PRODUCE, "
    "CLEANING, and DAIRY, which together account for over 70% of total supermarket sales volume.",

    "The primary evaluation metric used across all models is Mean Absolute Error (MAE) and "
    "Weighted Absolute Percentage Error (WMAPE), which avoids division by zero on zero-sales days.",

    "Lag features in the feature store (sales_lag_1, sales_lag_7, sales_lag_14, sales_lag_28) "
    "and rolling statistics (7-day and 28-day rolling means and standard deviations) are strictly "
    "shifted by 1 day to prevent lookahead target leakage.",

]

def _benchmark_facts():
    """Knowledge-base entries with benchmark numbers, built from the result files so they cannot go stale."""
    b, r = benchmark_summary(), benchmark_summary()["rolling_16_day"]
    ranking = ", ".join(f"{m} {v:,.0f}" for m, v in r["all_mae"].items())
    return [
        "LightGBM in this project is trained at granular row level (store x product family x day across 1,782 series), while "
        "ARIMA, SARIMA, and Prophet are fit on the national daily aggregate. Granularity alignment by bottom-up aggregation makes them "
        "comparable: national sales on day t are the sum of actual sales over all stores s and families f, so the national LightGBM "
        "forecast is the sum of its row forecasts, Y_hat_nat(t) = sum over s and f of y_hat(s,f,t). Errors are computed after "
        "summing, so row errors in opposite directions partly cancel.",
        f"Headline benchmark: {r['forecasts']} rolling 16-day forecasts, where every model knows the same past sales. National MAE, "
        f"lowest first: {ranking}. {top_two_sentence(r)} LightGBM also uses planned promotions, which the national models do not see.",
        f"One day ahead, LightGBM has MAE {b['one_step']['mae']:,.0f}, {abs(b['one_step']['change_vs_naive_pct']):.1f}% below the seasonal "
        f"naive ({b['one_step']['seasonal_naive_mae']:,.0f}) and {abs(b['one_step']['change_vs_runner_up_pct']):.1f}% below the next best model, "
        f"{b['one_step']['runner_up'].replace(' (one-step)', '')} ({b['one_step']['runner_up_mae']:,.0f}). It sees true sales up to yesterday, so this number is not comparable with "
        "forecasts made further ahead.",
        "An earlier claim that LightGBM beat SARIMA by 49.3% was withdrawn: it averaged only five test days, and LightGBM saw the "
        "previous day's real sales while SARIMA did not.",
        "The ARIMA and SARIMA orders, the log scale, and the Prophet set-up were chosen on training days only, by the error of rolling "
        "16-day forecasts. Closure days (25 December and 1 January) have their own effects in all three national models.",
    ]

# scikit-learn counts these as filler, but "bottom-up" and "top" sellers carry meaning here.
_KB_STOP_WORDS = ENGLISH_STOP_WORDS - {"bottom", "top"}


def _kb_terms(text):
    """Lower-case words without stop words or plural endings, so "payday" also finds "paydays"."""
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9_.]*[a-z0-9]", text.lower()) if w not in _KB_STOP_WORDS]
    return [w[:-3] + "y" if len(w) > 4 and w.endswith("ies")
            else w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]

@st.cache_resource
def _get_genai_kb_index():
    vectorizer = TfidfVectorizer(analyzer=_kb_terms)
    docs = GENAI_KNOWLEDGE_BASE + _benchmark_facts()
    return vectorizer, vectorizer.fit_transform(docs), docs

def genai_retrieve_context(query, k=3):
    vectorizer, doc_matrix, docs = _get_genai_kb_index()
    q_vec = vectorizer.transform([query])
    sims = (doc_matrix @ q_vec.T).toarray().ravel()
    top_idx = sims.argsort()[::-1][:k]
    return [docs[i] for i in top_idx if sims[i] > 0]

# Try importing shap for the tool
try:
    import shap as _genai_shap

    @st.cache_resource
    def _get_genai_shap_explainer(_model):
        return _genai_shap.TreeExplainer(_model)

    _GENAI_SHAP_AVAILABLE = True
except ImportError:
    _GENAI_SHAP_AVAILABLE = False


# The shipped model uses a Tweedie objective with a log link, so SHAP values add up on the log scale.
SHAP_SCALE_NOTE = (
    "SHAP values are on the log scale, not in sales units. exp(SHAP) is the factor a feature multiplies the "
    "forecast by. Never report a SHAP value as units sold."
)

# Sent with every sales figure: without it the model wrote "$7,867.20" for 7,867.2 units.
SALES_UNIT = "units sold (not dollars; the dataset has no prices or revenue)"


def build_tools_dict(df, model):
    def _window():
        return f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}"

    def _dates_used(used, start=None, end=None):
        """The dates behind a result, and a note when the user asked for days that are not loaded."""
        info = {"dates_used": f"{used['date'].min():%Y-%m-%d} to {used['date'].max():%Y-%m-%d}"}
        if (start and pd.to_datetime(start) < df["date"].min()) or (end and pd.to_datetime(end) > df["date"].max()):
            info["note"] = (f"The loaded data only covers {_window()}. This result uses {info['dates_used']}, "
                            "not the full range that was asked for.")
        return info

    def _avg_daily(groups):
        """Total sales per calendar day. A plain mean would divide by rows (one per store and family), not by days."""
        return groups["sales"].sum() / groups["date"].nunique()

    def _tool_get_model_comparison(**_):
        try:
            comp = load_comparison()
            bench = benchmark_summary()
            records = comp.to_dict(orient="records")
            # Try to attach Prophet summary metadata if available
            prophet_meta = load_json_artifact(PROPHET_SUMMARY_PATH)
            return {
                "unit": f"MAE, RMSE and Bias are in {SALES_UNIT}",
                "rolling_16_day_table": load_rolling().astype(object).where(load_rolling().notna(), None).to_dict(orient="records"),
                "best_16_day": {
                    "model": bench["rolling_16_day"]["model"],
                    "mae": round(bench["rolling_16_day"]["mae"], 2),
                    "seasonal_naive_mae": round(bench["rolling_16_day"]["seasonal_naive_mae"], 2),
                    "change_vs_seasonal_naive": f"{bench['rolling_16_day']['change_vs_naive_pct']:.1f}%",
                    "four_week_average_mae": round(bench["rolling_16_day"]["four_week_average_mae"], 2),
                    "change_vs_four_week_average": f"{bench['rolling_16_day']['change_vs_average_pct']:.1f}%",
                },
                "comparison_table": records,
                **{
                    f"best_{kind}": {
                        "model": bench[kind]["model"],
                        "mae": round(bench[kind]["mae"], 2),
                        "seasonal_naive_mae": round(bench[kind]["seasonal_naive_mae"], 2),
                        "change_vs_seasonal_naive": f"{bench[kind]['change_vs_naive_pct']:.1f}%",
                    }
                    for kind in ("one_step", "multi_step")
                },
                "comparison_note": (
                    "Lead with rolling_16_day_table: it is the business horizon and every model knows the same past sales there. "
                    + top_two_sentence(bench["rolling_16_day"]) +
                    " In comparison_table, one-step rows see true sales up to the previous day and multi-step rows forecast 338 days "
                    "blind. Never rank a one-step row against any other kind."
                ),
                "prophet_details": prophet_meta or "Prophet summary file is not available",
            }
        except Exception as e:
            return {"error": f"Could not load model comparison table: {e}"}

    def _tool_get_shap_drivers(store=None, family=None, date=None, **_):
        if not _GENAI_SHAP_AVAILABLE:
            return {"error": "The `shap` package isn't installed in this environment."}
        
        fam_code = _resolve_family_code(family)
        if fam_code is None and family is not None:
            return {"error": f"Unknown product family '{family}'. Use name or 0-32 code."}

        subset = df[(df["store_nbr"] == store) & (df["family"] == fam_code)]
        if subset.empty:
            return {
                "error": f"No data found for store={store}, family={FAMILY_NAMES.get(fam_code, fam_code)}."
            }

        target_date_str = None
        note = None
        if date is not None:
            try:
                target_date = pd.to_datetime(date)
                row_match = subset[subset["date"] == target_date]
                if not row_match.empty:
                    row = row_match.iloc[0]
                    target_date_str = target_date.strftime("%Y-%m-%d")
                else:
                    idx = (subset["date"] - target_date).abs().argsort().iloc[0]
                    row = subset.iloc[idx]
                    target_date_str = row["date"].strftime("%Y-%m-%d")
                    note = f"Requested date {date} not in sample window; evaluated nearest date {target_date_str}."
            except Exception:
                row = subset.sort_values("date").iloc[-1]
                target_date_str = row["date"].strftime("%Y-%m-%d")
                note = f"Could not parse date '{date}'; evaluated latest date {target_date_str}."
        else:
            row = subset.sort_values("date").iloc[-1]
            target_date_str = row["date"].strftime("%Y-%m-%d")

        X_row = row[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
        if pd.isna(X_row["sales_lag_1"]):
            return {"error": f"Store {store} has no sales history for {FAMILY_NAMES.get(fam_code, fam_code)}, so the model cannot forecast it."}
        X_row_df = pd.DataFrame([X_row.values], columns=MODEL_FEATURES)

        explainer = _get_genai_shap_explainer(model)
        shap_vals = explainer.shap_values(X_row_df)[0]
        contrib = sorted(zip(MODEL_FEATURES, shap_vals), key=lambda t: -abs(t[1]))[:6]

        drivers_list = [
            {
                "feature": FEATURE_LABELS.get(f, f),
                "shap_log_impact": round(float(v), 2),
                "sales_multiplier": round(float(np.exp(v)), 2),
                "direction": "Pushed sales UP" if v > 0 else "Pushed sales DOWN",
            }
            for f, v in contrib
        ]

        res = {
            "store": int(store) if store is not None else None,
            "family": FAMILY_NAMES.get(fam_code, fam_code),
            "date": target_date_str,
            "unit": SALES_UNIT,
            "actual_sales": float(row["sales"]),
            "predicted_sales": round(float(model.predict(X_row_df)[0]), 1),
            "scale_note": SHAP_SCALE_NOTE,
            "top_drivers": drivers_list,
            "_chart": {
                "type": "horizontal_bar",
                "title": f"SHAP Drivers: Store {store} - {FAMILY_NAMES.get(fam_code, fam_code)} ({target_date_str}), log scale",
                "labels": [d["feature"] for d in drivers_list],
                "values": [d["shap_log_impact"] for d in drivers_list],
            }
        }
        if note:
            res["note"] = note
        return res

    def _tool_get_anomalies(store=None, family=None, **_):
        fam_code = _resolve_family_code(family)
        query = df["is_anomaly"] == 1
        if store is not None:
            query &= (df["store_nbr"] == store)
        if fam_code is not None:
            query &= (df["family"] == fam_code)

        subset = df[query].sort_values("date")
        if subset.empty:
            return {"anomaly_dates": [], "note": "No flagged anomalies found for these criteria in the loaded window."}
        
        records = []
        for _, r in subset.head(15).iterrows():
            records.append({
                "date": str(r["date"].date()),
                "store": int(r["store_nbr"]),
                "family": FAMILY_NAMES.get(int(r["family"]), r["family"]),
                "sales": round(float(r["sales"]), 1),
            })
        return {
            "unit": SALES_UNIT,
            "dates_searched": _window(),
            "anomaly_count": int(len(subset)),
            "sample_anomalies": records,
        }

    def _tool_get_forecast_metrics(store=None, family=None, **_):
        fam_code = _resolve_family_code(family)
        if fam_code is None:
            return {"error": f"Please provide a valid product family name or code (0-32)."}
        if store is None:
            return {"error": "Please provide a valid store number (1-54)."}

        subset = df[(df["store_nbr"] == store) & (df["family"] == fam_code)].sort_values("date")
        if subset.empty:
            return {"error": f"No data found for store {store}, family {FAMILY_NAMES.get(fam_code, fam_code)}."}
        
        X = subset[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
        valid_mask = _has_history(X)
        X = X.loc[valid_mask]
        subset = subset.loc[valid_mask]
        if X.empty:
            return {"error": "All rows had missing features after coercion — cannot predict."}
        
        preds = model.predict(X.values)
        mae = float(np.mean(np.abs(subset["sales"].values - preds)))
        rmse = float(np.sqrt(np.mean((subset["sales"].values - preds) ** 2)))
        avg_sales = float(subset["sales"].mean())

        chart_dates = subset["date"].dt.strftime("%Y-%m-%d").tolist()
        chart_actual = np.round(subset["sales"].values, 1).tolist()
        chart_pred = np.round(preds, 1).tolist()

        return {
            "store": int(store),
            "family": FAMILY_NAMES.get(fam_code, fam_code),
            "unit": SALES_UNIT,
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "avg_daily_sales": round(avg_sales, 2),
            "n_days": int(len(subset)),
            "start_date": chart_dates[0] if chart_dates else None,
            "end_date": chart_dates[-1] if chart_dates else None,
            "_chart": {
                "type": "line",
                "title": f"Actual vs LightGBM Forecast: Store {store} - {FAMILY_NAMES.get(fam_code, fam_code)}",
                "dates": chart_dates,
                "actual": chart_actual,
                "predicted": chart_pred,
            }
        }

    def _tool_search_context(query=None, **_):
        snippets = genai_retrieve_context(query or "")
        if not snippets:
            return {"context_snippets": [], "note": "Nothing in the knowledge base matches. Do not repeat the search with similar "
                    "words. Answer from other tool results, or say that this is not covered."}
        return {"context_snippets": snippets}

    def _tool_query_sales_summary(store=None, family=None, city=None, state=None, 
                                  start_date=None, end_date=None, group_by="family", 
                                  top_n=5, only_holidays=False, only_weekends=False, **_):
        """Flexible multi-dimensional slice aggregator & ranking tool."""
        data = df.copy()

        if store is not None:
            data = data[data["store_nbr"] == store]
        if family is not None:
            fam_code = _resolve_family_code(family)
            if fam_code is not None:
                data = data[data["family"] == fam_code]
        if city is not None and "city" in data.columns:
            data = data[data["city"].str.lower() == str(city).strip().lower()]
        if state is not None and "state" in data.columns:
            data = data[data["state"].str.lower() == str(state).strip().lower()]
        if start_date is not None:
            parsed_start, date_err = _parse_safe_date(start_date)
            if date_err:
                return {"error": date_err}
            data = data[data["date"] >= parsed_start]
        if end_date is not None:
            parsed_end, date_err = _parse_safe_date(end_date)
            if date_err:
                return {"error": date_err}
            data = data[data["date"] <= parsed_end]
        if only_holidays and "is_holiday" in data.columns:
            data = data[data["is_holiday"] == 1]
        if only_weekends and "is_weekend" in data.columns:
            data = data[data["is_weekend"] == 1]

        if data.empty:
            return {"error": f"No records matched the filters. The loaded data only covers {_window()}."}

        valid_group_by = group_by if group_by in ["family", "store_nbr", "city", "day_of_week", "date"] else "family"
        
        top_n = max(1, min(int(top_n or 5), 20))
        
        if valid_group_by == "family":
            grouped = data.groupby("family").agg(
                total_sales=("sales", "sum"),
            ).assign(avg_daily=_avg_daily(data.groupby("family"))).sort_values("total_sales", ascending=False).head(top_n).reset_index()
            grouped["name"] = grouped["family"].map(lambda c: FAMILY_NAMES.get(c, f"Family {c}"))
            results = [
                {"name": r["name"], "total_sales": round(float(r["total_sales"]), 1), "avg_daily": round(float(r["avg_daily"]), 1)}
                for _, r in grouped.iterrows()
            ]
            chart_spec = {
                "type": "bar",
                "title": f"Top {len(results)} Product Families by Sales",
                "labels": [r["name"] for r in results],
                "values": [r["total_sales"] for r in results],
            }
        elif valid_group_by == "city":
            grouped = data.groupby("city").agg(
                total_sales=("sales", "sum"),
                store_count=("store_nbr", "nunique")
            ).assign(avg_daily=_avg_daily(data.groupby("city"))).sort_values("total_sales", ascending=False).head(top_n).reset_index()
            results = [
                {"city": r["city"], "total_sales": round(float(r["total_sales"]), 1), "avg_daily": round(float(r["avg_daily"]), 1), "stores": int(r["store_count"])}
                for _, r in grouped.iterrows()
            ]
            chart_spec = {
                "type": "bar",
                "title": f"Top {len(results)} Cities by Sales Volume",
                "labels": [r["city"] for r in results],
                "values": [r["total_sales"] for r in results],
            }
        elif valid_group_by == "store_nbr":
            grouped = data.groupby("store_nbr").agg(
                total_sales=("sales", "sum"),
                city=("city", "first")
            ).assign(avg_daily=_avg_daily(data.groupby("store_nbr"))).sort_values("total_sales", ascending=False).head(top_n).reset_index()
            results = [
                {"store_nbr": int(r["store_nbr"]), "city": str(r["city"]), "total_sales": round(float(r["total_sales"]), 1), "avg_daily": round(float(r["avg_daily"]), 1)}
                for _, r in grouped.iterrows()
            ]
            chart_spec = {
                "type": "bar",
                "title": f"Top {len(results)} Stores by Sales Volume",
                "labels": [f"Store {r['store_nbr']} ({r['city']})" for r in results],
                "values": [r["total_sales"] for r in results],
            }
        elif valid_group_by == "day_of_week":
            dow_names = {0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"}
            grouped = data.groupby("day_of_week").agg(
                total_sales=("sales", "sum"),
                days=("date", "nunique"),
            ).assign(avg_daily=_avg_daily(data.groupby("day_of_week"))).sort_index().reset_index()
            results = [
                {"day": dow_names.get(r["day_of_week"], str(r["day_of_week"])), "total_sales": round(float(r["total_sales"]), 1), "avg_daily": round(float(r["avg_daily"]), 1), "days": int(r["days"])}
                for _, r in grouped.iterrows()
            ]
            # Averages, not totals: 30 days hold five Mondays but only four Sundays.
            chart_spec = {
                "type": "bar",
                "title": "Average Daily Sales by Day of Week",
                "labels": [r["day"] for r in results],
                "values": [r["avg_daily"] for r in results],
            }
        else: # date trajectory
            daily = data.groupby("date")["sales"].sum().reset_index().sort_values("date")
            chart_dates = daily["date"].dt.strftime("%Y-%m-%d").tolist()
            chart_sales = np.round(daily["sales"].values, 1).tolist()
            results = {"date_range": [chart_dates[0], chart_dates[-1]], "total_sales": float(daily["sales"].sum()), "avg_daily": float(daily["sales"].mean())}
            chart_spec = {
                "type": "line",
                "title": "Daily Sales Trajectory for Selected Filter",
                "dates": chart_dates,
                "values": chart_sales,
            }

        return {
            "unit": SALES_UNIT,
            **_dates_used(data, start_date, end_date),
            "days_counted": int(data["date"].nunique()),
            "group_by": valid_group_by,
            "total_matched_sales": round(float(data["sales"].sum()), 1),
            "matched_rows": int(len(data)),
            "aggregates": results,
            "_chart": chart_spec,
        }

    def _tool_get_store_directory(city=None, state=None, store_type=None, cluster=None, store_nbr=None, **_):
        """Translates geographic names to store IDs and clusters."""
        # Read the raw store table: the feature store holds label-encoded type / cluster codes.
        try:
            stores_df = pd.read_csv(STORES_PATH).rename(columns={"type": "store_type"}).sort_values("store_nbr")
        except (OSError, ValueError):
            return {"error": "Store metadata file is not available."}

        if store_nbr is not None:
            stores_df = stores_df[stores_df["store_nbr"] == store_nbr]
        if city is not None:
            stores_df = stores_df[stores_df["city"].str.lower() == str(city).strip().lower()]
        if state is not None:
            stores_df = stores_df[stores_df["state"].str.lower() == str(state).strip().lower()]
        if store_type is not None:
            stores_df = stores_df[stores_df["store_type"].astype(str).str.upper() == str(store_type).strip().upper()]
        if cluster is not None:
            stores_df = stores_df[stores_df["cluster"] == int(cluster)]

        if stores_df.empty:
            return {"matching_stores": [], "note": "No stores matched the geographic or attribute filters."}

        records = []
        for _, r in stores_df.iterrows():
            records.append({
                "store_nbr": int(r["store_nbr"]),
                "city": r.get("city", "N/A"),
                "state": r.get("state", "N/A"),
                "store_type": r.get("store_type", "N/A"),
                "cluster": int(r.get("cluster", 0)),
            })
        return {
            "total_stores_found": len(records),
            "stores": records,
        }

    def _tool_get_slice_shap_importance(store=None, family=None, city=None, 
                                        start_date=None, end_date=None, sample_size=200, **_):
        """Aggregate SHAP feature drivers across a whole category or window."""
        if not _GENAI_SHAP_AVAILABLE:
            return {"error": "The `shap` package isn't installed in this environment."}
        
        data = df.copy()
        if store is not None:
            data = data[data["store_nbr"] == store]
        if family is not None:
            fam_code = _resolve_family_code(family)
            if fam_code is not None:
                data = data[data["family"] == fam_code]
        if city is not None and "city" in data.columns:
            data = data[data["city"].str.lower() == str(city).strip().lower()]
        if start_date is not None:
            parsed_start, date_err = _parse_safe_date(start_date)
            if date_err:
                return {"error": date_err}
            data = data[data["date"] >= parsed_start]
        if end_date is not None:
            parsed_end, date_err = _parse_safe_date(end_date)
            if date_err:
                return {"error": date_err}
            data = data[data["date"] <= parsed_end]

        clean = data[_has_history(data)]
        if clean.empty:
            return {"error": f"No matching rows with complete features. The loaded data only covers {_window()}."}

        sample_n = max(1, min(int(sample_size or 200), 500, len(clean)))
        sample = clean.sample(n=sample_n, random_state=42)
        X_sample = sample[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)

        explainer = _get_genai_shap_explainer(model)
        shap_vals = explainer.shap_values(X_sample)

        mean_abs = np.abs(shap_vals).mean(axis=0)
        mean_signed = shap_vals.mean(axis=0)

        feat_impact = sorted(
            [
                {
                    "feature": FEATURE_LABELS.get(f, f),
                    "mean_abs_shap_log": round(float(abs_val), 2),
                    "directional_bias": "Positive (boosts sales)" if signed > 0 else "Negative (suppresses sales)",
                }
                for f, abs_val, signed in zip(MODEL_FEATURES, mean_abs, mean_signed)
            ],
            key=lambda t: -t["mean_abs_shap_log"]
        )[:8]

        return {
            **_dates_used(clean, start_date, end_date),
            "sample_size": sample_n,
            "filter_scope": {
                "store": store,
                "family": FAMILY_NAMES.get(_resolve_family_code(family), family) if family else "All",
                "city": city or "All",
            },
            "scale_note": SHAP_SCALE_NOTE,
            "top_drivers": feat_impact,
            "_chart": {
                "type": "horizontal_bar",
                "title": f"Mean |SHAP| on the log scale (Sample N={sample_n})",
                "labels": [d["feature"] for d in feat_impact],
                "values": [d["mean_abs_shap_log"] for d in feat_impact],
            }
        }

    def _tool_simulate_what_if(store=None, family=None, date=None, 
                               onpromotion=None, promo_lag_1=None, promo_rolling_mean_7=None,
                               dcoilwtico=None, is_holiday=None, **_):
        """Counterfactual scenario analysis with live LightGBM booster."""
        if store is None or family is None:
            return {"error": "Please provide both store and family for the simulation."}
        
        fam_code = _resolve_family_code(family)
        if fam_code is None:
            return {"error": f"Invalid product family '{family}'."}

        subset = df[(df["store_nbr"] == store) & (df["family"] == fam_code)]
        if subset.empty:
            return {"error": f"No data for store {store}, family {FAMILY_NAMES.get(fam_code, fam_code)}."}

        note = None
        if date is not None:
            target_date, date_err = _parse_safe_date(date)
            if date_err:
                return {"error": date_err}
            row = subset[subset["date"] == target_date]
            if row.empty:
                row = subset.sort_values("date").iloc[-1:]
                note = (f"{date} is not in the loaded data window, so this simulation uses the latest available "
                        f"date, {row['date'].iloc[0]:%Y-%m-%d}.")
        else:
            row = subset.sort_values("date").iloc[-1:]

        row = row.iloc[0]
        actual_date = row["date"].strftime("%Y-%m-%d")

        X_base = row[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
        if pd.isna(X_base["sales_lag_1"]):
            return {"error": f"Store {store} has no sales history for {FAMILY_NAMES.get(fam_code, fam_code)}, so the model cannot forecast it."}
        baseline_pred = float(model.predict(pd.DataFrame([X_base.values], columns=MODEL_FEATURES))[0])

        X_sim = X_base.copy()
        overrides_applied = {}

        if onpromotion is not None:
            val = float(onpromotion)
            X_sim["onpromotion"] = val
            overrides_applied["onpromotion"] = val
        if promo_lag_1 is not None:
            val = float(promo_lag_1)
            X_sim["promo_lag_1"] = val
            overrides_applied["promo_lag_1"] = val
        if promo_rolling_mean_7 is not None:
            val = float(promo_rolling_mean_7)
            X_sim["promo_rolling_mean_7"] = val
            overrides_applied["promo_rolling_mean_7"] = val
        if dcoilwtico is not None:
            val = float(dcoilwtico)
            X_sim["dcoilwtico"] = val
            overrides_applied["dcoilwtico"] = val
        if is_holiday is not None:
            val = int(is_holiday)
            X_sim["is_holiday"] = val
            overrides_applied["is_holiday"] = val

        simulated_pred = float(model.predict(pd.DataFrame([X_sim.values], columns=MODEL_FEATURES))[0])
        delta = simulated_pred - baseline_pred
        pct_change = (delta / baseline_pred * 100) if baseline_pred > 0 else 0

        return {
            **({"note": note} if note else {}),
            "store": int(store),
            "family": FAMILY_NAMES.get(fam_code, fam_code),
            "date": actual_date,
            "unit": SALES_UNIT,
            "baseline_predicted_sales": round(baseline_pred, 1),
            "simulated_predicted_sales": round(simulated_pred, 1),
            "absolute_delta": round(delta, 1),
            "percentage_change": f"{pct_change:+.1f}%",
            "values_before": {name: round(float(X_base[name]), 2) for name in overrides_applied},
            "overrides": overrides_applied,
            "_chart": {
                "type": "comparison_bar",
                "title": f"Simulation Impact: Store {store} - {FAMILY_NAMES.get(fam_code, fam_code)}",
                "categories": ["Baseline Prediction", "Simulated Prediction"],
                "values": [round(baseline_pred, 1), round(simulated_pred, 1)],
            }
        }

    def _tool_scan_top_anomalies(city=None, family=None, start_date=None, end_date=None, top_n=5, **_):
        """Scans network-wide flagged outliers, most unusual first."""
        def _rounded(value, digits):
            return None if pd.isna(value) else round(float(value), digits)

        query = df["is_anomaly"] == 1
        if family is not None:
            fam_code = _resolve_family_code(family)
            if fam_code is not None:
                query &= (df["family"] == fam_code)
        if city is not None and "city" in df.columns:
            query &= (df["city"].str.lower() == str(city).strip().lower())
        if start_date is not None:
            parsed_start, date_err = _parse_safe_date(start_date)
            if date_err:
                return {"error": date_err}
            query &= (df["date"] >= parsed_start)
        if end_date is not None:
            parsed_end, date_err = _parse_safe_date(end_date)
            if date_err:
                return {"error": date_err}
            query &= (df["date"] <= parsed_end)

        anom = df[query].copy()
        if anom.empty:
            return {"top_anomalies": [], "note": f"No anomalies matched. The loaded data only covers {_window()}."}

        top_n = max(1, min(int(top_n or 5), 20))
        # Isolation Forest decision_function: the lower the score, the more unusual the day. Restarts after 28 empty
        # days are flagged by a rule, so their score can be missing or positive, and they come last.
        most_unusual = anom.sort_values(["anomaly_score", "sales"], ascending=[True, False]).head(top_n)

        records = []
        for _, r in most_unusual.iterrows():
            records.append({
                "date": str(r["date"].date()),
                "store_nbr": int(r["store_nbr"]),
                "city": r.get("city", "N/A"),
                "family": FAMILY_NAMES.get(int(r["family"]), r["family"]),
                "actual_sales": round(float(r["sales"]), 1),
                "7day_rolling_baseline": _rounded(r["rolling_mean_7"], 1),
                "anomaly_score": _rounded(r["anomaly_score"], 3),
            })

        searched = df if start_date is None else df[df["date"] >= parsed_start]
        searched = searched if end_date is None else searched[searched["date"] <= parsed_end]
        return {
            "unit": SALES_UNIT,
            **_dates_used(searched, start_date, end_date),
            "total_anomalies_in_slice": int(len(anom)),
            "sorted_by": ("anomaly_score, lowest (most unusual) first. It compares sales and promotions with the same store and "
                          "product's last 28 days, so these are not the days with the highest sales."),
            "top_anomalies": records,
            "_chart": {
                "type": "bar",
                "title": f"Units Sold on the {len(records)} Most Unusual Days",
                "labels": [f"Store {r['store_nbr']} ({r['city']}): {r['family']} [{r['date']}]" for r in records],
                "values": [r["actual_sales"] for r in records],
            }
        }

    tools = {
        "get_model_comparison": _tool_get_model_comparison,
        "get_shap_drivers": _tool_get_shap_drivers,
        "get_anomalies": _tool_get_anomalies,
        "get_forecast_metrics": _tool_get_forecast_metrics,
        "search_context": _tool_search_context,
        "query_sales_summary": _tool_query_sales_summary,
        "get_store_directory": _tool_get_store_directory,
        "get_slice_shap_importance": _tool_get_slice_shap_importance,
        "simulate_what_if": _tool_simulate_what_if,
        "scan_top_anomalies": _tool_scan_top_anomalies,
    }
    return {name: _resolves_family(fn) if "family" in inspect.signature(fn).parameters else fn
            for name, fn in tools.items()}


def get_genai_declarations():
    try:
        from google import genai as _google_genai
    except ImportError:
        return []

    return [
        _google_genai.types.Tool(
            function_declarations=[
                _google_genai.types.FunctionDeclaration(
                    name="get_model_comparison",
                    description=(
                        "Returns the head-to-head model comparison table (MAE, RMSE, MAPE, SMAPE) for ARIMA, "
                        "SARIMA, Meta Prophet, and LightGBM on national daily sales: rolling 16-day forecasts (headline), one day ahead, and 338 days."
                    ),
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={},
                        required=[],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="get_shap_drivers",
                    description=(
                        "Returns the actual sales value and top SHAP feature contributions driving "
                        "the LightGBM prediction for an exact store, product family, and date."
                    ),
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "store": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Store number (1-54)"),
                            "family": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Product family name or integer code (0-32)"),
                            "date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Date in YYYY-MM-DD format"),
                        },
                        required=["store", "family", "date"],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="get_anomalies",
                    description="Lists flagged statistical sales anomalies for a specific store and product family.",
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "store": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Store number (1-54)"),
                            "family": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Product family name or code"),
                        },
                        required=["store", "family"],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="get_forecast_metrics",
                    description="Computes LightGBM prediction accuracy (MAE, RMSE, average daily sales) for a store and family slice.",
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "store": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Store number (1-54)"),
                            "family": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Product family name or code"),
                        },
                        required=["store", "family"],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="search_context",
                    description=(
                        "Searches a knowledge base of domain context about this dataset (April 2016 Ecuador earthquake, "
                        "oil crash, holiday quirks, quincena paydays, bottom-up aggregation mathematics, model architecture)."
                    ),
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "query": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Search query or keyword"),
                        },
                        required=["query"],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="query_sales_summary",
                    description=(
                        "Aggregates and ranks sales by family, store, city, day_of_week, or date trajectory with optional "
                        "filters (store, family, city, state, date window, only_holidays, only_weekends). Returns top items and charts."
                    ),
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "store": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Optional store number (1-54)"),
                            "family": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional product family name or code"),
                            "city": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional Ecuadorian city name, e.g. 'Quito', 'Guayaquil'"),
                            "state": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional state name, e.g. 'Pichincha', 'Guayas'"),
                            "start_date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional YYYY-MM-DD start date"),
                            "end_date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional YYYY-MM-DD end date"),
                            "group_by": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Dimension to group and rank: 'family', 'store_nbr', 'city', 'day_of_week', or 'date'"),
                            "top_n": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Number of top items to return (default 5)"),
                            "only_holidays": _google_genai.types.Schema(type=_google_genai.types.Type.BOOLEAN, description="Filter only to official holiday dates"),
                            "only_weekends": _google_genai.types.Schema(type=_google_genai.types.Type.BOOLEAN, description="Filter only to Saturdays and Sundays"),
                        },
                        required=["group_by"],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="get_store_directory",
                    description="Look up store locations, cities, states, store types (A-E), and clusters across the 54 stores in Ecuador.",
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "city": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="City name, e.g. 'Quito', 'Guayaquil', 'Cuenca'"),
                            "state": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="State province name"),
                            "store_type": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Store type (A, B, C, D, E)"),
                            "cluster": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Cluster number (1-17)"),
                            "store_nbr": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Store number (1-54)"),
                        },
                        required=[],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="get_slice_shap_importance",
                    description=(
                        "Computes aggregate SHAP feature importance and directional bias across a category, city, or date window "
                        "using a representative sample, rather than requiring a single date."
                    ),
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "store": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Optional store number"),
                            "family": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional product family name or code"),
                            "city": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional city name"),
                            "start_date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional start date"),
                            "end_date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional end date"),
                            "sample_size": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Number of sample rows to explain (default 200)"),
                        },
                        required=[],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="simulate_what_if",
                    description=(
                        "Runs a counterfactual 'what-if' simulation using the trained LightGBM model. "
                        "Evaluates how predicted sales change if promotions, oil prices, or holidays change."
                    ),
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "store": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Store number (1-54)"),
                            "family": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Product family name or code"),
                            "date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Date in YYYY-MM-DD (defaults to latest available)"),
                            "onpromotion": _google_genai.types.Schema(type=_google_genai.types.Type.NUMBER, description="Override the number of items on promotion on the forecast day itself"),
                            "promo_lag_1": _google_genai.types.Schema(type=_google_genai.types.Type.NUMBER, description="Override previous day's promo items count"),
                            "promo_rolling_mean_7": _google_genai.types.Schema(type=_google_genai.types.Type.NUMBER, description="Override 7-day rolling promo intensity"),
                            "dcoilwtico": _google_genai.types.Schema(type=_google_genai.types.Type.NUMBER, description="Override WTI crude oil price in $/barrel"),
                            "is_holiday": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="1 if holiday, 0 if regular business day"),
                        },
                        required=["store", "family"],
                    ),
                ),
                _google_genai.types.FunctionDeclaration(
                    name="scan_top_anomalies",
                    description=(
                        "Scans the network or a specific city/category for flagged sales anomalies, most unusual first (lowest anomaly_score). "
                        "These are unusual days for one store and product, not the days with the highest sales."
                    ),
                    parameters=_google_genai.types.Schema(
                        type=_google_genai.types.Type.OBJECT,
                        properties={
                            "city": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional city filter"),
                            "family": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional product family name or code"),
                            "start_date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional start date"),
                            "end_date": _google_genai.types.Schema(type=_google_genai.types.Type.STRING, description="Optional end date"),
                            "top_n": _google_genai.types.Schema(type=_google_genai.types.Type.INTEGER, description="Number of most unusual days to return (default 5)"),
                        },
                        required=[],
                    ),
                ),
            ]
        )
    ]
