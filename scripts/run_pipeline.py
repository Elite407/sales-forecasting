"""Run every notebook and script in order, from the raw CSV files to the final tables.

    python scripts/run_pipeline.py [folder]

After each step the results are copied to `folder` (if given) and the step is remembered there, so a run that was
cut off continues where it stopped. Executed notebooks, with their charts, are saved in `folder/executed`.
Needs data/train.csv and about 12 GB of memory; it is meant for Google Colab (notebooks/colab_regenerate.ipynb).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    "01_data_cleaning.ipynb", "02_exploratory_data_analysis.ipynb",
    "check_data_rules.py",            # chooses on training days how early promotions are read
    "03_feature_engineering.ipynb",
    "national_models.py",             # chooses the ARIMA, SARIMA and Prophet settings on training days
    "04_arima_forecasting.ipynb", "05_sarima_forecasting.ipynb", "06_prophet_forecasting.ipynb",
    "07_lightgbm_forecasting.ipynb",
    "rebuild_benchmark.py", "store_level_benchmark.py", "family_choice.py", "store_level_forecasts.py",
    "08_model_comparison_and_evaluation.ipynb",
]
RESULTS = ["models", "reports", "data/processed"]
REBUILT = ["data/clean_merged.csv", "data/feature_store.csv"]  # large, but a resumed run needs them


def copy_new(src: Path, dst: Path) -> None:
    if src.exists() and (not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime + 1):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def sync(a: Path, b: Path) -> None:
    for rel in RESULTS:
        for f in (a / rel).glob("*"):
            if f.is_file():
                copy_new(f, b / rel / f.name)
    for rel in REBUILT:
        copy_new(a / rel, b / rel)


def main(save: Path | None) -> None:
    executed = (save or ROOT / "_run") / "executed"
    executed.mkdir(parents=True, exist_ok=True)
    log = executed.parent / "log.txt"
    done = [line.split(" done ")[0] for line in log.read_text().splitlines() if " done " in line] if log.exists() else []
    if done and save:
        print("Continuing after:", ", ".join(done), flush=True)
        sync(save, ROOT)
    env = {**os.environ, "SF_BASE_DIR": str(ROOT), "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    for step in STEPS:
        if step in done:
            continue
        t0 = time.time()
        print(f"\n===== {step} =====", flush=True)
        if step.endswith(".ipynb"):
            command = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", str(ROOT / "notebooks" / step),
                       "--output-dir", str(executed), "--output", step, "--ExecutePreprocessor.timeout=7200"]
        else:
            command = [sys.executable, str(ROOT / "scripts" / step)]
        r = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        (executed / f"{step}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
        print(r.stdout[-3000:], flush=True)
        if r.returncode:
            raise SystemExit(f"{step} FAILED\n{r.stderr[-4000:]}")
        if save:
            sync(ROOT, save)
        with open(log, "a") as fh:
            fh.write(f"{step} done in {time.time() - t0:.0f} s\n")
        print(f"{step} done in {time.time() - t0:.0f} s", flush=True)
    print("\nPIPELINE COMPLETE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
