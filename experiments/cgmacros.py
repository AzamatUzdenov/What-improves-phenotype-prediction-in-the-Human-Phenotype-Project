"""Compare glucose history with and without meal nutrients in CGMacros."""

import argparse
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hpp.meal_glucose import paired_metrics, positive_iauc

SENSORS = ("Libre GL", "Dexcom GL")
NUTRIENTS = ("Calories", "Carbs", "Protein", "Fat")
MEAL_TYPES = {"breakfast", "lunch", "dinner"}
START = -135
END = 120
HISTORY = np.arange(-135, -29, 15) - START
TARGET = np.arange(0, END + 1, 15) - START
PENALTIES = (.01, .1, 1., 10., 100., 1000.)
TABLES_SHA256 = "ec6a743cf5c01c5c552840b54d8948c5f60f0071860fb69fb98ad78eae271ee8"
PUBLISHED_ZIP = "05c8b0e6f1a2757050aced55ce4bf6ab2ac9b30f2fd8ca193056812d9c621d4d"


# GroupKFold assignments for the verified release, in sorted participant order.
# Each inner row covers the training participants of the corresponding outer fold.
# Freezing the assignments avoids CPU-dependent tie breaking for equal group sizes.
OUTER = [4, 3, 4, 1, 0, 2, 2, 1, 3, 0, 1, 3, 0, 4, 3, 4, 3, 1, 4, 1, 2, 0, 1, 0, 4, 2, 2, 1, 2, 4, 0, 0, 3, 2, 2, 4, 3, 0, 4, 1, 3, 2, 3, 1]
INNER = [
    [3, 2, 1, 0, 1, 0, 2, 3, 0, 1, 3, 3, 2, 2, 0, 0, 3, 1, 0, 3, 1, 3, 0, 1, 3, 2, 2, 3, 1, 2, 2, 0, 1, 1, 2, 0],
    [2, 0, 1, 0, 3, 1, 3, 0, 0, 2, 3, 1, 3, 3, 3, 1, 1, 0, 3, 0, 2, 1, 2, 2, 2, 3, 3, 2, 1, 2, 0, 0, 1, 1, 2],
    [0, 2, 3, 1, 0, 0, 3, 0, 1, 2, 1, 3, 3, 0, 2, 1, 3, 1, 0, 3, 0, 3, 1, 3, 2, 1, 2, 3, 2, 0, 2, 1, 2, 2, 1],
    [3, 2, 1, 1, 3, 1, 2, 0, 0, 3, 3, 2, 2, 3, 2, 2, 2, 1, 3, 0, 1, 2, 0, 1, 3, 0, 0, 3, 3, 2, 0, 0, 1, 1, 1],
    [3, 1, 0, 3, 1, 2, 0, 0, 0, 3, 3, 2, 1, 2, 2, 2, 1, 3, 0, 2, 3, 1, 1, 0, 0, 3, 2, 2, 3, 0, 1, 2, 1, 3, 1],
]


def participant_folds(people, assignment):
    keys, membership = np.unique(people, return_inverse=True)
    if len(keys) != len(assignment):
        raise ValueError("Unexpected CGMacros participant count.")
    return PredefinedSplit(np.asarray(assignment)[membership])


def window_data(data, anchor, nutrients):
    window = data.loc[anchor + pd.Timedelta(minutes=START):anchor + pd.Timedelta(minutes=END)]
    grid = pd.date_range(anchor + pd.Timedelta(minutes=START), periods=END - START + 1, freq="min")
    if not window.index.equals(grid):
        return None
    levels = window[list(SENSORS)].to_numpy(dtype=float)
    if not np.isfinite(levels).all() or (levels < 40).any() or (levels > 400).any():
        return None
    # Linear interpolation between documented 15/5-minute sensor samples puts
    # the nominal right endpoint of the last input at or before minute -15.
    # Also demand an observed bend after minute -30 within the premeal prefix
    # on each device. This excludes a single uninterrupted bridge spanning meal time.
    prefix_tail = levels[HISTORY[-1]:-START]
    if not (np.abs(np.diff(prefix_tail, n=2, axis=0)) > .08).any(axis=0).all():
        return None
    return levels[HISTORY], nutrients, levels[TARGET]


def records(path):
    outputs, counts = [], {"logged_meals": 0, "isolated_complete_nutrition": 0, "paired_sensor_meals": 0}
    with zipfile.ZipFile(path) as archive:
        members = sorted((Path(name).name, name) for name in archive.namelist()
                         if re.fullmatch(r"CGMacros-\d{3}\.csv", Path(name).name))
        if len(members) != 45 or len({name for name, _ in members}) != 45:
            raise ValueError("Expected the 45 CGMacros time series.")
        source_hashes = {}
        for member, path_in_zip in members:
            if archive.getinfo(path_in_zip).file_size > 15_000_000:
                raise ValueError("Unexpected CGMacros table size.")
            with archive.open(path_in_zip) as stream:
                source_hashes[member] = hashlib.sha256(stream.read()).hexdigest()
            with archive.open(path_in_zip) as stream:
                names = ["Timestamp", "Meal Type", *SENSORS, *NUTRIENTS]
                data = pd.read_csv(stream, usecols=names)
            stamps = pd.to_datetime(data.pop("Timestamp"), format="mixed", errors="raise")
            data.index = pd.DatetimeIndex(stamps)
            if data.index.hasnans or data.index.has_duplicates:
                raise ValueError("Ambiguous timestamps in a source CSV.")
            data = data.sort_index()
            labels = data["Meal Type"].astype("string").str.strip().str.lower()
            any_meal = data.index[labels.notna() & labels.ne("")]
            data[list(SENSORS + NUTRIENTS)] = data[list(SENSORS + NUTRIENTS)].apply(pd.to_numeric, errors="coerce")
            for anchor in data.index[labels.isin(MEAL_TYPES)]:
                counts["logged_meals"] += 1
                left = any_meal.searchsorted(anchor + pd.Timedelta(minutes=START), side="left")
                right = any_meal.searchsorted(anchor + pd.Timedelta(minutes=END), side="right")
                if right - left != 1:
                    continue
                nutrients = data.loc[anchor, list(NUTRIENTS)].to_numpy(dtype=float)
                if not np.isfinite(nutrients).all() or (nutrients < 0).any() or nutrients[0] <= 0:
                    continue
                counts["isolated_complete_nutrition"] += 1
                row = window_data(data, anchor, nutrients)
                if row is not None:
                    outputs.append((member, *row))
                    counts["paired_sensor_meals"] += 1
    counts["paired_sensor_people"] = len({person for person, *_ in outputs})
    combined_hash = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    return outputs, counts, combined_hash


def compare(rows, draws):
    if len({person for person, *_ in rows}) < 25:
        return {"status": "insufficient_independent_people"}
    people = np.asarray([row[0] for row in rows])
    histories = np.stack([row[1] for row in rows])
    diets = np.log1p(np.stack([row[2] for row in rows]))
    targets = np.stack([row[3] for row in rows])
    folds = list(participant_folds(people, OUTER).split())
    results = {}
    for index, sensor in enumerate(SENSORS):
        cgms = histories[:, :, index]
        curves = targets[:, :, index]
        test_targets = {
            "meal_cgm_trajectory": curves,
            "meal_ppgr": np.array([positive_iauc(row) for row in curves]),
        }
        panels = {"prior_cgm": cgms, "prior_cgm_plus_meal_nutrition": np.column_stack([cgms, diets])}
        results[sensor] = {}
        for endpoint, values in test_targets.items():
            predictions, alphas = {}, {}
            for arm, inputs in panels.items():
                forecasts = np.full(values.shape, np.nan)
                alphas[arm] = []
                for index_fold, (train, test) in enumerate(folds):
                    if set(people[train]) & set(people[test]):
                        raise ValueError("Participant overlap in the outer folds.")
                    scoring = "neg_mean_squared_error" if endpoint == "meal_cgm_trajectory" else "r2"
                    fit = GridSearchCV(
                        make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": PENALTIES},
                        cv=participant_folds(people[train], INNER[index_fold]),
                        scoring=scoring, error_score="raise",
                    ).fit(inputs[train], values[train])
                    forecasts[test] = fit.predict(inputs[test])
                    alphas[arm].append(fit.best_params_["ridge__alpha"])
                if not np.isfinite(forecasts).all():
                    raise ValueError("An outer-fold prediction is missing.")
                predictions[arm] = forecasts
            results[sensor][endpoint] = {"training_selected_alphas": alphas, **paired_metrics(people, values, predictions, draws)}
    return {"status": "scored", "outer_test_people": [len(set(people[test])) for _, test in folds],
            "results": results}


def evaluate(archive, draws=4000):
    rows, counts, digest = records(archive)
    if digest != TABLES_SHA256:
        raise ValueError("The 45 tables differ from the study release.")
    return {
        "source": "https://physionet.org/content/cgmacros/1.0.0/",
        "source_archive_published_sha256": PUBLISHED_ZIP,
        "combined_tabular_member_hash": digest,
        "source_scope": "External independent participants; Ridge refit within CGMacros",
        "history_minutes": (HISTORY + START).tolist(),
        "target_minutes": (TARGET + START).tolist(),
        "meal_isolation_minutes": [START, END],
        "scope": "Paired dual-device complete windows with later bends in the premeal interpolation prefix; "
                 "recorded consumed meal at prediction; group-nested 5x4 folds.",
        "interval_scope": "99% person bootstrap conditional on fixed fitted outer-fold predictions.",
        "counts": counts,
        **compare(rows, draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID", "").isdigit():
        parser.error("Run on an authorized SGE compute node.")
    result = evaluate(args.csv_archive, args.draws)
    with args.output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
