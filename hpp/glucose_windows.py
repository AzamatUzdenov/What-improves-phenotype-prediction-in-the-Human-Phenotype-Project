"""Conditional value of four older CGM days with recent input held fixed. Lab-only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hpp.glucose_days import FIELDS, TIR, new_assignment, prepare
from hpp.glycemic import (
    ALPHAS,
    DATE,
    PERSON,
    assignment,
    demographics,
    read,
    score,
    to_day,
)


def prespecified_inputs(table):
    recent = [f"{column}_{day}" for column in FIELDS for day in (5, 6)]
    older = [f"{column}_{day}" for column in FIELDS for day in range(1, 5)]
    recent_pools, older_pools, merged_pools = [], [], []
    for column in FIELDS:
        recent_field = f"{column}_pooled_recent"
        older_field = f"{column}_pooled_older"
        merged_field = f"{column}_pooled_all_six"
        table[recent_field] = table[[f"{column}_{day}" for day in (5, 6)]].mean(axis=1)
        table[older_field] = table[[f"{column}_{day}" for day in range(1, 5)]].mean(axis=1)
        table[merged_field] = table[[f"{column}_{day}" for day in range(1, 7)]].mean(axis=1)
        recent_pools.append(recent_field)
        older_pools.append(older_field)
        merged_pools.append(merged_field)
    inputs = {
        "recent_summary": recent_pools,
        "both_separate_summaries": recent_pools + older_pools,
        "both_merged_summary": merged_pools,
        "recent_daily": recent,
        "both_daily": recent + older,
    }
    contrasts = {
        "older_added_to_summary": {"both_separate_summaries": 1, "recent_summary": -1},
        "older_added_to_daily": {"both_daily": 1, "recent_daily": -1},
        "older_by_representation": {
            "both_daily": 1, "recent_daily": -1,
            "both_separate_summaries": -1, "recent_summary": 1,
        },
        "merged_by_representation": {
            "both_daily": 1, "recent_daily": -1,
            "both_merged_summary": -1, "recent_summary": 1,
        },
        "separate_over_merged_summary": {"both_separate_summaries": 1, "both_merged_summary": -1},
    }
    return inputs, contrasts


def split_known_participants(person):
    return "test" if assignment(person) == "test" else new_assignment(person)


def prepare_label_window():
    keys = [PERSON, "connection_id"]
    demo = demographics()
    day = read("daily", ["connection_id", DATE, *FIELDS])
    day[DATE] = to_day(day[DATE])
    day[FIELDS] = day[FIELDS].apply(pd.to_numeric, errors="coerce")
    valid = day[FIELDS[0]].between(40, 500) & day[FIELDS[1]].between(0, 200) & day[TIR].between(0, 100)
    day = day.loc[valid].dropna(subset=keys + [DATE] + FIELDS).drop_duplicates()
    day = day.loc[~day.duplicated(keys + [DATE], keep=False)].sort_values(keys + [DATE])
    by_connection = day.groupby(keys)[DATE]
    day = day.loc[day[DATE].gt(by_connection.transform("min"))
                  & day[DATE].lt(by_connection.transform("max"))].copy()
    discontinuity = day.groupby(keys)[DATE].diff().dt.days.ne(1)
    day["run"] = discontinuity.groupby([day[key] for key in keys]).cumsum()
    keys.append("run")
    groups = day.groupby(keys)
    day["index"] = groups.cumcount() + 1
    day = day.loc[groups[DATE].transform("size").ge(10) & day["index"].le(10)]
    windows = day.groupby(keys)[DATE].min().rename("starts").reset_index()
    windows = windows.merge(demo[[PERSON, "anchor"]], on=PERSON, validate="many_to_one")
    windows = windows.loc[(windows["starts"] - windows["anchor"]).abs().dt.days.le(45)]
    windows = windows.sort_values([PERSON, "starts", "connection_id"]).drop_duplicates(PERSON)
    counts = {"complete_ten_day_people": len(windows)}
    day = day.merge(windows[keys], on=keys, validate="many_to_one")
    early = day.loc[day["index"].le(6)].pivot(index=PERSON, columns="index", values=FIELDS)
    early.columns = [f"{field}_{int(i)}" for field, i in early.columns]
    later = day.loc[day["index"].gt(6)]
    labels = later.groupby(PERSON)[TIR].mean().rename("target").to_frame()
    labels["target_day7"] = later.loc[later["index"].eq(7)].set_index(PERSON)[TIR]
    return early.join(labels, validate="one_to_one").reset_index(), counts


def label_conditions(arms):
    features = {
        "averaged_target": "target",
        "one_day_target": "target_day7",
    }
    windows = {"daily": arms["both_daily"], "separate_pools": arms["both_separate_summaries"]}
    inputs = {f"{window}/{label}": fields for window, fields in windows.items() for label in features}
    labels = {f"{window}/{label}": field for window in windows for label, field in features.items()}
    contrasts = {
        "average_label_over_day7_with_daily": {"daily/averaged_target": 1, "daily/one_day_target": -1},
        "average_label_over_day7_with_pools": {
            "separate_pools/averaged_target": 1, "separate_pools/one_day_target": -1,
        },
        "label_quality_by_representation": {
            "daily/averaged_target": 1, "daily/one_day_target": -1,
            "separate_pools/averaged_target": -1, "separate_pools/one_day_target": 1,
        },
    }
    return inputs, contrasts, labels


def evaluate(table, counts, arms, contrasts, preflight, labels=None):
    split = table[PERSON].map(split_known_participants)
    train, validation, test = (table.loc[split.eq(role)] for role in ("train", "validation", "test"))
    result = {"counts": counts, "split_counts": {role: int(n) for role, n in split.value_counts().items()}}
    if min(len(train), len(validation), len(test)) < 80 or test["target"].nunique() < 2:
        return dict(result, status="insufficient_common_people_or_variation")
    if preflight:
        return dict(result, status="eligible")
    settings, test_predictions = {}, {}
    for name, features in arms.items():
        candidates = []
        training_label = labels[name] if labels is not None else "target"
        for alpha in ALPHAS:
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(train[features], train[training_label])
            residual = model.predict(validation[features]) - validation["target"].to_numpy()
            candidates.append((np.square(residual).mean(), alpha, model))
        _, settings[name], model = min(candidates, key=lambda row: row[0])
        test_predictions[name] = model.predict(test[features])
    scores, paired = score(test["target"].to_numpy(), test_predictions, contrasts, 20261202)
    return dict(result, status="scored", scores=scores, paired=paired, ridge_alpha=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--label-quality", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists.")
    if args.label_quality:
        table, counts = prepare_label_window()
    else:
        table, counts, _, _ = prepare(4, include_reserved=True)
    if table.empty:
        result = {"status": "window_unavailable", "counts": counts}
    else:
        keep = table[PERSON].map(assignment).eq("test") | table[PERSON].map(new_assignment).ne("test")
        table = table.loc[keep].copy()
        arms, contrasts = prespecified_inputs(table)
        labels = None
        if args.label_quality:
            arms, contrasts, labels = label_conditions(arms)
        result = evaluate(table, counts, arms, contrasts, args.preflight, labels)
    result["task_id"] = "cgm_time_in_range_70_180"
    result["variant_id"] = "days_7_to_10_merged_vs_separate_recency_control"
    result["target_definition"] = "Same-session TIR 70–180 mg/dL on inner days 7–10"
    result["recent_input_control"] = "The separate-summary and daily arms retain exact day-5–6 inputs. The merged-summary control averages all six days."
    result["predictor_scope"] = "Only CGM days before the fixed prediction time; visit data used for cohort eligibility."
    result["test_exposure"] = "Previously used for duration-by-representation test. Diagnostic only."
    if args.label_quality:
        result["variant_id"] = "train_day7_vs_four_day_tir_labels_by_representation"
        result["training_labels"] = "Use either day 7 or days 7–10 mean on the same ten-day eligible train people."
        result["validation_and_test_labels"] = "Four-day mean for all arms on the same people."
        result.pop("recent_input_control")
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
