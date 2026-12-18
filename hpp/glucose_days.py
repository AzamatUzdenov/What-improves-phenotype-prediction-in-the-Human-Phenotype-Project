"""Construct disjoint input and target days for glucose time in range."""

import hashlib

import pandas as pd

from hpp.glycemic import BASE, DATE, PERSON, assignment, demographics, read, to_day

FIELDS = ["cgm_daily_mean", "cgm_daily_sd", "cgm_daily_in_range_70_180"]
TIR = FIELDS[2]
NAMESPACE = "phenobench-later-tir-20261201-v1"


def new_assignment(person):
    digest = hashlib.sha256(f"{NAMESPACE}:{person}".encode()).digest()
    percentile = int.from_bytes(digest[:8], "big") / 2**64
    if percentile < 0.65:
        return "train"
    return "validation" if percentile < 0.80 else "test"


def prepare(target_days, include_reserved=False):
    window_days = 6 + target_days
    keys = [PERSON, "connection_id"]
    demo = demographics()
    if not include_reserved:
        demo = demo.loc[demo[PERSON].map(assignment).ne("test")]
    day = read("daily", ["connection_id", DATE] + FIELDS)
    day[DATE] = to_day(day[DATE])
    day[FIELDS] = day[FIELDS].apply(pd.to_numeric, errors="coerce")
    day = day.loc[day[FIELDS[0]].between(40, 500)
                  & day[FIELDS[1]].between(0, 200)
                  & day[TIR].between(0, 100)]
    day = day.dropna(subset=keys + [DATE] + FIELDS).drop_duplicates()
    day = day.loc[~day.duplicated(keys + [DATE], keep=False)].sort_values(keys + [DATE])
    # Connection times can start in the middle of a calendar day. Remove
    # its first and last observed day before finding a consecutive window.
    by_connection = day.groupby(keys)[DATE]
    day = day.loc[day[DATE].gt(by_connection.transform("min"))
                  & day[DATE].lt(by_connection.transform("max"))].copy()
    day["run"] = day.groupby(keys)[DATE].diff().dt.days.ne(1).groupby(
        [day[key] for key in keys]
    ).cumsum()
    keys.append("run")
    groups = day.groupby(keys)
    day["index"] = groups.cumcount() + 1
    day = day.loc[groups[DATE].transform("size").ge(window_days) & day["index"].le(window_days)]
    windows = day.groupby(keys)[DATE].min().rename("starts").reset_index()
    windows = windows.merge(demo[[PERSON, "anchor"]], on=PERSON, validate="many_to_one")
    windows = windows.loc[(windows["starts"] - windows["anchor"]).abs().dt.days.le(45)]
    windows = windows.sort_values([PERSON, "starts", "connection_id"]).drop_duplicates(PERSON)
    coverage = {
        "people_with_baseline_demographics_excluding_prior_test": len(demo),
        "complete_window_people": len(windows),
    }
    if windows.empty:
        return pd.DataFrame(columns=[PERSON]), coverage, {}, {}
    day = day.merge(windows[keys], on=keys, validate="many_to_one")
    early = day.loc[day["index"].le(6)]
    later = day.loc[day["index"].gt(6)]
    target = later.groupby(PERSON)[TIR].mean().rename("target")
    seq = early.pivot(index=PERSON, columns="index", values=FIELDS)
    seq.columns = [f"{name}_{int(i)}" for name, i in seq.columns]
    table = demo.merge(seq, on=PERSON, validate="one_to_one")
    table = table.merge(target, on=PERSON, validate="one_to_one")
    table["last_two_tir"] = table[[f"{TIR}_5", f"{TIR}_6"]].mean(axis=1)
    arms = {"demographics": BASE, "personal_previous_tir": BASE + ["last_two_tir"]}
    for nr_days, day_ids in [(2, (5, 6)), (6, range(1, 7))]:
        by_day, pooled = [], []
        for field in FIELDS:
            day_inputs = [f"{field}_{index}" for index in day_ids]
            aggregate = f"{field}_pooled_{nr_days}"
            table[aggregate] = table[day_inputs].mean(axis=1)
            by_day.extend(day_inputs)
            pooled.append(aggregate)
        arms[f"pooled_{nr_days}_days"] = BASE + pooled
        arms[f"daily_{nr_days}_days"] = BASE + by_day
    contrasts = {
        "prior_tir_added": {"personal_previous_tir": 1, "demographics": -1},
        "more_days_pooled": {"pooled_6_days": 1, "pooled_2_days": -1},
        "more_days_daily": {"daily_6_days": 1, "daily_2_days": -1},
        "duration_by_representation": {"daily_6_days": 1, "daily_2_days": -1,
                                       "pooled_6_days": -1, "pooled_2_days": 1},
        "six_days_over_prior_tir": {"pooled_6_days": 1, "personal_previous_tir": -1},
    }
    return table, coverage, arms, contrasts
