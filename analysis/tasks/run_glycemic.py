"""Prepare glycemic measurements and score paired predictions."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from prepare_independent_hemoglobin import assignment as assignment

BASE = ["age", "sex", "bmi"]
PHENO = Path(os.environ["HPP_ROOT"])
VISIT1 = "00_00_visit"
PERSON = "participant_id"
DATE = "collection_date"
STAGE = "research_stage"
HBA1C = "bt__hba1c_float_value"
GLUCOSE = "bt__glucose_float_value"
DXA = ["body_comp_total_fat_mass", "body_comp_total_tissue_percent_fat", "total_scan_vat_mass"]
SOURCE = {
    "events": "population/10k/events.parquet",
    "bmi": "anthropometrics/10k/anthropometrics.parquet",
    "labs": "v1.2/blood_tests/blood_tests.parquet",
    "iglu": "cgm/10k/iglu.parquet",
    "sessions": "cgm/10k/main_cgm.parquet",
    "daily": "cgm/10k/iglu_daily.parquet",
    "dxa": "body_composition/10k/body_composition.parquet",
}
ALPHAS = [0.1, 1, 10, 100, 1000]


def read(name, columns, *, stage=VISIT1):
    stage_fields = [STAGE] if stage is not None else []
    frame = pq.read_table(
        PHENO / SOURCE[name], columns=[PERSON] + stage_fields + columns,
    ).to_pandas(ignore_metadata=True)
    ids = frame[PERSON].astype("string").str.strip()
    valid = ids.str.fullmatch(r"[0-9]+", na=False)
    frame = frame.loc[valid].copy()
    frame[PERSON] = ids.loc[valid].str.lstrip("0")
    frame = frame.loc[frame[PERSON].ne("")]
    return frame.loc[frame[STAGE].eq(stage)].copy() if stage is not None else frame


def to_day(values):
    return pd.to_datetime(values, utc=True, format="mixed", errors="coerce").dt.floor("D")


def nearest(frame, reference, features, days):
    """Use one record per participant, dropping nearest dates with ambiguous values."""
    rows = frame[[PERSON, DATE] + features].dropna().drop_duplicates()
    rows = rows.merge(reference[[PERSON, "anchor"]], on=PERSON, validate="many_to_one")
    rows["gap"] = (rows[DATE] - rows["anchor"]).abs().dt.days
    rows = rows.loc[rows["gap"].le(days)].copy()
    rows = rows.loc[rows["gap"].eq(rows.groupby(PERSON)["gap"].transform("min"))]
    rows = rows[[PERSON] + features].drop_duplicates()
    return rows.loc[~rows.duplicated(PERSON, keep=False)]


def demographics():
    event = read("events", ["research_stage_date", "age_at_research_stage", "sex"])
    event = event.rename(columns={"age_at_research_stage": "age"})
    event["anchor"] = to_day(event["research_stage_date"])
    event["age"] = pd.to_numeric(event["age"], errors="coerce")
    event["sex"] = event["sex"].astype("string").str.strip().replace("", pd.NA)
    event = event.loc[event["age"].between(18, 100), [PERSON, "anchor", "age", "sex"]].dropna()
    event = event.drop_duplicates()
    event = event.loc[~event.duplicated(PERSON, keep=False)]
    bmi = read("bmi", [DATE, "bmi"])
    bmi[DATE] = to_day(bmi[DATE])
    bmi["bmi"] = pd.to_numeric(bmi["bmi"], errors="coerce")
    bmi = bmi.loc[bmi["bmi"].between(12, 70)]
    return event.merge(nearest(bmi, event, ["bmi"], 30), on=PERSON, validate="one_to_one")


def lab_target(demo, field, low, high):
    labs = read("labs", [DATE, field], stage=None)
    labs[DATE] = to_day(labs[DATE])
    labs[field] = pd.to_numeric(labs[field], errors="coerce")
    labs = labs.loc[labs[field].between(low, high)]
    return nearest(labs, demo, [field], 30)


def cgm_target():
    keys = [PERSON, "connection_id"]
    cgm = read("iglu", ["connection_id", "cgm_mean"])
    cgm["cgm_mean"] = pd.to_numeric(cgm["cgm_mean"], errors="coerce")
    cgm = cgm.loc[cgm["cgm_mean"].between(40, 500), keys + ["cgm_mean"]].dropna().drop_duplicates()
    cgm = cgm.loc[~cgm.duplicated(keys, keep=False)]
    sessions = read("sessions", ["connection_id", "cgm_first_date", "cgm_last_date"])
    for field in ("cgm_first_date", "cgm_last_date"):
        sessions[field] = to_day(sessions[field])
    sessions = sessions.loc[sessions["cgm_first_date"].lt(sessions["cgm_last_date"])]
    cgm = cgm.merge(sessions[keys].drop_duplicates(), on=keys, validate="one_to_one")
    return cgm.groupby(PERSON)["cgm_mean"].mean().rename("target").reset_index()


def create_mean_cohort(demo, require_complete=True):
    target = cgm_target()
    labs = lab_target(demo, GLUCOSE, 40, 400)
    dxa = read("dxa", [DATE] + DXA)
    dxa[DATE] = to_day(dxa[DATE])
    dxa[DXA] = dxa[DXA].apply(pd.to_numeric, errors="coerce")
    dxa = dxa.loc[np.isfinite(dxa[DXA]).all(axis=1) & dxa[DXA].gt(0).all(axis=1)]
    dxa = nearest(dxa, demo, DXA, 30)
    table = demo.merge(target, on=PERSON, validate="one_to_one")
    table = table.merge(labs, on=PERSON, how="left", validate="one_to_one")
    table = table.merge(dxa, on=PERSON, how="left", validate="one_to_one")
    counts = {
        "target_demo": len(table),
        "target_demo_labs": int(table[GLUCOSE].notna().sum()),
        "target_demo_dxa": int(table[DXA].notna().all(axis=1).sum()),
    }
    arms = {
        "demographics": BASE,
        "blood_glucose": BASE + [GLUCOSE],
        "dxa": BASE + DXA,
        "both": BASE + [GLUCOSE] + DXA,
    }
    contrasts = {
        "blood_glucose_added": {"blood_glucose": 1, "demographics": -1},
        "dxa_without_blood_glucose": {"dxa": 1, "demographics": -1},
        "dxa_with_blood_glucose": {"both": 1, "blood_glucose": -1},
        "interaction": {"both": 1, "dxa": -1, "blood_glucose": -1, "demographics": 1},
    }
    if require_complete:
        table = table.dropna(subset=arms["both"])
    return table, counts, arms, contrasts


def cgm_daily(demo, day_field):
    keys = [PERSON, "connection_id"]
    fields = ["cgm_daily_mean", "cgm_daily_sd"]
    daily = read("daily", ["connection_id", day_field] + fields).rename(columns={day_field: DATE})
    daily[DATE] = to_day(daily[DATE])
    daily[fields] = daily[fields].apply(pd.to_numeric, errors="coerce")
    daily = daily.loc[daily[fields[0]].between(40, 500) & daily[fields[1]].between(0, 200)]
    daily = daily[keys + [DATE] + fields].dropna().drop_duplicates()
    daily = daily.loc[~daily.duplicated(keys + [DATE], keep=False)].sort_values(keys + [DATE])
    # Use the first six consecutive valid UTC dates within the same V1 connection.
    daily["run"] = daily.groupby(keys)[DATE].diff().dt.days.ne(1).groupby(
        [daily[key] for key in keys]
    ).cumsum()
    keys = keys + ["run"]
    in_run = daily.groupby(keys)
    daily["day_index"] = in_run.cumcount()
    keep = daily["day_index"].lt(6) & in_run[DATE].transform("size").ge(6)
    window = daily.loc[keep]
    ordering = window.groupby(keys)[DATE].min().sort_values().reset_index()
    ordering = ordering.merge(demo[[PERSON, "anchor"]], on=PERSON, validate="many_to_one")
    ordering = ordering.loc[(ordering[DATE] - ordering["anchor"]).abs().dt.days.le(45)]
    ordering = ordering.sort_values([PERSON, DATE, "connection_id"]).drop_duplicates(PERSON)
    window = window.merge(ordering[keys], on=keys, validate="many_to_one")
    sequence = window.pivot(index=PERSON, columns="day_index", values=fields)
    sequence.columns = [f"{field}_day_{int(i) + 1}" for field, i in sequence.columns]
    return sequence.reset_index(), fields


def create_hba1c_cohort(demo, day_field):
    lab = lab_target(demo, HBA1C, 3, 15).rename(columns={HBA1C: "target"})
    sequence, daily_fields = cgm_daily(demo, day_field)
    cohort = demo.merge(lab, on=PERSON, validate="one_to_one")
    table = cohort.merge(sequence, on=PERSON, validate="one_to_one")
    arms = {"demographics": BASE}
    for n_days in (2, 6):
        ordered, pooled = [], []
        for field in daily_fields:
            day_fields = [f"{field}_day_{day}" for day in range(1, n_days + 1)]
            new_feature = f"{field}_pool_{n_days}"
            table[new_feature] = table[day_fields].mean(axis=1)
            ordered.extend(day_fields)
            pooled.append(new_feature)
        arms[f"pooled_{n_days}_days"] = BASE + pooled
        arms[f"daily_{n_days}_days"] = BASE + ordered
    counts = {"target_demo": len(cohort), "target_demo_six_consecutive_cgm_days": len(table)}
    contrasts = {
        "days_added_pooled": {"pooled_6_days": 1, "pooled_2_days": -1},
        "days_added_daily": {"daily_6_days": 1, "daily_2_days": -1},
        "days_by_representation": {"daily_6_days": 1, "daily_2_days": -1,
                                   "pooled_6_days": -1, "pooled_2_days": 1},
        "complete_cgm_added": {"pooled_6_days": 1, "demographics": -1},
    }
    return table, counts, arms, contrasts


def score(target, predictions, contrasts, seed):
    names = list(predictions)
    errors = np.column_stack(list(predictions.values())) - target[:, None]
    squared = errors**2
    weights = np.array([[terms.get(name, 0) for terms in contrasts.values()] for name in names])
    individual = -squared @ weights
    tss = ((target - target.mean()) ** 2).sum()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(4000):
        idx = rng.integers(len(target), size=len(target))
        values = target[idx]
        denominator = ((values - values.mean()) ** 2).sum()
        if denominator > 0:
            boot.append(individual[idx].sum(axis=0) / denominator)
    intervals = np.quantile(boot, [0.005, 0.025, 0.975, 0.995], axis=0).T
    scores = {
        name: {"r2": float(r2), "mae": float(mae)}
        for name, r2, mae in zip(names, 1 - squared.sum(axis=0) / tss, np.abs(errors).mean(axis=0))
    }
    effects = {}
    for name, point, limits in zip(contrasts, individual.sum(axis=0) / tss, intervals):
        effects[name] = {"delta_r2": float(point), "ci95": limits[1:3].tolist(), "ci99": limits[[0, 3]].tolist()}
    return scores, effects
