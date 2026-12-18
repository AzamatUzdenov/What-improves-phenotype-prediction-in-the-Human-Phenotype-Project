"""Validate input panels, assign people to splits and match eligible rows."""

import hashlib

import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")
SIZES = ("full", "half")
LEARNERS = ("linear", "boosting")
AVAILABILITY = "__optional_available"
REQUIRED_TEXT = (
    "task_id", "variant_id", "kind", "target_definition", "source_release",
    "source_route", "prediction_horizon", "relation_to_original",
)
OPTIONAL_TEXT = ("prior_exposure", "reference_track", "source_snapshot", "feature_time_policy")
DEFAULT_METRICS = {
    "regression": "r2", "binary": "roc_auc", "multiclass": "balanced_accuracy",
}
RELATIONS = ("original_definition", "variant")
HALF_STABILITY_TARGETS = {
    ("absolute_neutrophil_count", "same_visit_v1"),
    ("hba1c", "hmo_retrospective_six_day_cgm"),
    ("tsh", "hmo_v1_recovery_nearest_30d"),
}


class InputError(ValueError):
    """A configuration or source violation that can be reported safely."""


def columns(value, name, required=False):
    if not isinstance(value, list) or any(not isinstance(field, str) or not field for field in value):
        raise InputError(f"{name} must be a list of named columns.")
    if (required and not value) or len(value) != len(set(value)):
        raise InputError(f"{name} has no requested columns or has repeated columns.")
    return value


def normalize_spec(spec):
    if not isinstance(spec, dict) or any(
        not isinstance(spec.get(key), str) or not spec[key].strip() for key in REQUIRED_TEXT
    ):
        raise InputError("Required task, variant and provenance fields are absent or invalid.")
    kind = spec["kind"]
    if kind not in DEFAULT_METRICS or spec["relation_to_original"] not in RELATIONS:
        raise InputError("Unsupported task kind or relation to the PhenoBench task definition.")
    if any(field in spec and (not isinstance(spec[field], str) or not spec[field].strip())
           for field in OPTIONAL_TEXT):
        raise InputError("Optional provenance fields must be nonempty text.")
    metric = spec.get("metric", DEFAULT_METRICS[kind])
    if metric != DEFAULT_METRICS[kind] and not (kind == "binary" and metric == "balanced_accuracy"):
        raise InputError("Unsupported metric for the supplied endpoint type.")
    base = columns(spec.get("baseline_features"), "baseline_features", required=True)
    added = columns(spec.get("added_features", []), "added_features")
    cats = columns(spec.get("categorical_features", []), "categorical_features")

    history = spec.get("history")
    prior, timestamp_fields, carry = [], [], None
    if history is not None:
        if not isinstance(history, dict):
            raise InputError("History must supply both measurement times and prior features.")
        prior = columns(history.get("features"), "history.features", required=True)
        times = [history.get("time_column"), history.get("target_time_column")]
        reserved_names = {"participant_id", "target", "split"}
        if (any(not isinstance(value, str) or not value or value in reserved_names for value in times)
                or times[0] == times[1]):
            raise InputError("History requires distinct prior and target timestamp columns.")
        timestamp_fields = times
        carry = history.get("carry_column")
        if carry is not None and (carry not in prior or carry in cats or kind == "multiclass"):
            raise InputError("The optional carry column must be a numeric prior on a scalar target scale.")

    all_features = base + added + prior
    reserved = {"participant_id", "target", "split", AVAILABILITY, *timestamp_fields}
    if len(all_features) != len(set(all_features)) or reserved.intersection(all_features):
        raise InputError("Feature blocks must be disjoint and exclude IDs, target, split and timestamps.")
    if not set(cats).issubset(all_features):
        raise InputError("Categorical columns must appear in a feature block.")

    panels = {"baseline": base}
    if added:
        panels["measurement"] = base + added
    if prior:
        panels["history"] = base + prior
    if added and prior:
        panels["both"] = base + added + prior
    return kind, metric, panels, cats, timestamp_fields, carry


def split_assignment(participant, namespace):
    digest = hashlib.sha256(f"{namespace}:{participant}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    if bucket < 0.70:
        return "train"
    return "validation" if bucket < 0.85 else "test"


def prepare(frame, spec, panels, cats, timestamp_fields, carry, *, optional_panel=None):
    features = list(dict.fromkeys(field for panel in panels.values() for field in panel))
    selected = ["participant_id", "target"] + features + timestamp_fields
    if not frame.columns.is_unique or not set(selected).issubset(frame.columns):
        raise InputError("Lab table is missing declared columns or has repeated column names.")
    if "split" in frame:
        selected.append("split")
        scope = "supplied_participant_split"
    else:
        scope = "deterministic_common_hash_split"
    table = frame[selected].reset_index(drop=True).copy()
    person = table["participant_id"].astype("string").str.strip()
    if person.isna().any() or person.eq("").any() or person.duplicated().any():
        raise InputError("The table must contain one nonempty canonical identifier per participant.")
    table["participant_id"] = person
    namespace = spec.get("split_namespace")
    if not isinstance(namespace, str) or not namespace.strip():
        raise InputError("Provide the split namespace or documented split identifier.")
    if scope == "deterministic_common_hash_split":
        if spec.get("allow_hash_split") is not True:
            raise InputError("Without a supplied split, explicitly opt into the named common hash split.")
        table["split"] = person.map(lambda participant: split_assignment(participant, namespace))
    elif not table["split"].isin(SPLITS).all():
        raise InputError("Split labels must be train, validation or test.")

    labeled = table["target"].notna()
    parsed = pd.to_numeric(table["target"], errors="coerce")
    if not np.isfinite(parsed[labeled].to_numpy(dtype=float, na_value=np.nan)).all():
        raise InputError("Labeled targets must be finite numeric values.")
    table = table.loc[labeled].copy()
    table["target"] = parsed.loc[labeled].astype(float)
    if spec["kind"] == "binary" and not table["target"].isin([0.0, 1.0]).all():
        raise InputError("Binary labels must use numeric 0 and 1.")
    if spec["kind"] == "multiclass" and not table["target"].mod(1).eq(0).all():
        raise InputError("Multiclass labels must use integer codes.")

    numeric = [field for field in features if field not in cats]
    for field in numeric:
        table[field] = pd.to_numeric(table[field], errors="coerce")
    panel_eligible = {}
    for panel, fields in panels.items():
        valid = table[fields].notna().all(axis=1)
        numeric_panel = [field for field in fields if field in numeric]
        if numeric_panel:
            valid &= np.isfinite(table[numeric_panel].to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
        panel_eligible[panel] = valid

    ordered = pd.Series(True, index=table.index)
    if timestamp_fields:
        if any(pd.api.types.is_numeric_dtype(table[field]) for field in timestamp_fields):
            raise InputError("Convert numeric timestamps to datetime with an explicit source time unit.")
        prior, target = (
            pd.to_datetime(table[field], format="mixed", utc=True, errors="coerce")
            for field in timestamp_fields
        )
        ordered = prior.notna() & target.notna() & prior.lt(target)
        panel_eligible["history"] &= ordered
        if "both" in panel_eligible:
            panel_eligible["both"] &= ordered
        if carry is not None and spec["kind"] == "binary":
            if not table.loc[panel_eligible["history"], carry].isin([0, 1]).all():
                raise InputError("Binary carry-forward must be the same 0/1 endpoint at the prior time.")

    if optional_panel:
        observed = panel_eligible[optional_panel]
        optional_fields = [field for field in panels[optional_panel] if field not in panels["baseline"]]
        table[optional_fields] = table[optional_fields].astype(float).where(observed, np.nan, axis=0)
        table[AVAILABILITY] = observed.astype(int)
        common = panel_eligible["baseline"]
        if timestamp_fields:
            common = common & target.notna()
    else:
        common = pd.Series(True, index=table.index)
        for eligible in panel_eligible.values():
            common &= eligible
    counts, cohorts = {}, {}
    for group in SPLITS:
        role = table["split"].eq(group)
        counts[group] = {
            "labelled": int(role.sum()),
            "by_panel_before_matching": {name: int((role & valid).sum()) for name, valid in panel_eligible.items()},
            "common": int((role & common).sum()),
        }
        if timestamp_fields:
            counts[group]["valid_history_order"] = int((role & ordered).sum())
        if optional_panel:
            present = int((role & common & observed).sum())
            counts[group]["optional_present"] = present
            counts[group]["optional_unavailable"] = counts[group]["common"] - present
        cohort = table.loc[role & common].sort_values("participant_id").reset_index(drop=True)
        for field in cats:
            cohort[field] = cohort[field].astype(str)
        if spec["kind"] != "regression":
            cohort["target"] = cohort["target"].astype(int)
            counts[group]["common_class_counts"] = {
                str(label): int(count) for label, count in cohort["target"].value_counts(sort=False).items()
            }
        cohorts[group] = cohort
    return counts, cohorts, scope, namespace


def half_sample(train, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "regression":
        sample = rng.choice(len(train), size=len(train) // 2, replace=False)
    else:
        sample = np.concatenate([
            rng.choice(rows, size=len(rows) // 2, replace=False)
            for rows in train.groupby("target", sort=True).indices.values()
        ])
    return train.iloc[np.sort(sample)]


def eligibility_problem(cohorts, half, kind, min_counts, min_class_count):
    if len(half) < min_counts["half"]:
        return "insufficient_half_training"
    if any(len(cohorts[part]) < min_counts[part] for part in ("validation", "test")):
        return "insufficient_validation_or_test"
    if kind == "regression":
        if any(part["target"].nunique() < 2 for part in (half, cohorts["validation"], cohorts["test"])):
            return "constant_regression_label"
    else:
        labels = set(cohorts["train"]["target"])
        if len(labels) < 2:
            return "one_training_class"
        for part in (half, cohorts["validation"], cohorts["test"]):
            counts = part["target"].value_counts()
            if set(counts.index) != labels:
                return "class_absent_in_half_train_validation_or_test"
            if counts.min() < min_class_count:
                return "insufficient_class_support"
    return None
