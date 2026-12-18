"""Check and optionally score two meal-anchored glucose targets inside Weizmann."""

import argparse
import hashlib
import io
import json
import os
from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import isfinite
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(os.environ["HPP_ROOT"])
DIET = "v1.2/diet_logging/diet_logging_events.parquet"
CGM = "cgm/10k/main_cgm.parquet"
BULK = "cgm/10k/timeseries"
MINUTE = 60 * 10**9
STEP = 15 * MINUTE
SPAN = 120 * MINUTE
CLUSTER = 30 * MINUTE
KEY = ["participant_id", "research_stage"]
NUTRITION = ["calories_kcal", "carbohydrate_g", "protein_g", "lipid_g"]
SNAPSHOT_VERSION = "isolated-meals-v2-nutrition-complete"
HISTORY_SNAPSHOT = "isolated-meals-v2-8-versus-96-native-points"
HISTORY_POINTS = 96
SPLIT_NAMESPACE = "phenobench-meal-posix-discovery-v1"


def read(path, columns):
    return pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True)


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def utc_ns(series):
    if not isinstance(series.dtype, pd.DatetimeTZDtype) or series.isna().any():
        raise ValueError("Expected valid original timezone-aware timestamps.")
    return series.dt.tz_convert("UTC").astype("datetime64[ns, UTC]").astype("int64")


def isolated_meals(path):
    table = read(path, KEY + ["collection_timestamp", *NUTRITION])
    table = table.dropna(subset=KEY + ["collection_timestamp"]).copy()
    table["time"] = utc_ns(table["collection_timestamp"])
    result = {}
    for key, group in table.sort_values("time").groupby(KEY, sort=False):
        values = group["calories_kcal"].fillna(float("nan"))
        positive_rows = group.loc[values.gt(0) & values.lt(float("inf"))]
        positive = positive_rows["time"].tolist()
        nutrients = positive_rows[NUTRITION].to_numpy(dtype=float, na_value=float("nan"))
        dubious = group.loc[~(values.ge(0) & values.lt(float("inf"))), "time"].tolist()
        starts = []
        index = 0
        while index < len(positive):
            anchor = positive[index]
            cluster_end = bisect_right(positive, anchor + CLUSTER, lo=index)
            prior_clear = index == 0 or positive[index - 1] < anchor - SPAN
            next_clear = cluster_end == len(positive) or positive[cluster_end] > anchor + SPAN
            valid_energy = bisect_left(dubious, anchor - SPAN) == bisect_right(dubious, anchor + SPAN)
            if prior_clear and next_clear and valid_energy:
                cluster = nutrients[index:cluster_end]
                totals = None
                if ((cluster >= 0) & (cluster < float("inf"))).all():
                    totals = tuple(cluster.sum(axis=0).tolist())
                starts.append((anchor, totals))
            index = cluster_end
        if starts:
            result[key] = starts
    return result


def connection_index(path):
    names = ["connection_id", "cgm_filename", "cgm_first_date", "cgm_last_date"]
    table = read(path, KEY + names).dropna(subset=KEY + names).copy()
    table["start"] = utc_ns(table["cgm_first_date"])
    table["end"] = utc_ns(table["cgm_last_date"])
    table = table.loc[table["start"].lt(table["end"])]
    table = table.drop_duplicates(subset=KEY + ["connection_id", "cgm_filename", "start", "end"])
    table = table.loc[~table.duplicated(KEY + ["connection_id"], keep=False)]
    result = {}
    for key, group in table.groupby(KEY, sort=False):
        result[key] = list(group[["connection_id", "cgm_filename", "start", "end"]].itertuples(
            index=False, name=None,
        ))
    return result


def raw_cgm(root, pointer, person, connection):
    filename = Path(pointer).name
    path = (root / filename).resolve()
    if path.suffix != ".parquet" or path.parent != root.resolve():
        raise ValueError("Pointer lacks a contained Parquet source.")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    frame = read(io.BytesIO(raw), ["participant_id", "connection_id", "glucose", "collection_timestamp"])
    if (frame.empty or frame[["participant_id", "connection_id"]].isna().any().any()
            or not frame["participant_id"].eq(person).all() or not frame["connection_id"].eq(connection).all()):
        raise ValueError("CGM file identity does not match the connection index.")
    frame["time"] = utc_ns(frame["collection_timestamp"])
    valid = frame["glucose"].between(1e-9, float("inf"), inclusive="left")
    samples = frame.loc[valid, ["time", "glucose"]].drop_duplicates()
    # Conflicting repeats are unavailable, so the 15-minute grid cannot pass through them.
    samples = samples.loc[~samples["time"].duplicated(keep=False)].sort_values("time")
    return samples["time"].tolist(), samples["glucose"].tolist(), digest


def trajectory(times, values, anchor):
    targets = []
    for point in range(anchor, anchor + SPAN + 1, STEP):
        right = bisect_left(times, point)
        if 0 < right < len(times) and times[right] - times[right - 1] == STEP:
            fraction = (point - times[right - 1]) / STEP
            targets.append(values[right - 1] + fraction * (values[right] - values[right - 1]))
        elif (right + 1 < len(times) and times[right] == point
              and times[right + 1] - times[right] == STEP):
            # A native sample at the target time is a valid endpoint of a native bracket.
            targets.append(values[right])
        else:
            return None
    return targets


def positive_iauc(targets):
    baseline = targets[0]
    area = 0.0
    for left, right in zip(targets, targets[1:]):
        a, b = left - baseline, right - baseline
        if a >= 0 and b >= 0:
            area += (a + b) * 7.5
        elif max(a, b) > 0:
            positive = max(a, b)
            area += 7.5 * positive * positive / abs(a - b)
    return area


def strict_history(times, anchor, length=8):
    cutoff = bisect_left(times, anchor)
    history = times[max(0, cutoff - length):cutoff]
    return (len(history) == length and history[0] >= anchor - length * STEP
            and all(right - left == STEP for left, right in zip(history, history[1:])))


def split(person):
    bucket = int.from_bytes(
        hashlib.sha256(f"{SPLIT_NAMESPACE}:{person}".encode()).digest()[:8], "big",
    ) / 2**64
    return "train" if bucket < .70 else ("validation" if bucket < .85 else "test")


def suppressed(size):
    return int(size) if size == 0 or size >= 5 else None


def run(root, receipt=None, draws=4000, history_design=False):
    fixed_sources = {route: file_digest(root / route) for route in (DIET, CGM)}
    meals = isolated_meals(root / DIET)
    connections = connection_index(root / CGM)
    paired = defaultdict(list)
    counts = dict.fromkeys([
        "isolated_logged_meals", "unique_connection_support", "targets_with_nine_points",
        "targets_with_positive_iauc_definition", "paired_premeal_history",
        "paired_history_and_complete_meal_nutrients",
        "connection_file_unavailable_or_identity_invalid",
    ], 0)
    people = set()
    split_people = {part: set() for part in ("train", "validation", "test")}
    split_counts = dict.fromkeys(split_people, 0)
    history_length = HISTORY_POINTS if history_design else 8
    if history_design:
        counts["paired_both_history_lengths"] = 0
    for key, anchors in meals.items():
        counts["isolated_logged_meals"] += len(anchors)
        for anchor, nutrients in anchors:
            matches = [row for row in connections.get(key, ())
                       if row[2] <= anchor - SPAN and row[3] >= anchor + SPAN]
            if len(matches) == 1:
                connection, pointer, _, _ = matches[0]
                paired[(key[0], connection, pointer)].append((anchor, nutrients))
                counts["unique_connection_support"] += 1
    del meals, connections
    bulk_hash = hashlib.sha256()
    cohort_hash = hashlib.sha256()
    records = []
    for (person, connection, pointer), anchors in sorted(paired.items()):
        try:
            times, values, digest = raw_cgm(root / BULK, pointer, person, connection)
        except (OSError, KeyError, TypeError, ValueError):
            counts["connection_file_unavailable_or_identity_invalid"] += 1
            continue
        bulk_hash.update(json.dumps([int(person), connection, digest]).encode() + b"\n")
        if len({anchor for anchor, _ in anchors}) != len(anchors):
            raise ValueError("A participant-connection event has ambiguous stage membership.")
        for anchor, nutrients in sorted(anchors, key=lambda row: row[0]):
            targets = trajectory(times, values, anchor)
            if targets is None:
                continue
            counts["targets_with_nine_points"] += 1
            iauc = positive_iauc(targets)
            if isfinite(iauc):
                counts["targets_with_positive_iauc_definition"] += 1
            if not strict_history(times, anchor):
                continue
            counts["paired_premeal_history"] += 1
            people.add(person)
            if nutrients is None or not all(map(isfinite, nutrients)) or not isfinite(iauc):
                continue
            counts["paired_history_and_complete_meal_nutrients"] += 1
            if history_design:
                if not strict_history(times, anchor, history_length):
                    continue
                counts["paired_both_history_lengths"] += 1
            part = split(person)
            split_people[part].add(person)
            split_counts[part] += 1
            cohort_hash.update(json.dumps([int(person), connection, int(anchor), part]).encode() + b"\n")
            if receipt is not None:
                end = bisect_left(times, anchor)
                records.append((int(person), part, values[end - history_length:end], nutrients, targets, iauc))
    counts["people_with_paired_premeal_history"] = len(people)
    if {route: file_digest(root / route) for route in (DIET, CGM)} != fixed_sources:
        raise ValueError("Index or logged diet source changed during evaluation.")
    snapshot = {
        "contract": HISTORY_SNAPSHOT if history_design else SNAPSHOT_VERSION,
        "source_sha256": fixed_sources,
        "read_bulk_evidence_sha256": bulk_hash.hexdigest(),
        "matched_event_roster_sha256": cohort_hash.hexdigest(),
        "matched_split": {
            part: {"meals": suppressed(size), "people": suppressed(len(split_people[part]))}
            for part, size in split_counts.items()
        },
    }
    result = {
        "task_ids": ["meal_cgm_trajectory", "meal_ppgr"],
        "variant_id": ("posix_10k_meal_history_representation" if history_design
                       else "posix_10k_isolated_logged_meal_eligibility"),
        "relation_to_original": "variant",
        "aggregate_only": True,
        "status": "aggregate_preflight_only",
        "sources": [DIET, CGM, BULK],
        "target": {
            "trajectory": "nine 0-120 minute mg/dL coordinates, linear native 15-minute brackets",
            "ppgr": "positive piecewise-linear integral above interpolated t=0, mg/dL*min",
        },
        "scope": "Greedy 30-minute cluster of positive-energy events, +/-120 minute isolation, "
        "unambiguous sensor connection, known energy and no canonical event/split/nutrition bundle.",
        "counts": {key: suppressed(value) for key, value in counts.items()},
        "snapshot": snapshot,
    }
    if receipt is not None:
        if (not isinstance(receipt, dict) or receipt.get("status") != "aggregate_preflight_only"
                or receipt.get("aggregate_only") is not True or receipt.get("snapshot") != snapshot):
            raise ValueError("Scoring needs the matching snapshot from the aggregate preflight.")
        result.update(evaluate(records, draws, history_design=history_design))
    return result


def paired_metrics(people, target, predictions, draws, contrasts=None):
    import numpy as np

    target = target.reshape(len(target), -1)
    names = list(predictions)
    _, memberships = np.unique(people, return_inverse=True)
    n_people = int(memberships.max()) + 1
    dimensions = target.shape[1]
    centered = target - target.mean(axis=0)
    arrays = [np.ones_like(centered), centered, centered ** 2]
    for prediction in predictions.values():
        error = target - prediction.reshape(target.shape)
        arrays += [error ** 2, np.abs(error)]
    cluster = np.zeros((n_people, len(arrays), dimensions))
    for index, values in enumerate(arrays):
        np.add.at(cluster[:, index, :], memberships, values)

    def metrics(totals):
        n, first, second = totals[:3]
        variation = second - first ** 2 / n
        if (variation <= 0).any():
            return None
        square = totals[3::2]
        absolute = totals[4::2]
        return np.column_stack([
            (1 - square / variation).mean(axis=1),
            (absolute / n).mean(axis=1),
            np.sqrt((square / n).mean(axis=1)),
        ])

    weights = (np.array([[terms.get(name, 0) for name in names] for terms in contrasts.values()])
               if contrasts else np.array([[-1, 1]]))

    def benefit(scores):
        # Improvements are positive on all three metrics.
        return (weights @ scores) * (1, -1, -1)

    point = metrics(cluster.sum(axis=0))
    if point is None:
        return {"status": "constant_test_target"}
    rng = np.random.default_rng(20261202)
    samples = []
    for _ in range(draws):
        chosen = rng.integers(0, n_people, size=n_people)
        estimate = metrics(cluster[chosen].sum(axis=0))
        if estimate is not None and np.isfinite(estimate).all():
            samples.append(benefit(estimate))
    if len(samples) < max(1000, int(draws * .95)):
        return {"status": "insufficient_bootstrap_variation"}
    bounds = np.quantile(samples, [.005, .995], axis=0)
    labels = ("r2", "mae", "rmse")
    comparisons = []
    effect = benefit(point)
    for index in range(len(weights)):
        comparisons.append({
            name: {
                "delta": float(effect[index, metric]),
                "paired_interval_99": bounds[:, index, metric].tolist(),
            }
            for metric, name in enumerate(labels)
        })
    result = {
        "status": "scored",
        "scores": {name: dict(zip(labels, row.tolist())) for name, row in zip(names, point)},
        "valid_participant_bootstrap_draws": len(samples),
    }
    if contrasts:
        result["paired_contrasts"] = dict(zip(contrasts, comparisons))
        result["contrast_weights"] = contrasts
    else:
        result["improvement_after_meal_nutrition"] = comparisons[0]
    return result


def history_panels(history, nutrition):
    import numpy as np

    def summary(values):
        time = np.arange(values.shape[1], dtype=float)
        time -= time.mean()
        slope = values @ time / np.square(time).sum()
        return np.column_stack([values[:, -1], values.mean(axis=1), values.std(axis=1), slope])

    recent, older = history[:, -8:], history[:, :-8]
    meal = np.log1p(nutrition)
    short_summary = summary(recent)
    return {
        "short_summary": np.column_stack([short_summary, meal]),
        "long_summary": np.column_stack([short_summary, summary(older), meal]),
        "short_native": np.column_stack([recent, meal]),
        "long_native": np.column_stack([recent, older, meal]),
    }


HISTORY_CONTRASTS = {
    "duration_in_summary": {"long_summary": 1, "short_summary": -1},
    "duration_in_native": {"long_native": 1, "short_native": -1},
    "native_over_summary_short": {"short_native": 1, "short_summary": -1},
    "native_over_summary_long": {"long_native": 1, "long_summary": -1},
    "duration_by_representation": {"long_native": 1, "short_native": -1, "long_summary": -1, "short_summary": 1},
}


def evaluate(records, draws, *, history_design=False):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    person, partitions, history, nutrition, curves, iauc = map(list, zip(*records)) if records else (
        [], [], [], [], [], [],
    )
    groups = {name: np.asarray(partitions) == name for name in ("train", "validation", "test")}
    people = np.asarray(person)
    support = dict.fromkeys(groups, 80) if history_design else {"train": 30, "validation": 20, "test": 30}
    if not records or any(len(np.unique(people[groups[name]])) < minimum for name, minimum in support.items()):
        return {"status": "insufficient_eligible_people"}
    train, validation, test = (groups[name] for name in ("train", "validation", "test"))
    base = np.asarray(history)
    if history_design:
        panels = history_panels(base, nutrition)
    else:
        panels = {"prior_cgm": base, "prior_cgm_plus_meal_nutrition": np.column_stack([base, np.log1p(nutrition)])}
    endpoints = {}
    definitions = (
        ("meal_cgm_trajectory", np.asarray(curves), "mg/dL", "rmse"),
        ("meal_ppgr", np.asarray(iauc), "mg/dL*min", "r2"),
    )
    with threadpool_limits(limits=1):
        for name, target, units, primary in definitions:
            optimized = {}
            predictions = {}
            for arm, features in panels.items():
                candidates = []
                for penalty in (.01, .1, 1., 10., 100., 1000.):
                    model = make_pipeline(StandardScaler(), Ridge(alpha=penalty))
                    model.fit(features[train], target[train])
                    validation_predictions = model.predict(features[validation])
                    criterion = (
                        -mean_squared_error(target[validation], validation_predictions)
                        if primary == "rmse" else r2_score(target[validation], validation_predictions)
                    )
                    candidates.append((criterion, penalty, model))
                _, penalty, chosen = max(candidates, key=lambda row: row[:2])
                optimized[arm] = penalty
                predictions[arm] = chosen.predict(features[test])
            endpoints[name] = {
                "primary_metric": primary,
                "error_unit": units,
                "ridge_penalty": optimized,
                **paired_metrics(
                    people[test], target[test], predictions, draws,
                    HISTORY_CONTRASTS if history_design else None,
                ),
            }
    if history_design:
        return {
            "status": "scored" if all(row["status"] == "scored" for row in endpoints.values()) else "not_scored",
            "variant_id": "posix_10k_meal_history_representation",
            "split_namespace": SPLIT_NAMESPACE,
            "score_details": {
                "features": "8 or 96 immediately preceding native CGM readings, same meal nutrition in every arm; "
                "summary preserves the recent block and separately summarizes earlier readings",
                "inference": "paired bootstrap by participant, conditional on fixed Ridge models",
                "requested_draws": draws,
                "scores": "higher is better for all contrasts, including error reductions",
            },
            "endpoints": endpoints,
        }
    return {
        "status": "scored" if any(row["status"] == "scored" for row in endpoints.values()) else "not_scored",
        "variant_id": "posix_10k_isolated_logged_meal_discovery",
        "split_namespace": SPLIT_NAMESPACE,
        "score_details": {
            "features": "eight native CGM readings in absolute mg/dL strictly before the logged meal; "
            "the added arm includes log1p of recorded kcal and g of carbohydrate, protein and lipid",
            "center": "predictors standardized using train participants only; supervised curve targets "
            "are absolute, and supervised positive iAUC is relative to interpolated time-zero glucose",
            "metrics": "coordinate-mean R2, mean absolute error, and pooled root mean squared error",
            "inference": "paired participant-cluster intervals conditional on the fitted Ridge models",
            "interpretation": "meal-conditioned prediction assumes the logged meal composition is supplied "
            "at prediction; the POSIX variant estimates association and does not clarify intervention effects",
        },
        "endpoints": endpoints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--eligibility-receipt", type=Path)
    parser.add_argument("--history-design", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    if args.output.exists() or args.draws < 1000:
        parser.error("Use a fresh lab aggregate output and at least 1000 bootstrap draws.")
    if args.score != (args.eligibility_receipt is not None):
        parser.error("Supply --score and --eligibility-receipt together.")
    try:
        receipt = json.loads(args.eligibility_receipt.read_text()) if args.score else None
        version = HISTORY_SNAPSHOT if args.history_design else SNAPSHOT_VERSION
        if args.score and (not isinstance(receipt, dict)
                           or receipt.get("snapshot", {}).get("contract") != version):
            parser.error("Score requires the updated matched-nutrition aggregate preflight.")
        payload = json.dumps(
            run(args.pheno_root, receipt, args.draws, args.history_design), indent=2, allow_nan=False,
        ) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ImportError) as error:
        parser.error(f"The protected source, receipt, or evaluation failed ({type(error).__name__}).")


if __name__ == "__main__":
    main()
