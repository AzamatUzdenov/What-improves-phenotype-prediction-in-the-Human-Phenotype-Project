"""Compare diversity training-label rules on the same HPP specimens and people."""

import argparse
import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluation import assess, metric_values
from hpp.microbiome import (
    BASE,
    FILES,
    PERSON,
    PHENO,
    RELEASE,
    ROOT,
    ROUTE,
    TARGETS,
    V1,
    V2,
    alpha_targets,
    count,
    digest,
    identity_index,
    legacy_modules,
    profile,
    spec_for,
    v1_demographics,
)
from methods.cohorts import LEARNERS, SPLITS, normalize_spec, prepare
from methods.models import fit_arm

THRESHOLD = 1e-4
MINIMUM = {"train": 160, "validation": 80, "test": 80}
DRAWS = 4000
SEED = 20261202
MARGIN = 0.02
CONTRACT = "microbiome-matched-training-label-threshold-by-learner-v1"


def threshold_labels(index, matrix):
    # Scale the stored profile to fractions, then keep strictly > 1e-4.
    # The published alternative leaves the retained entropy terms on that scale.
    relative = np.nan_to_num(matrix, nan=0.0)
    relative /= relative.sum(axis=1, keepdims=True)
    retained = relative > THRESHOLD
    log_relative = np.zeros_like(relative)
    np.log(relative, out=log_relative, where=retained)
    labels = index.to_frame(index=False)[[PERSON, "research_stage"]]
    labels["shannon"] = np.round(-(relative * log_relative).sum(axis=1), 2)
    labels["richness"] = retained.sum(axis=1)
    return labels.groupby([PERSON, "research_stage"], as_index=False).mean()


def score_arm(table, task, field, stage, bounds, preflight, calibration_reference=None):
    eligible = table.loc[
        table["research_stage"].eq(stage) & table[field].between(*bounds)
    ].rename(columns={field: "target"})
    alternative = eligible.set_index(PERSON, verify_integrity=True)[field + "_threshold"]
    spec = spec_for(
        task, f"legacy_10k_diversity_label_threshold_{'v1' if stage == V1 else 'v2'}",
        f"Participant-stage mean {field} from all recorded positive species",
        ROUTE + FILES["species"], "V1 demographic inputs, V1 target" if stage == V1 else "V1 demographic inputs, V2 target",
        relation="variant",
        time_policy="Research stages define timing. Features are V1 age, sex and BMI. No specimen clocks or diet inputs.",
    )
    spec["source_release"] = RELEASE
    kind, metric, panels, cats, date_fields, carry = normalize_spec(spec)
    counts, groups, split_source, split_name = prepare(eligible, spec, panels, cats, date_fields, carry)
    output = {
        **spec, "primary_metric": metric, "cohort_counts": counts,
        "split_source": split_source, "split_namespace": split_name,
        "split_sha256": {
            part: hashlib.sha256(json.dumps(group[PERSON].tolist()).encode()).hexdigest()
            for part, group in groups.items()
        },
        "reference_label": "all_positive", "alternative_training_label": "threshold",
        "inference": "Pointwise paired test participant bootstrap with fixed fits.",
    }
    if any(len(groups[name]) < lower or groups[name]["target"].nunique() < 2
           for name, lower in MINIMUM.items()):
        return {**output, "status": "insufficient_support", "reason": "matched_split_below_minimum"}
    train, val, test = (groups[name] for name in SPLITS)
    other_train = train.assign(target=train[PERSON].map(alternative))
    if not np.isfinite(other_train["target"]).all() or other_train["target"].nunique() < 2:
        return {**output, "status": "insufficient_support", "reason": "alternative_train_labels_invalid"}
    difference = eligible.set_index(PERSON, verify_integrity=True).loc[test[PERSON], field + "_threshold"].to_numpy(copy=True)
    difference -= test["target"].to_numpy()
    output["test_label_agreement"] = {
        "labels_differ": count(np.count_nonzero(np.abs(difference) > 1e-10)),
        "median_threshold_minus_full": float(np.median(difference)),
        "p90_absolute_difference": float(np.quantile(np.abs(difference), .90)),
    }
    if preflight:
        return {**output, "status": "preflight_ready"}
    definitions = {
        f"diversity_label:threshold_over_full/{family}": {f"threshold/{family}": 1, f"full/{family}": -1}
        for family in LEARNERS
    }
    definitions["diversity_label:rule_by_method"] = {
        "threshold/boosting": 1, "full/boosting": -1, "threshold/linear": -1, "full/linear": 1,
    }
    predictions, settings = {}, {}
    with threadpool_limits(limits=1):
        for rule, training in (("full", train), ("threshold", other_train)):
            for family in LEARNERS:
                key = f"{rule}/{family}"
                predictions[key], settings[key] = fit_arm(training, val, test, list(BASE), cats, kind, family, metric, SEED)
    if calibration_reference is not None:
        return calibrate(output, calibration_reference, alternative, val, test, predictions)
    scores, effects, valid = assess(
        test["target"].to_numpy(), predictions, definitions, metric, DRAWS, SEED + 100, MARGIN,
    )
    if valid != DRAWS:
        raise ValueError("Incomplete bootstrap.")
    return {
        **output, "status": "scored", "scores": scores, "paired_contrasts": effects,
        "selected_models": settings, "requested_draws": DRAWS, "valid_draws": valid,
    }


def calibrate(output, reference, alternative, val, test, predictions):
    metric = output["primary_metric"]
    y = test["target"].to_numpy()
    replay = metric_values(y, np.column_stack(list(predictions.values())), metric)
    if (
        reference["status"] != "scored" or output["split_sha256"] != reference["split_sha256"]
        or not np.allclose(replay, [reference["scores"][arm][metric] for arm in predictions], rtol=0, atol=1e-10)
    ):
        raise ValueError("Unadjusted predictions fail the reference score replay.")
    correction = float((val["target"] - val[PERSON].map(alternative)).mean())
    definitions = {}
    for family in LEARNERS:
        predictions[f"adjusted/{family}"] = predictions[f"threshold/{family}"] + correction
        definitions[f"diversity_calibration:gain/{family}"] = {
            f"adjusted/{family}": 1, f"threshold/{family}": -1,
        }
        definitions[f"diversity_calibration:residual/{family}"] = {
            f"adjusted/{family}": 1, f"full/{family}": -1,
        }
    scores, effects, valid = assess(y, predictions, definitions, metric, DRAWS, SEED + 100, MARGIN)
    if valid != DRAWS:
        raise ValueError("Incomplete calibration bootstrap.")
    return {
        **output, "variant_id": output["variant_id"] + "__offset_calibration",
        "status": "scored", "scores": scores, "paired_contrasts": effects,
        "requested_draws": DRAWS, "valid_draws": valid,
        "validation_mean_full_minus_threshold": correction,
    }


def evaluate(root, pilot, preflight, preflight_report, calibration_report):
    paths = {key: root / PHENO[key] for key in ("events", "bmi")}
    index_path, species_path = (root / "gut_microbiome/10k" / FILES[key] for key in ("index", "species"))
    inputs = {**paths, "index": index_path, "species": species_path}
    hashes = {name: digest(path) for name, path in inputs.items()}
    index = identity_index(index_path)
    species = profile(species_path, index.index, species=True)
    ten_k = np.asarray(index.index.get_level_values("cohort").str.lower() == "10k", dtype=bool)
    idx, species = index.index[ten_k], species if ten_k.all() else species[ten_k]
    full, valid = alpha_targets(idx, species)
    limited = threshold_labels(idx[valid], species if valid.all() else species[valid])
    labels = full.merge(limited, on=[PERSON, "research_stage"], suffixes=("", "_threshold"), validate="one_to_one")
    if len(labels) != len(full) or len(labels) != len(limited):
        raise ValueError("Label policies differ in specimen coverage.")
    labels[PERSON] = labels[PERSON].astype("string")
    qt, _, _ = legacy_modules(pilot)
    demo, _ = v1_demographics(paths, qt)
    table = labels.merge(demo[[PERSON, *BASE]], on=PERSON, how="left", validate="many_to_one")
    specs = [(task, field, stage, (lo, hi))
             for task, (field, lo, hi, _) in TARGETS.items() for stage in (V1, V2)]
    readiness = [score_arm(table, *spec, True) for spec in specs]
    output = {
        "contract": CONTRACT, "mode": "preflight" if preflight else "evaluation",
        "aggregate_only": True, "source_sha256": hashes, "practical_margin_r2": MARGIN,
        "relative_abundance_threshold": THRESHOLD, "minimum_split_people": MINIMUM, "tasks": readiness,
    }
    if not preflight:
        baseline = json.loads(preflight_report.read_text())
        # Derived descriptive quantiles can differ at machine precision between
        # workers. Bind input bytes, support and exact membership instead.
        reference = {**output, "mode": "preflight"}
        for witness in (baseline, reference):
            witness["tasks"] = [{key: value for key, value in row.items() if key != "test_label_agreement"}
                                for row in witness["tasks"]]
        if reference != baseline:
            raise ValueError("Input or support differs from the cluster preflight.")
        references = {}
        if calibration_report is not None:
            reference = json.loads(calibration_report.read_text())
            if (reference.get("contract") != CONTRACT or reference.get("mode") != "evaluation"
                    or reference.get("source_sha256") != hashes):
                raise ValueError("Calibration needs the original scored reference.")
            references = {(row["task_id"], row["variant_id"]): row for row in reference["tasks"]}
            output["calibration_reference_sha256"] = digest(calibration_report)
        output["tasks"] = []
        for spec, ready in zip(specs, readiness):
            if ready["status"] != "preflight_ready":
                if references:
                    ready = {**ready, "variant_id": ready["variant_id"] + "__offset_calibration"}
                output["tasks"].append(ready)
                continue
            original = references[(ready["task_id"], ready["variant_id"])] if references else None
            output["tasks"].append(score_arm(table, *spec, False, original))
    if {name: digest(path) for name, path in inputs.items()} != hashes:
        raise ValueError("A source changed during processing.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--score-from", type=Path)
    parser.add_argument("--calibrate-from", type=Path)
    args = parser.parse_args()
    if args.calibrate_from is not None and args.score_from is None:
        parser.error("Calibration needs both verified preflight and score references.")
    try:
        report = evaluate(args.pheno_root, args.pilot_dir, args.preflight, args.score_from, args.calibrate_from)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, TypeError, ValueError, ImportError, OverflowError) as error:
        position = " > ".join(f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(error.__traceback__)
                              if Path(frame.filename).name in {Path(__file__).name, "microbiome.py"})
        parser.error(f"Protected diversity contrast failed ({type(error).__name__}, {position}).")


if __name__ == "__main__":
    main()
