"""Cluster-side sensitivity of historical LDL label transfer to a validation-only offset."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from hpp.provenance import receipt_payload

BOOTSTRAP_SEED = 20261203
DRAWS = 20000
MARGIN = 2.0


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError("Replay mismatch: " + label)


def paired_ldl(old, stage):
    paths = {k: old.ROOT / v for k, v in old.CURRENT.items()}
    qt, _, _ = old.legacy_modules(stage)
    anchors = old.visit_anchors(paths["events"], qt)
    anchors = anchors.loc[anchors["stage"].eq(old.V1), [old.PERSON, "visit_day"]]
    demo, _ = old.v1_demographics(paths, qt)
    nmr_task, clinical, conversion = old.REGISTERED["ldl"]
    field, = old.NMR[nmr_task].fields
    qualifier = clinical.field.replace("_float_value", "_categorical_value")
    hmo_path = old.ROOT / old.BLOOD
    columns = [clinical.field]
    if qualifier in old.pq.read_schema(hmo_path).names:
        columns.append(qualifier)
    labs = old.read_labs(hmo_path, columns, qt)
    nmr = old.nmr_rows(old.ROOT / old.MEASUREMENTS["nmr"], field, old.NMR[nmr_task], anchors, qt)
    return old.match_labs(labs, clinical, nmr, conversion, demo, qt, historical=True)


def summary(point, samples):
    lower, upper = np.quantile(samples, [.005, .995])
    return {"point": float(point), "ci99_pointwise": [float(lower), float(upper)]}


def mae_contrasts(y, same, other, offset):
    within = np.abs(same - y).mean(axis=-1)
    raw = np.abs(other - y).mean(axis=-1)
    adjusted = np.abs(other + offset - y).mean(axis=-1)
    return np.stack((within, raw, adjusted, raw - within, adjusted - within, adjusted - raw), axis=-1)


def calibration(y, predictions, val_diff):
    offset = float(val_diff.mean())
    point = {family: mae_contrasts(y, *arms, offset) for family, arms in predictions.items()}
    n_val, n_test = len(val_diff), len(y)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = {family: [] for family in predictions}
    offsets = []
    for start in range(0, DRAWS, 200):
        size = min(200, DRAWS - start)
        val_index = rng.integers(n_val, size=(size, n_val))
        test_index = rng.integers(n_test, size=(size, n_test))
        draw_offset = val_diff[val_index].mean(axis=1)
        offsets.append(draw_offset)
        for family, (same, other) in predictions.items():
            draw = mae_contrasts(y[test_index], same[test_index], other[test_index], draw_offset[:, None])
            samples[family].append(draw)
    keys = ("mae_within", "mae_switched", "mae_corrected", "switched_minus_within",
            "corrected_minus_within", "corrected_minus_switched")
    estimates = {}
    for family, blocks in samples.items():
        draws = np.concatenate(blocks)
        estimates[family] = {
            key: summary(point[family][j], draws[:, j]) for j, key in enumerate(keys)
        }
        lo, hi = estimates[family]["corrected_minus_within"]["ci99_pointwise"]
        if -MARGIN < lo and hi < MARGIN:
            decision = "inside_margin"
        elif lo > MARGIN:
            decision = "higher_mae_after_correction"
        elif hi < -MARGIN:
            decision = "lower_mae_after_correction"
        else:
            decision = "inconclusive"
        estimates[family]["residual_margin_verdict"] = decision
    return summary(offset, np.concatenate(offsets)), estimates


def score_direction(old, pairs, spec):
    ref, alt = spec["test_assay"], spec["alternative_training_assay"]
    kind, metric, panels, cats, dates, carry = old.normalize_spec(spec)
    counts, groups, split_source, namespace = old.prepare(
        pairs.rename(columns={ref: "target"}), spec, panels, cats, dates, carry
    )
    require_equal(counts, spec["cohort_counts"], "counts")
    require_equal((split_source, namespace), (spec["split_source"], spec["split_namespace"]), "partition")
    train, val, test = (groups[role] for role in old.SPLITS)
    # The old split assigns each person a unique role. Keep all original test rows.
    roster = pairs.set_index(old.PERSON, verify_integrity=True)
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if set(groups[a][old.PERSON]) & set(groups[b][old.PERSON]):
            raise ValueError("Non-disjoint participants.")
    train_alt = train.assign(target=train[old.PERSON].map(roster[alt]))
    val_alt = val[old.PERSON].map(roster[alt]).to_numpy(dtype=float)
    val_diff = val["target"].to_numpy(dtype=float) - val_alt
    y = test["target"].to_numpy(dtype=float)
    if not np.isfinite(val_diff).all() or train_alt["target"].isna().any():
        raise ValueError("Missing paired LDL label.")
    predictions = {}
    max_abs_diff = 0.
    with threadpool_limits(limits=1):
        for family in old.LEARNERS:
            arms = []
            for source, frame in (("same", train), ("other", train_alt)):
                pred, selection = old.fit_arm(frame, val, test, list(old.BASE), cats, kind, family, metric, 20261202)
                key = f"{source}/{family}"
                require_equal(selection["settings"], spec["selected_models"][key]["settings"], "settings " + key)
                err = pred - y
                replicated = {"mae": np.abs(err).mean(), "rmse": np.sqrt((err**2).mean()),
                              "r2": 1. - (err**2).sum() / ((y - y.mean())**2).sum()}
                for name, value in replicated.items():
                    expected = spec["scores"][key][name]
                    if not np.isfinite(value) or abs(value - expected) > 1e-8:
                        raise ValueError("Old held-out score not reproduced: " + key + "/" + name)
                    max_abs_diff = max(max_abs_diff, abs(value - expected))
                arms.append(pred)
            predictions[family] = arms
    offset, estimates = calibration(y, predictions, val_diff)
    return {"reference": ref, "alternative": alt, "n_train": len(train), "n_validation": len(val),
            "n_test": len(test), "max_abs_replay_difference": float(max_abs_diff),
            "offset_mg_dl": offset, "scores_mg_dl": estimates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    job_id = os.environ.get("JOB_ID", "")
    if not re.fullmatch(r"[1-9]\d*", job_id) or not os.environ.get("QUEUE"):
        raise RuntimeError("Run on a Weizmann SGE compute host.")
    from hpp import lipid_assay as old
    stage = Path(old.__file__).parent
    name = "lipid_assay_historical_score"
    path = Path(f"{name}.aggregate.json")
    previous = receipt_payload(path, Path(f"{name}.receipt.json"), name)
    for file, expected in previous["source_sha256"].items():
        require_equal(sha(old.ROOT / file), expected, "input " + file)
    pairs = paired_ldl(old, stage)
    originals = [t for t in previous["tasks"] if t["task_id"] in ("ldl", "ldl_nmr")]
    require_equal(sorted(t["test_assay"] for t in originals), ["hmo", "nmr"], "two LDL directions")
    results = [score_direction(old, pairs, t) for t in originals]
    for file, expected in previous["source_sha256"].items():
        require_equal(sha(old.ROOT / file), expected, "final input " + file)
    result = {
        "job_id": job_id, "aggregate_only": True, "reference_sha256": sha(path),
        "source_sha256": previous["source_sha256"],
        "runner_sha256": sha(Path(__file__)), "draws": DRAWS, "seed": BOOTSTRAP_SEED,
        "analysis": "Reference minus alternative mean paired LDL on validation participants. "
                    "Primary contrast is corrected alternate MAE minus same-source MAE in Ridge. "
                    "Secondary boosting. Positive difference means greater error.",
        "interval": "Independent resampling of validation and test people with replacement; common "
                    "draws across arms; fixed fitted models and hyperparameters. Pointwise percentiles.",
        "margin_mg_dl": MARGIN, "directions": results,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
