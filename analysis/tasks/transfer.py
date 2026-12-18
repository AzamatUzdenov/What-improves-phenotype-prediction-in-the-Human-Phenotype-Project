"""Reapply the validation-only species-richness offset across HPP visits."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from provenance import receipt_payload
from threadpoolctl import threadpool_limits

BOOTSTRAP_SEED = 20261203
DRAWS = 4000
MARGIN = .02


def load_visits(adapter, pilot, hashes):
    paths = {key: adapter.ROOT / adapter.PHENO[key] for key in ("events", "bmi")}
    profile_dir = adapter.ROOT / "gut_microbiome" / "10k"
    inputs = {**paths, **{k: profile_dir / adapter.FILES[k] for k in ("index", "species")}}
    if {k: adapter.digest(p) for k, p in inputs.items()} != hashes:
        raise ValueError("Historical raw-data digests disagree.")
    index = adapter.identity_index(inputs["index"])
    abundance = adapter.profile(inputs["species"], index.index, species=True)
    selected = np.asarray(index.index.get_level_values("cohort").str.lower() == "10k")
    idx = index.index[selected]
    if not selected.all():
        abundance = abundance[selected]
    full, valid = adapter.alpha_targets(idx, abundance)
    filtered = adapter.threshold_labels(idx[valid], abundance if valid.all() else abundance[valid])
    keys = [adapter.PERSON, "research_stage"]
    labels = full.merge(filtered, on=keys, suffixes=("", "_threshold"), validate="one_to_one")
    if len(labels) != len(full) or len(labels) != len(filtered):
        raise ValueError("Specimen support differs.")
    labels[adapter.PERSON] = labels[adapter.PERSON].astype("string")
    qt, _, _ = adapter.legacy_modules(pilot)
    demo, _ = adapter.v1_demographics(paths, qt)
    table = labels.merge(demo[[adapter.PERSON, *adapter.BASE]], on=adapter.PERSON, how="left",
                         validate="many_to_one")
    return table, inputs


def replay_visit(adapter, table, stage, reference, calibrated):
    person = adapter.PERSON
    visit = table.loc[(table["research_stage"] == stage) & table["richness"].between(1, 5000)]
    visit = visit.rename(columns={"richness": "target"})
    alternative = visit.set_index(person, verify_integrity=True)["richness_threshold"]
    kind, metric, panels, cats, dates, carry = adapter.normalize_spec(reference)
    counts, groups, split_source, split_name = adapter.prepare(visit, reference, panels, cats, dates, carry)
    memberships = {p: hashlib.sha256(json.dumps(g[person].tolist()).encode()).hexdigest()
                   for p, g in groups.items()}
    if (memberships != reference["split_sha256"] or memberships != calibrated["split_sha256"]
            or counts != reference["cohort_counts"] or split_source != reference["split_source"]
            or split_name != reference["split_namespace"]):
        raise ValueError("Role assignments differ.")
    train, val, test = (groups[k] for k in adapter.SPLITS)
    other = train.assign(target=train[person].map(alternative))
    shift = (val["target"] - val[person].map(alternative)).to_numpy(dtype=float)
    y = test["target"].to_numpy()
    if not np.isclose(shift.mean(), calibrated["validation_mean_full_minus_threshold"], rtol=0, atol=1e-10):
        raise ValueError("Validation correction does not replay.")
    predictions = {}
    for label, training in (("full", train), ("threshold", other)):
        for learner in adapter.LEARNERS:
            arm = f"{label}/{learner}"
            pred, _ = adapter.fit_arm(training, val, test, list(adapter.BASE), cats, kind, learner,
                                      metric, adapter.SEED)
            r2 = adapter.metric_values(y, pred[:, None], metric)[0]
            if not np.isclose(r2, reference["scores"][arm]["r2"], rtol=0, atol=1e-10):
                raise ValueError("Original fitted R2 does not replay.")
            predictions[arm] = pred
    return dict(y=y, predictions=predictions, shift=shift, val_people=set(val[person]),
                test_people=set(test[person]), train_people=set(train[person]))


def transfer(source, target, learners, seed):
    if source["val_people"] & target["test_people"] or source["val_people"] & target["train_people"]:
        raise ValueError("Cross-visit split contamination.")
    y, predictions, shifts = target["y"], target["predictions"], source["shift"]
    n, m = len(y), len(shifts)
    # Each draw pairs both fitted pipelines on the same destination participants.
    # A separate draw on source validation participants propagates offset uncertainty.
    def score(test_idx, correction):
        obs = y[test_idx]
        denominator = np.sum((obs - obs.mean()) ** 2)
        if denominator <= 0:
            raise ValueError("R2 is undefined.")
        out = []
        for learner in learners:
            full_err = predictions[f"full/{learner}"][test_idx] - obs
            shifted_err = predictions[f"threshold/{learner}"][test_idx] + correction - obs
            out.append((full_err @ full_err - shifted_err @ shifted_err) / denominator)
        return out

    point = score(np.arange(n), shifts.mean())
    rng = np.random.default_rng(seed)
    estimates = np.empty((DRAWS, len(learners)))
    for i in range(DRAWS):
        shift = shifts[rng.integers(m, size=m)].mean()
        estimates[i] = score(rng.integers(n, size=n), shift)
    low, high = np.quantile(estimates, [.005, .995], axis=0)
    return {"validation_people": m, "test_people": n, "source_validation_offset_species": float(shifts.mean()),
            "residual_transferred_minus_full_r2": {
                learner: {"delta": point[j], "ci99_pointwise": [low[j], high[j]],
                          "within_margin": bool(-MARGIN < low[j] and high[j] < MARGIN)}
                for j, learner in enumerate(learners)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--calibrated", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("JOB_ID"):
        ap.error("Use a protected SGE compute job.")
    import run_microbiome_label_matrix as adapter

    original = receipt_payload(args.reference, Path("microbiome_label_score.receipt.json"), "microbiome_label_score")
    calibrated = receipt_payload(args.calibrated, Path("microbiome_label_calibration_score.receipt.json"), "microbiome_label_calibration_score")
    if (original["source_sha256"] != calibrated["source_sha256"]
            or calibrated["calibration_reference_sha256"] != adapter.digest(args.reference)):
        raise ValueError("Reference sources disagree.")
    with threadpool_limits(limits=1):
        table, inputs = load_visits(adapter, args.stage, original["source_sha256"])
        visits = {}
        for name, code in (("v1", adapter.V1), ("v2", adapter.V2)):
            variant = "legacy_10k_diversity_label_threshold_" + name
            def row(report, suffix):
                matches = [r for r in report["tasks"] if r["task_id"] == "gut_species_richness"
                           and r["variant_id"] == variant + suffix and r["status"] == "scored"]
                if len(matches) != 1:
                    raise ValueError("Cannot bind the reference visit.")
                return matches[0]
            visits[name] = replay_visit(adapter, table, code, row(original, ""),
                                        row(calibrated, "__offset_calibration"))
        output = {
            "status": "scored", "aggregate_only": True, "job_id": os.environ["JOB_ID"],
            "source_sha256": original["source_sha256"], "reference_sha256": adapter.digest(args.reference),
            "calibration_sha256": adapter.digest(args.calibrated), "script_sha256": adapter.digest(Path(__file__)),
            "bootstrap_draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED, "margin_r2": MARGIN,
            "inference": "Percentile bootstrap, separate source validation and paired target test people; fixed selected fits. Reused HPP discovery test.",
            "primary": "v1_to_v2/linear", "v1_to_v2": transfer(visits["v1"], visits["v2"], adapter.LEARNERS, BOOTSTRAP_SEED),
            "reverse_sensitivity_v2_to_v1": transfer(visits["v2"], visits["v1"], adapter.LEARNERS, BOOTSTRAP_SEED + 1),
        }
    if {k: adapter.digest(p) for k, p in inputs.items()} != original["source_sha256"]:
        raise ValueError("Input changed during evaluation.")
    with args.output.open("x") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
