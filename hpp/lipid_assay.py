"""Measure training-label source effects on matched HMO and NMR lipids."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from evaluation import assess
from hpp.chemistry_body import CURRENT, MEASUREMENTS
from hpp.chemistry_body import ENDPOINTS as NMR
from hpp.hmo_visit import (
    BLOOD,
    DICTIONARY,
    Endpoint,
    documented_units,
    local_days,
    read_dictionary,
    read_labs,
    source_is_documented,
    visit_anchors,
)
from hpp.hmo_visit import ENDPOINTS as HMO
from hpp.scalar import (
    BASE,
    PERSON,
    ROOT,
    V1,
    legacy_modules,
    spec_for,
    v1_demographics,
)
from methods.cohorts import LEARNERS, SPLITS, normalize_spec, prepare
from methods.models import fit_arm

NMR_DICTIONARY = "v1.2/nightingale_metabolomics/metadata/nightingale_metabolomics_data_dictionary.csv"
FROZEN_BLOOD = "v1.2/blood_tests/blood_tests.parquet"
FUNDUS = "v1.2/fundus/microvasculature.parquet"
REGISTERED = {
    "ldl": ("ldl_nmr", HMO["ldl"], 38.67),
    "tg": ("tg_nmr", HMO["tg"], 88.57),
    "hdl_nmr": ("hdl_nmr", Endpoint("bt__hdl_cholesterol_float_value", 10, 200, "mg/dL", "HDL cholesterol"), 38.67),
}
MINIMUM = {"train": 160, "validation": 80, "test": 80}
PROVIDERS = {"clalit", "maccabi", "meuhedet", "leumit", "weizmann", "wis", "wix", "amc"}


def small_count(n):
    return int(n) if n == 0 or n >= 5 else None


def inspect_sources(root):
    checks = {}
    for relative in (BLOOD, FROZEN_BLOOD, FUNDUS):
        path = root / relative
        if not path.is_file():
            checks[relative] = {"status": "unavailable"}
            continue
        parquet = pq.ParquetFile(path)
        names = parquet.schema_arrow.names
        keys = ("provider", "source", "lab", "hmo", "quality", "grade", "image", "capture",
                "automorph", "unit", "stage", "date", "result")
        summary = {"row_count": parquet.metadata.num_rows,
                   "relevant_fields": [name for name in names if any(key in name.casefold() for key in keys)]}
        if relative != FUNDUS:
            for key in ("hmo", "source", "lab", "provider"):
                if key not in names:
                    continue
                df = parquet.read(columns=[key]).to_pandas(ignore_metadata=True)
                labels = df[key].astype("string").str.strip().str.casefold().replace("", pd.NA)
                summary[key] = {
                    "missing": small_count(labels.isna().sum()),
                    "known": {name: small_count(labels.eq(name).sum()) for name in sorted(PROVIDERS)},
                    "uninterpreted_nonempty_rows": small_count((labels.notna() & ~labels.isin(PROVIDERS)).sum()),
                    "uninterpreted_distinct_labels": small_count(labels[labels.notna() & ~labels.isin(PROVIDERS)].nunique()),
                }
        checks[relative] = summary
    return {"status": "aggregate_source_probe", "probe_scope": "blood source labels and fundus companion schema only",
            "sources": checks}


def unique_nearest(rows, distance):
    minimum = rows.groupby(PERSON)[distance].transform("min")
    best = rows.loc[rows[distance].eq(minimum)]
    return best.loc[~best.duplicated(PERSON, keep=False)]


def nmr_rows(path, field, endpoint, anchors, qt):
    clock = qt.pheno_collection_column(path, None)
    rows = qt.read_pheno(path, [clock, field])
    rows = rows.loc[rows["stage"].eq(V1), [PERSON, clock, field]].copy()
    rows["nmr_day"] = local_days(rows[clock], qt)
    rows["nmr"] = pd.to_numeric(rows[field], errors="coerce")
    rows = rows.loc[rows["nmr"].between(endpoint.low, endpoint.high), [PERSON, "nmr_day", "nmr"]]
    rows = rows.dropna(subset=["nmr_day"]).drop_duplicates()
    rows = rows.merge(anchors, on=PERSON, validate="many_to_one")
    rows["visit_distance"] = (rows["nmr_day"] - rows["visit_day"]).abs().dt.days
    return unique_nearest(rows.loc[rows["visit_distance"].le(30)], "visit_distance")


def match_labs(labs, clinical, nmr, ratio, demo, qt, *, historical=False):
    qualifier = clinical.field.replace("_float_value", "_categorical_value")
    values = pd.to_numeric(labs[clinical.field], errors="coerce")
    valid = values.between(clinical.low, clinical.high) & labs["lab_day"].notna()
    if qualifier in labs:
        flags = labs[qualifier].astype("string").str.strip()
        valid &= flags.isna() | flags.eq("")
    lab = labs.loc[valid, [PERSON, "lab_day", "provider"]].assign(hmo=values[valid]).drop_duplicates()
    pair = nmr.merge(lab, on=PERSON, validate="one_to_many")
    pair["gap_days"] = (pair["lab_day"] - pair["nmr_day"]).abs().dt.days
    gap_visit = (pair["lab_day"] - pair["visit_day"]).abs().dt.days
    if historical:
        eligible = pair["gap_days"].le(180) & gap_visit.le(180) & pair["lab_day"].le(pair["nmr_day"])
    else:
        eligible = pair["gap_days"].le(14) & gap_visit.le(30)
    pair = unique_nearest(pair.loc[eligible], "gap_days")
    pair = pair.merge(demo[[PERSON, "anchor", *BASE]], on=PERSON, validate="one_to_one")
    pair = pair.loc[local_days(pair["anchor"], qt).eq(pair["visit_day"])].copy()
    pair["nmr"] *= ratio
    return pair


def score_reference(pair, task, analyte, reference, preflight, draws, *, historical=False):
    other = "nmr" if reference == "hmo" else "hmo"
    variant = f"lipid_matched_assays_{analyte}_test_{reference}"
    if historical:
        variant += "__historical_hmo_180d"
    timing = (
        "NMR within 30 days of V1; HMO no later than NMR and within 180 days of V1 and NMR."
        if historical else "Both readings within 30 days of V1 and within 14 days of each other."
    )
    spec = spec_for(
        task, variant, f"{analyte} test label from fixed {reference} source in mg/dL",
        f"{BLOOD} and {MEASUREMENTS['nmr']}", "V1 contemporaneous paired assay recovery",
        relation="variant", time_policy=timing,
    )
    spec["source_release"] = "Pheno 10K HMO and frozen v1.2 Nightingale"
    kind, metric, panels, cats, date_fields, carry = normalize_spec(spec)
    counts, groups, split_source, split_name = prepare(
        pair.rename(columns={reference: "target"}), spec, panels, cats, date_fields, carry,
    )
    result = {
        **spec, "primary_metric": metric, "cohort_counts": counts, "split_source": split_source,
        "split_namespace": split_name, "test_assay": reference, "alternative_training_assay": other,
        "bootstrap_unit": "matched test participants",
    }
    if any(len(groups[name]) < lower or groups[name]["target"].nunique() < 2 for name, lower in MINIMUM.items()):
        return {**result, "status": "insufficient_support", "reason": "matched_assay_sample_below_prespecified_minimum"}
    if preflight:
        return {**result, "status": "preflight_ready"}
    train, val, test = (groups[name] for name in SPLITS)
    alt = pair.set_index(PERSON, verify_integrity=True)[other]
    other_train = train.assign(target=train[PERSON].map(alt))
    if other_train["target"].isna().any() or other_train["target"].nunique() < 2:
        raise ValueError("The alternative training labels do not match the same people.")
    definitions = {}
    for family in LEARNERS:
        definitions[f"training_assay:other_over_same/{family}"] = {f"other/{family}": 1, f"same/{family}": -1}
    definitions["training_assay:source_by_method"] = {
        "other/boosting": 1, "same/boosting": -1, "other/linear": -1, "same/linear": 1,
    }
    trained = {"same": train, "other": other_train}
    predictions, settings = {}, {}
    with threadpool_limits(limits=1):
        for source, frame in trained.items():
            for family in LEARNERS:
                key = f"{source}/{family}"
                predictions[key], settings[key] = fit_arm(frame, val, test, list(BASE), cats, kind, family, metric, 20261202)
    scores, contrasts, effective = assess(test["target"].to_numpy(), predictions, definitions, metric, draws, 20261202 + 100, .02)
    matched_pairs = test[[PERSON]].merge(pair[[PERSON, "nmr", "hmo", "gap_days"]], on=PERSON, validate="one_to_one")
    shift = matched_pairs["nmr"] - matched_pairs["hmo"]
    return {
        **result, "status": "scored", "scores": scores, "paired_contrasts": contrasts, "selected_models": settings,
        "requested_draws": draws, "valid_draws": effective,
        "test_assay_agreement_descriptive": {
            "median_gap_days": float(matched_pairs["gap_days"].median()),
            "p90_gap_days": float(matched_pairs["gap_days"].quantile(.90)),
            "median_nmr_minus_hmo_mg_dl": float(shift.median()),
            "p90_absolute_difference_mg_dl": float(shift.abs().quantile(.90)),
        },
    }


def file_hash(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def evaluate(root, pilot, preflight, draws, *, historical=False):
    qt, _, _ = legacy_modules(pilot)
    hmo, hmo_dictionary = root / BLOOD, root / DICTIONARY
    nmr, nmr_dictionary = root / MEASUREMENTS["nmr"], root / NMR_DICTIONARY
    paths = {name: root / route for name, route in CURRENT.items()}
    sources = [hmo, hmo_dictionary, nmr, nmr_dictionary, *paths.values()]
    fingerprints = {str(p.relative_to(root)): file_hash(p) for p in sources}
    hmo_schema, nmr_schema = (set(pq.read_schema(path).names) for path in (hmo, nmr))
    docs_hmo, docs_nmr = read_dictionary(hmo_dictionary), read_dictionary(nmr_dictionary)
    if not source_is_documented(docs_hmo, hmo_schema):
        raise ValueError("HMO date and provider not documented.")
    anchors = visit_anchors(paths["events"], qt)
    anchors = anchors.loc[anchors["stage"].eq(V1), [PERSON, "visit_day"]]
    demo, _ = v1_demographics(paths, qt)
    results = []
    for analyte, (nmr_task, clinical, ratio) in REGISTERED.items():
        field, = NMR[nmr_task].fields
        dictionary = docs_nmr.get(field, {})
        verified = (
            field in nmr_schema and dictionary.get("units", "").strip().casefold() == "mmol/l"
            and Path(dictionary.get("relative_location", "")).name == nmr.name
            and documented_units(clinical, docs_hmo, hmo_schema)
        )
        references = ((analyte, "hmo"), (nmr_task, "nmr"))
        if not verified:
            suffix = "__historical_hmo_180d" if historical else ""
            results.extend({"task_id": task, "variant_id": f"lipid_matched_assays_{analyte}_test_{reference}{suffix}",
                            "status": "source_or_contract_unavailable", "reason": "unit_or_file_binding_unverified"}
                           for task, reference in references)
            continue
        qualifiers = [x for x in [clinical.field.replace("_float_value", "_categorical_value")] if x in hmo_schema]
        labs = read_labs(hmo, [clinical.field, *qualifiers], qt)
        panel = nmr_rows(nmr, field, NMR[nmr_task], anchors, qt)
        paired = match_labs(labs, clinical, panel, ratio, demo, qt, historical=historical)
        results.extend(score_reference(paired, task, analyte, ref, preflight, draws, historical=historical)
                       for task, ref in references)
    if fingerprints != {str(p.relative_to(root)): file_hash(p) for p in sources}:
        raise ValueError("Input source changed during the run.")
    return {"mode": "preflight" if preflight else "evaluation", "tasks": results, "source_sha256": fingerprints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--source-probe", action="store_true")
    parser.add_argument("--historical-window", action="store_true")
    parser.add_argument("--draws", default=4000, type=int)
    args = parser.parse_args()
    try:
        result = (inspect_sources(args.pheno_root) if args.source_probe else
                  evaluate(args.pheno_root, args.pilot_dir, args.preflight, args.draws,
                           historical=args.historical_window))
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, ValueError, AttributeError, TypeError, ImportError) as error:
        import traceback
        position = " > ".join(f"{f.name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)
                              if Path(f.filename).name == Path(__file__).name)
        parser.error(f"Protected assay adapter failed ({type(error).__name__}, {position}).")


if __name__ == "__main__":
    main()
