"""Evaluate the native numeric frozen FPG field on an approved Weizmann node."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hpp.curated_status import DICTIONARY, LOADER, LOADER_SHA256, safe_count
from hpp.scalar import (
    PERSON,
    PHENO,
    ROOT,
    V1,
    legacy_modules,
    spec_for,
    v1_demographics,
)
from methods.cohorts import InputError, normalize_spec, prepare
from methods.scoring import evaluate_task

TASK = "fpg"
VARIANT = "frozen_v1_2_stage_associated_fpg_native_scale"
FIELD = "diabetes__bloodtest_fpg"
LISTED = "curated_phenotypes/diabetes.parquet"
ROUTE = "v1.2/curated_phenotypes/dfs/diabetes.parquet"
DESCRIPTION = "Fasting plasma glucose (FPG) blood test"


def load_target(membership):
    dictionary = ROOT / DICTIONARY
    with dictionary.open(newline="", encoding="utf-8-sig") as stream:
        matches = [row for row in csv.DictReader(stream) if row["tabular_field_name"] == FIELD]
    expected = {"description_string": DESCRIPTION, "relative_location": LISTED, "field_string": FIELD}
    if len(matches) != 1 or any(matches[0][name] != value for name, value in expected.items()):
        raise InputError("The frozen dictionary does not identify the expected FPG blood-test field.")
    path = ROOT / ROUTE
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != hashlib.sha256((ROOT / "v1.2" / LISTED).read_bytes()).hexdigest():
        raise InputError("The frozen FPG parquet differs from the dictionary-listed file.")
    before = path.stat()
    required = [PERSON, "research_stage", FIELD]
    schema = pq.ParquetFile(path).schema_arrow
    if any(schema.names.count(name) != 1 for name in required) or not pa.types.is_float64(schema.field(FIELD).type):
        raise InputError("Frozen FPG requires the literal numeric field and explicit visit keys.")
    data = pq.read_table(path, columns=required).to_pandas(ignore_metadata=True)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise InputError("The frozen FPG source changed during the read.")
    visit = data.loc[data["research_stage"].eq(V1), [PERSON, FIELD]].copy()
    raw = visit[PERSON].astype("string").str.strip()
    normalized = raw.str.lstrip("0")
    valid = raw.str.fullmatch(r"[0-9]+", na=False) & normalized.fillna("").ne("")
    ids = pd.DataFrame({"raw": raw, PERSON: normalized}).drop_duplicates()
    if not valid.all() or ids[PERSON].duplicated().any():
        raise InputError("Ambiguous or unsupported frozen 10K V1 identifiers.")
    visit[PERSON] = normalized
    linked = visit.loc[visit[PERSON].isin(membership)]
    finite_positive = linked[FIELD].where(np.isfinite(linked[FIELD]) & linked[FIELD].gt(0))
    values = linked[[PERSON]].assign(target=finite_positive).drop_duplicates()
    unambiguous = values.loc[~values[PERSON].duplicated(keep=False)]
    observed = unambiguous.dropna(subset=["target"])
    return observed, {
        "observed_finite_positive_unique_10k_v1_participants": safe_count(len(observed)),
        "10k_v1_source_participants": safe_count(linked[PERSON].nunique()),
        "ambiguous_10k_v1_participants": safe_count(linked[PERSON].nunique() - len(unambiguous)),
        "source_value_distinct_count": safe_count(observed["target"].nunique()),
        "source_parquet_sha256": digest,
        "source_dictionary_sha256": hashlib.sha256(dictionary.read_bytes()).hexdigest(),
    }


def numeric_support(table, spec):
    _, _, panels, categories, dates, carry = normalize_spec(spec)
    _, cohorts, _, _ = prepare(table, spec, panels, categories, dates, carry)
    counts = {}
    supported = True
    distinct_together = set()
    for role, cohort in cohorts.items():
        values = cohort["target"]
        distinct = values.nunique()
        distinct_together.update(values.unique())
        largest_share = float(values.value_counts(normalize=True).max()) if len(values) else None
        counts[role] = {
            "distinct_native_values": safe_count(distinct),
            "largest_value_share": round(largest_share, 3) if largest_share is not None and len(values) >= 30 else None,
        }
        supported = supported and distinct >= 10 and largest_share < 0.50
    return supported and len(distinct_together) >= 20, counts


def run(pilot, preflight, draws):
    if hashlib.sha256(LOADER.read_bytes()).hexdigest() != LOADER_SHA256:
        raise InputError("The frozen curated loader revision has changed; rebind the 10K ID contract.")
    qt, _, _ = legacy_modules(pilot)
    paths = {key: ROOT / PHENO[key] for key in ("events", "bmi")}
    events = qt.read_pheno(paths["events"], [])
    membership = set(events.loc[events["stage"].eq(V1), PERSON])
    targets, details = load_target(membership)
    demographics, bmi_time_field = v1_demographics(paths, qt)
    matched = targets.merge(demographics[[PERSON, "age", "sex", "bmi"]], on=PERSON, validate="one_to_one")
    spec = spec_for(
        TASK, VARIANT, "Archived fasting plasma glucose blood-test values, native units undocumented",
        f"{ROUTE} + {PHENO['events']} + {PHENO['bmi']}", "V1 stage-associated archived laboratory field",
        relation="variant", base=("age", "sex"), added=("bmi",),
        time_policy=f"FPG curated snapshot assigned to V1; lab date absent; {bmi_time_field} BMI within 30 days of V1",
    )
    spec["source_release"] = "Weizmann frozen Pheno v1.2 diabetes supporting lab field; live V1 demographics"
    details_desc = {"target_units": "undocumented native scale",
                    "preflight_support_rule": "At least 20 distinct common values and 10 per split; no split mode share >=0.50"}
    eligibility = evaluate_task(matched, spec, preflight=True, draws=draws)
    if eligibility["status"] == "preflight_ready":
        supported, counts = numeric_support(matched, spec)
        details_desc["matched_numeric_support"] = counts
        if supported and not preflight:
            eligibility = evaluate_task(matched, spec, preflight=False, draws=draws)
        elif not supported:
            eligibility["status"] = "insufficient_numeric_support"
            eligibility["reason"] = "The stage-associated FPG field did not clear the numeric concentration screen."
    for metrics in eligibility.get("scores", {}).values():
        metrics.pop("mae", None)
        metrics.pop("rmse", None)
    return {"scope": "Weizmann frozen v1.2 native FPG variant",
            "mode": "eligibility_only" if preflight else "common_paired_scoring",
            "rows": [{**eligibility, **details_desc, **details}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=1000)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not os.getenv("JOB_ID"):
        parser.error("Submit the adapter on an approved Weizmann SGE compute node.")
    result = run(args.pilot_dir.resolve(), args.preflight, args.draws)
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
