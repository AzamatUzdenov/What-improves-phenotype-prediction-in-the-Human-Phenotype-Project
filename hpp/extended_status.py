"""Build conservative HPP clinical-label variants on a Weizmann SGE node."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hpp.curated_status import (
    DICTIONARY,
    LOADER,
    LOADER_SHA256,
    Definition,
    label_table,
    make_spec,
    safe_count,
    verified_dictionary_route,
)
from hpp.scalar import (
    PERSON,
    PHENO,
    ROOT,
    SOURCE_ERRORS,
    V1,
    legacy_modules,
    safe_failure,
    v1_demographics,
)
from methods.cohorts import InputError
from methods.scoring import evaluate_task

LIPIDS = {
    "hyperlipidemia__hypertriglyceridemia": (
        "Hypertriglyceridemia curated phenotype",
        ("Hypertriglyceridemia",), ("Normal Triglycerides",),
    ),
    "hyperlipidemia__hyperlipoproteinemia": (
        "Hyperlipoproteinemia curated phenotype",
        ("Hypercholesterolemia", "High Cholesterol Values", "Controlled Hypercholesterolemia"),
        ("Normal Cholesterol Values", "High Normal"),
    ),
    "hyperlipidemia__combined_hyperlipoproteinemia": (
        "Combined (Mixed) Hyperlipoproteinemia", (True,), (False,),
    ),
}
T2D = Definition(
    "diabetes", "Curated diabetes category", ("diabetes",), ("non-diabetes",),
    ("prediabetes", "low confidence diabetes"),
)
LIPID_SCOPE = Definition(
    "hyperlipidemia", "", ("at least one explicit positive lipid axis",),
    ("all three explicit negative lipid axes",), (),
)
VARIANTS = {
    "hyperlipidemia_status": "frozen_v1_2_complete_lipid_axes",
    "t2d_status": "frozen_v1_2_curated_diabetes_any_type",
}


def lipid_routes(dictionary):
    published = "curated_phenotypes/hyperlipidemia.parquet"
    for field, (description, _, _) in LIPIDS.items():
        records = [row for row in dictionary if row["field_string"] == field]
        if len(records) != 1 or any(records[0][key] != expected for key, expected in {
            "tabular_field_name": field, "description_string": description,
            "relative_location": published,
        }.items()):
            raise InputError("The frozen dictionary does not bind all three exact curated lipid axes.")
    return f"v1.2/{published}", "v1.2/curated_phenotypes/dfs/hyperlipidemia.parquet"


def lipid_labels(path, membership):
    required = [PERSON, "research_stage", *LIPIDS]
    schema = pq.ParquetFile(path).schema_arrow
    if any(schema.names.count(column) != 1 for column in required):
        raise InputError("Frozen lipid axis parquet lacks a required key or curated component.")
    for field, (_, _, controls) in LIPIDS.items():
        dtype = schema.field(field).type
        if pa.types.is_dictionary(dtype):
            dtype = dtype.value_type
        valid = (pa.types.is_boolean(dtype) if isinstance(controls[0], bool)
                 else pa.types.is_string(dtype) or pa.types.is_large_string(dtype))
        if not valid:
            raise InputError("A curated lipid axis is not stored as the required literal text or Boolean type.")

    rows = pq.read_table(path, columns=required).to_pandas(ignore_metadata=True)
    source = rows.loc[rows["research_stage"].eq(V1), [PERSON, *LIPIDS]].copy()
    raw = source[PERSON].astype("string").str.strip()
    normalized = raw.str.lstrip("0")
    if not (raw.str.fullmatch(r"[0-9]+", na=False) & normalized.fillna("").ne("")).all():
        raise InputError("Frozen lipid records include invalid 10K baseline identifiers.")
    id_map = pd.DataFrame({"raw": raw, PERSON: normalized}).drop_duplicates()
    if id_map[PERSON].duplicated().any():
        raise InputError("Frozen lipid records include colliding normalized participant identifiers.")
    source[PERSON] = normalized
    explicit = source.loc[source[PERSON].isin(membership)].drop_duplicates()
    unambiguous = explicit.loc[~explicit[PERSON].duplicated(keep=False)].copy()
    recognized = pd.Series(True, index=unambiguous.index)
    positive = pd.Series(False, index=unambiguous.index)
    for field, (_, cases, controls) in LIPIDS.items():
        cell = unambiguous[field]
        recognized &= cell.isin((*cases, *controls))
        positive |= cell.isin(cases)
    status = unambiguous.loc[recognized, [PERSON]].assign(target=positive.loc[recognized].astype(int))
    return status, {
        "eligible_source_v1_10k_count": safe_count(explicit[PERSON].nunique()),
        "conflicting_profile_count": safe_count(explicit[PERSON].nunique() - len(unambiguous)),
        "v1_incomplete_or_nonbinary_profiles": safe_count(int((~recognized).sum())),
        "explicit_cases": safe_count(int(status["target"].sum())),
        "explicit_controls": safe_count(int(status["target"].eq(0).sum())),
    }


def run(pilot, selected, preflight, draws):
    qt, _, _ = legacy_modules(pilot)
    if hashlib.sha256(LOADER.read_bytes()).hexdigest() != LOADER_SHA256:
        raise InputError("The reviewed LabData loader revision no longer matches the frozen ID contract.")
    dictionary_path = ROOT / DICTIONARY
    dictionary_sha256 = hashlib.sha256(dictionary_path.read_bytes()).hexdigest()
    with dictionary_path.open(newline="", encoding="utf-8-sig") as stream:
        dictionary = list(csv.DictReader(stream))
    paths = {key: ROOT / PHENO[key] for key in ("events", "bmi")}
    events = qt.read_pheno(paths["events"], [])
    membership = set(events.loc[events["stage"].eq(V1), PERSON])
    demographics, bmi_time_field = v1_demographics(paths, qt)

    rows = []
    for task in selected:
        details = {}
        try:
            lipid = task == "hyperlipidemia_status"
            endpoint = LIPID_SCOPE if lipid else T2D
            listed, route = lipid_routes(dictionary) if lipid else verified_dictionary_route(dictionary, endpoint)
            label_path = ROOT / route
            checksum = hashlib.sha256(label_path.read_bytes()).hexdigest()
            if checksum != hashlib.sha256((ROOT / listed).read_bytes()).hexdigest():
                raise InputError("The frozen source is different from the dictionary-listed parquet.")
            if lipid:
                labels, counts = lipid_labels(label_path, membership)
            else:
                labels, _, counts = label_table(label_path, endpoint, membership)
            details = {"label_counts": counts, "label_dictionary_route": listed, "label_source_sha256": checksum}
            spec = make_spec(task, endpoint, route, bmi_time_field)
            spec["variant_id"] = VARIANTS[task]
            if not lipid:
                spec["target_definition"] = "Frozen curated diabetes versus non-diabetes with diabetes type unspecified"
            matched = labels.merge(demographics[[PERSON, "age", "sex", "bmi"]], on=PERSON, validate="one_to_one")
            support = matched["target"].value_counts()
            if any(support.get(value, 0) < 10 for value in (0, 1)):
                raise InputError("Fewer than ten explicit cases or controls remain after the 10K join.")
            result = evaluate_task(matched, spec, preflight=preflight, draws=draws)
        except (*SOURCE_ERRORS, qt.ContractError) as error:
            result = safe_failure(task, VARIANTS[task], error)
        rows.append({**result, **details})
    return {
        "mode": "eligibility_only" if preflight else "common_paired_scoring",
        "scope": "Weizmann frozen v1.2 V1 clinical status variants",
        "data_dictionary": DICTIONARY,
        "data_dictionary_sha256": dictionary_sha256,
        "labdata_curated_loader_sha256": LOADER_SHA256,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", required=True, choices=tuple(VARIANTS))
    parser.add_argument("--draws", type=int, default=1000)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not os.getenv("JOB_ID"):
        parser.error("Submit the adapter on an approved Weizmann SGE compute node.")
    selected = tuple(dict.fromkeys(args.task))
    result = run(args.pilot_dir.resolve(), selected, args.preflight, args.draws)
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
