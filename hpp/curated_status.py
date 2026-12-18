"""Build and evaluate frozen Weizmann HPP clinical-status variants on the lab cluster."""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hpp.scalar import (
    PERSON,
    PHENO,
    ROOT,
    SOURCE_ERRORS,
    V1,
    legacy_modules,
    safe_failure,
    spec_for,
    v1_demographics,
)
from methods.cohorts import InputError
from methods.scoring import evaluate_task

VARIANT = "frozen_v1_2_same_visit_v1"
CURATED_DIR = "curated_phenotypes"
DICTIONARY = f"v1.2/{CURATED_DIR}/metadata/curated_phenotypes_data_dictionary.csv"
LOADER = Path(os.environ["LAB_LOADERS"]) / "CuratedPhenotypeLoader.py"
LOADER_SHA256 = "8aa6ef8c924b384b11126ee3cdfec3866840b837ed2aba4f503651a239ad5c8c"


@dataclass(frozen=True)
class Definition:
    table: str
    source_description: str
    cases: tuple[str, ...]
    controls: tuple[str, ...]
    excluded: tuple[str, ...]
    use_bmi: bool = True

    @property
    def field(self):
        return self.table + "__curated_phenotype"


TASKS = {
    "fatty_liver_disease_status": Definition(
        "mafld", "Curated NAFLD phenotype", ("MAFLD/NASH",), ("Normal liver",),
        ("Suspected MAFLD/NASH / Intermediate risk",),
    ),
    "hypertension_status": Definition(
        "hypertension", "Curated hypertension category", ("Hypertension",), ("Non hypertensive",),
        ("High BP without diagnosis of hypertension", "Suspected hypertension"),
    ),
    "prediabetes_status": Definition(
        "diabetes", "Curated diabetes category", ("prediabetes",), ("non-diabetes",),
        ("diabetes", "low confidence diabetes"),
    ),
    "obesity_status": Definition(
        "bmi", "Curated BMI category", ("Obese", "Severe obesity"), ("Normal", "Overweight"),
        ("Underweight",), use_bmi=False,
    ),
}


def label_table(path, endpoint, membership):
    schema = pq.ParquetFile(path).schema_arrow
    required = [PERSON, "research_stage", endpoint.field]
    if any(schema.names.count(column) != 1 for column in required):
        raise InputError("Frozen label must carry an explicit stage, participant and exact target field.")
    dtype = schema.field(endpoint.field).type
    if pa.types.is_dictionary(dtype):
        dtype = dtype.value_type
    if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        raise InputError("Frozen label is not a string or string-valued dictionary.")
    source = pq.read_table(path, columns=required).to_pandas(ignore_metadata=True)
    visit = source.loc[source["research_stage"].eq(V1), [PERSON, endpoint.field]].copy()
    identifiers = visit[PERSON].astype("string").str.strip()
    normalized = identifiers.str.lstrip("0")
    if not (identifiers.str.fullmatch(r"[0-9]+", na=False) & normalized.fillna("").ne("")).all():
        raise InputError("Frozen label contains unsupported 10K identifiers at the baseline stage.")
    mapping_ids = pd.DataFrame({"raw": identifiers, PERSON: normalized}).drop_duplicates()
    if mapping_ids[PERSON].duplicated().any():
        raise InputError("Distinct frozen label identifiers become ambiguous under 10K normalization.")
    visit[PERSON] = normalized
    all_v1 = int(visit[PERSON].nunique())
    visit = visit.loc[visit[PERSON].isin(membership)].copy()
    visit[endpoint.field] = visit[endpoint.field].astype("string")

    # Reject records that disagree for a person before making the binary map.
    distinct = visit.drop_duplicates()
    ambiguous = distinct[PERSON].duplicated(keep=False)
    distinct = distinct.loc[~ambiguous]
    label = distinct[endpoint.field]
    mapping = dict.fromkeys(endpoint.cases, 1) | dict.fromkeys(endpoint.controls, 0)
    target = label.map(mapping)
    eligible = distinct[[PERSON]].assign(target=target).dropna(subset=["target"])
    counts = {
        "source_v1_participants_before_membership_check": safe_count(all_v1),
        "source_v1_10k_participants": safe_count(visit[PERSON].nunique()),
        "ambiguous_v1_participants": safe_count(int(visit[PERSON].nunique() - len(distinct))),
        "v1_explicit_case_participants": safe_count(int(target.eq(1).sum())),
        "v1_explicit_control_participants": safe_count(int(target.eq(0).sum())),
        "v1_documented_excluded_participants": safe_count(int(label.isin(endpoint.excluded).sum())),
        "v1_missing_label_participants": safe_count(int(label.isna().sum())),
        "v1_other_nonmissing_label_participants": safe_count(int((target.isna() & label.notna()
                                                                  & ~label.isin(endpoint.excluded)).sum())),
    }
    return eligible, str(dtype), counts


def verified_dictionary_route(dictionary, endpoint):
    records = [row for row in dictionary if row["field_string"] == endpoint.field]
    route = f"{CURATED_DIR}/{endpoint.table}.parquet"
    if len(records) != 1 or records[0]["tabular_field_name"] != endpoint.field:
        raise InputError("Expected target field is missing or duplicated in the frozen data dictionary.")
    if records[0]["description_string"] != endpoint.source_description or records[0]["relative_location"] != route:
        raise InputError("Frozen data dictionary does not bind the expected curated definition and source path.")
    return f"v1.2/{route}", f"v1.2/{CURATED_DIR}/dfs/{endpoint.table}.parquet"


def safe_count(value):
    return value if value == 0 or value >= 10 else "<10"


def age_sex(path, qt):
    data = qt.read_pheno(path, ["research_stage_date", "age_at_research_stage", "sex"])
    data = data.loc[data["stage"].eq(V1)].rename(columns={"age_at_research_stage": "age"})
    data["anchor"] = qt.timestamp(data["research_stage_date"])
    data["age"] = pd.to_numeric(data["age"], errors="coerce").where(lambda value: value.between(18, 100))
    data["sex"] = data["sex"].astype("string").str.strip().replace("", pd.NA)
    return qt.stable_rows(data, ["anchor", "age", "sex"])[[PERSON, "age", "sex"]]


def make_spec(task, endpoint, label_route, bmi_time_field):
    routes = [label_route, PHENO["events"]]
    time_policy = "V1 10K stage only; curated-label observation date unavailable; cross-sectional discrimination"
    if endpoint.use_bmi:
        routes.append(PHENO["bmi"])
        time_policy += f"; same-stage BMI dated by {bmi_time_field} within 30 days of the V1 anchor"
    spec = spec_for(
        task, VARIANT, f"{', '.join(endpoint.cases)} versus {', '.join(endpoint.controls)}",
        " + ".join(routes), "V1 same-visit curated status discrimination", relation="variant",
        base=("age", "sex"), added=("bmi",) if endpoint.use_bmi else (), time_policy=time_policy,
    )
    spec.update({
        "kind": "binary",
        "source_release": "Weizmann Pheno frozen v1.2 curated-label snapshot; live 10K V1 demographics",
        "minimum_class_n": 10,
    })
    return spec


def run(pheno_root, pilot, selected, preflight, draws):
    qt, _, _ = legacy_modules(pilot)
    paths = {key: pheno_root / PHENO[key] for key in ("events", "bmi")}
    loader_sha256 = hashlib.sha256(LOADER.read_bytes()).hexdigest()
    if loader_sha256 != LOADER_SHA256:
        raise InputError("The reviewed LabData curated-loader revision has changed; rebind the 10K ID contract.")
    source_dictionary = pheno_root / DICTIONARY
    dictionary_sha256 = hashlib.sha256(source_dictionary.read_bytes()).hexdigest()
    with source_dictionary.open(newline="", encoding="utf-8-sig") as stream:
        dictionary = list(csv.DictReader(stream))
    events = qt.read_pheno(paths["events"], [])
    membership = set(events.loc[events["stage"].eq(V1), PERSON])
    if not membership:
        raise InputError("No explicitly staged 10K identifiers in the baseline events registry.")
    benchmarks = {}
    rows = []
    for task in selected:
        endpoint = TASKS[task]
        details = {}
        try:
            documented_route, route = verified_dictionary_route(dictionary, endpoint)
            label_path = pheno_root / route
            file_info = label_path.stat()
            label_sha256 = hashlib.sha256(label_path.read_bytes()).hexdigest()
            documented_sha256 = hashlib.sha256((pheno_root / documented_route).read_bytes()).hexdigest()
            if label_sha256 != documented_sha256:
                raise InputError("The frozen loader parquet differs from the dictionary-declared original.")
            labels, dtype, counts = label_table(label_path, endpoint, membership)
            after = label_path.stat()
            if (after.st_size, after.st_mtime_ns) != (file_info.st_size, file_info.st_mtime_ns):
                raise InputError("The frozen label source changed during the read.")
            details = {
                "label_dictionary_route": documented_route,
                "label_storage_value_type": dtype,
                "label_counts": counts,
                "label_source_bytes": file_info.st_size,
                "label_source_mtime_ns": file_info.st_mtime_ns,
                "label_source_sha256": label_sha256,
            }
            if endpoint.use_bmi not in benchmarks:
                if endpoint.use_bmi:
                    benchmarks[True] = v1_demographics(paths, qt)
                else:
                    benchmarks[False] = age_sex(paths["events"], qt), None
            demographics, bmi_time_field = benchmarks[endpoint.use_bmi]
            spec = make_spec(task, endpoint, route, bmi_time_field)
            features = spec["baseline_features"] + spec["added_features"]
            joined = labels.merge(demographics[[PERSON, *features]], on=PERSON, validate="one_to_one")
            details["participants_linked_to_v1_demographics"] = safe_count(len(joined))
            case_counts = joined["target"].value_counts()
            if any(case_counts.get(group, 0) < 10 for group in (0, 1)):
                raise InputError("Fewer than ten participants in at least one explicit class after the 10K join.")
            result = evaluate_task(joined, spec, preflight=preflight, draws=draws)
        except (*SOURCE_ERRORS, qt.ContractError) as error:
            result = safe_failure(task, VARIANT, error)
        rows.append({**result, **details})
    return {
        "scope": "Authorized Weizmann 10K frozen v1.2 curated binary status variants",
        "mode": "eligibility_only" if preflight else "common_paired_scoring",
        "data_dictionary": DICTIONARY,
        "data_dictionary_sha256": dictionary_sha256,
        "labdata_curated_loader_sha256": loader_sha256,
        "identity_bridge": "LabData 10K numeric identifier convention; explicit 10K V1 membership in live events",
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", choices=tuple(TASKS))
    parser.add_argument("--draws", type=int, default=1000)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not os.getenv("JOB_ID"):
        parser.error("Submit this adapter on an approved Weizmann SGE compute node.")
    selected = tuple(dict.fromkeys(args.task)) if args.task else tuple(TASKS)
    result = run(ROOT, args.pilot_dir.resolve(), selected, args.preflight, args.draws)
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
