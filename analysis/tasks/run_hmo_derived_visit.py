"""Run V1 derived eGFR, FIB-3, FIB-4, FLI and glucose–triglyceride variants from HMO rows."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from run_hmo_visit_matrix import (
    BLOOD,
    CURRENT,
    DICTIONARY,
    NAMESPACE,
    PERSON,
    ROOT,
    SOURCE_ERRORS,
    V1,
    WINDOW,
    Endpoint,
    assessed,
    documented_units,
    fingerprint,
    legacy_modules,
    local_days,
    read_dictionary,
    read_labs,
    safe_failure,
    source_is_documented,
    spec_for,
    v1_demographics,
    visit_anchors,
)

CREATININE = Endpoint("bt__creatinine_float_value", 0.1, 30, "mg/dL", "Creatinine")
AST = Endpoint("bt__ast_float_value", 1, 2000, "U/L", "AST")
ALT = Endpoint("bt__alt_float_value", 1, 2000, "U/L", "ALT")
PLATELETS = Endpoint("bt__platelets_float_value", 1, 1500, "k/uL", "Platelets")
TRIGLYCERIDES = Endpoint("bt__triglycerides_float_value", 20, 1500, "mg/dL", "Triglycerides")
GLUCOSE = Endpoint("bt__glucose_float_value", 40, 400, "mg/dL", "Glucose")
GGT = Endpoint("bt__ggt_float_value", 1, 2000, "U/L", "Gamma-glutamyl transferase")
FIB_COMPONENTS = (AST, ALT, PLATELETS)
COMPONENTS = {
    "egfr": (CREATININE,), "fib3": FIB_COMPONENTS, "fib4": FIB_COMPONENTS, "fli": (TRIGLYCERIDES, GGT),
    "tyg": (GLUCOSE, TRIGLYCERIDES),
}
PANEL = {
    "egfr": ["bmi"], "fib3": ["sex", "bmi"], "fib4": ["sex", "bmi"], "fli": ["age", "sex"],
    "tyg": ["age", "sex", "bmi"],
}
VARIANT = {
    "egfr": "hmo_ckd_epi_2021_v1_nearest_30d",
    "fib3": "hmo_fib3_v1_shared_draw_nearest_30d",
    "fib4": "hmo_fib4_v1_shared_draw_nearest_30d",
    "fli": "hmo_fli_v1_aligned_anthropometry_30d",
    "tyg": "hmo_v1_same_export_row_tyg_fasting_unverified",
}
DEFINITION = {
    "egfr": "Race-free 2021 CKD-EPI creatinine equation; V1 event age, verified sex and HMO creatinine; 10–150 mL/min/1.73 m².",
    "fib3": "PhenoBench FIB-3, AST/(platelets × sqrt(ALT)); 0.001–1.0, joint FIB-3/FIB-4 eligibility.",
    "fib4": "FIB-4, V1 event age × AST/(platelets × sqrt(ALT)); 0.1–10.0, joint FIB-3/FIB-4 eligibility.",
    "fli": "Bedogni FLI 0–100 using HMO triglycerides and GGT, and directly measured V1 BMI and waist.",
    "tyg": (
        "Natural log of glucose × triglycerides / 2 from the same dated HMO export row. "
        "Glucose 40–400 mg/dL, triglycerides 20–1500 mg/dL and result 6–13. "
        "Specimen identity and fasting status are unverified."
    ),
}
FROZEN_EVENTS = "v1.2/events/events.parquet"
FROZEN_EVENTS_DICTIONARY = "v1.2/events/metadata/events_data_dictionary.csv"
FROZEN_CODING = "v1.2/metadata/coding_mapping.csv"
SEX_CODE = "9"
SEX_LABELS = {"0": "female", "1": "male"}
NIDDK_EGFR = ("https://www.niddk.nih.gov/research-funding/research-programs/"
              "kidney-clinical-research-epidemiology/laboratory/glomerular-filtration-rate-equations/adults")
BEDOGNI_FLI = "https://doi.org/10.1186/1471-230X-6-33"
ANTHRO_DICTIONARY = "anthropometrics/10k/2-anthropometrics_data_dictionary.csv"
ANTHRO_DATE = "collection_date"
WAIST = "waist_circumference"


def qualifier(component):
    return component.field.replace("_float_value", "_categorical_value")


def nearest_unambiguous(relevant, v1, day_column):
    relevant = relevant.drop_duplicates().merge(v1, on=PERSON, validate="many_to_one")
    distance = (relevant[day_column] - relevant["visit_day"]).abs()
    closest = distance.groupby(relevant[PERSON]).transform("min")
    nearest = relevant.loc[distance.le(WINDOW) & distance.eq(closest)]
    return nearest.loc[~nearest.duplicated(PERSON, keep=False)]


def nearest_complete(labs, v1, components):
    fields = [part.field for part in components]
    numbers = labs[fields].apply(pd.to_numeric, errors="coerce")
    valid = labs["lab_day"].notna()
    for part in components:
        valid &= numbers[part.field].between(part.low, part.high)
        flag_field = qualifier(part)
        if flag_field in labs:
            flag = labs[flag_field].astype("string").str.strip()
            valid &= flag.isna() | flag.eq("")
    # All component values originate in the same exported HMO row.
    relevant = labs.loc[valid, [PERSON, "lab_day", "provider"]].join(numbers.loc[valid])
    return nearest_unambiguous(relevant, v1, "lab_day")


def metadata_sex_mapping(dictionary_path, coding_path):
    with dictionary_path.open(encoding="utf-8-sig", newline="") as stream:
        entries = [row["data_coding"] for row in csv.DictReader(stream) if row["tabular_field_name"] == "sex"
                   and row["relative_location"] == "events/events.parquet"]
    if entries != [SEX_CODE]:
        raise ValueError("The frozen event dictionary does not bind its sex coding.")
    with coding_path.open(encoding="utf-8-sig", newline="") as stream:
        values = [(row["coding"], row["english"].strip().casefold()) for row in csv.DictReader(stream)
                  if row["code_number"] == SEX_CODE]
    if len(values) != len(SEX_LABELS) or dict(values) != SEX_LABELS:
        raise ValueError("The frozen event sex coding has changed.")
    return dict(values)


def verified_event_sex(frame, root, qt, track):
    current = frame["sex"].astype("string").str.strip().str.casefold()
    labels = current.where(current.isin(SEX_LABELS.values()))
    codes = current.isin(SEX_LABELS)
    if not codes.any():
        return labels
    archive_paths = [root / entry for entry in (FROZEN_EVENTS, FROZEN_EVENTS_DICTIONARY, FROZEN_CODING)]
    if not all(track(path) for path in archive_paths):
        raise ValueError("Frozen source needed to validate numeric V1 sex is unavailable.")
    archive, dictionary, coding = archive_paths
    mapping = metadata_sex_mapping(dictionary, coding)
    frozen = qt.read_pheno(archive, ["research_stage_date", "sex"])
    frozen = frozen.loc[frozen["stage"].eq(V1)].copy()
    frozen["visit_day"] = local_days(frozen["research_stage_date"], qt)
    decoded = frozen["sex"].astype("string").str.strip().str.casefold().replace(mapping)
    frozen["decoded_sex"] = decoded.where(decoded.isin(mapping.values()))
    frozen = qt.stable_rows(frozen, ["visit_day", "decoded_sex"])
    same_date = frame[[PERSON, "visit_day"]].merge(
        frozen, on=[PERSON, "visit_day"], how="left", validate="one_to_one",
    )
    confirmed = same_date.set_index(PERSON)["decoded_sex"]
    archived = frame[PERSON].map(confirmed)
    recovered = current.map(mapping)
    agrees = codes & recovered.eq(archived).fillna(False)
    return labels.where(~agrees, recovered)


def ckd_epi_2021(creatinine, age, sex):
    female = sex.eq("female").to_numpy(dtype=bool, na_value=False)
    ratio = creatinine / np.where(female, 0.7, 0.9)
    value = (142 * np.minimum(ratio, 1) ** np.where(female, -0.241, -0.302)
             * np.maximum(ratio, 1) ** -1.2 * 0.9938 ** age * np.where(female, 1.012, 1.0))
    return value.where(age.between(18, 100) & sex.isin(SEX_LABELS.values()))


def fli_value(tg, ggt, bmi, waist):
    logit = 0.953 * np.log(tg) + 0.139 * bmi + 0.718 * np.log(ggt) + 0.053 * waist - 15.745
    return 100 / (1 + np.exp(-logit))


def prepared_fli(labs, anchors, demo, root, qt, track):
    dictionary, anthro = root / ANTHRO_DICTIONARY, root / CURRENT["bmi"]
    if not track(dictionary):
        raise ValueError("The 10K anthropometry dictionary is unavailable.")
    source = read_dictionary(dictionary)
    schema = set(pq.read_schema(anthro).names)
    expected = {
        "bmi": ("continuous", "kg/m2", "Body mass index (BMI)"),
        WAIST: ("integer", "cm", "Waist circumference"),
        ANTHRO_DATE: ("time", "time", "Collection date (YYYY-MM-DD)"),
    }
    for field, (kind, unit, description) in expected.items():
        observed = source.get(field, {})
        if (field not in schema or observed.get("relative_location") != anthro.name
                or observed.get("value_type", "").casefold() != kind
                or observed.get("units", "").casefold() != unit
                or observed.get("description_string") != description):
            raise ValueError("Direct BMI, waist or date is unmatched to the live anthropometry dictionary.")

    raw = qt.read_pheno(anthro, [ANTHRO_DATE, "bmi", WAIST])
    body = raw.loc[raw["stage"].eq(V1)].copy()
    body["anthro_day"] = local_days(body[ANTHRO_DATE], qt)
    body[["bmi", WAIST]] = body[["bmi", WAIST]].apply(pd.to_numeric, errors="coerce")
    valid = body["anthro_day"].notna() & body["bmi"].between(10, 100) & body[WAIST].between(50, 200)
    body = nearest_unambiguous(body.loc[valid, [PERSON, "anthro_day", "bmi", WAIST]], anchors, "anthro_day")
    blood = nearest_complete(labs, anchors, COMPONENTS["fli"])
    joined = blood.merge(body[[PERSON, "visit_day", "anthro_day", "bmi", WAIST]],
                         on=[PERSON, "visit_day"], validate="one_to_one")
    gap = (joined["lab_day"] - joined["anthro_day"]).abs()
    aligned = joined.loc[gap.le(WINDOW)].merge(
        demo[[PERSON, "age", "sex", "anchor"]], on=PERSON, validate="one_to_one",
    )
    aligned = aligned.loc[local_days(aligned["anchor"], qt).eq(aligned["visit_day"])].copy()
    value = fli_value(aligned[TRIGLYCERIDES.field], aligned[GGT.field], aligned["bmi"], aligned[WAIST])
    target = aligned[[PERSON, *PANEL["fli"]]].assign(target=value.where(value.between(0, 100)))
    counts = {
        "unique_nearest_hmo_rows": int(len(blood)),
        "unique_nearest_anthropometry_rows": int(len(body)),
        "shared_v1_participant_rows": int(len(joined)),
        "eligible_after_gap_and_event_check": int(len(target)),
        "eligible_target_values": int(target["target"].notna().sum()),
    }
    return target, counts


def prepared_targets(tasks, labs, anchors, demo, root, qt, track):
    frames, qc = {}, {}
    for grouped, components in (
        ({"egfr"}, (CREATININE,)), ({"fib3", "fib4"}, FIB_COMPONENTS), ({"tyg"}, COMPONENTS["tyg"]),
    ):
        selected = grouped.intersection(tasks)
        if not selected:
            continue
        nearest = nearest_complete(labs, anchors, components)
        population = nearest.merge(demo, on=PERSON, how="inner", validate="one_to_one")
        population = population.loc[local_days(population["anchor"], qt).eq(population["visit_day"])].copy()
        usage = {"unique_nearest_hmo_rows": int(len(nearest)), "verified_v1_event_links": int(len(population))}
        try:
            if grouped == {"egfr"}:
                sex = verified_event_sex(population, root, qt, track)
                value = ckd_epi_2021(population[CREATININE.field], population["age"], sex)
                outcomes = {"egfr": value.where(value.between(10, 150))}
            elif grouped == {"tyg"}:
                value = np.log(population[GLUCOSE.field] * population[TRIGLYCERIDES.field] / 2)
                outcomes = {"tyg": value.where(value.between(6, 13))}
            else:
                fib3 = population[AST.field] / (population[PLATELETS.field] * np.sqrt(population[ALT.field]))
                fib4 = population["age"] * fib3
                eligible = fib3.between(.001, 1) & fib4.between(.1, 10)
                outcomes = {"fib3": fib3.where(eligible), "fib4": fib4.where(eligible)}
        except SOURCE_ERRORS as error:
            for task in selected:
                qc[task] = {"error_type": type(error).__name__, **usage}
            continue
        for task in selected:
            target = outcomes[task]
            frames[task] = population[[PERSON, *PANEL[task]]].assign(target=target)
            qc[task] = {**usage, "eligible_target_values": int(target.notna().sum())}
    if "fli" in tasks:
        try:
            frames["fli"], qc["fli"] = prepared_fli(labs, anchors, demo, root, qt, track)
        except SOURCE_ERRORS as error:
            qc["fli"] = {"error_type": type(error).__name__}
    return frames, qc


def run(root, pilot, selected, preflight, draws):
    tasks = [task for task in COMPONENTS if not selected or task in selected]
    qt, _, _ = legacy_modules(pilot)
    paths = {name: root / relative for name, relative in CURRENT.items()}
    table, dictionary_path = root / BLOOD, root / DICTIONARY
    fingerprints, snapshots, rows = {}, {}, []

    def track(path):
        return fingerprint(path, qt, fingerprints, snapshots)

    sources_bound = all([track(path) for path in (table, dictionary_path, *paths.values())])
    schema = set(pq.read_schema(table).names) if sources_bound else set()
    dictionary = read_dictionary(dictionary_path) if sources_bound else {}
    if not sources_bound or not source_is_documented(dictionary, schema):
        eligible, reason = [], "HMO source, provider field or acquisition date contract unavailable."
    else:
        eligible = [task for task in tasks if all(documented_units(part, dictionary, schema)
                                                 for part in COMPONENTS[task])]
        reason = "A formula component or its matching live export units are unavailable."
    rows.extend({"task_id": task, "variant_id": VARIANT[task], "status": "source_or_contract_unavailable",
                 "reason": reason} for task in tasks if task not in eligible)
    if eligible:
        fields = {field for task in eligible for part in COMPONENTS[task]
                  for field in (part.field, qualifier(part)) if field in schema}
        labs = read_labs(table, sorted(fields), qt)
        anchors = visit_anchors(paths["events"], qt)
        demo, _ = v1_demographics(paths, qt)
        frames, qc = prepared_targets(eligible, labs, anchors.loc[anchors["stage"].eq(V1)], demo, root, qt, track)
        for task in eligible:
            if task not in frames:
                rows.append({"task_id": task, "variant_id": VARIANT[task], "status": "source_or_contract_unavailable",
                             "reason": "Target formula or eligibility contract unavailable.", "cohort_qc": qc[task]})
                continue
            field_names = ",".join(part.field for part in COMPONENTS[task])
            route = f"{BLOOD}:{field_names}"
            time_policy = "Nearest unique complete HMO row within ±30 local days of the V1 event."
            if task == "fli":
                route += f" + {CURRENT['bmi']}:bmi,{WAIST}"
                time_policy += (" Nearest complete same-row V1 anthropometry within the same window. "
                                "HMO to anthropometry gap at most 30 days; historical recovery.")
            spec = spec_for(
                task, VARIANT[task], DEFINITION[task], route,
                "V1 contemporaneous recovery", relation="variant", base=PANEL[task],
                time_policy=time_policy,
            )
            spec["source_release"] = "Current 10K HMO export; derived formula variant"
            if task == "fib3":
                spec["reference_track"] = spec["reference_track"].replace("/fib3.md", "/fib4.md")
            formula_reference = {"egfr": NIDDK_EGFR, "fli": BEDOGNI_FLI}.get(task, spec["reference_track"])
            limitation = {
                "egfr": "IDMS traceability of this HMO creatinine export is undocumented.",
                "fli": "HMO assay harmonization and fasting are unverified. The time link is at calendar-day resolution.",
                "tyg": ("The current HMO export is distinct from the benchmark's pinned Weizmann route. "
                        "An exported row does not establish a shared draw, fasting or an insulin resistance measure."),
            }.get(task, "The PhenoBench source audit identified HMO platelet parser disagreement.")
            try:
                rows.append(assessed(frames[task], spec, preflight, draws, cohort_qc=qc[task],
                                     categorical_qualifiers_excluded=sorted(
                                         qualifier(part) for part in COMPONENTS[task] if qualifier(part) in fields),
                                     formula_reference=formula_reference, source_limitation=limitation))
            except SOURCE_ERRORS as error:
                rows.append(safe_failure(task, VARIANT[task], error))

    for path, previous in snapshots.items():
        state = path.stat()
        if previous != (state.st_size, state.st_mtime_ns, state.st_dev, state.st_ino):
            raise ValueError("A fingerprinted source changed during execution.")
    return {"mode": "eligibility" if preflight else "evaluation", "split_namespace": NAMESPACE,
            "scope": "V1 HMO-derived clinical-score variants", "aggregate_only": True,
            "sources": {str(path): value for path, value in fingerprints.items()},
            "status_counts": dict(Counter(row["status"] for row in rows)), "tasks": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", choices=sorted(COMPONENTS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID", "").isdigit():
        parser.error("Run on an authorized laboratory SGE compute node.")
    os.umask(0o077)
    try:
        report = run(args.pheno_root, args.pilot_dir, args.task, args.preflight, args.draws)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except SOURCE_ERRORS as error:
        parser.error(f"HMO-derived run stopped ({type(error).__name__}); no person-level data emitted.")


if __name__ == "__main__":
    main()
