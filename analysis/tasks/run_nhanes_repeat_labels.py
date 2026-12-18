"""Load the NHANES examination tables and align repeat blood pressure readings."""

import hashlib

import pandas as pd
from repeat_labels import READINGS

CDC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
DATA_USE = "https://www.cdc.gov/nchs/policy/data-user-agreement.html"
FEATURES = ["age", "sex", "bmi"]
MARGIN = 0.02


def source_receipt(root, year, name):
    path = root / f"{name}.xpt"
    payload = path.read_bytes()
    if not payload.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"):
        raise ValueError("Expected a CDC SAS transport file.")
    return path, {
        "file": path.name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        "source": f"{CDC}/{year}/DataFiles/{name}.xpt",
        "codebook": f"{CDC}/{year}/DataFiles/{name}.htm",
    }


CYCLES = {"development": (2009, "F", 6), "test": (2011, "G", 7)}
SOURCE_COLUMNS = {
    "DEMO": ["SEQN", "SDDSRVYR", "RIDSTATR", "RIDAGEYR", "RIAGENDR"],
    "BMX": ["SEQN", "BMXBMI"],
    "BPX": ["SEQN", "BPXSY1", "BPXSY2", "BPXDI1", "BPXDI2"],
}
ENDPOINTS = {
    "sbp": (("BPXSY1", "BPXSY2"), 60, 300),
    "dbp": (("BPXDI1", "BPXDI2"), 10, 180),
}
SPLIT_NAMESPACE = "phenobench-sbp-reading-budget-2009-development-2011-test-v1"
VARIANT = "nhanes_first_two_sbp_reading_budget_f_to_g"
RELEASE = "CDC NHANES 2009–2010 (development) and 2011–2012 (external test)"


def load_cycle(root, role):
    year, suffix, release = CYCLES[role]
    tables, receipts = {}, {}
    for stem, fields in SOURCE_COLUMNS.items():
        name = f"{stem}_{suffix}"
        path, receipts[name] = source_receipt(root, year, name)
        frame = pd.read_sas(path, format="xport")[fields]
        key = frame["SEQN"]
        if not len(frame) or not (key.ge(1) & key.mod(1).eq(0)).all() or key.duplicated().any():
            raise ValueError("Expected nonempty CDC tables with unique respondent sequence numbers.")
        tables[stem] = frame

    demo, bmi, bp = (tables[stem] for stem in SOURCE_COLUMNS)
    if not demo["SDDSRVYR"].eq(release).all():
        raise ValueError("Unexpected NHANES demographic release code.")
    identities = set(demo["SEQN"])
    if not set(bmi["SEQN"]).union(bp["SEQN"]).issubset(identities):
        raise ValueError("An examination table does not match the demographic release.")
    joined = demo.merge(bmi, on="SEQN", validate="one_to_one").merge(bp, on="SEQN", validate="one_to_one")
    adults = joined["RIDSTATR"].eq(2) & joined["RIDAGEYR"].between(40, 70)
    joined["sex"] = joined["RIAGENDR"].map({1: "male", 2: "female"})
    matched = adults & joined["sex"].notna() & joined["BMXBMI"].between(10, 100)
    data = joined.loc[matched].rename(columns={"RIDAGEYR": "age", "BMXBMI": "bmi"}).copy()
    data["participant_id"] = data["SEQN"].astype(int).astype(str)
    columns = ["participant_id", *FEATURES, *SOURCE_COLUMNS["BPX"][1:]]
    counts = {
        "demographic_rows": len(demo),
        "matched_examination_rows": len(joined),
        "matched_examination_adults_40_70": int(adults.sum()),
        "complete_baseline_features_adults_40_70": len(data),
    }
    return data[columns].sort_values("participant_id").reset_index(drop=True), identities, receipts, counts


def endpoint_frame(frame, task):
    columns, low, high = ENDPOINTS[task]
    first, second = columns
    valid = frame[first].between(low, high) & frame[second].between(low, high)
    result = frame.loc[valid, ["participant_id", "split", *FEATURES, first, second]].rename(
        columns=dict(zip(columns, READINGS)),
    ).copy()
    result["target"] = (result[READINGS[0]] + result[READINGS[1]]) / 2
    return result


def endpoint_spec(task):
    columns, low, high = ENDPOINTS[task]
    return {
        "task_id": task,
        "variant_id": VARIANT,
        "kind": "regression",
        "target_definition": (
            f"Arithmetic mean of original seated readings {columns[0]} and {columns[1]}, "
            f"both within {low}–{high} mmHg."
        ),
        "source_release": RELEASE,
        "source_route": "CDC DEMO_F/G, BMX_F/G, BPX_F/G matched within each wave by SEQN.",
        "prediction_horizon": "Same-examination recovery of the mean of the first two seated readings",
        "relation_to_original": "variant",
        "reference_track": "External NHANES analogue of the HPP paired pressure-label experiment",
        "feature_time_policy": "Age, sex and BMI only; BP and repeated measurements are target inputs only.",
        "baseline_features": list(FEATURES),
        "categorical_features": ["sex"],
        "split_namespace": SPLIT_NAMESPACE,
        "equivalence_margin": MARGIN,
    }
