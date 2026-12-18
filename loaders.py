"""HPP measurement tables, NHANES records and input checks."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import yaml

from methods.repeat_labels import READINGS

ROOT = Path(__file__).resolve().parent


@lru_cache
def config():
    with (ROOT / "config.yaml").open() as stream:
        return yaml.safe_load(stream)


PHENO = {
    "ecg": "ecg/10k/ecg_main.parquet",
    "pressure": "blood_pressure/10k/blood_pressure.parquet",
    "sleep": "sleep/10k/main.parquet",
    "events": "population/10k/events.parquet",
    "bmi": "anthropometrics/10k/anthropometrics.parquet",
    "iglu": "cgm/10k/iglu.parquet",
    "sessions": "cgm/10k/main_cgm.parquet",
    "cgm_daily": "cgm/10k/iglu_daily.parquet",
    "hmo": "v1.2/blood_tests/blood_tests.parquet",
    "dxa": "body_composition/10k/body_composition.parquet",
}


class ContractError(ValueError):
    pass


def read_pheno(path, fields):
    import pyarrow.parquet as pq

    try:
        frame = pq.read_table(path, columns=["participant_id", "cohort", "research_stage"] + fields)
        table = frame.to_pandas(ignore_metadata=True)
    except (OSError, ValueError, TypeError):
        raise ContractError("Required Pheno fields unavailable in " + path.name) from None
    table = table.loc[table["cohort"].astype("string").str.lower().eq("10k").fillna(False)].copy()
    original = table["participant_id"].astype("string").str.strip()
    normalized = original.str.lstrip("0")
    valid = original.str.fullmatch(r"[0-9]+", na=False) & normalized.fillna("").ne("")
    if not valid.all():
        raise ContractError("Pheno 10K source contains unsupported participant identifiers.")
    if pd.DataFrame({"original": original, "normalized": normalized}).drop_duplicates()["normalized"].duplicated().any():
        raise ContractError("Distinct Pheno identifiers collapse under the shared split normalization.")
    table["participant_id"] = normalized
    return table.rename(columns={"research_stage": "stage"})


def lab_inputs():
    paths = {}
    for key in ("HPP_ROOT", "LAB_LOADERS", "EXTERNAL_DATA", "PHENOBENCH_TABICL_REGRESSOR_CHECKPOINT"):
        path = Path(os.environ.get(key, ""))
        if not path.is_absolute():
            raise ValueError(f"Set {key} to an absolute lab path.")
        paths[key] = path.resolve(strict=True)
    hpp, loaders, external = (paths[k] for k in ("HPP_ROOT", "LAB_LOADERS", "EXTERNAL_DATA"))
    for path in (hpp / "v1.2", hpp.parent / "10K/warehouse", loaders / "helpers_10k.py",
                 loaders / "CuratedPhenotypeLoader.py", loaders / "MedicalConditionLoader.py",
                 external / "but-cgm/SHA256SUMS.txt", external / "cgmacros.zip"):
        path.resolve(strict=True)
    verify_nhanes(external / "nhanes")
    return hpp, loaders, external


def fetch(url, path, expected):
    """Cache a file only after checking its SHA-256 digest."""
    def checksum(source):
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    if path.exists():
        if checksum(path) != expected:
            raise ValueError(f"Checksum failed for {path.name}")
        return
    from shutil import copyfileobj
    from tempfile import TemporaryDirectory

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        with urlopen(url, timeout=120) as response, target.open("xb") as stream:
            copyfileobj(response, stream)
        if checksum(target) != expected:
            raise ValueError(f"Download checksum failed for {path.name}")
        target.replace(path)


def verify_nhanes(directory, download=False):
    for name, expected in NHANES_FILES.items():
        path = directory / f"{name}.xpt"
        year = 2009 if name.endswith("_F") else 2011
        if download:
            fetch(f"{CDC}/{year}/DataFiles/{path.name}", path, expected)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected NHANES file {name}")


def public_inputs(cache):
    from methods.tabicl import CHECKPOINT_NAME, CHECKPOINT_REVISION, CHECKPOINT_SHA256

    verify_nhanes(cache, download=True)
    checkpoint = cache / CHECKPOINT_NAME
    fetch(f"https://huggingface.co/jingang/TabICL/resolve/{CHECKPOINT_REVISION}/{CHECKPOINT_NAME}",
          checkpoint, CHECKPOINT_SHA256)
    return checkpoint


NHANES_FILES = {
    "DEMO_F": "78c4d4a6e5eafa9da3bbb24a90d140fef5d8c0cda932a7ff8ee609288d4fae07",
    "BMX_F": "1fa42e07764037674c3f56e1e76f990e10c32245897597de3d731c57b91d869a",
    "BPX_F": "d09af545c732e5fb72c437e870823ec5d9efaed1ef3522210dcc1d8f47b9be57",
    "DEMO_G": "eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d",
    "BMX_G": "4814bfc3047ed400b9d43d285f8c3ea7c940ac6489404a9b699579715d158ec3",
    "BPX_G": "1dd66110f41465d601cd54f1e3c6010baafb9375f09fbcaa3aef2536876146fd"
}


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


def nhanes_input(data_dir):
    """Use the 2009–10 release for development and 2011–12 for testing."""

    from methods.cohorts import split_assignment

    development, dev_ids, dev_receipts, dev_counts = load_cycle(data_dir, "development")
    test, test_ids, test_receipts, test_counts = load_cycle(data_dir, "test")
    if dev_ids.intersection(test_ids):
        raise ValueError("Development and test NHANES releases overlap by public respondent key.")
    is_train = development["participant_id"].map(
        lambda person: split_assignment(person, SPLIT_NAMESPACE)).eq("train")
    development["split"] = is_train.map({True: "train", False: "validation"})
    test["split"] = "test"
    population = pd.concat((development, test), ignore_index=True)
    frame = endpoint_frame(population, "sbp")
    spec = endpoint_spec("sbp")
    sources = {"source_counts": {"development": dev_counts, "test": test_counts},
               "source_receipts": {**dev_receipts, **test_receipts},
               "disjoint_cycle_keys_verified": True,
               "measurement_protocol": "Auscultatory BPX seated consecutive readings after five minutes of rest.",
               "scope": "Repeat-complete exam participants aged 40–70. Predictive and BMI results are unweighted.",
               "data_use": DATA_USE}
    return frame, spec, sources
