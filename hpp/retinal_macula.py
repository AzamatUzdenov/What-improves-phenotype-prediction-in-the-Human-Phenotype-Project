"""Audit the existing HPP macular feature release on an approved SGE node."""

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(os.environ["HPP_ROOT"])
OLD = ROOT / "fundus/10k"
MACULAR = OLD / "M3/Macular_centred"
QC = OLD / "M1/results_ensemble.parquet"
CROP = OLD / "M0/crop_info.parquet"
TABLES = ("Macular_Measurement.parquet", "Macular_Zone_B_Measurement.parquet",
          "Macular_Zone_C_Measurement.parquet", "Disc_cup_results.parquet")
DICTIONARIES = (OLD / "3-fundus_data_dictionary.csv",
                ROOT / "v1.2/fundus/metadata/fundus_data_dictionary.csv")
SIDE_FIELDS = [f"{vessel}_tortuosity_density_{eye}"
               for vessel in ("artery", "vein") for eye in ("left", "right")]
CAPTURE = ["RegistrationCode", "Date", "Eye"]
NAMES = ("Name", "Image_id", "image_id", "image_name", "filename")
CORE = re.compile(r"(?:artery|vein)_(?:tortuosity_density|average_width|fractal_dimension|vessel_density)|"
                  r"(?:tortuosity_density|average_width|fd_boxc|fractal_dimension|vessel_density)_(?:artery|vein)", re.I)


def safe_count(n):
    return int(n) if n == 0 or n >= 5 else None


def source(path):
    return {"relative_path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def dictionary(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = {row["tabular_field_name"]: row for row in csv.DictReader(stream)}
    return {
        **source(path),
        "tortuosity_density": {field: {"units": (records[field].get("units") or "").strip(),
                                        "file": records[field].get("relative_location")}
                               for field in SIDE_FIELDS if field in records},
    }


def names(path, key):
    return pq.read_table(path, columns=[key])[key].to_pandas().astype("string")


def stem(values):
    return (values.str.strip().str.replace(r"^.*[/\\]", "", regex=True)
            .str.replace(r"\.(?:png|jpe?g|bmp|tiff?)$", "", case=False, regex=True))


def distinct_names(values):
    return set(values[values.notna() & values.str.len().gt(0) & ~values.duplicated(keep=False)].tolist())


def supported_values(source, field):
    schema = source.schema_arrow.field(field).type
    if pa.types.is_dictionary(schema):
        schema = schema.value_type
    if not (pa.types.is_integer(schema) or pa.types.is_floating(schema)):
        return {"status": "not_numeric"}
    values = pd.to_numeric(source.read(columns=[field])[field].to_pandas(), errors="raise")
    return {
        "within_card_range": safe_count(values.between(0, 2).sum()),
        "negative": safe_count(values.lt(0).sum()),
        "above_range": safe_count(values.gt(2).sum()),
        "null": safe_count(values.isna().sum()),
    }


def table(path, crop, quality, legacy_sides):
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    cols = schema.names
    typed = {name: str(schema.field(name).type) for name in cols
             if name in (*CAPTURE, *NAMES) or CORE.fullmatch(name)}
    measurements = {field: supported_values(parquet, field)
                    for field in typed if "tortuosity_density" in field.lower()}
    result = {**source(path), "rows": parquet.metadata.num_rows, "columns": len(cols),
              "relevant_columns": typed, "tortuosity_density_support": measurements}
    key = next((item for item in NAMES if item in cols), None)
    if key:
        cap = distinct_names(stem(names(path, key)))
        result["capture_name_check"] = {
            "field": key, "unique_normalized_names": safe_count(len(cap)),
            "matched_to_m0_unique_name": safe_count(len(cap & crop)),
            "matched_to_m1_unique_name": safe_count(len(cap & quality)),
            "matched_to_historic_each_eye_unique_name": {
                eye: safe_count(len(cap & historical)) for eye, historical in legacy_sides.items()
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID") or args.output.exists():
        parser.error("Use a live SGE job and a fresh output.")
    try:
        crop = distinct_names(stem(names(CROP, "Name")))
        qc_keys = pq.ParquetFile(QC).schema_arrow.names
        qc_key = next((field for field in NAMES if field in qc_keys), None)
        quality = distinct_names(stem(names(QC, qc_key))) if qc_key else set()
        old = OLD / "fundus.parquet"
        historic = {eye: distinct_names(stem(names(old, f"fundus_image_{eye}")))
                    for eye in ("left", "right")}
        result = {
            "mode": "retinal_tortuosity_audit", "aggregate_only": True,
            "tables": {item: table(MACULAR / item, crop, quality, historic) for item in TABLES},
            "dictionaries": [dictionary(path) for path in DICTIONARIES],
            "link_sources": {label: source(path) for label, path in (("m0", CROP), ("m1", QC), ("historic", old))},
            "scope": "Declared tabular M3 features and names in M0, M1 and the historic export. "
                     "No image file or segmentation pointer is opened. Name matches do not certify historical units.",
        }
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    except (ValueError, KeyError, OSError, AttributeError, TypeError) as error:
        parser.error(f"Protected macular custodian audit failed ({type(error).__name__}).")


if __name__ == "__main__":
    main()
