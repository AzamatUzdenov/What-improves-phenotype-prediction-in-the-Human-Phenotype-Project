"""Link retinal capture quality to individual eyes inside the authorised laboratory."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(os.environ["HPP_ROOT"]) / "fundus/10k"
STAGES = ("00_00_visit", "02_00_visit")
EYES = {"left": "left", "right": "right", "l": "left", "r": "right",
        "os": "left", "od": "right", "l_eye": "left", "r_eye": "right"}
QUALITY = {
    "softmax_good": "fundus_image_quality_good_score",
    "softmax_usable": "fundus_image_quality_usable_score",
    "softmax_bad": "fundus_image_quality_bad_score",
    "good_sd": "fundus_image_quality_sd_good",
    "usable_sd": "fundus_image_quality_sd_usable",
    "bad_sd": "fundus_image_quality_sd_bad",
}
CROP = {"centre_w": "preprocessing_centre_width", "centre_h": "preprocessing_centre_height",
        "radius": "preprocessing_radius", "Scale_resolution": "preprocessing_scale_resolution"}
FEATURES = {"FD_boxC_artery": "artery_fractal_dimension", "Vessel_Density_artery": "artery_vessel_density",
            "Average_width_artery": "artery_average_width", "Average_width_vein": "vein_average_width"}
BOUND_FEATURES = {key: FEATURES[key] for key in ("FD_boxC_artery", "Vessel_Density_artery")}
GROUP = ["participant_id", "day", "eye"]


def source_files():
    return {name: ROOT / rel for name, rel in {
        "wide": "fundus.parquet", "dictionary": "3-fundus_data_dictionary.csv",
        "quality": "M1/results_ensemble.parquet", "crop": "M0/crop_info.parquet",
        "artery": "M3/Artery_Features_Measurement.parquet", "vein": "M3/Vein_Features_Measurement.parquet",
    }.items()}


def image_stem(values):
    text = values.astype("string").str.strip().str.replace("\\", "/", regex=False)
    return text.str.rsplit("/", n=1).str[-1].str.replace(r"\.[a-zA-Z0-9]+$", "", regex=True).replace("", pd.NA)


def id_frame(narrow, key):
    source = narrow.copy()
    code = source["RegistrationCode"].astype("string").str.extract(r"^10K_([0-9]+)$", expand=False)
    source["participant_id"] = pd.to_numeric(code, errors="coerce").astype("Int64")
    source["day"] = pd.to_datetime(source["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    source["eye"] = source["Eye"].astype("string").str.strip().str.lower().map(EYES)
    source["stem"] = image_stem(source[key])
    return source


def wide_eyes(paths):
    fields = ["fundus_image", "image_view_type", "fundus_image_quality_prediction",
              *QUALITY.values(), *CROP.values(), *FEATURES.values()]
    ids = ["participant_id", "research_stage", "array_index", "collection_timestamp", "cohort"]
    table = pq.read_table(paths["wide"], columns=[*ids, *(f"{f}_{s}" for f in fields for s in ("left", "right"))])
    base = table.to_pandas(ignore_metadata=True)
    base = base.loc[base["cohort"].astype("string").str.lower().eq("10k") & base["research_stage"].isin(STAGES)]
    pieces = []
    for eye in ("left", "right"):
        rename = {f"{f}_{eye}": f for f in fields}
        eye_rows = base[[*ids, *rename]].rename(columns=rename).copy()
        eye_rows["eye"] = eye
        pieces.append(eye_rows)
    frame = pd.concat(pieces, ignore_index=True).drop_duplicates()
    frame["observed"] = frame["collection_timestamp"]
    frame["day"] = frame["observed"].dt.tz_convert("Asia/Jerusalem").dt.strftime("%Y-%m-%d")
    frame["wide_stem"] = image_stem(frame["fundus_image"])
    frame["view"] = frame["image_view_type"].astype("string").str.strip().str.lower()
    frame["wide_id"] = np.arange(len(frame))
    return frame


def distinct(frame, keys):
    frame = frame.dropna(subset=keys).drop_duplicates()
    return frame.loc[~frame.duplicated(keys, keep=False)]


def source_links():
    paths = source_files()
    wide = wide_eyes(paths)
    audit = {"wide_eyes":len(wide)}
    pieces = {}
    for kind, name, cols in (("quality", "Name", [*QUALITY, "Prediction"]), ("crop", "Name", [*CROP, "Scale"]),
                             ("artery", "Image_id", list(FEATURES)[:3]), ("vein", "Image_id", ["Average_width_vein"])):
        raw = pq.read_table(paths[kind], columns=["RegistrationCode", "Date", "Eye", name, *cols]).to_pandas(ignore_metadata=True)
        frame = id_frame(raw, name)
        subset = frame[GROUP + ["stem", *cols]]
        pieces[kind] = distinct(subset, GROUP + ["stem"])
        audit[kind] = {"rows":len(raw), "valid_person":int(frame["participant_id"].notna().sum()),
                       "valid_eye":int(frame["eye"].notna().sum()), "unique":len(pieces[kind]),
                       "matches_wide_stem":int(frame["stem"].isin(wide["wide_stem"].dropna()).sum())}
    key = [*GROUP, "stem"]
    joined = pieces["quality"].merge(pieces["crop"], on=key, validate="one_to_one")
    audit["m1_m0_same_identity"] = len(joined)
    for region in ("artery", "vein"):
        joined = joined.merge(pieces[region], on=key, how="left", validate="one_to_one")
    audit["m3_artery_with_m1_m0"] = int(joined["FD_boxC_artery"].notna().sum())
    by_visit = wide.merge(joined, on=GROUP, how="inner")
    audit["wide_with_m1_m0_same_person_day_eye"] = by_visit["wide_id"].nunique()
    match_name = by_visit["wide_stem"].eq(by_visit["stem"]).fillna(False)
    def equal_fields(mapping):
        flags = [np.isclose(by_visit[a].to_numpy(dtype=float), by_visit[b].to_numpy(dtype=float),
                            rtol=1e-10, atol=1e-12) for a,b in mapping.items()]
        return np.logical_and.reduce(flags)
    quality_ok = equal_fields(QUALITY)
    crop_ok = equal_fields(CROP)
    audit["same_path_stem"] = by_visit.loc[match_name,"wide_id"].nunique()
    audit["same_six_quality_scores"] = by_visit.loc[quality_ok,"wide_id"].nunique()
    audit["same_four_crop_fields"] = by_visit.loc[crop_ok,"wide_id"].nunique()
    # The independent M0/M1 key identifies one image. Require a unique per-person,
    # day and eye match using both families of numerical measurements.
    hits = by_visit.loc[quality_ok & crop_ok].copy()
    hits = hits.loc[~hits.duplicated("wide_id", keep=False) & ~hits.duplicated(key, keep=False)]
    audit["unique_capture_links"] = len(hits)
    grade_agrees = hits["Prediction"].notna() & hits["Prediction"].eq(hits["fundus_image_quality_prediction"])
    central_good = grade_agrees & hits["Prediction"].eq(0) & hits["view"].eq("central")
    audit["same_discrete_quality"] = int(grade_agrees.sum())
    audit["central_good"] = int(central_good.sum())
    audit["by_stage_eye"] = {
        stage: {
            eye: {
                "unique_capture_links": int((hits["research_stage"].eq(stage) & hits["eye"].eq(eye)).sum()),
                "same_discrete_quality": int((hits["research_stage"].eq(stage) & hits["eye"].eq(eye) & grade_agrees).sum()),
                "central_good": int((hits["research_stage"].eq(stage) & hits["eye"].eq(eye) & central_good).sum()),
            }
            for eye in ("left", "right")
        }
        for stage in STAGES
    }
    audit["features"] = {}
    for raw, field in FEATURES.items():
        common = hits.loc[central_good, [raw, field]].dropna()
        audit["features"][field] = {"common":len(common), "equal":int(np.isclose(common[raw],common[field],rtol=1e-10,atol=1e-12).sum())}
    return wide, hits, audit


def metric_bound_captures(wide, hits, feature_map=BOUND_FEATURES):
    visit_key = ["participant_id", "research_stage"]
    # A missing or unknown view on a capture with observed metrics can affect
    # central-only selection, as can an unmatched central recapture.
    verified = hits.loc[hits["Prediction"].isin((0, 1, 2)) &
                        hits["Prediction"].eq(hits["fundus_image_quality_prediction"])]
    potential = wide[list(feature_map.values())].notna().any(axis=1)
    uncertain = (~wide["view"].isin(("central", "nasal"))
                 | (wide["view"].eq("central") & ~wide["wide_id"].isin(verified["wide_id"])))
    excluded = wide.loc[potential & uncertain.fillna(True), visit_key].drop_duplicates().assign(exclude=True)
    selected = verified.loc[verified["Prediction"].eq(0) & verified["view"].eq("central")].merge(
        excluded, on=visit_key, how="left", validate="many_to_one",
    )
    selected = selected.loc[selected["exclude"].isna()].copy()
    selected["capture_id"] = selected["participant_id"].astype(str) + "/" + selected["day"] + "/" + selected["eye"] + "/" + selected["stem"]
    if selected["capture_id"].duplicated().any():
        raise ValueError("A bound source capture appears more than once.")
    binding = {}
    for raw, field in feature_map.items():
        wide_values, source_values = (selected[key].to_numpy(dtype=float, na_value=np.nan) for key in (field, raw))
        wide_finite, source_finite = np.isfinite(wide_values), np.isfinite(source_values)
        pairs = wide_finite & source_finite
        agreement = pairs & np.isclose(wide_values, source_values, rtol=1e-10, atol=1e-12)
        unbound = (wide_finite | source_finite) & ~agreement
        bad_visits = pd.MultiIndex.from_frame(selected.loc[unbound, visit_key].drop_duplicates())
        in_bad_visit = pd.MultiIndex.from_frame(selected[visit_key]).isin(bad_visits)
        retained = agreement & ~in_bad_visit
        binding[field] = {
            stage: {
                "wide_observed_without_m3": int((selected["research_stage"].eq(stage) & wide_finite & ~source_finite).sum()),
                "m3_observed_without_wide": int((selected["research_stage"].eq(stage) & source_finite & ~wide_finite).sum()),
                "m3_numeric_disagreements": int((selected["research_stage"].eq(stage) & pairs & ~agreement).sum()),
                "m3_excluded_participant_visits": int((bad_visits.get_level_values("research_stage") == stage).sum()),
                "retained_metric_m3_pairs": int((selected["research_stage"].eq(stage) & retained).sum()),
                "retained_metric_m3_matches": int((selected["research_stage"].eq(stage) & retained & agreement).sum()),
            }
            for stage in STAGES
        }
        selected[field] = selected[field].where(retained)
    result = selected[[*visit_key, "eye", "observed", "capture_id", *feature_map.values()]].copy()
    result.attrs["metric_binding"] = binding
    return result


def bound_captures():
    wide, hits, audit = source_links()
    if audit["same_discrete_quality"] == 0:
        raise ValueError("Capture-level source grades are unbound.")
    return metric_bound_captures(wide, hits)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    if not os.environ.get("JOB_ID"): parser.error("SGE execution required")
    paths = source_files()
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    wide, hits, audit = source_links()
    bound = metric_bound_captures(wide, hits)
    audit["metric_binding"] = bound.attrs["metric_binding"]
    if hashes != {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}:
        raise ValueError("A retinal source changed during the capture audit.")
    result={"aggregate_only":True,"status":"source_audited","audit":audit,
            "source_sha256":hashes}
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
