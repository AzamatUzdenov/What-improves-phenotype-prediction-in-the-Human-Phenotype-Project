"""Test documented transformations on previously linked numeric fundus captures."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from hpp.retinal_quality import source_files, source_links


def compare(expected, observed):
    residual = expected - observed
    relative = np.abs(residual) / np.maximum(np.abs(observed), 1e-12)
    return {
        "pairs": len(observed),
        "equal_within_rtol_1e_10": int(np.isclose(expected, observed, atol=1e-12, rtol=1e-10).sum()),
        "absolute_error_median": float(np.median(np.abs(residual))),
        "relative_error_median": float(np.median(relative)),
        "relative_error_p99": float(np.quantile(relative, .99)),
        "relative_error_max": float(relative.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID"):
        parser.error("Use a protected SGE compute node.")
    _, hits, audit = source_links()
    if len(hits) != audit["same_discrete_quality"] or len(hits) != audit["unique_capture_links"]:
        raise ValueError("The graded capture matches did not reconcile.")
    strict = hits.loc[hits["view"].eq("central") & hits["Prediction"].eq(0)]
    output = {"mode": "retinal_width_replay", "aggregate_only": True,
              "source_sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in source_files().items()},
              "matched_capture_links":len(hits), "eligible_good_central_captures": len(strict), "features": {}}
    for vessel in ("artery", "vein"):
        cols = [f"Average_width_{vessel}", f"{vessel}_average_width", "Scale_resolution", "Scale"]
        subset = strict.loc[:,cols].dropna()
        raw, observed, resolution, scale = subset.to_numpy(dtype=float).T
        if not all(np.isfinite(a).all() and (a>0).all() for a in (raw,observed,resolution,scale)):
            raise ValueError("Nonpositive, nonfinite historic or primary values.")
        hypotheses = {
            "as_exported": raw,
            "times_scale_resolution": raw * resolution,
            "times_resize_scale": raw * scale,
            "times_1000": raw * 1000,
            "over_scale_resolution": raw / resolution,
            "over_resize_scale": raw / scale,
        }
        output["features"][vessel] = {
            "comparisons": {name:compare(values,observed) for name,values in hypotheses.items()},
            "median_prepared_to_raw_ratio":float(np.median(observed/raw)),
        }
    with args.output.open("x") as stream:
        json.dump(output,stream,indent=2,allow_nan=False)


if __name__ == "__main__":
    main()
