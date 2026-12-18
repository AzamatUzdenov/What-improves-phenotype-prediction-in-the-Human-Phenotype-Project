"""Read the lab warehouse tables and assign participant splits."""

import ast
import hashlib

import pandas as pd

STAGES = ("baseline", "02_00_visit")
NAMESPACE = "phenobench-independent-20261130-v1"


def trusted_constants(helper):
    names = {"_10k_stages_dict", "_10k_test_users"}
    tree = ast.parse(helper.read_bytes())
    definitions = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    definitions[target.id] = ast.literal_eval(node.value)
    stages = {key: value for key, value in definitions["_10k_stages_dict"].items()
              if "registration" not in key}
    return stages, set(map(str, definitions["_10k_test_users"]))


def load_csv(root, filename, fields, source_rules, *, stage=False):
    columns = ["participant_id"] + list(fields)
    if stage:
        columns.append("research_stage")
    data = pd.read_csv(root / filename, usecols=columns, dtype={"participant_id": "string"})
    stages, test_users = source_rules
    data["participant_id"] = data["participant_id"].str.strip()
    data = data.loc[data["participant_id"].str.fullmatch(r"[0-9]+", na=False)].copy()
    data["participant_id"] = data["participant_id"].str.lstrip("0")
    data = data.loc[data["participant_id"].ne("") & ~data["participant_id"].isin(test_users)].copy()
    if stage:
        data["stage"] = data["research_stage"].map(stages)
        data = data.loc[data["stage"].isin(STAGES)].drop(columns="research_stage")
    return data


def assignment(participant):
    digest = hashlib.sha256(f"{NAMESPACE}:{participant}".encode()).digest()
    percentile = int.from_bytes(digest[:8], "big") / 2**64
    if percentile < 0.70:
        return "train"
    return "validation" if percentile < 0.85 else "test"
