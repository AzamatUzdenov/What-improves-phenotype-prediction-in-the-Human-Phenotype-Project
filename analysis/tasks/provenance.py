"""Bind each local aggregate to its producing job and source files."""
import hashlib
import json
import os
from pathlib import Path


def code_hash():
    root = Path(__file__).resolve().parents[2]
    paths = [root / "study.py", root / "requirements.txt", root / "analysis" / "design.csv",
             Path(__file__).with_name("joint_selection_protocol.json")]
    paths.extend(sorted((root / "analysis").rglob("*.py")))
    sha = hashlib.sha256()
    for path in paths:
        sha.update(path.relative_to(root).as_posix().encode())
        sha.update(hashlib.sha256(path.read_bytes()).digest())
    return sha.hexdigest()


def receipt(mode, raw, code):
    return {"mode": mode, "execution": "weizmann_sge", "job_id": os.environ["JOB_ID"],
            "output_name": f"{mode}.aggregate.json", "output_sha256": hashlib.sha256(raw).hexdigest(),
            "staged_code_manifest_sha256": code}


def receipt_payload(path, proof, mode):
    raw = path.read_bytes()
    if (path.name != f"{mode}.aggregate.json" or proof.name != f"{mode}.receipt.json"
            or json.loads(proof.read_text()) != receipt(mode, raw, code_hash())):
        raise ValueError(f"Cannot verify {mode} against this run.")
    return json.loads(raw)
