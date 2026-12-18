"""Read and validate HPP dates, participant keys and source files."""

import hashlib

import pandas as pd

PHENO_COLLECTION_COLUMNS = ("collection_timestamp", "collection_date")


class ContractError(ValueError):
    pass


def timestamp(values):
    def convert(value):
        if pd.isna(value):
            return pd.NaT
        try:
            instant = pd.Timestamp(value)
            if instant.tzinfo is None:
                instant = instant.tz_localize("Asia/Jerusalem", ambiguous="NaT", nonexistent="NaT")
            return instant.tz_convert("UTC")
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    return pd.to_datetime(values.map(convert), utc=True)


def before_followup(earlier, followup, date_only=False):
    if date_only:
        earlier = earlier.dt.tz_convert("Asia/Jerusalem").dt.normalize()
        followup = followup.dt.tz_convert("Asia/Jerusalem").dt.normalize()
    return earlier.lt(followup)


def pheno_collection_column(path, selected):
    import pyarrow.parquet as pq

    names = pq.read_schema(path).names
    for field in ((selected,) if selected else PHENO_COLLECTION_COLUMNS):
        if field in names:
            return field
    raise ContractError("Declared collection timestamp or collection date unavailable in " + path.name)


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


def stable_rows(frame, fields):
    frame = frame[["participant_id"] + fields].dropna().drop_duplicates()
    return frame.loc[~frame["participant_id"].duplicated(keep=False)].copy()


def source_fingerprint(path):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    state = lambda value: (value.st_size, value.st_mtime_ns, value.st_dev, value.st_ino)
    if state(before) != state(after):
        raise ContractError("Source changed while computing checksum: " + path.name)
    return {"path": str(path.resolve()), "size_bytes": after.st_size, "sha256": digest.hexdigest()}, state(after)
