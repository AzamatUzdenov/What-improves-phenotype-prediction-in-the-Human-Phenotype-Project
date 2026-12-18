"""Read and validate HPP dates, participant keys and source files."""

import hashlib

import pandas as pd

from loaders import ContractError
from loaders import read_pheno as read_pheno

PHENO_COLLECTION_COLUMNS = ("collection_timestamp", "collection_date")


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
