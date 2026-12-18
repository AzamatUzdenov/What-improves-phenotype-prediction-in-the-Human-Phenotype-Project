"""Build matched meal-level arrays in cluster memory."""

import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

MINUTE = 60 * 10**9
SECOND = MINUTE // 60
STEP = 15 * MINUTE
SPAN = 120 * MINUTE
CUTOFF_LAG = 30 * MINUTE
TIMING_TOLERANCE = 5 * SECOND
LONG = 96
SHORT = 8
BUT_RELEASE = "https://physionet.org/files/but-cgm/1.0.0/"
BUT_MEMBER = re.compile(r"([0-9]{6})/\1_(CGM|meals)\.csv")


@dataclass(frozen=True)
class Meal:
    person: int
    event_key: str
    partition: str
    anchor: int
    clock_hour: float
    history: tuple
    nutrients: tuple
    area: float


def grid_indices(positions, anchor, length, tolerance):
    """Match distinct native observations to fixed slots before the cutoff."""
    cutoff = anchor - CUTOFF_LAG
    stop = bisect_right(positions, cutoff)
    if stop < length:
        return None
    last_time = int(positions[stop - 1])
    if not 0 <= cutoff - last_time < STEP:
        return None
    expected = np.arange(last_time - (length - 1) * STEP, last_time + 1, STEP, dtype=np.int64)
    if np.array_equal(positions[stop - length:stop], expected):
        return np.arange(stop - length, stop)
    available = positions[:stop]
    right = np.minimum(available.searchsorted(expected), stop - 1)
    left = np.maximum(0, right - 1)
    nearest = np.where(abs(available[left] - expected) <= abs(available[right] - expected), left, right)
    if (abs(available[nearest] - expected) > tolerance).any() or (np.diff(nearest) <= 0).any():
        return None
    if available[nearest[0]] < cutoff - length * STEP:
        return None
    if length >= SHORT and available[nearest[-SHORT]] < cutoff - SHORT * STEP:
        return None
    return nearest


def complete_history(positions, observed, anchor, tolerance=0):
    """Return a long native window; the short input is exactly its final eight values."""
    indices = grid_indices(positions, anchor, LONG, tolerance)
    return tuple(observed[indices]) if indices is not None else None


def bracketed_targets(positions, anchor, native_step, tolerance):
    """Use each true target time, requiring a bounded one-cadence bracket."""
    brackets = []
    for point in range(anchor, anchor + SPAN + 1, STEP):
        right = bisect_left(positions, point)
        exact = right < len(positions) and positions[right] == point
        if exact:
            brackets.append((right, right, 0.0))
            continue
        if not 0 < right < len(positions):
            return None
        width = positions[right] - positions[right - 1]
        if abs(width - native_step) > tolerance:
            return None
        brackets.append((right - 1, right, float((point - positions[right - 1]) / width)))
    return brackets


def complete_curve(positions, observed, anchor, native_step, tolerance=0):
    brackets = bracketed_targets(positions, anchor, native_step, tolerance)
    if brackets is None:
        return None
    return [float(observed[left] + fraction * (observed[right] - observed[left]))
            for left, right, fraction in brackets]


def meal_record(reference, person, key, partition, anchor, local_hour,
                positions, observed, nutrients, native_step):
    if nutrients is None or not np.isfinite(nutrients).all():
        return None
    if min(nutrients) < 0 or nutrients[0] <= 0 or sum(nutrients[1:]) <= 0:
        return None
    history = complete_history(positions, observed, anchor, TIMING_TOLERANCE)
    curve = complete_curve(positions, observed, anchor, native_step, TIMING_TOLERANCE)
    if history is None or curve is None:
        return None
    return Meal(person, key, partition, anchor, local_hour, history, tuple(nutrients),
                float(reference.positive_iauc(curve)))


def hpp_meals(root, reference):
    sources = {
        name: reference.file_digest(root / name)
        for name in (reference.DIET, reference.CGM)
    }
    diet = reference.isolated_meals(root / reference.DIET)
    connections = reference.connection_index(root / reference.CGM)
    indexed = defaultdict(list)
    counts = dict(isolated=0, unique_connection=0, invalid_file_count=0)
    for key, meals in diet.items():
        counts["isolated"] += len(meals)
        for anchor, nutrients in meals:
            cutoff = anchor - CUTOFF_LAG
            valid = [
                row for row in connections.get(key, ())
                if row[2] <= cutoff - (LONG - 1) * STEP and row[3] >= anchor + SPAN
            ]
            if len(valid) == 1:
                connection, filename, _, _ = valid[0]
                indexed[(int(key[0]), connection, filename)].append((anchor, nutrients))
                counts["unique_connection"] += 1
    digest = hashlib.sha256()
    records = []
    for (person, connection, pointer), meals in sorted(indexed.items()):
        try:
            times, values, raw_digest = reference.raw_cgm(
                root / reference.BULK, pointer, person, connection,
            )
        except (OSError, KeyError, TypeError, ValueError):
            counts["invalid_file_count"] += 1
            continue
        digest.update(json.dumps([person, str(connection), raw_digest]).encode() + b"\n")
        positions, observed = np.asarray(times, dtype="int64"), np.asarray(values, dtype=float)
        if len({anchor for anchor, _ in meals}) != len(meals):
            raise ValueError("Ambiguous HPP meal-to-session match.")
        local = pd.to_datetime([anchor for anchor, _ in meals], utc=True).tz_convert("Asia/Jerusalem")
        for (anchor, nutrients), moment in zip(meals, local):
            record = meal_record(
                reference, person, str(connection), reference.split(person), anchor,
                moment.hour + moment.minute / 60 + moment.second / 3600,
                positions, observed, nutrients, STEP,
            )
            if record is not None:
                records.append(record)
    if sources != {name: reference.file_digest(root / name) for name in sources}:
        raise ValueError("HPP indices changed during the scan.")
    return records, {
        "indexed_source_sha256": sources, "raw_sources_sha256": digest.hexdigest(),
        **counts,
    }


def but_manifest(path):
    entries = {}
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        digest, separator, member = row.partition(" ")
        if not separator:
            continue
        member = member.strip().lstrip("*").removeprefix("./")
        if BUT_MEMBER.fullmatch(member):
            if member in entries or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
                raise ValueError("Invalid or duplicated BUT release checksum entry.")
            entries[member] = digest.lower()
    if not entries:
        raise ValueError("No BUT meal or CGM members in the official manifest.")
    return entries


def but_csv(path, columns):
    frame = pd.read_csv(path, sep=";", encoding="utf-8-sig", usecols=columns)
    timestamp = columns[0]
    frame[timestamp] = pd.to_datetime(frame[timestamp], format="mixed", errors="raise")
    if frame[timestamp].isna().any() or isinstance(frame[timestamp].dtype, pd.DatetimeTZDtype):
        raise ValueError("Expected documented local date-shifted BUT timestamps.")
    frame["ns"] = frame[timestamp].astype("datetime64[ns]").astype("int64")
    numeric = columns[1:]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    return frame.sort_values("ns", kind="stable")


def but_isolated_meals(frame, columns):
    """Match HPP 30-minute greedy positive-energy clustering and 120-minute isolation."""
    energy = frame[columns[0]]
    valid_energy = np.isfinite(energy) & energy.ge(0)
    dubious = frame.loc[~valid_energy, "ns"].to_numpy()
    positive = frame.loc[energy.gt(0) & valid_energy]
    times = positive["ns"].to_numpy()
    nutrients = positive[columns].to_numpy(dtype=float)
    index = 0
    while index < len(times):
        anchor = int(times[index])
        end = bisect_right(times, anchor + 30 * MINUTE, lo=index)
        prior_clear = index == 0 or times[index - 1] < anchor - SPAN
        later_clear = end == len(times) or times[end] > anchor + SPAN
        no_dubious = bisect_left(dubious, anchor - SPAN) == bisect_right(dubious, anchor + SPAN)
        if prior_clear and later_clear and no_dubious:
            cluster = nutrients[index:end]
            if np.isfinite(cluster).all() and (cluster >= 0).all():
                moment = positive.iloc[index]["Time"]
                yield anchor, moment.hour + moment.minute / 60 + moment.second / 3600, cluster.sum(axis=0)
        index = end


def but_meals(root, reference):
    manifest = root / "SHA256SUMS.txt"
    entries = but_manifest(manifest)
    sessions = sorted({member.split("/")[0] for member in entries})
    checksums = {}
    records = []
    eligible_pairs = 0
    for key in sessions:
        cgm_name, meals_name = (f"{key}/{key}_{suffix}.csv" for suffix in ("CGM", "meals"))
        for member in (cgm_name, meals_name):
            if member in entries:
                checksum = reference.file_digest(root / member)
                if checksum != entries[member]:
                    raise ValueError("A staged BUT CSV differs from the published release.")
                checksums[member] = checksum
        if cgm_name not in entries or meals_name not in entries:
            continue
        eligible_pairs += 1
        cgm = but_csv(root / cgm_name, ["Timestamp", "Glycemia"])
        cgm = cgm.loc[np.isfinite(cgm["Glycemia"]) & cgm["Glycemia"].gt(0)]
        cgm = cgm.drop_duplicates(["ns", "Glycemia"])
        cgm = cgm.loc[~cgm["ns"].duplicated(keep=False)]
        positions = cgm["ns"].to_numpy()
        observed = cgm["Glycemia"].to_numpy() * 18.0182
        columns = ["Calories", "Carbs", "Protein", "Fats"]
        meals = but_csv(root / meals_name, ["Time", *columns])
        for anchor, hour, nutrients in but_isolated_meals(meals, columns):
            record = meal_record(reference, int(key[:3]), key, "external_group_cv", anchor,
                                 hour, positions, observed, nutrients, 5 * MINUTE)
            if record is not None:
                records.append(record)
    digest = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    return records, {
        "manifest_sha256": reference.file_digest(manifest), "csv_sha256": digest,
        "sessions_with_either_csv": len(sessions), "sessions_with_both_csv": eligible_pairs,
    }


def snapshot(records, sources):
    roster = hashlib.sha256()
    counts = defaultdict(lambda: {"events": 0, "people_set": set()})
    seen = set()
    for record in sorted(records, key=lambda row: (row.person, row.anchor, row.event_key)):
        identity = (record.person, record.event_key, record.anchor)
        if identity in seen:
            raise ValueError("Duplicate event key.")
        seen.add(identity)
        roster.update(json.dumps([*identity, record.partition]).encode() + b"\n")
        counts[record.partition]["events"] += 1
        counts[record.partition]["people_set"].add(record.person)
    return {
        "source": sources, "roster_sha256": roster.hexdigest(),
        "counts": {split: {"events": row["events"], "people": len(row["people_set"])}
                   for split, row in counts.items()},
    }
