"""Offline TabICL v2 regression arm for the Weizmann scalar evaluator.

PhenoBench v3 lists tabicl 2.1.1 and a single-estimator CPU float32 protocol:
https://arxiv.org/html/2609.06080v3#S4.SS1
The exact package API supports local weight-only loading without downloads:
https://github.com/soda-inria/tabicl/blob/v2.1.1/src/tabicl/_sklearn/regressor.py
Checkpoint identity is pinned to the upstream public revision below:
https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19
The public benchmark release does not provide its originating run's checkpoint digest.
"""

import hashlib
import os
import stat
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGE_VERSION = "2.1.1"
CHECKPOINT_NAME = "tabicl-regressor-v2-20260212.ckpt"
CHECKPOINT_REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
CHECKPOINT_BYTES = 114_324_594
CHECKPOINT_SHA256 = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
CHECKPOINT_PATH_ENV = "PHENOBENCH_TABICL_REGRESSOR_CHECKPOINT"
CHECKPOINT_HASH_ENV = "PHENOBENCH_TABICL_REGRESSOR_SHA256"


def file_identity(path):
    metadata = path.stat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("The TabICL checkpoint must be a local regular file.")
    return (
        metadata.st_dev, metadata.st_ino, metadata.st_size,
        metadata.st_mtime_ns, metadata.st_ctime_ns,
    )


@lru_cache(maxsize=1)
def verify_checkpoint_bytes(path, identity):
    if identity[2] != CHECKPOINT_BYTES:
        raise ValueError("The local TabICL checkpoint size differs from the pinned regression checkpoint.")
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if file_identity(path) != identity:
        raise ValueError("The TabICL checkpoint changed during verification.")
    if checksum.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("The local TabICL checkpoint differs from the pinned regression checkpoint.")


def local_checkpoint():
    source = os.environ.get(CHECKPOINT_PATH_ENV)
    expected = os.environ.get(CHECKPOINT_HASH_ENV, "").strip().lower()
    if not source or not Path(source).is_absolute() or expected != CHECKPOINT_SHA256:
        raise ValueError("Set the absolute TabICL regression checkpoint path and its pinned SHA-256.")
    path = Path(source).resolve(strict=True)
    identity = file_identity(path)
    verify_checkpoint_bytes(path, identity)
    return path, identity


def validate_tabicl_runtime():
    """Validate model assets for scoring without reading any evaluation data."""
    try:
        installed = version("tabicl")
    except PackageNotFoundError as error:
        raise ImportError("The pinned TabICL package is unavailable in this environment.") from error
    if installed != PACKAGE_VERSION:
        raise ImportError(f"The TabICL arm requires tabicl=={PACKAGE_VERSION}.")

    from tabicl import TabICLRegressor

    checkpoint, identity = local_checkpoint()
    return TabICLRegressor, checkpoint, identity


def fit_tabicl_arm(train, val, test, fields, cats, kind, metric, seed):
    """Build one frozen-weight context and return only test predictions and settings."""
    if (kind, metric) != ("regression", "r2"):
        raise ValueError("The TabICL arm supports regression with R² only.")
    fields = list(fields)
    if not fields or len(set(fields)) != len(fields) or {"target", "participant_id", "split"} & set(fields):
        raise ValueError("Supply unique predictor columns and exclude targets and identifiers.")
    if not len(train) or len(val) < 2 or not len(test):
        raise ValueError("The TabICL arm requires a training context, validation and test rows.")
    if any(not set(fields).issubset(frame.columns) for frame in (train, val, test)):
        raise ValueError("The TabICL arm requires the same predictor columns in all splits.")

    from numpy import asarray, float32, isfinite
    from sklearn import __version__ as sklearn_version
    from sklearn.preprocessing import FunctionTransformer

    from evaluation import metric_values
    from methods.models import make_model, values

    def finite_float32(matrix):
        numeric = asarray(matrix, dtype=float32)
        if not isfinite(numeric).all():
            raise ValueError("The matched TabICL inputs must be finite.")
        return numeric

    y_train = asarray(train["target"], dtype=float32)
    y_val = asarray(val["target"], dtype=float)
    if not isfinite(y_train).all() or not isfinite(y_val).all():
        raise ValueError("The TabICL training and validation labels must be finite.")
    if y_val.min() == y_val.max():
        raise ValueError("A constant validation target cannot support R².")

    regressor, checkpoint, identity = validate_tabicl_runtime()
    estimator = regressor(
        model_path=checkpoint,
        checkpoint_version=CHECKPOINT_NAME,
        allow_auto_download=False,
        device="cpu",
        n_estimators=1,
        use_amp=False,
        use_fa3=False,
        kv_cache=False,
        offload_mode="cpu",
        n_jobs=1,
        random_state=int(seed),
    )
    model = make_model(fields, cats, estimator)
    model.steps.insert(-1, ("float32", FunctionTransformer(finite_float32)))
    model.fit(train[fields], y_train)
    if file_identity(checkpoint) != identity:
        raise ValueError("The TabICL checkpoint changed during model loading.")
    validation = asarray(values(model, val, fields, metric), dtype=float)
    predictions = asarray(values(model, test, fields, metric), dtype=float)
    if (validation.shape != (len(val),) or predictions.shape != (len(test),)
            or not isfinite(validation).all() or not isfinite(predictions).all()):
        raise ValueError("TabICL returned invalid regression predictions.")
    validation_score = float(metric_values(y_val, validation[:, None], metric)[0])
    if not isfinite(validation_score):
        raise ValueError("The TabICL validation R² is nonfinite.")
    settings = {
        "scikit_learn_version": sklearn_version,
        "tabicl_version": PACKAGE_VERSION,
        "public_checkpoint_name": CHECKPOINT_NAME,
        "public_checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "device": "cpu",
        "input_dtype": "float32",
        "n_estimators": 1,
        "seed": int(seed),
    }
    return predictions, {
        "train_n": len(train), "validation_score": validation_score, "settings": settings,
    }
