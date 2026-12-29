"""A verified native AsterSort publication can preserve LFP session identity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from .transfer import file_digest

ASTER_CONTINUITY = "preprocessAsterContinuity"


def source_stamp(path: Path) -> list[int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _metadata_value(value):
    if isinstance(value, dict):
        return {key: _metadata_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return {"shape": value.shape, "dtype": value.dtype.str, "values": _metadata_value(value.tolist())}
    if isinstance(value, (tuple, list)):
        return [_metadata_value(item) for item in value]
    if isinstance(value, np.generic):
        return _metadata_value(value.item())
    if isinstance(value, complex):
        return {"complex": [value.real.hex(), value.imag.hex()]}
    if isinstance(value, float):
        return {"float": value.hex()}
    return value


def _metadata_digest(session: dict) -> str:
    general = dict(session["general"])
    general.pop("basePath", None)
    fields = {"general": general, **{key: session.get(key) for key in ("extracellular", "epochs", "channelTags")}}
    payload = json.dumps(_metadata_value(fields), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def make_aster_continuity(path: Path) -> dict:
    stamp = source_stamp(path)
    session = loadmat(path, simplify_cells=True, variable_names=["session"])["session"]
    if stamp is None or session["general"]["name"] != path.name.removesuffix(".session.mat"):
        raise ValueError("The native AsterSort handoff needs the original processed session.")
    old_basepath = session["general"].get("basePath")
    receipt = {
        "version": 1, "sessionPath": str(path.resolve()), "beforeStamp": stamp,
        "beforeBasePath": old_basepath if isinstance(old_basepath, str) else None,
        "metadataSHA256": _metadata_digest(session),
        "originalSHA256": file_digest(path),
    }
    if source_stamp(path) != stamp:
        raise ValueError("Session metadata changed while preparing native AsterSort import.")
    return receipt


def read_aster_continuity(path: Path) -> tuple[dict, dict, list[int]] | None:
    try:
        stamp = source_stamp(path)
        if stamp is None:
            return None
        variables = loadmat(path, simplify_cells=True, variable_names=[ASTER_CONTINUITY, "session"])
        marker = variables.get(ASTER_CONTINUITY)
        if not isinstance(marker, str):
            return None
        receipt = json.loads(marker)
        session = variables["session"]
        before = receipt.get("beforeStamp") if isinstance(receipt, dict) else None
        general = session["general"]
        sorting = np.asarray(session.get("spikeSorting", []), dtype=object).reshape(-1)
        if (not sorting.size or any(not isinstance(row, dict) or row.get("method") != "AsterSort" for row in sorting)
                or not isinstance(before, list) or len(before) != 4 or any(type(value) is not int for value in before)
                or receipt.get("version") != 1 or receipt.get("sessionPath") != str(path.resolve())
                or general.get("name") != path.name.removesuffix(".session.mat")
                or not isinstance(general.get("basePath"), str)
                or Path(general["basePath"]).resolve() != path.resolve().parent
                or receipt.get("metadataSHA256") != _metadata_digest(session) or source_stamp(path) != stamp):
            return None
        return receipt, session, stamp
    except (OSError, TypeError, ValueError, KeyError, AttributeError, NotImplementedError, MatReadError):
        return None


def matching_session_sources(previous, current, session_path: Path, continuity) -> bool:
    if previous == current:
        return True
    if not isinstance(previous, dict) or not isinstance(current, dict) or session_path is None or continuity is None:
        return False
    receipt, _, live_stamp = continuity
    key = str(session_path.resolve())
    return (current.get(key) == live_stamp and previous.get(key) == receipt["beforeStamp"]
            and {**previous, key: live_stamp} == current)
