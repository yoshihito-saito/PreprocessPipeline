"""Verify ownership and identity before publishing session behavior products."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import savemat

from .io import atomic_write_path, validate_mat_output, _mat_payload_nbytes, _MAT_V5_SAFE_PAYLOAD_BYTES
from .paths import reject_links
from .wildx_sync import source_stamp


def shared_path(path: Path) -> bool:
    """Recognize Windows network shares, including mapped drive letters."""
    path = Path(path).resolve()
    if path.drive.startswith("\\\\"):
        return True
    if path.drive:
        import ctypes
        return ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) == 4
    return False


def require_local(path: Path):
    if shared_path(path):
        raise ValueError("Choose a local output folder. Shared recordings are read-only.")


def output_version(path: Path, key: str, *, overwrite: bool):
    require_local(path)
    reject_links(path)
    if not path.exists():
        return None
    if not overwrite:
        raise FileExistsError(f"{path} exists. Select overwrite to regenerate it.")
    version = source_stamp(path)
    check_saved_product(path, key)
    return version


def check_saved_product(path: Path, key: str) -> None:
    """Check ownership before replacing either a local or stored analysis result."""
    previous = validate_mat_output(path, key)[key]
    if not isinstance(previous, dict):
        raise ValueError(f"Unknown {key} product in {path}")
    if key == "behavior" and "automaze" in previous:
        raise ValueError(f"Preserving existing NeuroAnalysis annotations in {path}. Use a separate export.")
    info = previous.get("processinginfo", {})
    if not isinstance(info, dict) or info.get("producer") != "PreprocessPipeline" or info.get("product") != key:
        if key != "behavior" or not isinstance(info, dict) or info.get("function") != "behavior.py":
            raise ValueError(f"Preserving an unrecognized {key} file at {path}")


def _payload_size(value) -> int:
    if isinstance(value, dict):
        return sum(_payload_size(item) for item in value.values())
    if isinstance(value, np.ndarray) and value.dtype == object:
        return sum(_payload_size(item) for item in value.flat)
    return _mat_payload_nbytes(value)


def publish(path: Path, key: str, product: dict, version) -> None:
    info = product.setdefault("processinginfo", {})
    info.update(producer="PreprocessPipeline", product=key)
    payload = {key: product}
    if _payload_size(payload) >= _MAT_V5_SAFE_PAYLOAD_BYTES:
        raise ValueError(f"{key} exceeds safe MAT v5 size. Select a shorter recording.")

    def validate(temporary):
        validate_mat_output(temporary, key)
        reject_links(path)
        if (source_stamp(path) if path.exists() else None) != version:
            raise FileExistsError(f"Output changed during export. Preserving {path}")

    atomic_write_path(
        path, lambda partial: savemat(partial, payload, do_compression=True, long_field_names=True),
        validator=validate,
    )
