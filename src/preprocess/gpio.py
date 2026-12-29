"""Session-wide, point-only WILDX events in the existing digitalIn format."""
from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np

from .behavior_output import output_version, publish
from .events import _build_empty_cell_row, _save_digital_plot
from .io import validate_mat_output
from .wildx_sync import inputs, read_clocked_table, session_epochs


def _event_digest(product):
    """Hash the channel/ordinal/clock association independent of MAT cell squeezing."""
    digest = hashlib.sha256()
    for rec in np.atleast_1d(product["processinginfo"]["recordings"]).flat:
        digest.update(str(rec["recording"]).encode())
        for field in ("channel", "eventIndex", "deviceRtcMs", "sessionSeconds", "extrapolated"):
            values = np.asarray(rec[field], dtype="<f8").reshape(-1)
            digest.update(np.asarray([values.size], dtype="<i8").tobytes())
            digest.update(values.tobytes())
    return digest.hexdigest()


def _matches(product, stamp):
    info = product.get("processinginfo", {})
    if (info.get("sourceFormat") != "wildx_gpio" or info.get("schema") != 1
            or info.get("producer") != "PreprocessPipeline" or info.get("product") != "digitalIn"
            or info.get("inputFingerprint") != stamp or info.get("timeReference") != "neural_session_seconds"
            or info.get("eventDigest") != _event_digest(product)
            or np.any(info["offStateKnown"]) or len(product["timestampsOn"]) != 16):
        return False
    records = np.atleast_1d(info["recordings"])
    for line, values in enumerate(product["timestampsOn"]):
        times = np.concatenate([np.atleast_1d(r["sessionSeconds"])[np.atleast_1d(r["channel"]) == line]
                                for r in records])
        if (not np.array_equal(times[np.isfinite(times)], np.asarray(values).reshape(-1))
                or any(np.size(product[key][line]) for key in ("timestampsOff", "ints", "intsPeriods", "dur"))):
            return False
    return True


def validate_saved_gpio(base: Path, output: Path, basename: str) -> None:
    """Recheck a saved run without recomputing or publishing its digital events."""
    epochs = session_epochs(base, output, basename)
    _, stamp = inputs(epochs, "gpio")
    path = output / "digitalIn.events.mat"
    if not _matches(validate_mat_output(path, "digitalIn")["digitalIn"], stamp):
        raise ValueError("WILDX digital events are stale. Review inputs before regenerating them.")


def prepare_gpio(base: Path, output: Path, basename: str, *, save=False, overwrite=False,
                 require_local=False, expected=None):
    """Return the same onset table in preview and export. Never rewrite the input logs."""
    if save:
        from .mergepoints import prepare_behavior_timeline
        prepare_behavior_timeline(base, output, basename)
    epochs = session_epochs(base, output, basename)
    if not epochs:
        return None
    paths, stamp = inputs(epochs, "gpio")
    target = output / "digitalIn.events.mat"
    from .products import existing_product

    if expected is not None and stamp != expected:
        raise ValueError("GPIO sources changed during tracking")
    path = existing_product(output, base, target.name, overwrite=overwrite)
    if (output / f"{basename}.DigitalIn.events.mat").exists() or (
        path is not None and (path.parent / f"{basename}.DigitalIn.events.mat").exists()
    ):
        raise ValueError("Conflicting digital events. Select the original capture and one verified output.")
    existing = None
    if path is not None:
        raw = validate_mat_output(path, "digitalIn")["digitalIn"]
        if _matches(raw, stamp):
            if path == target or not require_local:
                return raw
            existing = raw
        elif path == target:
            raise ValueError(f"Digital events do not match this WILDX source and order: {path}")
        # Stale Storage events cannot override the current capture's clocks.
    version = output_version(target, "digitalIn", overwrite=overwrite) if save else None
    result = _compute(tuple(epochs), tuple(paths), stamp)
    if existing is not None and _event_digest(existing) != _event_digest(result):
        raise ValueError("Saved and recomputed GPIO differ")
    if inputs(session_epochs(base, output, basename), "gpio")[1] != stamp:
        raise ValueError("GPIO input changed while preparing events")
    if save:
        publish(target, "digitalIn", result, version)
        _save_digital_plot(output, result, overwrite=overwrite)
    return result


@lru_cache(maxsize=1)
def _compute(epochs, paths, stamp):
    """Share the most recent bounded AP scan across discovery and preview."""
    times = [[] for _ in range(16)]
    audits = []
    for epoch, path in zip(epochs, paths):
        if path is None:
            continue
        frame, seconds, clock = read_clocked_table(epoch, path, "gpio")
        lines = frame.channel.to_numpy(float)
        ticks = frame.device_rtc_ms.to_numpy(float)
        if (not np.isfinite(lines).all() or not np.isfinite(ticks).all() or np.any(np.diff(ticks) < 0)
                or np.any(lines != np.floor(lines)) or np.any((lines < 0) | (lines > 15))):
            raise ValueError(f"Unknown trigger line or GPIO clock reset in {path}")
        mapped = np.isfinite(seconds)
        for line in np.unique(lines).astype(int):
            times[line].append(seconds[(lines == line) & mapped])
        clock.update(channel=lines, eventIndex=frame.event_index.to_numpy(), sequence=frame.sequence.to_numpy(),
                     deviceRtcMs=ticks, pcSeconds=frame.pc_unix_seconds.to_numpy(float),
                     pcLower=frame.pc_lower_unix_seconds.to_numpy(float),
                     pcUpper=frame.pc_upper_unix_seconds.to_numpy(float), sessionSeconds=seconds,
                     mapped=mapped, clockMapped=frame.status.eq("mapped").to_numpy())
        if "np_start_relative_seconds" in frame:
            clock.update(relativeSeconds=frame.np_start_relative_seconds.to_numpy(float),
                         relativeLower=frame.np_start_relative_lower_seconds.to_numpy(float),
                         relativeUpper=frame.np_start_relative_upper_seconds.to_numpy(float))
        audits.append(clock)
    onsets = _build_empty_cell_row(16, (0, 1))
    for i, parts in enumerate(times):
        if parts:
            onsets[0, i] = np.concatenate(parts).reshape(-1, 1)
    if not any(x.size for x in onsets[0]):
        raise ValueError("No calibrated GPIO events inside AP support")
    result = dict(timestampsOn=onsets, timestampsOff=_build_empty_cell_row(16, (0, 1)),
                  ints=_build_empty_cell_row(16, (2, 0)), dur=_build_empty_cell_row(16, (1, 0)),
                  intsPeriods=_build_empty_cell_row(16, (0, 2)),
                  processinginfo=dict(sourceFormat="wildx_gpio", schema=1, offStateKnown=np.zeros((1, 16), bool),
                                      timeReference="neural_session_seconds", inputFingerprint=stamp,
                                      gpioChannel=np.arange(16), recordings=np.asarray(audits, dtype=object)))
    result["processinginfo"]["eventDigest"] = _event_digest(result)
    return result
