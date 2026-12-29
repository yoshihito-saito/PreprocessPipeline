"""Export verified WILDX sensor observations independently of cameras and Bpod."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .behavior_output import output_version, publish
from .io import validate_mat_output
from .mergepoints import prepare_behavior_timeline
from .wildx_sync import inputs, read_clocked_table, session_epochs, start_reference

_NAMES = ["ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"]
_UNITS = ["m/s^2"] * 3 + ["rad/s"] * 3 + ["uT"] * 3


def _native(epoch, path):
    table, times, clock = read_clocked_table(epoch, path, "imu")
    flags = table.valid_flags.to_numpy(float)
    if not np.isfinite(flags).all() or np.any(flags < 0) or np.any(flags != np.floor(flags)):
        raise ValueError("Invalid IMU validity flags")
    flags = flags.astype(np.int64)
    cols = [name + suffix for name, suffix in zip(
        _NAMES, ["_micro_g"] * 3 + ["_milli_dps"] * 3 + ["_nano_tesla"] * 3
    )]
    data = table[cols].to_numpy(float, copy=True)
    data[:, :3] *= 9.81e-6
    data[:, 3:6] *= np.pi / 180000
    data[:, 6:] *= 0.001
    data[(flags & 1) == 0, :6] = np.nan
    data[(flags & 2) == 0, 6:] = np.nan
    if np.isinf(data).any():
        raise ValueError("Invalid IMU sensor value")
    counters = table.sensor_time_unwrapped.to_numpy(np.int64)
    new_run = (table.segment.diff().ne(0) | table.sequence.diff().ne(1) |
               table.sequence_gap.ne(0) | table.transport_gaps.diff().ne(0) |
               table.queue_overflow.diff().ne(0)).to_numpy()
    clock.update(method="native_i2c_completion_proxy", magFreshnessKnown=False, originalIndex=table.sample_index.to_numpy(),
                 sequence=table.sequence.to_numpy(), counter=counters, flags=flags,
                 pcSeconds=table.pc_unix_seconds.to_numpy(float),
                 lower=table.pc_lower_unix_seconds.to_numpy(float),
                 upper=table.pc_upper_unix_seconds.to_numpy(float))
    return times, data, counters, new_run, np.zeros((len(data), 2), bool), clock


def _grid(epoch, path):
    """Use witnessed NSG1 scheduled slots. Cached copies are not new conversions."""
    folder = path.parent
    info = dict(line.split("=", 1) for line in path.read_text(encoding="utf-8-sig").splitlines() if "=" in line)
    start, reference = start_reference(epoch)
    if (info["schema"] != "NP_IMU_NSG1_GRID_V1" or info["output_grid_hz"].split(";")[0] != "1250"
            or int(info["final_capture_generation"]) != start["capture_generation"]
            or any(info[k].lower() != "true" for k in (
                "grid_phase_qualified", "enforced_schedule_verified", "first_slot_phase_valid"
            ))):
        raise ValueError("Cannot map the IMU grid without a qualified phase and recording identity")
    hz = int(info["phase_source_hz"])
    if (reference.get("offset_source_hz") != hz or hz <= 0 or reference.get("sample_index") != 0
            or reference["sample_rate_numerator"] / reference["sample_rate_denominator"] != epoch.rate):
        raise ValueError("IMU and AP source clocks disagree")
    count = int(info["rows"])
    flags = np.fromfile(folder / "analogin_validity.dat", np.uint8)
    if count <= 0 or len(flags) != count or (folder / "analogin.dat").stat().st_size != count * 32:
        raise ValueError("IMU validity and grid length disagree")
    slots = np.empty(count, np.int64)
    pos = 0
    for piece in pd.read_csv(folder / "imu_grid_segments.csv").itertuples():
        stop = pos + int(piece.row_count)
        if pos != piece.first_file_row or not pos < stop <= count:
            raise ValueError("Invalid IMU segment span")
        slots[pos:stop] = np.arange(piece.first_slot, piece.first_slot + piece.row_count)
        pos = stop
    observed = (flags & 1) != 0
    first = int(info["first_accepted_slot"])
    if (pos != count or np.any(np.diff(slots) <= 0) or not observed.any()
            or slots[observed][0] != first or (flags > 63).any()):
        raise ValueError("Missing IMU slot evidence or conflicting counters")
    # Check sparse and materialized holes against the same slot ledger.
    extent = int(info["slot_extent"])
    gaps = pd.read_csv(folder / "imu_grid_gaps.csv")
    starts = gaps.first_slot.to_numpy(np.int64)
    lengths = gaps.slot_count.to_numpy(np.int64)
    found = slots[observed]
    if (found[-1] >= extent or np.any(lengths <= 0) or np.any(starts < 0)
            or np.any(starts + lengths > extent) or np.any(starts[1:] < starts[:-1] + lengths[:-1])
            or lengths.sum() + found.size != extent
            or np.any(np.searchsorted(found, starts) != np.searchsorted(found, starts + lengths))):
        raise ValueError("IMU gap ledger disagrees with observed slots")
    # SourceWindowVerified bounds the final scheduled copy, independently of
    # grid-phase qualification. Test the complete uncertainty interval of each
    # retained copy against AP rows, even when the original tail failed this test.
    whole_window = info["source_window_verified"].lower()
    denominator = int(info["phase_denominator"])
    lower, upper = (int(info[f"phase_{side}_source_tick_numerator"]) for side in ("lower", "upper"))
    jitter = int(info["maximum_relative_slot_jitter_source_ticks"])
    rate = int(epoch.rate)
    if (whole_window not in {"true", "false"} or denominator <= 0 or not 0 <= lower <= upper
            or jitter < 0 or hz % 1250 or rate != epoch.rate or hz % rate
            or hz // 1250 <= jitter):
        raise ValueError("Invalid IMU phase, jitter or AP source grid")
    phase = np.array([lower, upper], float) / denominator / hz
    offset = phase.mean() - float(reference["offset_source_ticks"]) / hz
    step = hz // 1250 * denominator
    begin = (reference["offset_source_ticks"] + epoch.first * (hz // rate)) * denominator
    end = begin + (epoch.stop - epoch.start) * (hz // rate) * denominator
    delta = jitter * denominator
    # The first slot has a measured interval without relative jitter.
    earliest = first + max(1, (begin - lower + delta + step - 1) // step)
    latest = first + (end - upper - delta - 1) // step
    in_range = observed & ((slots >= earliest) & (slots <= latest))
    if begin <= lower and upper < end:
        in_range |= observed & (slots == first)
    rows = ((slots - first) / 1250 + offset) * epoch.rate - epoch.first
    times = np.where(in_range, (epoch.start + rows) / epoch.rate, np.nan)
    raw = np.fromfile(folder / "analogin.dat", "<i2").reshape(count, 16)[:, 1:10]
    data = raw.astype(float)
    data[raw == -32768] = np.nan
    data[:, :3] *= 9.81 / 4096
    data[:, 3:6] *= np.pi / (180 * 16.4)
    data[:, 6:] *= 0.3
    data[(flags & 35) != 3, :6] = np.nan
    data[(flags & 37) != 5, 6:] = np.nan
    held = (flags[:, None] & np.array([8, 16], np.uint8)) != 0
    clock = dict(recording=epoch.name, method="cached_slots", magFreshnessKnown=True, firstSlotPhaseSeconds=phase,
                 jitterTicks=jitter, sourceHz=hz, sourceWindowVerified=whole_window == "true",
                 referenceProbe=reference["probe"], counter=slots, flags=flags, firstAcceptedSlot=first,
                 firstSlotOffsetSeconds=offset, missingSlots=int(lengths.sum()), gapStarts=starts, gapLengths=lengths,
                 excludedObserved=int(np.count_nonzero(observed & ~in_range)),
                 sampleRate=epoch.rate, accuracy="unmeasured", sourceFile=str(path))
    return times, data, slots, np.r_[True, np.diff(slots) != 1], held, clock


def _regular_grid(times, data, slots, breaks, held, clock):
    """Filter fresh observations separately for each sensor group on the AP time axis."""
    from scipy.signal import firwin, resample_poly

    # Same 2/25 ratio and 501-tap Kaiser low-pass as NeuroLogger. A convolution
    # touching a gap or an unsupported edge must remain invalid, including at cuts.
    kernel = firwin(501, 1 / 25, window=("kaiser", 5.0))
    groups = (slice(0, 6), slice(6, 9))
    slices = []
    for group, cols in enumerate(groups):
        good = np.isfinite(times) & np.isfinite(data[:, cols]).all(axis=1)
        left = np.flatnonzero(good & (breaks | np.r_[True, ~good[:-1]]))
        right = np.flatnonzero(good & np.r_[breaks[1:] | ~good[1:], True]) + 1
        for a, b in zip(left, right, strict=True):
            fresh = np.flatnonzero(~held[a:b, group]) + a
            if len(fresh) < 2:
                continue
            # Interpolate only between real updates in one uninterrupted run.
            # Align each filter to the original slot phase, including after a gap.
            first, last = fresh[0], fresh[-1]
            pad = int((slots[first] - clock["firstAcceptedSlot"]) % 25)
            origin = first - pad
            centers = np.arange((last - origin) * 2 // 25 + 1, dtype=np.int64) * 25
            supported = (centers >= pad * 2 + 250) & (centers <= (last - origin) * 2 - 250)
            if not supported.any():
                continue
            grid = np.arange(first, last + 1)
            block = np.empty((supported.sum(), cols.stop - cols.start))
            for j, col in enumerate(range(cols.start, cols.stop)):
                values = np.interp(grid, fresh, data[fresh, col])
                filtered = resample_poly(np.pad(values, (pad, 0)), 2, 25, window=kernel)
                block[:, j] = filtered[:len(centers)][supported]
            slices.append((origin * 2 + centers[supported], cols, block))
    if not slices:
        raise ValueError(f"{clock['recording']}: no continuous IMU interval supports the 100 Hz filter")
    positions = np.unique(np.concatenate([p for p, _, _ in slices]))
    rows = positions // 2
    result = np.full((len(rows), 9), np.nan)
    for p, cols, values in slices:
        result[np.searchsorted(positions, p), cols] = values
    ticks = slots[rows] * 2 + positions % 2
    t = times[rows] + (positions % 2) / 2500
    clock.update(method="freshLinearKaiser", sourceRateHz=1250, outputRateHz=100,
                 filterTaps=len(kernel), halfSlot=positions % 2 != 0, mappedRows=rows,
                 heldMaskBasis="source slot at or before filter center", biasCorrected=False)
    return t, result, np.r_[True, np.diff(ticks) != 25], rows


_NEUROLOGGER_SHA256 = "97742907dc5c6fbaa69bd8fe5ef95a6eb98bc8e51469ce475d17e575462fd4bf"


@lru_cache(maxsize=1)
def _fusion_backend():
    import hashlib
    import sys
    import types

    try:
        from wild_preprocess.analog import imu_fusion as module
    except ModuleNotFoundError as exc:
        if exc.name != "wild_preprocess":
            raise
        # Only load the reviewed standalone module from the tool checkout.
        from .wildx_sync import tool_checkout

        try:
            path = tool_checkout("Neurologger", "NEUROLOGGER_ROOT") / "Code/wild_preprocess/analog/imu_fusion.py"
            source = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as exc:
            raise ImportError("Install NeuroLogger or set NEUROLOGGER_ROOT") from exc
        if hashlib.sha256(source.encode()).hexdigest() != _NEUROLOGGER_SHA256:
            raise ImportError("Unrecognized NeuroLogger implementation. Install a supported wild_preprocess package.")
        module = types.ModuleType("_preprocess_neurologger_ahrs")
        sys.modules[module.__name__] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
    else:
        # An installed release may use other equations or filter settings.
        try:
            source = Path(module.__file__).read_text(encoding="utf-8-sig")
        except (OSError, TypeError, UnicodeError):
            return module, None
        if hashlib.sha256(source.encode()).hexdigest() != _NEUROLOGGER_SHA256:
            return module, None

    try:
        from ._imu_ahrs import orientations
    except ImportError:
        return module, None
    return module, orientations


def _orientation(times, data, breaks, eligible):
    module, accelerated = _fusion_backend()

    result = np.full((len(times), 4), np.nan)
    # The resampler marks exactly one restart after a missing interval.
    # Comparing adjacent step sizes again would discard the first recovery pair.
    breaks = breaks.copy()
    breaks[1:] |= ~eligible[:-1] | ~eligible[1:]
    # Allocate one slice per eligible run, including after long missing spans.
    starts = np.flatnonzero(eligible & np.r_[True, breaks[1:]])
    stops = np.flatnonzero(eligible & np.r_[breaks[1:], True]) + 1
    for start, stop in zip(starts, stops, strict=True):
        if stop - start < 2:
            continue
        rate = (stop - start - 1) / (times[stop - 1] - times[start])
        run = data[start:stop]
        if accelerated is not None:
            result[start + 1:stop] = accelerated(module, run, rate)
        else:
            reference = module.fuse_imu_ahrs(run[:, :3], run[:, 3:6], run[:, 6:],
                                             sample_rate_hz=rate, include_diagnostics=False)
            result[start + 1:stop] = reference.quaternions[1:]
    return result


def export_imu(basepath: Path, output_dir: Path, basename: str, *, export_dir: Path,
               overwrite=False, fusion=False):
    """Return the independent CellExplorer timeseries destination and processing notes."""
    target = Path(export_dir) / f"{basename}.IMU.timeseries.mat"
    prepare_behavior_timeline(basepath, output_dir, basename)
    epochs = session_epochs(basepath, output_dir, basename)
    paths, stamp = inputs(epochs, "imu")
    from .products import existing_product
    existing = existing_product(Path(export_dir), Path(basepath), target.name, overwrite=overwrite)
    if existing is not None:
        product = validate_mat_output(existing, "IMU")["IMU"]
        info = product.get("processinginfo", {})
        stored = np.atleast_1d(product["timestamps"])
        if (info.get("producer") != "PreprocessPipeline" or info.get("product") != "IMU"
                or info.get("schema") != 1 or not stored.size or not np.isfinite(stored).all()
                or np.any(np.diff(stored) <= 0)
                or np.atleast_2d(product["data"]).shape != (stored.size, 13 if fusion else 9)
                or info.get("inputFingerprint") != stamp or bool(info.get("fusionRequested")) != fusion
                or info.get("timeReference") != "neural_session_seconds"):
            raise ValueError("Existing IMU output does not match source order, timing or fusion request")
        return existing, ["Reused matching IMU output", *map(str, np.atleast_1d(info.get("notes", [])))]
    version = output_version(target, "IMU", overwrite=overwrite)
    notes, blocks, records = [], [], []
    for index, (epoch, path) in enumerate(zip(epochs, paths)):
        if path is None:
            notes.append(f"{epoch.name}: no IMU")
            continue
        reader = _grid if path.name == "analogin_encoding.txt" else _native
        times, data, counters, breaks, held, clock = reader(epoch, path)
        if reader is _grid:
            times, data, breaks, source_rows = _regular_grid(times, data, counters, breaks, held, clock)
            held = held[source_rows]
        else:
            source_rows = np.arange(len(times))
        valid = np.isfinite(times) & np.isfinite(data).any(axis=1)
        rows = np.flatnonzero(valid)
        if not rows.size or np.any(np.diff(times[rows]) <= 0):
            raise ValueError(f"{epoch.name}: missing or nonmonotone IMU times")
        # Retain physical axes. A recording-wide median can remove genuine rotations.
        if reader is _native:
            clock.update(mappedRows=rows, excludedRows=np.flatnonzero(~valid), biasCorrected=False)
        else:
            notes.append(f"{epoch.name}: {len(rows)} filtered rows at 100 Hz, {clock['missingSlots']} missing slots, "
                         f"{clock['excludedObserved']} outside verified AP coverage")
        results = data[rows]
        fresh_known = np.ones_like(held)
        fresh_known[:, 1] = clock["magFreshnessKnown"]
        if fusion:
            eligible = fresh_known.all(axis=1) & valid & np.isfinite(data).all(axis=1)
            if reader is _native:
                eligible &= ~held.any(axis=1)
            quat = np.full((len(rows), 4), np.nan)
            if eligible.any():
                try:
                    quat = _orientation(times, data, breaks, eligible)[rows]
                except ImportError as exc:
                    notes.append(f"Orientation unavailable ({exc}). Preserved sensor axes.")
            elif not clock["magFreshnessKnown"]:
                notes.append(f"{epoch.name}: native CSV lacks per-row magnetometer freshness")
            if not np.isfinite(quat).all(axis=1).any():
                notes.append(f"{epoch.name}: no qualified nine-axis orientation")
            results = np.column_stack((results, quat))
        blocks.append((times[rows], results, source_rows[rows], held[rows], fresh_known[rows], np.full(len(rows), index)))
        records.append(clock)
        del data, times, counters, held, breaks
    if inputs(session_epochs(basepath, output_dir, basename), "imu")[1] != stamp:
        raise ValueError("IMU input changed while processing")
    t, values, source, held, held_known, recording = (np.concatenate(parts) for parts in zip(*blocks))
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("IMU times must increase across recordings")
    product = dict(timestamps=t[:, None], data=values, channelNames=np.asarray(
        _NAMES + (["qw", "qx", "qy", "qz"] if fusion else []), object),
        units=np.asarray(_UNITS + (["1"] * 4 if fusion else []), object),
        validMask=np.isfinite(values), heldMask=held, heldKnown=held_known, sourceRow=source, epochIndex=recording,
        processinginfo=dict(schema=1, heldGroups=np.array(["accelGyro", "mag"], object),
                            orientationMethod="NeuroLogger AHRS wxyz" if fusion else "disabled",
                            orientationAvailable=bool(fusion and np.isfinite(values[:, 9:]).all(axis=1).any()),
                            calibrated=False, timeReference="neural_session_seconds", indexBase=0,
                            inputFingerprint=stamp, fusionRequested=fusion, notes=np.asarray(notes, object),
                            recordings=np.asarray(records, object), epochNames=np.asarray([e.name for e in epochs], object)))
    if all(rec.get("outputRateHz") == 100 for rec in records):
        product["sr"] = 100.0
    publish(target, "IMU", product, version)
    return target, notes
