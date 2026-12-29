"""Read-only LFP detection and CellExplorer event export for the GUI worker."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from threading import Event, Thread
from typing import Any

import numpy as np
from scipy.io import loadmat, savemat

from src.preprocess.paths import reject_links, require_separate_paths
from src.preprocess.session_lineage import read_aster_continuity, source_stamp
from src.preprocess.transfer import file_digest
from src.preprocess.wildx_np import independent_lf_clock

from .config_model import _raw_recording_is_present
from .lfp_recording import LfpRecording, _interval_rows, _same_metadata, _session_struct

RESULT_PREFIX = "@@LFP_DETECTION@@"
TARGETS = {
    "Ripple": ("SWR", "ripples", ("Ripple", "SharpWave"), 0),
    "SlowWave": ("Delta waves", "deltaWaves", ("SlowWave",), 3),
    "DentateSpike": ("Dentate spikes", "dentateSpikes", ("DentateSpike", "DentateMolecular"), 4),
    "Theta": ("Theta cycles", "thetacycles", ("Theta",), 5),
}
STATE_KEYS = {"Wake": "WAKEstate", "NREM": "NREMstate", "REM": "REMstate"}
BLOCK_SECONDS = 600
PADDING_SECONDS = 10
DETECTOR_VERSION = 1
NEURO_PY_REVISION = "3a46a79501c493638b1c047c9b92f8a664c8e806"


class DetectionCancelled(Exception):
    """The parent requested cancellation or closed its dedicated control pipe."""


def _check_cancelled(cancelled: Event) -> None:
    if cancelled.is_set():
        raise DetectionCancelled


def source_files(lfp: Path, xml: Path | None = None, chanmap: Path | None = None) -> dict[str, list[int] | None]:
    paths = {
        lfp, lfp.with_suffix(".session.mat"), lfp.with_suffix(".MergePoints.events.mat"),
        lfp.with_suffix(".lfp_metadata.json"), lfp.with_suffix(".SleepState.states.mat"),
        lfp.with_suffix(".EMGFromLFP.LFP.mat"), xml or lfp.with_suffix(".xml"),
        chanmap or lfp.parent / "chanMap.mat",
    }
    if chanmap is None:
        paths.add(lfp.with_suffix(".chanMap.mat"))
    return {str(path.resolve()): source_stamp(path) for path in sorted(paths)}


def check_sources(files: dict[str, list[int] | None]) -> None:
    for path, stamp in files.items():
        if source_stamp(Path(path)) != stamp:
            raise ValueError(f"Detection input changed: {Path(path).name}. Reload the preview.")


def local_session_dir(root: Path, existing: Path | None, basename: str) -> Path:
    if not basename or basename in {".", ".."} or Path(basename).name != basename:
        raise ValueError("Select one valid local session name.")
    root = root.expanduser().absolute()
    reject_links(root)
    root = root.resolve()
    folder = root / basename
    if existing is not None and existing.name == basename:
        candidate = existing.expanduser().absolute()
        resolved = candidate.resolve()
        if resolved != root and resolved.is_relative_to(root):
            reject_links(candidate)
            folder = candidate
    reject_links(folder)
    return folder.resolve()


def verify_local_output(folder: Path, lfp: Path, raw_roots: list[Path]) -> None:
    reject_links(folder)
    if folder.name != lfp.stem:
        raise ValueError("Output folder name differs from the saved LFP session.")
    if folder.exists():
        if not folder.is_dir() or _raw_recording_is_present(folder):
            raise ValueError(f"Output must be a processed local session folder: {folder}")
        source_session = lfp.with_suffix(".session.mat")
        for metadata in folder.glob("*.session.mat"):
            reject_links(metadata)
            session = _session_struct(metadata)
            general = session.get("general", {})
            if metadata.name.casefold() != f"{lfp.stem}.session.mat".casefold():
                copy = loadmat(metadata, simplify_cells=True, variable_names=["preprocessLfpViewer"]).get("preprocessLfpViewer")
                if (isinstance(copy, dict) and copy.get("version") == 1 and "manualBad" in copy
                        and isinstance(general, dict) and general.get("name") == lfp.stem):
                    original = _session_struct(source_session)
                    original_general = original.get("general", {})
                    if _same_metadata(session.get("extracellular"), original.get("extracellular")):
                        if _same_metadata(general.get("basePath"), original_general.get("basePath")):
                            continue
                        continuity = read_aster_continuity(source_session)
                        if continuity is not None and isinstance(copy.get("autoSource"), str):
                            receipt = continuity[0]
                            sources = json.loads(copy["autoSource"])
                            if (isinstance(sources, dict)
                                    and sources.get(str(source_session.resolve())) == receipt["beforeStamp"]
                                    and _same_metadata(general.get("basePath"), receipt["beforeBasePath"])):
                                continue
                raise ValueError(f"Different session metadata found in the output folder: {metadata}")
            if not isinstance(general, dict) or general.get("name", lfp.stem) != lfp.stem:
                raise ValueError(f"Different session metadata found in the output folder: {metadata}")
            if folder != lfp.parent and not metadata.samefile(source_session):
                if file_digest(metadata) != file_digest(source_session):
                    raise ValueError(f"Cannot verify that this local session belongs to the selected LFP: {folder}")
        local_lfp = folder / lfp.name
        reject_links(local_lfp)
        if local_lfp.is_file() and not local_lfp.samefile(lfp):
            raise ValueError("The local session has a different LFP. Preview saved LFP before detection.")
    for raw in raw_roots:
        if (raw.resolve() == folder and folder == lfp.parent and not (folder / f"{lfp.stem}.dat").is_file()
                and folder.is_dir() and not _raw_recording_is_present(folder)):
            # A saved-LFP-only local session can be both the input and output folder.
            continue
        require_separate_paths(raw, folder)


def result_identity(path: Path) -> dict | None:
    reject_links(path)
    stamp = source_stamp(path)
    if stamp is None:
        return None
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Event output is not an unlinked regular file: {path}")
    digest = file_digest(path)
    if source_stamp(path) != stamp:
        raise ValueError(f"Event output changed while being inspected: {path}")
    return {"stamp": stamp, "sha256": digest}


def event_path(folder: Path, basename: str, target: str) -> Path:
    return folder / f"{basename}.{TARGETS[target][1]}.events.mat"


def tagged_channels(target: str, tags: dict[str, list[int]], count: int,
                    protected: set[int]) -> tuple[int, ...]:
    roles = TARGETS[target][2]
    if target == "Ripple" and tags.get("RippleNoise"):
        roles += ("RippleNoise",)
    channels = []
    for role in roles:
        selected = tags.get(role, [])
        if len(selected) != 1:
            raise ValueError(f"Assign exactly one {role} channel.")
        channel = selected[0]
        if not isinstance(channel, int) or not 0 <= channel < count:
            raise ValueError(f"{role} does not identify a channel in the saved LFP.")
        if channel in protected or channel in tags.get("Bad", ()):
            raise ValueError(f"{role} channel {channel} is Bad or disconnected.")
        channels.append(channel)
    if len(channels) != len(set(channels)):
        raise ValueError("Assign distinct channels to the detector roles.")
    return tuple(channels)


def verified_edges(recording: LfpRecording) -> tuple[int, ...]:
    sidecar = recording.path.with_suffix(".lfp_metadata.json")
    if sidecar.is_file():
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        intervals = _interval_rows(data["concatenated_sample_intervals"])
        if (data.get("format") != "WILDX NP derived LFP" or data.get("format_version") != 1
                or data["sampling_frequency"] != recording.rate or data["num_channels"] != recording.count
                or data["dtype"] != "<i2" or not intervals.size
                or not np.isfinite(intervals).all() or np.any(intervals != np.rint(intervals))
                or np.any(intervals[:, 1] <= intervals[:, 0]) or intervals[0, 0] != 0
                or not np.array_equal(intervals[1:, 0], intervals[:-1, 1])
                or intervals[-1, 1] != recording.sample_count):
            raise ValueError("The saved LF sample-grid metadata does not match the LFP file.")
        return (0, *(int(stop) for stop in intervals[:, 1]))
    if issue := recording.display_filter_boundary_error():
        raise ValueError(issue)
    if recording.filter_edges is not None:
        return recording.filter_edges
    if len(recording.session_epochs) > 1:
        raise ValueError("Multiple saved epochs require verified MergePoints or LF grid metadata.")
    return (0, recording.sample_count)


def _emit(kind: str, **data: Any) -> None:
    print(RESULT_PREFIX + json.dumps({"kind": kind, **data}), flush=True)


def _blocks(edges: tuple[int, ...], rate: float, start: float, stop: float):
    unit = max(1, min(750_000, round(BLOCK_SECONDS * rate)))
    pad = round(PADDING_SECONDS * rate)
    first, last = int(np.ceil(start * rate)), int(np.ceil(stop * rate))
    for lo, hi in pairwise(edges):
        for left in range(max(lo, first), min(hi, last), unit):
            right = min(left + unit, last, hi)
            yield left, right, max(lo, left - pad), min(hi, right + pad)


def _sleep_intervals(recording: LfpRecording, state: str) -> np.ndarray:
    from neuro_py.io.matlab import load_mat

    path = recording.path.with_suffix(".SleepState.states.mat")
    data = load_mat(path)["SleepState"]
    rows = _interval_rows(data["ints"][STATE_KEYS[state]])
    if (not np.isfinite(rows).all() or np.any(rows[:, 0] < 0)
            or np.any(rows[:, 1] <= rows[:, 0])
            or np.any(rows[:, 1] > recording.duration + 1 / recording.rate)):
        raise ValueError(f"{state} intervals do not match the LFP timeline.")
    return rows


def _emg_trace(recording: LfpRecording) -> tuple[np.ndarray, np.ndarray]:
    from neuro_py.io.matlab import load_mat

    path = recording.path.with_suffix(".EMGFromLFP.LFP.mat")
    data = load_mat(path)["EMGFromLFP"]
    times = np.asarray(data["timestamps"], dtype=float).reshape(-1)
    values = np.asarray(data["data"], dtype=float).reshape(-1)
    if (len(times) < 2 or len(times) != len(values) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or times[0] < 0
            or times[-1] > recording.duration + 1 / recording.rate):
        raise ValueError("EMG timestamps do not match the LFP timeline.")
    return times, values


def _swr(values, timestamps, rate, channels, settings) -> np.ndarray:
    from neuro_py.detectors.sharp_wave_ripple import detect_sharp_wave_ripples

    events = detect_sharp_wave_ripples(
        ripple_signal=values[:, 0], sharp_wave_signal=values[:, 1],
        noise_signal=values[:, 2] if len(channels) == 3 else None,
        fs=rate, timestamps=timestamps, ripple_channel=channels[0],
        sharp_wave_channel=channels[1], noise_channel=channels[2] if len(channels) == 3 else None,
        high_threshold=settings["swr_threshold"],
        noise_threshold=settings["noise_threshold"] if len(channels) == 3 else None,
        require_sharp_wave=True, save_mat=False,
    )
    return events[["start", "stop", "peaks", "amplitude"]].to_numpy(dtype=float)


def _delta(values, timestamps, rate, channels, settings, recording, nrem, emg, state):
    from neuro_py.detectors.delta_wave import detect_delta_waves

    events = detect_delta_waves(
        basepath=str(recording.basepath) if nrem or emg is not None else None,
        lfp=values[:, 0], fs=rate, channel=channels[0], timestamps=timestamps,
        nrem_restrict=nrem, emg_threshold=0.6 if emg is not None else np.inf,
        detection_epochs=state, threshold=settings["delta_threshold"], verify_firing=False, save_mat=False,
    )
    intervals = _interval_rows(events.attrs["detectorinfo"]["detectionintervals"])
    return events[["start", "stop", "peaks", "amplitude"]].to_numpy(dtype=float), intervals


def _dentate(values, timestamps, rate, channels, settings, emg, scratch: Path) -> np.ndarray:
    from neuro_py.detectors.dentate_spike import DetectDS, nel
    from scipy.signal import find_peaks

    class ArrayDetectDS(DetectDS):
        def get_xml_data(self):
            # The read-only input was already checked against the session metadata.
            self.fs = rate

    origin = timestamps[0]
    if emg is None:
        # DetectDS always asks its loader for a high-EMG mask. NaNs explicitly
        # represent missing measurements and yield neither high nor low intervals.
        local_emg = np.full(2, np.nan)
        local_times = np.array([0.0, max(1 / rate, timestamps[-1] - origin)])
    else:
        times, local_emg = emg
        local_times = times - origin
    savemat(scratch / f"{scratch.name}.EMGFromLFP.LFP.mat", {
        "EMGFromLFP": {"timestamps": local_times, "data": local_emg}
    }, oned_as="row")
    detector = ArrayDetectDS(
        str(scratch), hilus_ch=channels[0], mol_ch=channels[1], method="seperately",
        primary_thres_hilus=settings["dentate_threshold"],
    )
    detector.lfp = nel.AnalogSignalArray(
        data=values.T, timestamps=timestamps - origin, fs=rate,
    )
    # The pinned detector cannot index an empty nelpy interval array.
    # Check its unchanged candidate criteria before invoking the joint detector.
    detector.get_filtered_lfp()
    filtered = detector.filtered_lfp.data
    widths = [int(detector.min_duration * rate), int(detector.max_duration * rate)]
    for signal, polarity, z in (
        (filtered[0], 1, detector.primary_thres_hilus),
        (filtered[1], -1, detector.primary_thres_mol),
    ):
        peaks, _ = find_peaks(polarity * signal, height=signal.mean() + z * signal.std(), width=widths)
        if not peaks.size:
            return np.empty((0, 4))
    try:
        detector.detect_ds()
    except TypeError:
        # With high EMG available, upstream also indexes the empty union
        # when neither layer has mutually overlapping candidates.
        if not hasattr(detector, "ds_epoch") or not detector.ds_epoch.isempty:
            raise
    if detector.ds_epoch.isempty:
        return np.empty((0, 4))
    return np.column_stack((detector.ds_epoch.data + origin, detector.peaks + origin, detector.peak_val))


def _theta(values, timestamps, rate, settings) -> np.ndarray:
    from neuro_py.lfp.theta_cycles import _detect_bycycle_features, filter_signal

    thresholds = {
        "amp_fraction": 0.1, "amp_consistency": 0.4, "period_consistency": 0.5,
        "monotonicity": 0.6, "min_n_cycles": settings["theta_cycles"],
    }
    filtered = filter_signal(values[:, 0], rate, "lowpass", 48, remove_edges=False)
    cycles = _detect_bycycle_features(filtered, rate, (6, 10), thresholds)
    if len(cycles) < 2:
        return np.empty((0, 4))
    use = cycles["is_burst"].to_numpy(dtype=bool)[1:]
    maxima = cycles["sample_peak"].to_numpy(dtype=int)
    minima = cycles["sample_last_trough"].to_numpy(dtype=int)[1:]
    valid = use & (maxima[:-1] < minima) & (minima < maxima[1:])
    return np.column_stack((
        timestamps[maxima[:-1][valid]], timestamps[maxima[1:][valid]],
        timestamps[minima[valid]], cycles["band_amp"].to_numpy(dtype=float)[1:][valid],
    ))


def _eligible_events(rows: np.ndarray, core: tuple[float, float], requested: tuple[float, float],
                     state: np.ndarray | None) -> np.ndarray:
    if not rows.size:
        return rows
    keep = (np.isfinite(rows[:, :3]).all(axis=1) & (rows[:, 0] <= rows[:, 2])
            & (rows[:, 2] <= rows[:, 1]) & (rows[:, 0] < rows[:, 1])
            & (rows[:, 2] >= core[0]) & (rows[:, 2] < core[1])
            & (rows[:, 0] >= requested[0]) & (rows[:, 1] <= requested[1]))
    if state is not None:
        in_state = np.zeros(len(rows), dtype=bool)
        for start, stop in state:
            in_state |= (rows[:, 0] >= start) & (rows[:, 1] <= stop)
        keep &= in_state
    return rows[keep]


def _clip_intervals(rows: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    clipped = np.column_stack((np.maximum(rows[:, 0], bounds[0]), np.minimum(rows[:, 1], bounds[1])))
    return clipped[clipped[:, 1] > clipped[:, 0]]


def _effective_intervals(core: tuple[float, float], state: np.ndarray | None,
                         usable: np.ndarray | None) -> np.ndarray:
    if usable is None:
        usable = np.asarray([core])
    clipped = _clip_intervals(usable, core)
    if state is None or not len(clipped):
        return clipped
    if not len(state):
        return np.empty((0, 2))
    return np.concatenate([_clip_intervals(clipped, tuple(bounds)) for bounds in state])


@contextmanager
def _exclusive_output_lock(path: Path):
    reject_links(path)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError(f"LFP result is locked: {path}") from None
    try:
        os.write(fd, f"pid={os.getpid()}".encode("ascii"))
        yield
    finally:
        try:
            owned = os.fstat(fd)
        finally:
            os.close(fd)
        try:
            current = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if (owned.st_dev, owned.st_ino) == (current.st_dev, current.st_ino):
                path.unlink()


def _publish(path: Path, target: str, rows: np.ndarray, channels: tuple[int, ...],
             parameters: dict, intervals: list[list[float]], rate: float,
             provenance: dict, expected: dict | None, cancelled: Event) -> int:
    label, field, _, _ = TARGETS[target]
    rows = rows[np.sort(np.unique(rows[:, :3], axis=0, return_index=True)[1])]
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    timestamps, peaks = rows[:, :2], rows[:, 2]
    info = {
        "detectorname": f"neuro_py {label}", "samplingRate": rate,
        "channels": np.asarray(channels) + 1, "channels0": np.asarray(channels),
        "detectionintervals": np.asarray(intervals).reshape(-1, 2),
        "detectionparms": parameters,
        "preprocessPipeline": json.dumps(provenance, sort_keys=True),
        "preprocessDetectorVersion": DETECTOR_VERSION, "neuroPyRevision": NEURO_PY_REVISION,
    }
    payload = {
        "timestamps": timestamps, "peaks": peaks, "duration": timestamps[:, 1] - timestamps[:, 0],
        "center": timestamps.mean(axis=1), "amplitude": rows[:, 3],
        "amplitudeUnits": "zscore" if target == "SlowWave" else "counts",
        "eventID": np.empty(0), "eventIDlabels": np.empty(0), "eventIDbinary": np.empty(0),
        "detectorinfo": info,
    }
    if target == "Theta":
        info["theta_channel"] = channels[0]
        payload["amplitudes"] = payload["amplitude"]
    elif target == "DentateSpike":
        info["h_channel"], info["ml_channel"] = channels
        payload["amplitudes"] = payload["amplitude"]
    elif target == "Ripple":
        parameters["ripple_channel"] = channels[0]

    reject_links(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".partial")
    staging = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as handle:
            savemat(handle, {field: payload}, oned_as="column", long_field_names=True)
            handle.flush()
            os.fsync(handle.fileno())
        _check_cancelled(cancelled)
        lock = path.with_name(f".{path.name}.lock")
        with _exclusive_output_lock(lock):
            reject_links(path)
            check_sources(provenance["sources"])
            if result_identity(path) != expected:
                raise ValueError(f"Existing result changed after confirmation. Preserved {path.name}.")
            _check_cancelled(cancelled)
            if expected is not None:
                os.replace(staging, path)
            elif os.name == "nt":
                staging.rename(path)
            else:
                os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    return len(rows)


def run_detection(request: dict, *, cancelled: Event | None = None) -> None:
    if cancelled is None:
        cancelled = Event()
    _check_cancelled(cancelled)
    lfp = Path(request["lfp"])
    xml = Path(request["xml"]) if request["xml"] else None
    chanmap = Path(request["chanmap"]) if request["chanmap"] else None
    files = request["sources"]
    check_sources(files)
    recording = LfpRecording(lfp, chanmap, xml_path=xml, load_events=False)
    if recording.general.get("name", recording.basename) != recording.basename:
        raise ValueError("The .session.mat belongs to a different recording.")
    if recording.map_invalid or recording.xml_mapping_error:
        raise ValueError(recording.channel_mapping_issue or "The saved LFP channel configuration is invalid.")
    edges = verified_edges(recording)
    start = request["start"]
    stop = recording.duration if request["stop"] is None else request["stop"]
    if not 0 <= start < stop <= recording.duration + 1e-9:
        raise ValueError(f"Enter a range inside the {recording.duration:.6f} s LFP.")
    stop = min(stop, recording.duration)
    blocks = list(_blocks(edges, recording.rate, start, stop))
    if not blocks:
        raise ValueError("No saved LFP samples fall inside that range.")
    destination = local_session_dir(
        Path(request["local_root"]), Path(request["existing"]) if request["existing"] else None, recording.basename,
    )
    if destination != Path(request["output"]):
        raise ValueError("The local destination changed after confirmation.")
    raw_roots = [Path(path) for path in request["raw_roots"]]
    verify_local_output(destination, lfp, raw_roots)
    _check_cancelled(cancelled)
    destination.mkdir(parents=True, exist_ok=True)
    verify_local_output(destination, lfp, raw_roots)
    _emit("output", path=str(destination))
    provenance = {
        "version": DETECTOR_VERSION, "lfp": str(lfp), "sources": files,
        "interval_seconds": [start, stop], "tags": request["tags"], "settings": request["settings"],
    }
    targets = request["targets"]
    options = request["settings"]
    independent = independent_lf_clock(lfp)
    settings = {**options, "blockSeconds": BLOCK_SECONDS, "paddingSeconds": PADDING_SECONDS,
                "verifyFiring": False}
    with tempfile.TemporaryDirectory(prefix="preprocess-dentate-") as scratch:
        for index, target in enumerate(targets):
            try:
                _check_cancelled(cancelled)
                check_sources(files)
                channels = tagged_channels(target, request["tags"], recording.count, recording.protected)
                state = None if options["state"] == "All" else _sleep_intervals(recording, options["state"])
                nrem = (target == "SlowWave" and options["state"] == "All" and options["metadata"]
                        and lfp.with_suffix(".SleepState.states.mat").is_file())
                use_emg = (target in {"SlowWave", "DentateSpike"} and options["metadata"]
                           and lfp.with_suffix(".EMGFromLFP.LFP.mat").is_file())
                if independent and (nrem or use_emg or state is not None):
                    raise ValueError("This independent LF clock has no verified AP/state alignment. Choose LFP only and All states.")
                if nrem:
                    _sleep_intervals(recording, "NREM")
                emg = _emg_trace(recording) if use_emg else None
                all_rows = []
                intervals = []
                processed = False
                rate = recording.rate
                for i, (left, right, first, last) in enumerate(blocks):
                    _check_cancelled(cancelled)
                    check_sources(files)
                    _emit("progress", target=target, value=index * len(blocks) + i, total=len(targets) * len(blocks))
                    if last - first < max(64, round(rate * (3 if target in {"Theta", "SlowWave"} else 0.5))):
                        continue
                    processed = True
                    usable = None
                    values = recording.read_samples(first, last, list(channels)).astype(float)
                    times = np.arange(first, last, dtype=float) / rate
                    if target == "Ripple":
                        rows = _swr(values, times, rate, channels, options)
                    elif target == "SlowWave":
                        rows, usable = _delta(values, times, rate, channels, options, recording, nrem, emg, state)
                    elif target == "DentateSpike":
                        rows = _dentate(values, times, rate, channels, options, emg, Path(scratch))
                    else:
                        rows = _theta(values, times, rate, options)
                    core = left / rate, right / rate
                    core = max(start, core[0]), min(stop, core[1])
                    intervals.extend(_effective_intervals(core, state, usable).tolist())
                    all_rows.append(_eligible_events(rows, core, (start, stop), state))
                if not processed:
                    raise ValueError("The verified LFP intervals are too short for this detector.")
                _check_cancelled(cancelled)
                verify_local_output(destination, lfp, raw_roots)
                output = event_path(destination, recording.basename, target)
                count = _publish(
                    output, target, np.concatenate(all_rows), channels,
                    {**settings, "nremUsed": nrem, "emgUsed": use_emg}, intervals, rate,
                    provenance, request["expected"][target], cancelled,
                )
                _emit("saved", target=target, path=str(output), count=count)
            except DetectionCancelled:
                raise
            except ImportError as exc:
                _emit("failed", target=target, message=f"{exc}. Install the pinned [lfp] extra.")
            except Exception as exc:
                _emit("failed", target=target, message=str(exc))
        _emit("done")


def _watch_parent_pipe(cancelled: Event) -> None:
    # Do not block on a buffered Python stream during interpreter shutdown.
    try:
        os.read(sys.stdin.fileno(), 1)
    except OSError:
        pass
    cancelled.set()


if __name__ == "__main__":
    try:
        # An older GUI closes stdin after sending its unframed JSON request.
        # Only the new protocol keeps the dedicated control pipe open.
        request = json.loads(sys.stdin.readline())
        cancelled = Event()
        if request.get("cancel_on_stdin_eof"):
            Thread(target=_watch_parent_pipe, args=(cancelled,), daemon=True).start()
        run_detection(request, cancelled=cancelled)
    except DetectionCancelled:
        _emit("cancelled")
    except Exception as exc:
        _emit("error", message=str(exc))
        sys.exit(1)
