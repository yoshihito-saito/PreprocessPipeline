from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import savemat
from .io import atomic_save_figure, atomic_savemat, atomic_write_path, validate_mat_output


ANALOG_FIGURE = Path("pulses/analogPulsesDetection.png")
DIGITAL_FIGURE = Path("Pulses/digitalIn.png")


ANALOG_BEHAVIOR_DEFAULT_FS = 1250.0
ANALOG_PULSE_PERIOD_LAG_SEC = 20.0
DIGITAL_PERIOD_LAG_SEC = 5.0
ANALOG_EM_THRESHOLD = 0.3


def _concat_binary_files(paths: list[Path], out_path: Path, overwrite: bool) -> Path | None:
    if not paths:
        return None
    if out_path.exists() and not overwrite:
        if not out_path.is_file() or out_path.stat().st_size == 0:
            raise ValueError(f"Invalid existing intermediate binary with overwrite=False: {out_path}")
        return out_path

    expected_size = sum(int(p.stat().st_size) for p in paths)
    def _write(temporary: Path) -> None:
        with open(temporary, "wb") as fout:
            for p in paths:
                with open(p, "rb") as fin:
                    while True:
                        chunk = fin.read(1024 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
    def _validate(temporary: Path) -> None:
        if temporary.stat().st_size != expected_size:
            raise ValueError(f"Incomplete intermediate binary: {temporary}")
    return atomic_write_path(out_path, _write, validator=_validate)


def materialize_intermediate_dat(
    *,
    output_dir: Path,
    basename: str,
    analogin_paths: list[Path],
    digitalin_paths: list[Path],
    auxiliary_paths: list[Path],
    supply_paths: list[Path],
    time_paths: list[Path],
    sample_counts: list[int],
    overwrite: bool,
) -> dict[str, Path]:
    out: dict[str, Path] = {}

    p = _concat_binary_files(analogin_paths, output_dir / "analogin.dat", overwrite)
    if p is not None:
        out["analogin"] = p

    p = _concat_binary_files(digitalin_paths, output_dir / "digitalin.dat", overwrite)
    if p is not None:
        out["digitalin"] = p

    p = _concat_binary_files(auxiliary_paths, output_dir / "auxiliary.dat", overwrite)
    if p is not None:
        out["auxiliary"] = p

    p = _concat_binary_files(supply_paths, output_dir / "supply.dat", overwrite)
    if p is not None:
        out["supply"] = p

    p = _concat_binary_files(time_paths, output_dir / "time.dat", overwrite)
    if p is not None:
        out["time"] = p

    if "time" not in out:
        time_auto = output_dir / "time.dat"
        if overwrite or not time_auto.exists():
            t = (
                np.concatenate([np.arange(n, dtype=np.int64) for n in sample_counts])
                if sample_counts
                else np.array([], dtype=np.int64)
            )
            t.tofile(time_auto)
        out["time"] = time_auto

    return out


def _normalize_channel_indices(channels: list[int] | None, n_channels: int) -> list[int]:
    if n_channels <= 0:
        return []
    if not channels:
        return list(range(n_channels))

    vals = [int(ch) for ch in channels]
    invalid = [v for v in vals if v < 0 or v >= n_channels]
    if invalid:
        raise ValueError(
            f"Channel indices must be 0-based and within [0, {n_channels - 1}]. "
            f"Got invalid values: {sorted(set(invalid))}"
        )
    seen: set[int] = set()
    normalized: list[int] = []
    for v in vals:
        if v in seen:
            continue
        seen.add(v)
        normalized.append(v)
    return normalized


def _decode_analog_counts(
    raw: np.ndarray, openephys_adc_epochs: list[tuple[int, int, list[float]]] | None,
) -> np.ndarray:
    """Recover signed OE counts without modifying the sidecar's stored words."""
    decoded = raw.astype(np.float64)
    for start, stop, _gains in openephys_adc_epochs or []:
        decoded[start:stop] = raw[start:stop].view(np.int16)
    return decoded


def _build_analog_behavior_struct(
    *,
    analog_data_u16: np.ndarray,
    active_channels_1based: list[int],
    sampling_rate: float = ANALOG_BEHAVIOR_DEFAULT_FS,
    interval_start: float = 0.0,
    openephys_adc_epochs: list[tuple[int, int, list[float]]] | None = None,
) -> dict[str, Any]:
    n_samples = int(analog_data_u16.shape[0])
    scaled = analog_data_u16.astype(np.float64)
    scaled -= 6800.0
    scaled *= 5.0
    scaled /= 59000.0 - 6800.0
    for start, stop, gains in openephys_adc_epochs or []:
        for pos in range(start, stop, 1_000_000):
            end = min(pos + 1_000_000, stop)
            scaled[pos:end] = analog_data_u16[pos:end].view(np.int16).astype(np.float64) * gains

    timestamps = (np.arange(1, n_samples + 1, dtype=np.float64) / float(sampling_rate)).reshape(-1, 1)
    if interval_start > 0:
        timestamps = timestamps + np.floor(interval_start * sampling_rate) / sampling_rate
        timestamps = timestamps - 1.0 / float(sampling_rate)
    duration = float(n_samples) / float(sampling_rate)

    analog_inp = {
        "Filename": "analogin.dat",
        "data": scaled,
        "timestamps": timestamps,
        "channels": np.asarray(active_channels_1based, dtype=np.float64).reshape(1, -1),
        "samplingRate": float(sampling_rate),
        "interval": np.asarray([[float(interval_start), float(interval_start) + duration]], dtype=np.float64),
        "duration": duration,
        "region": "analog",
    }
    if openephys_adc_epochs:
        analog_inp["adcDecoding"] = "openephys_signed_int16"
        analog_inp["adcSignedEpochSamples"] = np.asarray([(s, e) for s, e, _g in openephys_adc_epochs])
        analog_inp["units"] = "V"
    return analog_inp


def _find_rising_falling_edges_matlab(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = np.diff(binary.astype(np.int8))
    # MATLAB getAnalogPulses/getDigitalIn use find(diff(...)==...) and strfind([0,1]/[1,0]),
    # both of which return the transition index itself (no +1 shift).
    rising = np.flatnonzero(diff == 1).astype(np.int64)
    falling = np.flatnonzero(diff == -1).astype(np.int64)
    return rising, falling


def _pair_intervals(on_times: np.ndarray, off_times: np.ndarray) -> np.ndarray:
    if on_times.size == 0 or off_times.size == 0:
        return np.empty((2, 0), dtype=np.float64)

    off_idx = np.searchsorted(off_times, on_times, side="right")
    valid = off_idx < off_times.size
    if not np.any(valid):
        return np.empty((2, 0), dtype=np.float64)

    on_valid = on_times[valid]
    off_valid = off_times[off_idx[valid]]
    return np.vstack([on_valid, off_valid]).astype(np.float64)


def _build_periods(intervals_2xN: np.ndarray, lag_sec: float) -> np.ndarray:
    if intervals_2xN.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    starts = intervals_2xN[0, :]
    ends = intervals_2xN[1, :]
    periods: list[list[float]] = [[float(starts[0]), np.nan]]
    gap_idx = np.flatnonzero(np.diff(starts) > float(lag_sec))
    for idx in gap_idx:
        periods[-1][1] = float(ends[idx])
        periods.append([float(starts[idx + 1]), np.nan])
    periods[-1][1] = float(ends[-1])
    return np.asarray(periods, dtype=np.float64)


def _baseline_correct_by_epochs(signal: np.ndarray, merge_timestamps_sec: np.ndarray | None, sr: float) -> np.ndarray:
    if merge_timestamps_sec is None:
        return signal
    ts = np.asarray(merge_timestamps_sec, dtype=np.float64)
    if ts.ndim != 2 or ts.shape[1] != 2:
        return signal

    corrected = signal.copy()
    n = corrected.size
    for start_sec, stop_sec in ts:
        start = max(0, int(np.floor(float(start_sec) * float(sr))))
        stop = min(n, int(np.floor(float(stop_sec) * float(sr))))
        if stop <= start:
            continue
        med = np.median(corrected[start:stop])
        corrected[start:stop] = corrected[start:stop] - med
    return corrected


def _effectiveness_metric(signal: np.ndarray) -> float:
    if signal.size < 2:
        return 0.0
    v = float(np.var(signal))
    if v <= 0.0:
        return 0.0
    midpoint = 0.5 * (float(np.min(signal)) + float(np.max(signal)))
    upper = signal >= midpoint
    lower = ~upper
    pu = float(np.mean(upper))
    pl = float(np.mean(lower))
    vu = float(np.var(signal[upper])) if np.any(upper) else 0.0
    vl = float(np.var(signal[lower])) if np.any(lower) else 0.0
    return 1.0 - (pu * vu + pl * vl) / v


def _camera_cadence_matches(
    signal: np.ndarray, threshold: float, sr: float, fps: float, tolerance: float,
    epochs: list[tuple[int, int, list[float]]],
    fps_by_epoch: list[float] | None = None,
) -> bool:
    """Check bounded native-rate windows for a regular camera frame clock."""
    if fps <= 0:
        return False
    window = max(1, int(10 * sr))
    for idx, (start, stop, _gains) in enumerate(epochs):
        epoch_fps = fps_by_epoch[idx] if fps_by_epoch is not None else fps
        for pos in (start, max(start, (start + stop - window) // 2), max(start, stop - window)):
            rising, _falling = _find_rising_falling_edges_matlab(signal[pos:min(pos + window, stop)] > threshold)
            if rising.size >= 3 and np.all(np.abs(np.diff(rising) * epoch_fps / sr - 1.0) <= tolerance):
                return True
    return False


def _detect_analog_pulses(
    *,
    analog_data_u16: np.ndarray,
    channel_ids_1based: list[int],
    sr: float,
    merge_timestamps_sec: np.ndarray | None,
    min_dur_sec: float | None = None,
    sess_epochs_1based: list[int] | None = None,
    openephys_adc_epochs: list[tuple[int, int, list[float]]] | None = None,
    camera_adc_channel: int | None = None,
    camera_sync_auto: bool = False,
    camera_fps: float = 40.0,
    camera_pulses_delta_range: float = 0.01,
    camera_fps_by_epoch: list[float] | None = None,
) -> dict[str, Any] | None:
    pul_rows: list[np.ndarray] = []
    amp_rows: list[np.ndarray] = []
    dur_rows: list[np.ndarray] = []
    event_id_rows: list[np.ndarray] = []
    channel_rows: list[np.ndarray] = []
    period_rows: list[np.ndarray] = []
    camera_threshold_info: dict[str, Any] = {}
    candidate_channels: list[int] = []
    candidate_thresholds: list[float] = []

    n_cols = int(analog_data_u16.shape[1]) if analog_data_u16.ndim == 2 else 0
    if n_cols <= 0:
        return None

    for jj, ch1 in enumerate(channel_ids_1based, start=1):
        col_idx = jj - 1
        if col_idx < 0 or col_idx >= n_cols:
            continue

        d = _decode_analog_counts(analog_data_u16[:, col_idx], openephys_adc_epochs)
        d = _baseline_correct_by_epochs(d, merge_timestamps_sec, sr=sr)

        em_values: list[float] = []
        if merge_timestamps_sec is not None:
            ts = np.asarray(merge_timestamps_sec, dtype=np.float64)
            if ts.ndim == 2 and ts.shape[1] == 2:
                for start_sec, stop_sec in ts:
                    s = max(0, int(np.floor(float(start_sec) * float(sr))))
                    e = min(d.size, int(np.floor(float(stop_sec) * float(sr))))
                    if e - s > 1:
                        em_values.append(_effectiveness_metric(d[s:e]))
        if not em_values:
            em_values = [_effectiveness_metric(d)]
        if max(em_values) < ANALOG_EM_THRESHOLD:
            d[:] = 0.0

        if np.any(d < 0):
            d = d - np.min(d)

        sampled = d[::100] / 0.6745 if d.size > 0 else np.array([], dtype=np.float64)
        thr = float(150.0 * np.median(sampled)) if sampled.size else 0.0
        if thr == 0.0 or not np.any(d > thr):
            thr = float(4.5 * np.std(d)) if d.size else 0.0

        is_camera = ch1 == camera_adc_channel
        if openephys_adc_epochs and camera_sync_auto:
            low, high = float(np.min(d)), float(np.max(d))
            probe_threshold = thr if thr < high else 0.5 * (low + high)
            is_camera = is_camera or (high > low and _camera_cadence_matches(
                d, probe_threshold, sr, camera_fps, camera_pulses_delta_range, openephys_adc_epochs,
                camera_fps_by_epoch,
            ))
        if openephys_adc_epochs and is_camera:
            method = "legacy"
            low, high = float(np.min(d)), float(np.max(d))
            # A camera sync signal is a two-level electrical signal. A standard
            # deviation threshold can exceed its High level when pulse duty
            # cycle is large; recover only selected or cadence-matching inputs.
            if high > low and thr >= high:
                thr = 0.5 * (low + high)
                method = "midrange_unreachable_legacy_threshold"
            candidate_channels.append(int(ch1))
            candidate_thresholds.append(float(thr))
            if ch1 == camera_adc_channel:
                camera_threshold_info = {
                    "cameraAdcChannel": int(ch1),
                    "cameraThreshold": float(thr),
                    "cameraThresholdMethod": method,
                }

        d_bin = d > thr
        on_idx, off_idx = _find_rising_falling_edges_matlab(d_bin)
        on_t = on_idx.astype(np.float64) / float(sr)
        off_t = off_idx.astype(np.float64) / float(sr)
        intervals = _pair_intervals(on_t, off_t)
        if intervals.size == 0:
            continue

        baseline_d = np.int32(np.median(d[::100])) if d.size else np.int32(0)
        vals: list[float] = []
        keep_mask: list[bool] = []
        for start_t, stop_t in intervals.T:
            s = max(0, int(np.rint(start_t * sr)) - 1)
            e = min(d.size - 1, int(np.rint(stop_t * sr)) - 1)
            if e < s:
                vals.append(0.0)
                keep_mask.append(False)
                continue
            med_val = float(np.median(np.int32(d[s : e + 1])) - baseline_d)
            vals.append(med_val)
            keep_mask.append(bool((med_val >= (thr - baseline_d) * 0.4) and (start_t >= 0.0)))

        keep = np.asarray(keep_mask, dtype=bool)
        if not np.any(keep):
            continue

        kept = intervals[:, keep]
        amps = np.asarray(vals, dtype=np.float64)[keep]
        durs = kept[1, :] - kept[0, :]
        event_ids = np.full(kept.shape[1], float(jj), dtype=np.float64)
        channels = np.full(kept.shape[1], float(ch1), dtype=np.float64)
        periods = _build_periods(kept, lag_sec=ANALOG_PULSE_PERIOD_LAG_SEC)

        pul_rows.append(kept.T)
        amp_rows.append(amps.reshape(-1, 1))
        dur_rows.append(durs.reshape(-1, 1))
        event_id_rows.append(event_ids.reshape(-1, 1))
        channel_rows.append(channels.reshape(-1, 1))
        if periods.size:
            period_rows.append(periods)

    if not pul_rows:
        return None

    pulses = {
        "timestamps": np.vstack(pul_rows).astype(np.float64),
        "amplitude": np.vstack(amp_rows).astype(np.float64),
        "duration": np.vstack(dur_rows).astype(np.float64),
        "eventGroupID": np.vstack(event_id_rows).astype(np.float64),
        "analogChannel": np.vstack(channel_rows).astype(np.float64),
        "intsPeriods": np.vstack(period_rows).astype(np.float64) if period_rows else np.empty((0, 2), dtype=np.float64),
    }
    if openephys_adc_epochs:
        pulses["adcDecoding"] = "openephys_signed_int16"
        pulses["adcSignedEpochSamples"] = np.asarray([(s, e) for s, e, _g in openephys_adc_epochs])
        pulses.update(camera_threshold_info)
        pulses["cameraSyncAuto"] = bool(camera_sync_auto)
        pulses["cameraCandidateChannels"] = np.asarray(candidate_channels, dtype=np.float64)
        pulses["cameraCandidateThresholds"] = np.asarray(candidate_thresholds, dtype=np.float64)
        if camera_sync_auto:
            pulses["cameraSyncFps"] = float(camera_fps)
            pulses["cameraSyncTolerance"] = float(camera_pulses_delta_range)
            pulses["cameraSyncFpsByEpoch"] = np.asarray(camera_fps_by_epoch or [], dtype=np.float64)

    sort_idx = np.argsort(pulses["timestamps"][:, 0], kind="mergesort")
    for key in ("timestamps", "amplitude", "duration", "eventGroupID", "analogChannel"):
        pulses[key] = pulses[key][sort_idx, :]
    if pulses["intsPeriods"].size:
        period_sort_idx = np.argsort(pulses["intsPeriods"][:, 0], kind="mergesort")
        pulses["intsPeriods"] = pulses["intsPeriods"][period_sort_idx, :]

    if min_dur_sec is not None and float(min_dur_sec) > 0.0:
        keep = np.flatnonzero(pulses["duration"].reshape(-1) > float(min_dur_sec))
        pulses["timestamps"] = pulses["timestamps"][keep, :]
        pulses["amplitude"] = pulses["amplitude"][keep, :]
        pulses["duration"] = pulses["duration"][keep, :]
        pulses["eventGroupID"] = pulses["eventGroupID"][keep, :]
        pulses["analogChannel"] = pulses["analogChannel"][keep, :]

    if sess_epochs_1based:
        ts = np.asarray(merge_timestamps_sec, dtype=np.float64)
        if ts.ndim == 2 and ts.shape[1] == 2:
            keep_rows: list[int] = []
            for epoch_id in sess_epochs_1based:
                idx = int(epoch_id) - 1
                if idx < 0 or idx >= ts.shape[0]:
                    continue
                start, stop = float(ts[idx, 0]), float(ts[idx, 1])
                mask = (pulses["timestamps"][:, 0] >= start) & (pulses["timestamps"][:, 1] <= stop)
                keep_rows.extend(np.flatnonzero(mask).tolist())
            if keep_rows:
                keep = np.asarray(sorted(set(keep_rows)), dtype=np.int64)
                pulses["timestamps"] = pulses["timestamps"][keep, :]
                pulses["amplitude"] = pulses["amplitude"][keep, :]
                pulses["duration"] = pulses["duration"][keep, :]
                pulses["eventGroupID"] = pulses["eventGroupID"][keep, :]
                pulses["analogChannel"] = pulses["analogChannel"][keep, :]
            else:
                return None

    return pulses


def _build_empty_cell_row(n_cells: int, shape: tuple[int, int]) -> np.ndarray:
    out = np.empty((1, n_cells), dtype=object)
    for i in range(n_cells):
        out[0, i] = np.empty(shape, dtype=np.float64)
    return out


def _build_openephys_digital_word_segment(ttl_path: Path | None, sample_count: int) -> np.ndarray:
    segment = np.zeros(max(0, int(sample_count)), dtype=np.uint16)
    if segment.size == 0 or ttl_path is None or not ttl_path.exists():
        return segment

    sample_numbers_path = ttl_path / "sample_numbers.npy"
    states_path = ttl_path / "states.npy"
    full_words_path = ttl_path / "full_words.npy"
    if not sample_numbers_path.exists() or not states_path.exists() or not full_words_path.exists():
        return segment

    sample_numbers = np.asarray(np.load(sample_numbers_path), dtype=np.int64).reshape(-1)
    states = np.asarray(np.load(states_path), dtype=np.int64).reshape(-1)
    full_words = np.asarray(np.load(full_words_path), dtype=np.uint64).reshape(-1)
    if sample_numbers.size == 0:
        return segment
    if sample_numbers.size != states.size or sample_numbers.size != full_words.size:
        raise ValueError(
            "Open Ephys TTL arrays must have matching lengths: "
            f"{sample_numbers_path}, {states_path}, {full_words_path}"
        )

    order = np.argsort(sample_numbers, kind="mergesort")
    sample_numbers = sample_numbers[order]
    full_words = full_words[order]

    cursor = 0
    current_word = np.uint16(0)
    for sample_number, full_word in zip(sample_numbers, full_words, strict=True):
        boundary = int(np.clip(sample_number, 0, segment.size))
        if boundary > cursor:
            segment[cursor:boundary] = current_word
        current_word = np.uint16(int(full_word) & 0xFFFF)
        cursor = boundary
    if cursor < segment.size:
        segment[cursor:] = current_word
    return segment


def build_openephys_digital_word_signal(
    ttl_paths: list[Path | None],
    sample_counts: list[int],
) -> np.ndarray | None:
    """Build a merged Open Ephys digital word, zero-filling epochs without TTL."""
    if not ttl_paths or not sample_counts:
        return None
    if len(ttl_paths) != len(sample_counts):
        raise ValueError("Open Ephys TTL paths and sample counts must have the same length.")

    total_samples = int(sum(max(0, int(n)) for n in sample_counts))
    if total_samples <= 0:
        return None

    digital_word = np.zeros(total_samples, dtype=np.uint16)
    cursor = 0
    has_any = False
    for ttl_path, sample_count in zip(ttl_paths, sample_counts, strict=True):
        n_samples = max(0, int(sample_count))
        segment = _build_openephys_digital_word_segment(ttl_path, n_samples)
        if segment.size:
            digital_word[cursor : cursor + n_samples] = segment
            if np.any(segment):
                has_any = True
        cursor += n_samples
    if not has_any:
        return None
    return digital_word


def _build_digital_in_struct(
    *,
    digital_data_u16: np.ndarray,
    digital_channels_1based: list[int] | None,
    fs: float,
    word_channels: int,
) -> tuple[dict[str, Any], bool]:
    n_channels = 16
    selected = set(digital_channels_1based or [])

    timestamps_on = _build_empty_cell_row(n_channels, (0, 1))
    timestamps_off = _build_empty_cell_row(n_channels, (0, 1))
    ints = _build_empty_cell_row(n_channels, (2, 0))
    dur = _build_empty_cell_row(n_channels, (1, 0))
    ints_periods = _build_empty_cell_row(n_channels, (0, 2))

    if digital_data_u16.ndim == 1:
        digital_data_u16 = digital_data_u16.reshape(-1, 1)

    has_any = False
    for ch1 in range(1, n_channels + 1):
        if selected and ch1 not in selected:
            continue

        if word_channels <= 1:
            bit = ((digital_data_u16[:, 0] & (1 << (ch1 - 1))) > 0).astype(np.uint8)
        else:
            ch0 = ch1 - 1
            if ch0 >= digital_data_u16.shape[1]:
                continue
            bit = (digital_data_u16[:, ch0] != 0).astype(np.uint8)

        on_idx, off_idx = _find_rising_falling_edges_matlab(bit)
        if on_idx.size == 0 and off_idx.size == 0:
            continue

        has_any = True
        on_t = on_idx.astype(np.float64) / float(fs)
        off_t = off_idx.astype(np.float64) / float(fs)
        d = np.zeros((2, max(on_t.size, off_t.size)), dtype=np.float64)
        if on_t.size:
            d[0, : on_t.size] = on_t
        if off_t.size:
            d[1, : off_t.size] = off_t

        if d.shape[1] and d[0, 0] > d[1, 0]:
            d = np.flip(d, axis=0)
        if d.shape[1] and d[1, -1] == 0:
            d[1, -1] = np.nan

        channel_periods = _build_periods(d, lag_sec=DIGITAL_PERIOD_LAG_SEC)
        ch0 = ch1 - 1
        timestamps_on[0, ch0] = on_t.reshape(-1, 1)
        timestamps_off[0, ch0] = off_t.reshape(-1, 1)
        ints[0, ch0] = d
        dur[0, ch0] = (d[1, :] - d[0, :]).reshape(1, -1)
        ints_periods[0, ch0] = channel_periods

    return (
        {
            "timestampsOn": timestamps_on,
            "timestampsOff": timestamps_off,
            "ints": ints,
            "dur": dur,
            "intsPeriods": ints_periods,
        },
        has_any,
    )


def _save_analog_plot(
    output_dir: Path, analog_data_u16: np.ndarray, channel_ids_1based: list[int], sr: float,
    *, overwrite: bool,
    openephys_adc_epochs: list[tuple[int, int, list[float]]] | None = None,
) -> None:
    out_path = output_dir / ANALOG_FIGURE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        if out_path.is_file() and out_path.stat().st_size > 0:
            return
        raise ValueError(f"Invalid existing analog plot with overwrite=False: {out_path}")
    try:
        from matplotlib.figure import Figure
    except Exception as exc:
        raise RuntimeError("Could not create analog pulse plot; no placeholder was published.") from exc

    n_samples = int(analog_data_u16.shape[0])
    if n_samples == 0:
        return
    step = max(1, n_samples // 5000)
    xt = np.arange(0, n_samples, step, dtype=np.float64) / float(sr)
    sampled_epochs = [
        ((start + step - 1) // step, (stop + step - 1) // step, gains)
        for start, stop, gains in openephys_adc_epochs or []
    ]
    sampled = _decode_analog_counts(analog_data_u16[::step], sampled_epochs)

    n_show = min(max(1, len(channel_ids_1based)), 8)
    fig = Figure(figsize=(12, 2.2 * n_show))
    axes = fig.subplots(n_show, 1, sharex=True)
    if n_show == 1:
        axes = [axes]
    for i in range(n_show):
        col = i if i < analog_data_u16.shape[1] else 0
        axes[i].plot(xt, sampled[:, col], linewidth=0.6)
        axes[i].set_ylabel(f"Ch{channel_ids_1based[i] if i < len(channel_ids_1based) else i + 1}")
    axes[-1].set_xlabel("s")
    fig.tight_layout()
    atomic_save_figure(out_path, fig, dpi=120)


def _save_digital_plot(output_dir: Path, digital_in: dict[str, Any], *, overwrite: bool) -> None:
    out_path = output_dir / DIGITAL_FIGURE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        if out_path.is_file() and out_path.stat().st_size > 0:
            return
        raise ValueError(f"Invalid existing digital plot with overwrite=False: {out_path}")
    try:
        from matplotlib.figure import Figure
    except Exception as exc:
        raise RuntimeError("Could not create digital input plot; no placeholder was published.") from exc

    ints_periods = digital_in["intsPeriods"]
    fig = Figure(figsize=(12, 4))
    ax = fig.subplots()
    y = 0
    for i in range(16):
        periods = np.asarray(ints_periods[0, i]) if isinstance(ints_periods, np.ndarray) else np.empty((0, 2))
        if not periods.size and "timestampsOn" in digital_in:
            points = np.asarray(digital_in["timestampsOn"][0, i]).reshape(-1)
            if points.size:
                ax.plot(points, np.full(points.shape, y), "|", color="k", markersize=4)
        if periods.size:
            for start, stop in periods:
                if np.isnan(stop):
                    continue
                ax.plot([start, stop], [y, y], color="k", linewidth=3)
        y += 1
    ax.set_ylim(-1, 16)
    ax.set_xlabel("s")
    ax.set_ylabel("Digital channel")
    fig.tight_layout()
    atomic_save_figure(out_path, fig, dpi=120)


def _find_existing_digital_events_file(output_dir: Path) -> Path | None:
    exact = output_dir / "digitalIn.events.mat"
    if exact.exists():
        return exact
    candidates = sorted(output_dir.glob("*DigitalIn.events.mat"))
    if candidates:
        return candidates[0]
    return None


def export_analog_digital_events(
    *,
    output_dir: Path,
    basename: str,
    analog_inputs: bool,
    analog_channels: list[int] | None,
    analog_num_channels: int,
    analog_active_channels_1based: list[int] | None = None,
    digital_inputs: bool,
    digital_channels: list[int] | None,
    digital_word_channels: int,
    digital_active_channels_1based: list[int] | None = None,
    sr: float,
    analog_sr: float | None,
    digital_sr: float | None,
    analog_dat_path: Path | None,
    digital_dat_path: Path | None,
    merge_timestamps_sec: np.ndarray | None,
    overwrite: bool,
    pulse_min_dur_sec: float | None = None,
    pulse_sess_epochs_1based: list[int] | None = None,
    openephys_ttl_paths: list[Path] | None = None,
    openephys_sample_counts: list[int] | None = None,
    openephys_adc_epochs: list[tuple[int, int, list[float]]] | None = None,
    camera_adc_channel: int | None = None,
    camera_sync_auto: bool = False,
    camera_fps: float = 40.0,
    camera_pulses_delta_range: float = 0.01,
    camera_fps_by_epoch: list[float] | None = None,
) -> tuple[list[Path], list[Path]]:
    if analog_channels:
        _normalize_channel_indices(analog_channels, max(int(analog_num_channels), 1))
    del analog_channels  # neurocode preprocessSession computes analogInp/pulses on all active ADC channels
    del digital_active_channels_1based  # neurocode getDigitalIn decodes 16-bit word space

    analog_paths: list[Path] = []
    digital_paths: list[Path] = []
    analog_sr_eff = float(analog_sr) if analog_sr is not None else float(sr)
    digital_sr_eff = float(digital_sr) if digital_sr is not None else float(sr)

    if analog_inputs and analog_dat_path is not None and analog_dat_path.exists():
        behavior_out = output_dir / f"{basename}.analogInput.behavior.mat"
        pulses_out = output_dir / f"{basename}.pulses.events.mat"
        if not overwrite and behavior_out.exists():
            saved = validate_mat_output(behavior_out, "analogInp")
            if openephys_adc_epochs and saved["analogInp"].get("adcDecoding") != "openephys_signed_int16":
                raise ValueError(f"{behavior_out} predates signed OE ADC decoding; rerun analog inputs with overwrite enabled.")
        if not overwrite and pulses_out.exists():
            saved = validate_mat_output(pulses_out, "pulses")
            if saved["pulses"].get("cameraSyncOnly", False):
                raise ValueError(f"{pulses_out} contains camera sync only; full analog inputs require overwrite enabled.")
            if openephys_adc_epochs and saved["pulses"].get("adcDecoding") != "openephys_signed_int16":
                raise ValueError(f"{pulses_out} predates signed OE ADC decoding; rerun analog inputs with overwrite enabled.")
            if openephys_adc_epochs and camera_adc_channel is not None and saved["pulses"].get("cameraAdcChannel") != camera_adc_channel:
                raise ValueError(f"{pulses_out} was not generated for camera ADC {camera_adc_channel}; rerun analog inputs with overwrite enabled.")
            if openephys_adc_epochs and camera_sync_auto and (
                not saved["pulses"].get("cameraSyncAuto", False)
                or saved["pulses"].get("cameraSyncFps") != camera_fps
                or saved["pulses"].get("cameraSyncTolerance") != camera_pulses_delta_range
                or not np.array_equal(
                    np.asarray(saved["pulses"].get("cameraSyncFpsByEpoch", [])).reshape(-1),
                    np.asarray(camera_fps_by_epoch or []),
                )
            ):
                raise ValueError(f"{pulses_out} predates the current automatic camera sync settings; rerun analog inputs with overwrite enabled.")
        need_behavior = overwrite or not behavior_out.exists()
        need_pulses = overwrite or not pulses_out.exists()

        if need_behavior or need_pulses:
            raw = np.fromfile(analog_dat_path, dtype=np.uint16)
            n_ch = int(analog_num_channels) if int(analog_num_channels) > 0 else 1
            if raw.size % n_ch != 0:
                raise ValueError(
                    f"analogin.dat size is not divisible by analog channel count: size={raw.size}, n_ch={n_ch}"
                )
            analog_data = raw.reshape(-1, n_ch)
            active_channels_1based = (
                [int(ch) for ch in analog_active_channels_1based]
                if analog_active_channels_1based
                else [i + 1 for i in range(n_ch)]
            )
            if camera_adc_channel is not None and camera_adc_channel not in active_channels_1based:
                raise ValueError(f"Camera ADC {camera_adc_channel} is not present in {active_channels_1based}")

            analog_inp = _build_analog_behavior_struct(
                analog_data_u16=analog_data,
                active_channels_1based=active_channels_1based,
                sampling_rate=analog_sr_eff if openephys_adc_epochs else ANALOG_BEHAVIOR_DEFAULT_FS,
                openephys_adc_epochs=openephys_adc_epochs,
            )
            if need_behavior:
                atomic_savemat(behavior_out, {"analogInp": analog_inp}, required_key="analogInp")
            _save_analog_plot(
                output_dir, analog_data, active_channels_1based, analog_sr_eff,
                overwrite=overwrite, openephys_adc_epochs=openephys_adc_epochs,
            )

            pulses = _detect_analog_pulses(
                analog_data_u16=analog_data,
                channel_ids_1based=active_channels_1based,
                sr=analog_sr_eff,
                merge_timestamps_sec=merge_timestamps_sec,
                min_dur_sec=pulse_min_dur_sec,
                sess_epochs_1based=pulse_sess_epochs_1based,
                openephys_adc_epochs=openephys_adc_epochs,
                camera_adc_channel=camera_adc_channel,
                camera_sync_auto=camera_sync_auto, camera_fps=camera_fps,
                camera_pulses_delta_range=camera_pulses_delta_range,
                camera_fps_by_epoch=camera_fps_by_epoch,
            )
            if pulses is None:
                if overwrite and pulses_out.exists():
                    pulses_out.unlink()
            elif need_pulses:
                atomic_savemat(pulses_out, {"pulses": pulses}, required_key="pulses")

        if behavior_out.exists():
            analog_paths.append(behavior_out)
        if pulses_out.exists():
            analog_paths.append(pulses_out)

    if digital_inputs and digital_dat_path is not None and digital_dat_path.exists():
        existing_digital = _find_existing_digital_events_file(output_dir)
        if (not overwrite) and existing_digital is not None:
            validate_mat_output(existing_digital, "digitalIn")
            digital_paths.append(existing_digital)
        else:
            digital_out = output_dir / "digitalIn.events.mat"
            raw = np.fromfile(digital_dat_path, dtype=np.uint16)
            word_ch = int(digital_word_channels) if int(digital_word_channels) > 0 else 1
            if raw.size % word_ch != 0:
                raise ValueError(
                    f"digitalin.dat size is not divisible by digital word channel count: size={raw.size}, n_ch={word_ch}"
                )
            digital_data = raw.reshape(-1, word_ch)

            selected_0based = _normalize_channel_indices(digital_channels, 16) if digital_channels else []
            selected_1based = [i + 1 for i in selected_0based] if selected_0based else None
            digital_in, has_any = _build_digital_in_struct(
                digital_data_u16=digital_data,
                digital_channels_1based=selected_1based,
                fs=digital_sr_eff,
                word_channels=word_ch,
            )
            if has_any:
                atomic_savemat(digital_out, {"digitalIn": digital_in}, required_key="digitalIn")
                _save_digital_plot(output_dir, digital_in, overwrite=overwrite)
                digital_paths.append(digital_out)
            elif digital_out.exists():
                digital_out.unlink()
    elif digital_inputs and openephys_ttl_paths is not None and openephys_sample_counts is not None:
        existing_digital = _find_existing_digital_events_file(output_dir)
        if (not overwrite) and existing_digital is not None:
            validate_mat_output(existing_digital, "digitalIn")
            digital_paths.append(existing_digital)
        else:
            digital_out = output_dir / "digitalIn.events.mat"
            digital_word = build_openephys_digital_word_signal(openephys_ttl_paths, openephys_sample_counts)
            if digital_word is None:
                if digital_out.exists():
                    digital_out.unlink()
            else:
                digital_data = digital_word.reshape(-1, 1)
                selected_0based = _normalize_channel_indices(digital_channels, 16) if digital_channels else []
                selected_1based = [i + 1 for i in selected_0based] if selected_0based else None
                digital_in, has_any = _build_digital_in_struct(
                    digital_data_u16=digital_data,
                    digital_channels_1based=selected_1based,
                    fs=digital_sr_eff,
                    word_channels=1,
                )
                if has_any:
                    atomic_savemat(digital_out, {"digitalIn": digital_in}, required_key="digitalIn")
                    _save_digital_plot(output_dir, digital_in, overwrite=overwrite)
                    digital_paths.append(digital_out)
                elif digital_out.exists():
                    digital_out.unlink()

    return analog_paths, digital_paths
