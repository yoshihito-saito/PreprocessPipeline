"""Zero-based half-open recording contract shared by preprocessing, resume and import."""
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .wildx_np import has_wildx_np_marker


def validate_settings(settings):
    if getattr(settings.preprocess, "save_concatenated_dat", True):
        if not settings.preprocess.overwrite:
            _check_existing_mode(getattr(settings, "local_output_dir", None), getattr(settings, "basename", ""))
        return
    if settings.multi_day_enabled:
        raise ValueError("Use one original session with ordered segments, without multi-day staging.")
    validate_dat_mode(settings.to_preprocess_config(), settings.local_output_dir, settings.basename)


def _check_existing_mode(output_dir, basename):
    if output_dir is None or (Path(output_dir) / f"{basename}.dat").is_file():
        return
    session = Path(output_dir) / f"{basename}.session.mat"
    if not session.is_file():
        return
    saved = loadmat(session, simplify_cells=True, variable_names=["session"])["session"]
    if saved["extracellular"].get("segmentedOnly"):
        raise ValueError("Existing session was prepared without a DAT. Choose a fresh output root before saving a DAT.")


def validate_dat_mode(config, output_dir, basename, planned_sorter=None):
    if config.save_concatenated_dat:
        if not config.overwrite:
            _check_existing_mode(output_dir, basename)
        return
    if (not np.isfinite([config.gain_to_uV, config.offset_to_uV]).all() or config.gain_to_uV <= 0):
        raise ValueError("Segment mode requires a finite positive gain and a finite offset.")
    if not config.do_preprocess and (config.artifact_ttl_group_mode != "none"
                                     or config.artifact_highamp_group_mode != "none"):
        raise ValueError("Artifact removal requires signal preprocessing.")
    if config.state_score and not config.make_lfp:
        raise ValueError("Enable Make LFP for state scoring in a fresh segmented session.")
    if config.save_raw or config.sorter or planned_sorter:
        raise ValueError("Disable Sorting and Save concatenated raw DAT when Save processed concatenated DAT is off.")
    if np.dtype(config.dtype) != np.dtype("<i2") or has_wildx_np_marker(config.basepath):
        raise ValueError("Segment mode requires headerless little-endian int16 inputs without WILDX NP.")
    if output_dir is None or Path(output_dir).resolve().is_relative_to(Path(config.basepath).resolve()):
        raise ValueError("Select a separate local output directory for segmented processing.")
    for suffix in (".dat", "_raw.dat"):
        path = Path(output_dir) / (basename + suffix)
        if path.exists():
            raise ValueError(f"Existing DAT left untouched. Choose a fresh local output root: {path}")


def describe_segments(catalog, merge, rate, n_channels, recordings):
    paths = catalog.amplifier_paths
    selections = getattr(catalog, "ephys_channel_indices_by_subsession", None) or [None] * len(paths)
    widths = getattr(catalog, "source_total_channels", None) or [n_channels] * len(paths)
    return encode_segments(paths, merge, rate, n_channels, selections, widths, (
        (r.get_num_frames(), r.get_channel_gains(), r.get_channel_offsets()) for r in recordings
    ))


def encode_segments(paths, merge, rate, n_channels, selections, widths, measurements):
    """Encode one checked frame count and voltage conversion per original DAT."""
    rows = []
    gains = []
    offsets = []
    for path, name, bounds, selection, width, (frames, gain, offset) in zip(
        paths, merge.foldernames, merge.timestamps_samples, selections, widths, measurements, strict=True
    ):
        start, stop = map(int, bounds)
        columns = list(range(n_channels)) if selection is None else list(map(int, selection))
        gains.append(np.asarray(gain, dtype=float).tolist())
        offsets.append(np.asarray(offset, dtype=float).tolist())
        stat = path.stat()
        if (len(gains[-1]) != n_channels or len(offsets[-1]) != n_channels
                or not np.isfinite([gains[-1], offsets[-1]]).all() or min(gains[-1]) <= 0
                or stop <= start or frames != stop - start or stat.st_size != (stop - start) * int(width) * 2
                or len(columns) != n_channels or len(set(columns)) != n_channels
                or min(columns) < 0 or max(columns) >= width):
            raise ValueError(f"Incompatible DAT shape or ephys columns: {path}")
        rows.append(dict(path=str(path.resolve()), name=str(name), start=start, stop=stop,
                         width=int(width), columns=columns, mtime_ns=stat.st_mtime_ns))
    return json.dumps(dict(dtype="<i2", rate=float(rate), channels=int(n_channels),
                           gain=gains, offset=offsets,
                           segments=rows), allow_nan=False)


def read_segments(base, *, require_omitted=False):
    base = Path(base)
    session = loadmat(base / f"{base.name}.session.mat", simplify_cells=True)["session"]
    extra = session["extracellular"]
    if "recordingSegments" not in extra:
        raise ValueError("Run preprocessing with source segment metadata in a fresh local output root.")
    if (require_omitted and not extra.get("segmentedOnly")) or (extra.get("segmentedOnly") and (base / f"{base.name}.dat").exists()):
        raise ValueError("Expected a segmented session without a concatenated DAT.")
    info = json.loads(extra["recordingSegments"])
    rows = info["segments"]
    n = info["channels"]
    rate = info["rate"]
    gain = np.asarray(info["gain"])
    offset = np.asarray(info["offset"])
    if (not rows or n < 1 or n != extra["nChannels"] or info["dtype"] != "<i2"
            or np.dtype(extra["precision"]) != np.dtype("<i2")
            or rate <= 0 or rate != extra["sr"] or not np.isfinite(rate)
            or gain.shape != (len(rows), n) or offset.shape != gain.shape
            or gain[0, 0] != extra["leastSignificantBit"] or np.any(gain <= 0)
            or not np.isfinite(gain).all() or not np.isfinite(offset).all()):
        raise ValueError("Incompatible session rate, gain or channel layout.")
    merge = loadmat(base / f"{base.name}.MergePoints.events.mat", simplify_cells=True)["MergePoints"]
    bounds = np.array([[s["start"], s["stop"]] for s in rows])
    if (bounds.dtype.kind not in "iu" or bounds[0, 0] != 0 or bounds[-1, 1] != extra["nSamples"]
            or session["general"]["name"] != base.name
            or session["general"]["duration"] != bounds[-1, 1] / rate
            or not np.array_equal(bounds[1:, 0], bounds[:-1, 1])
            or not np.array_equal(np.atleast_2d(merge["timestamps_samples"]), bounds)
            or not np.array_equal(np.atleast_2d(merge["timestamps"]), bounds / rate)
            or not np.array_equal(np.atleast_2d(merge["firstlasttimpoints_samples"]),
                                  np.column_stack((np.zeros(len(rows)), bounds[:, 1] - bounds[:, 0])))
            or np.atleast_1d(merge["foldernames"]).tolist() != [s["name"] for s in rows]):
        raise ValueError("MergePoints or session coverage disagrees with original segments.")
    epochs = session["epochs"]
    epochs = [epochs] if isinstance(epochs, dict) else epochs
    for epoch, s in zip(epochs, rows, strict=True):
        if (epoch["name"] != s["name"] or epoch["startTime"] != s["start"] / rate
                or epoch["stopTime"] != s["stop"] / rate):
            raise ValueError("Session epochs disagree with source segment order or clock.")
        stat = Path(s["path"]).stat()
        cols = s["columns"]
        if (s["stop"] <= s["start"] or stat.st_size != (s["stop"] - s["start"]) * s["width"] * 2
                or stat.st_mtime_ns != s["mtime_ns"] or len(cols) != n or len(set(cols)) != n
                or min(cols) < 0 or max(cols) >= s["width"]):
            raise ValueError(f"Changed source segment or columns: {s['path']}")
    bad = np.asarray(session.get("channelTags", {}).get("Bad", {}).get("channels", [])).ravel()
    if not np.all((bad >= 1) & (bad <= n) & (bad == np.floor(bad))):
        raise ValueError("Invalid one-based session.channelTags.Bad channels")
    info["bad_channels"] = (bad.astype(int) - 1).tolist()
    return info
