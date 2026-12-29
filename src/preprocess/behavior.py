from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
import hashlib
from pathlib import Path
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .behavior_output import output_version, publish
from .gpio import prepare_gpio
from .wildx_sync import fingerprint, session_epochs, source_stamp

from .io import load_xml_metadata, _openephys_subsession_name, _resolve_subsession_entry


_FILTERED_TRACKING = re.compile(r"(?<![a-z])filtered(?![a-z])", re.IGNORECASE)
VIDEO_PATTERNS = ("*.avi", "*.mp4", "*.mov", "*.m4v")
VIDEO_SUFFIXES = tuple(pattern[1:] for pattern in VIDEO_PATTERNS)


@dataclass(frozen=True)
class DlcFile:
    """folder_path owns video and event files. path can point to a local tracking result."""

    folder_name: str
    folder_path: Path
    path: Path
    priority: int
    video_path: Path | None = None
    frame_range: tuple[int, int] | None = None
    camera_frames: int | None = None


@dataclass
class DlcTrackingTable:
    frame_index: np.ndarray
    x: np.ndarray
    y: np.ndarray
    likelihood: np.ndarray
    point_names: list[str]
    x_field_names: list[str]
    y_field_names: list[str]
    likelihood_field_names: list[str]


@dataclass(frozen=True)
class CameraSyncCandidate:
    source: str
    channel: int
    timestamps: np.ndarray
    is_global: bool
    gpio: dict | None = None
    frame_count: int | None = None
    trigger_count: int | None = None
    leading_extra: bool = False
    review_cadence: bool = False

    @property
    def key(self) -> str:
        return f"{self.source}:{self.channel}"

    @property
    def label(self) -> str:
        if self.gpio is not None:
            return f"WILDX GPIO {self.channel - 1}"
        return f"Analog (ADC{self.channel})" if self.source == "adc" else f"Digital (TTL{self.channel - 1})"

    def matches_video(self, fps: float, n_frames: int, tolerance: float) -> bool:
        return self.for_video(fps, n_frames, tolerance) is not None

    def for_video(self, fps: float, n_frames: int, tolerance: float) -> CameraSyncCandidate | None:
        """Attach the counts used for a match, without assuming where an extra pulse belongs."""
        if not np.isfinite(fps) or fps <= 0 or not 0 <= tolerance < 1 or n_frames < 3:
            return None
        raw = self.timestamps if self.gpio is None else self.gpio["ticks"] / 1000
        # A faster unrelated line must not become a camera candidate by decimation.
        if raw.size < 3 or not np.isfinite(raw).all() or abs(np.median(np.diff(raw)) * fps - 1.0) > tolerance:
            return None
        try:
            keep = _camera_trigger_mask(self, fps, tolerance)
        except ValueError:
            # An isolated WILDX startup edge can precede a complete camera train.
            # Do not move a mid-recording defect to the first or last frame.
            if self.gpio is None or fps != 40 or raw[1] <= raw[0]:
                return None
            if self.gpio["ticks"][1] - self.gpio["ticks"][0] in (1, 24, 25, 26):
                return None
            try:
                keep = _camera_trigger_mask(self, fps, tolerance, leading_extra=True)
            except ValueError:
                return None
            if int(keep.sum()) != n_frames:
                return None
            return replace(self, frame_count=n_frames, trigger_count=n_frames + 1, leading_extra=True)
        count = int(keep.sum())
        if count in (n_frames, n_frames + 1):
            # Retain wired matches for review even when the existing tolerant
            # detector debounces a short interval or permits a long cycle.
            review = self.gpio is None and (not keep.all() or np.any(np.diff(raw) * fps > 1 + tolerance))
            return replace(self, frame_count=n_frames, trigger_count=count, review_cadence=bool(review))
        return None

    @property
    def lab_trim(self) -> str | None:
        if self.review_cadence or self.first_interval_ms <= 1:
            return None
        if self.leading_extra:
            return "first"
        return "last" if self.trigger_count != self.frame_count else "none"

    @property
    def first_interval_ms(self) -> float:
        if self.gpio is not None:
            return float(self.gpio["ticks"][1] - self.gpio["ticks"][0])
        return float((self.timestamps[1] - self.timestamps[0]) * 1000)

    def timing_stamp(self) -> str:
        clock = self.gpio["ticks"] if self.gpio is not None else self.timestamps
        return fingerprint([self.key, self.frame_count, self.trigger_count,
                            hashlib.sha256(np.ascontiguousarray(clock)).hexdigest()])


@dataclass(frozen=True)
class CameraDecision:
    signal: str
    stamp: str
    trim: str
    authority: str


@dataclass
class BehaviorProcessingResult:
    behavior: dict[str, Any]
    output_path: Path
    warnings: list[str] = field(default_factory=list)
    dlc_files: list[DlcFile] = field(default_factory=list)
    pixel_to_cm_ratio: float | None = None
    clean_mask: np.ndarray | None = None
    sub_session_mask: np.ndarray | None = None


def _basename(basepath: Path) -> str:
    return Path(basepath).resolve().name


def _find_existing_mat(basepath: Path, basename: str, output_dir: Path | None, suffix: str) -> Path | None:
    from .products import existing_product

    return existing_product(output_dir, basepath, f"{basename}{suffix}")


def _load_mergepoints(
    basepath: Path,
    basename: str,
    output_dir: Path | None,
) -> tuple[list[str], np.ndarray] | tuple[None, None]:
    path = _find_existing_mat(basepath, basename, output_dir, ".MergePoints.events.mat")
    if path is None:
        return None, None
    loaded = loadmat(path, simplify_cells=True)
    merge = loaded.get("MergePoints")
    if not isinstance(merge, dict):
        raise ValueError(f"Invalid MergePoints structure in {path}")
    foldernames_raw = merge.get("foldernames", [])
    if isinstance(foldernames_raw, str):
        foldernames = [foldernames_raw]
    else:
        foldernames = [str(v) for v in np.asarray(foldernames_raw, dtype=object).reshape(-1).tolist()]
    timestamps = np.asarray(merge.get("timestamps", []), dtype=np.float64)
    if timestamps.ndim == 1 and timestamps.size == 2:
        timestamps = timestamps.reshape(1, 2)
    if (timestamps.shape != (len(foldernames), 2) or len(foldernames) != len(set(foldernames))
            or not np.isfinite(timestamps).all() or np.any(timestamps[:, 1] <= timestamps[:, 0])
            or np.any(timestamps[1:, 0] < timestamps[:-1, 1])):
        raise ValueError(f"Ambiguous recording names or intervals in {path}")
    return foldernames, timestamps


def default_neural_timing(base: Path, output: Path, name: str, selected: list[str]) -> bool:
    """Choose a GUI default from recording evidence, independently of trigger quality."""
    if selected:
        return True
    # Keep neural time on even when no pulses have been exported yet. A
    # failed search or an incomplete recording must not imply video-only.
    evidence = {"neuropixels_ap.dat", "amplifier.dat", "continuous.dat", "structure.oebin",
                "digitalin.dat", "analogin.dat", "digitalin.events.mat", "pulses.events.mat",
                "wildx_np_metadata.json", "preprocesssession_manifest.json",
                f"{name}.dat".lower(), f"{name}.lfp".lower(), f"{name}.eeg".lower()}

    def has_signals(files):
        return any(f.lower() in evidence or f.lower().endswith(
            (".mergepoints.events.mat", ".pulses.events.mat", ".digitalin.events.mat", ".rhd", ".rhs")
        ) for f in files)

    if output != base and output.is_dir() and has_signals(p.name for p in output.iterdir()):
        return True
    from .wildx_np import _has_stream_marker, walk_acquisition_directories

    video = False
    unreadable = []
    for root, _dirs, files in walk_acquisition_directories(base, onerror=unreadable.append):
        if has_signals(files) or _has_stream_marker(files):
            return True
        if Path(root) == base or Path(root).parent == base:
            video |= any(f.lower().endswith(VIDEO_SUFFIXES) for f in files)
    return not video or bool(unreadable)


def _tracking_folders(basepath, foldernames, preview_order):
    if foldernames:
        return [(name, basepath / name) for name in foldernames]
    if preview_order:
        # The GUI can inspect tracking before the user creates MergePoints.
        folders = []
        for entry in preview_order:
            path = _resolve_subsession_entry(entry, basepath)
            if not path.is_relative_to(basepath):
                raise ValueError("Tracking selection is outside this basepath")
            if path.is_dir():
                name = _openephys_subsession_name(path)
                folders.append((name, next(p for p in (path, *path.parents) if p.name == name)))
            elif path.name == "neuropixels_ap.dat" and path.parent.name.startswith("segment_"):
                segment = path.parent
                name = f"{segment.parent.name}/{segment.name}"
                folders.extend([(name, segment), (name, segment.parent)])
            else:
                folders.append((path.parent.name, path.parent))
        return folders
    return [(basepath.name, basepath)] + [(p.name, p) for p in sorted(basepath.iterdir()) if p.is_dir()]


def _find_video_file(folder: Path) -> Path | None:
    for pattern in VIDEO_PATTERNS:
        matches = sorted(p for p in folder.glob(pattern) if p.is_file())
        if matches:
            return matches[0]
    return None


def _tracking_csv(path: Path) -> bool:
    # Probe only the header. A capture may also contain very large sensor/event logs.
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        header = stream.read(8192).lower()
    return "likelihood" in header and ("coords" in header or "_x" in header)


def _tracking_candidate(path: Path) -> bool:
    name = path.name.lower()
    # Only the finalized KinoMorph table belongs in the tracking pipeline.
    if name in {"yolo.csv", "keypoints_raw.csv", "bbox-source.h5", "keypoints.h5", "yolo.h5"} or name.endswith(".raw.h5"):
        return False
    if path.suffix.lower() == ".csv":
        return _tracking_csv(path)
    # Inspect HDF5 metadata without loading an entire tracking table during discovery.
    import tables
    try:
        with tables.open_file(path, mode="r") as store:
            if "/df_with_missing" in store:
                return True
            if "dlc" in name or _FILTERED_TRACKING.search(path.stem):
                groups = list(store.root._v_groups.values())
                return len(groups) == 1 and getattr(groups[0]._v_attrs, "pandas_type", "") in ("frame", "frame_table")
            return False
    except (OSError, tables.HDF5ExtError):
        return False


def _tracking_result(entries: list[Path], video_only: bool) -> tuple[Path, int] | None:
    """Rank files within one location. Only probe lower ranks if no supported file matched."""
    ranked: dict[int, list[Path]] = {}
    for path in entries:
        suffix = path.suffix.lower()
        if suffix not in (".csv", ".h5"):
            continue
        # Preserve the video-only preference for finalized KinoMorph keypoints.
        csv = int(suffix == ".csv")
        if path.name.lower() == "keypoints.csv":
            rank = 0 if video_only else 4
        elif _FILTERED_TRACKING.search(path.stem):
            rank = int(video_only) + csv
        elif "dlc" in path.stem.lower():
            rank = int(video_only) + 2 + csv
        else:
            rank = 5 + csv
        ranked.setdefault(rank, []).append(path)
    for rank in sorted(ranked):
        matches = [path for path in ranked[rank] if path.is_file() and _tracking_candidate(path)]
        if len(matches) > 1:
            raise ValueError(f"Multiple tracking candidates in {matches[0].parent}. Select one source.")
        if matches:
            return matches[0], rank
    return None


def discover_dlc_files(
    basepath: Path,
    *,
    output_dir: Path | None = None,
    basename: str | None = None,
    video_only: bool = False,
    preview_order: list[str] | None = None,
) -> list[DlcFile]:
    """Prefer the matching Local work folder while keeping the recording as the video and timing source."""
    basepath = Path(basepath).resolve()
    basename = basename or _basename(basepath)
    foldernames, epochs = None, []
    if not video_only:
        try:
            foldernames, _ = _load_mergepoints(basepath, basename, output_dir)
            if foldernames:
                epochs = session_epochs(basepath, output_dir or basepath, basename)
        except (OSError, ValueError, KeyError):
            if preview_order is None:
                raise
            # The source editor may open raw keypoints without a usable neural timeline.
            # Trigger matching and export always rediscover without preview_order.
            foldernames = None
    folders = _tracking_folders(basepath, foldernames, None if video_only else preview_order)
    ranges = {e.name: e.frame_range for e in epochs}
    counts = {e.name: e.camera_frames for e in epochs}
    if epochs:
        folders = []
        for epoch in epochs:
            folders.append((epoch.name, epoch.folder))
            if epoch.capture != epoch.folder:
                folders.append((epoch.name, epoch.capture))
    output = Path(output_dir).resolve() if output_dir is not None else basepath
    # A WILDX recording can reference both a segment and its parent capture.
    # Search both local counterparts before considering either original folder.
    recordings: dict[str, list[Path]] = {}
    for name, folder in folders:
        if folder != output or output == basepath:
            recordings.setdefault(name, []).append(folder)

    found: list[DlcFile] = []
    for name, paths in recordings.items():
        original = {}
        local = {}
        for folder in dict.fromkeys(paths):
            if not folder.is_dir():
                continue
            entries = list(folder.iterdir())
            videos = [p for p in entries if p.suffix.lower() in VIDEO_SUFFIXES and p.is_file()]
            if video_only and not videos:
                continue
            original[folder] = (videos, entries)
            if output != basepath and folder.is_relative_to(basepath):
                mirror = (output / folder.relative_to(basepath)).resolve()
                if mirror.is_relative_to(output) and mirror.is_dir():
                    local[folder] = (videos, list(mirror.iterdir()))

        for locations in (local, original):
            selected = []
            for folder, (videos, entries) in locations.items():
                result = _tracking_result(entries, video_only)
                if result is None:
                    continue
                if len(videos) > 1:
                    raise ValueError(f"Multiple video sources for {name}")
                path, priority = result
                selected.append(DlcFile(
                    folder_name=name, folder_path=folder, path=path, priority=priority,
                    video_path=videos[0] if videos else None,
                    frame_range=ranges.get(name), camera_frames=counts.get(name),
                ))
            if selected:
                break
        if not selected:
            continue
        if len(selected) > 1:
            raise ValueError(f"Provide one tracking source per recording for {name}.")
        item = selected[0]
        for previous in found:
            if previous.path.resolve() == item.path.resolve():
                other, span = previous.frame_range, item.frame_range
                if previous.camera_frames != item.camera_frames:
                    raise ValueError("Conflicting cameraFrameCount values for one shared video")
                if not span or not other or max(span[0], other[0]) < min(span[1], other[1]):
                    raise ValueError("Shared video requires disjoint cameraFrameRange values")
        found.append(item)
    return found


def _flatten_column_parts(parts: tuple[Any, ...] | Any) -> str:
    if not isinstance(parts, tuple):
        return str(parts)
    cleaned = [
        str(part)
        for part in parts
        if str(part) and not str(part).startswith("Unnamed:")
    ]
    return "_".join(cleaned)


def _point_name_from_column(parts: tuple[Any, ...] | Any, coord: str) -> str:
    if not isinstance(parts, tuple):
        text = str(parts)
        suffix = f"_{coord}"
        if text.lower().endswith(suffix):
            text = text[: -len(suffix)]
        tokens = [token for token in text.split("_") if token]
        if len(tokens) >= 2 and tokens[0].lower().startswith("dlc"):
            # Best effort fallback for already-flattened DLC names. Prefer the
            # final two tokens so body_1 or ear_2 are not collapsed to 1/2.
            return "_".join(tokens[-2:])
        return text
    cleaned = [
        str(part)
        for part in parts
        if str(part) and not str(part).startswith("Unnamed:")
    ]
    if cleaned and cleaned[-1].lower() == coord.lower():
        cleaned = cleaned[:-1]
    if len(cleaned) >= 2 and cleaned[0].lower().startswith("dlc"):
        cleaned = cleaned[1:]
    return "_".join(cleaned) if cleaned else ""


def _coord_columns(field_names: list[str], coord: str) -> list[int]:
    coord_l = coord.lower()
    cols: list[int] = []
    for idx, name in enumerate(field_names):
        parts = [p.lower() for p in str(name).split("_") if p]
        if not parts:
            continue
        if parts[-1] == coord_l or str(name).lower().endswith(f"_{coord_l}"):
            cols.append(idx)
    return cols


def _dlc_point_name(field_name: str, coord: str) -> str:
    text = str(field_name)
    suffix = f"_{coord}"
    if text.lower().endswith(suffix):
        return text[: -len(suffix)]
    parts = [part for part in text.split("_") if part]
    if parts and parts[-1].lower() == coord.lower():
        return "_".join(parts[:-1])
    return text


def dlc_point_names(table: DlcTrackingTable) -> list[str]:
    return list(table.point_names)


def _load_keypoints_csv(path: Path) -> DlcTrackingTable:
    header = pd.read_csv(path, header=None, nrows=3)
    if header.iloc[:, 0].tolist() != ["scorer", "bodyparts", "coords"]:
        raise ValueError(f"{path} must have scorer/bodyparts/coords headers")
    # Read values separately so an all-missing first frame remains a data row.
    values = pd.read_csv(path, header=None, skiprows=3, float_precision="round_trip")
    df = values.iloc[:, 1:].copy()
    df.columns = pd.MultiIndex.from_arrays(
        [header.iloc[level, 1:].tolist() for level in (1, 2)],
        names=["bodyparts", "coords"],
    )
    df.index = pd.to_numeric(values.iloc[:, 0], errors="raise")
    field_names = [_flatten_column_parts(col) for col in df.columns]
    x_cols = _coord_columns(field_names, "x")
    y_cols = _coord_columns(field_names, "y")
    likelihood_cols = _coord_columns(field_names, "likelihood")
    if not (x_cols and y_cols and likelihood_cols):
        raise ValueError(f"{path} must have x/y/likelihood columns")
    return _table_from_dataframe(df, field_names, x_cols, y_cols, likelihood_cols)


def _load_dlc_csv(path: Path) -> DlcTrackingTable:
    last_error: Exception | None = None
    for header_rows in range(1, 51):
        try:
            df = pd.read_csv(path, header=list(range(header_rows)), nrows=1)
        except Exception as exc:
            last_error = exc
            continue
        field_names = [_flatten_column_parts(col) for col in df.columns]
        x_cols = _coord_columns(field_names, "x")
        y_cols = _coord_columns(field_names, "y")
        likelihood_cols = _coord_columns(field_names, "likelihood")
        if x_cols and y_cols and likelihood_cols:
            df = pd.read_csv(path, header=list(range(header_rows)), float_precision="round_trip")
            if 0 not in x_cols + y_cols + likelihood_cols:
                df.index = df.iloc[:, 0]
            return _table_from_dataframe(df, field_names, x_cols, y_cols, likelihood_cols)
    if last_error is not None:
        raise ValueError(f"{path} is not a readable DLC CSV file: {last_error}") from last_error
    raise ValueError(f"{path} is not a DLC CSV file")


def _load_dlc_h5(path: Path) -> DlcTrackingTable:
    df = pd.read_hdf(path)
    field_names = [_flatten_column_parts(col) for col in df.columns]
    x_cols = _coord_columns(field_names, "x")
    y_cols = _coord_columns(field_names, "y")
    likelihood_cols = _coord_columns(field_names, "likelihood")
    if not (x_cols and y_cols and likelihood_cols):
        raise ValueError(f"{path} is not a DLC H5 file with x/y/likelihood columns")
    return _table_from_dataframe(df, field_names, x_cols, y_cols, likelihood_cols)


def _table_from_dataframe(
    df: pd.DataFrame,
    field_names: list[str],
    x_cols: list[int],
    y_cols: list[int],
    likelihood_cols: list[int],
) -> DlcTrackingTable:
    if df.empty:
        raise ValueError("Tracking input has no frames")
    if df.columns.nlevels > 3 or "individuals" in df.columns.names:
        raise ValueError("Select one animal and export a 2D tracking table before synchronization")
    n_points = len(x_cols)
    # Standard DLC CSVs put the header labels in the frame-number column.
    # HDF5 uses named levels. A scorer need not have a DLC-prefixed name.
    columns = df.columns
    header = ("scorer", "bodyparts", "coords")
    if columns.nlevels == 3 and (tuple(columns.names) == header or columns[0] == header):
        if len({columns[i][0] for i in x_cols + y_cols + likelihood_cols}) != 1:
            raise ValueError("Select a single tracking scorer before processing.")
        columns = columns.droplevel(0)
    names = [_point_name_from_column(columns[i], "x") for i in x_cols]
    if len(set(names)) != n_points or _coord_columns(field_names, "z"):
        raise ValueError("Require unique 2D keypoints")
    def aligned(indices, axis):
        order = {_point_name_from_column(columns[i], axis): i for i in indices}
        if set(order) != set(names) or len(indices) != n_points:
            raise ValueError(f"Ambiguous {axis} columns for these keypoints")
        return [order[n] for n in names]
    y_cols = aligned(y_cols, "y")
    likelihood_cols = aligned(likelihood_cols, "likelihood")
    x = df.iloc[:, x_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y = df.iloc[:, y_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    likelihood = df.iloc[:, likelihood_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    frame_index = pd.to_numeric(pd.Series(df.index), errors="coerce").to_numpy(dtype=np.float64)
    if (not np.all(np.isfinite(frame_index)) or frame_index.size != x.shape[0]
            or np.any(frame_index < 0) or np.any(frame_index != np.floor(frame_index))
            or np.any(np.diff(frame_index) <= 0)):
        raise ValueError("Tracking input needs explicit numeric source frame IDs")
    return DlcTrackingTable(
        frame_index=frame_index,
        x=x,
        y=y,
        likelihood=likelihood,
        point_names=names,
        x_field_names=[field_names[i] for i in x_cols],
        y_field_names=[field_names[i] for i in y_cols],
        likelihood_field_names=[field_names[i] for i in likelihood_cols],
    )


def load_dlc_tracking(path: Path) -> DlcTrackingTable:
    suffix = path.suffix.lower()
    if suffix == ".h5":
        return _load_dlc_h5(path)
    if suffix == ".csv":
        if path.name.lower() == "keypoints.csv":
            return _load_keypoints_csv(path)
        return _load_dlc_csv(path)
    raise ValueError(f"Unsupported DLC file type: {path}")


def load_tracking_rows(item: DlcFile) -> DlcTrackingTable:
    table = load_dlc_tracking(item.path)
    if item.frame_range is not None:
        start, stop = item.frame_range
        take = (table.frame_index >= start) & (table.frame_index < stop)
        if not take.any():
            raise ValueError(f"No tracking frames in the requested range for {item.folder_name}")
        table.frame_index = table.frame_index[take]
        table.x, table.y, table.likelihood = table.x[take], table.y[take], table.likelihood[take]
    return table


def resolve_dlc_primary_index(table: DlcTrackingTable, primary_coords: int = 1, primary_point: str | None = None) -> int:
    names = dlc_point_names(table)
    if primary_point:
        wanted = str(primary_point).strip()
        for idx, name in enumerate(names):
            if name == wanted:
                return idx
        wanted_l = wanted.lower()
        for idx, name in enumerate(names):
            if name.lower() == wanted_l:
                return idx
        raise ValueError(
            f"DLC point '{primary_point}' was not found. Available points: "
            + ", ".join(names)
        )
    primary_idx = int(primary_coords) - 1
    if primary_idx < 0:
        raise ValueError("primary_coords is MATLAB-style 1-based and must be >= 1.")
    if primary_idx >= len(names):
        raise ValueError(
            f"primary_coords={primary_coords} is out of range; available points={len(names)}"
        )
    return primary_idx


def reorder_dlc_primary(table: DlcTrackingTable, primary_idx: int) -> DlcTrackingTable:
    n_points = table.x.shape[1]
    if primary_idx < 0 or primary_idx >= n_points:
        raise ValueError(f"primary_idx={primary_idx} is out of range for {n_points} DLC point(s)")
    order = [primary_idx] + [idx for idx in range(n_points) if idx != primary_idx]
    return DlcTrackingTable(
        frame_index=table.frame_index,
        x=table.x[:, order],
        y=table.y[:, order],
        likelihood=table.likelihood[:, order],
        point_names=[table.point_names[idx] for idx in order],
        x_field_names=[table.x_field_names[idx] for idx in order],
        y_field_names=[table.y_field_names[idx] for idx in order],
        likelihood_field_names=[table.likelihood_field_names[idx] for idx in order],
    )


def low_confidence(likelihood: np.ndarray, threshold: float) -> np.ndarray:
    return ~np.isfinite(likelihood) | (likelihood < float(threshold))


def _apply_likelihood_filter(table: DlcTrackingTable, threshold: float) -> DlcTrackingTable:
    x = table.x.copy()
    y = table.y.copy()
    bad = low_confidence(table.likelihood, threshold)
    x[bad] = np.nan
    y[bad] = np.nan
    return DlcTrackingTable(
        frame_index=table.frame_index,
        x=x,
        y=y,
        likelihood=table.likelihood,
        point_names=table.point_names,
        x_field_names=table.x_field_names,
        y_field_names=table.y_field_names,
        likelihood_field_names=table.likelihood_field_names,
    )


def _read_video_fps(video_path: Path | None) -> float | None:
    if video_path is None:
        return None
    try:
        import cv2  # type: ignore

        capture = cv2.VideoCapture(str(video_path))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()
        if fps > 0:
            return fps
    except Exception:
        pass
    try:
        import imageio.v3 as iio  # type: ignore

        meta = iio.immeta(video_path)
        fps = meta.get("fps")
        if isinstance(fps, (int, float)) and float(fps) > 0:
            return float(fps)
    except Exception:
        return None
    return None


def load_representative_frame(video_path: Path) -> np.ndarray:
    return load_video_preview(video_path)[0]


def load_video_preview(video_path: Path, *, frame_index: int = 0) -> tuple[np.ndarray, float | None]:
    """Read the calibration frame and its FPS in one capture on the common path."""
    try:
        import cv2  # type: ignore

        capture = cv2.VideoCapture(str(video_path))
        try:
            if frame_index and not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                raise ValueError("Cannot seek to the first frame of the selected range.")
            ok, frame = capture.read()
            fps = float(capture.get(cv2.CAP_PROP_FPS))
        finally:
            capture.release()
        if ok and frame is not None:
            return cv2.cvtColor(np.asarray(frame), cv2.COLOR_BGR2RGB), fps if fps > 0 else _read_video_fps(video_path)
    except Exception:
        pass
    try:
        import imageio.v3 as iio  # type: ignore
    except Exception as exc:
        raise RuntimeError("Reading video frames requires OpenCV or imageio.") from exc
    try:
        frame = iio.imread(video_path, index=frame_index)
    except Exception as exc:
        raise RuntimeError(f"Could not load frame {frame_index} from {video_path}: {exc}") from exc
    return np.asarray(frame), _read_video_fps(video_path)


def tracking_background(video_path: Path, frame_ids: np.ndarray, shape: tuple[int, int]) -> np.ndarray | None:
    """Sample the selected recording in source pixels for a display-only background."""
    import imageio.v2 as iio

    samples = []
    with iio.get_reader(str(video_path), format="FFMPEG") as reader:
        for frame_id in frame_ids:
            try:
                frame = np.asarray(reader.get_data(int(frame_id)))
            except (IndexError, OSError, RuntimeError):
                continue
            if frame.shape[:2] == shape:
                samples.append(frame[..., :3].mean(axis=2, dtype=np.float32).astype(np.uint8))
    if len(samples) < 3:
        return None
    return np.median(np.stack(samples), axis=0, overwrite_input=True).astype(np.uint8)


def _cell_lengths(cell: Any) -> list[int]:
    if isinstance(cell, np.ndarray) and cell.dtype == object:
        values = cell.reshape(-1).tolist()
    elif isinstance(cell, (list, tuple)):
        values = list(cell)
    else:
        values = [cell]
    return [np.asarray(v).size for v in values]


def _cell_item(cell: Any, idx: int) -> np.ndarray:
    if isinstance(cell, np.ndarray) and cell.dtype == object:
        values = cell.reshape(-1).tolist()
        return np.asarray(values[idx], dtype=np.float64).reshape(-1)
    if isinstance(cell, (list, tuple)):
        return np.asarray(cell[idx], dtype=np.float64).reshape(-1)
    if idx == 0:
        return np.asarray(cell, dtype=np.float64).reshape(-1)
    return np.empty((0,), dtype=np.float64)


def _sampling_rate_from_xml(basepath: Path, basename: str) -> float:
    xml_path = basepath / f"{basename}.xml"
    if not xml_path.exists():
        raise FileNotFoundError(f"Cannot infer digitalin.dat sampling rate without XML: {xml_path}")
    return float(load_xml_metadata(xml_path).sr)


def camera_sync_candidates(
    *, basepath: Path, basename: str, output_dir: Path | None,
    dlc_file: DlcFile, merge_interval: np.ndarray | None, gpio: dict | None = None,
) -> list[CameraSyncCandidate]:
    """Read existing sync events on each input, preserving recorded timestamps."""
    candidates: list[CameraSyncCandidate] = []

    def add(source: str, channel: int, timestamps: np.ndarray, is_global: bool) -> None:
        timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if is_global and merge_interval is not None:
            timestamps = timestamps[(timestamps >= merge_interval[0]) & (timestamps < merge_interval[1])]
        if timestamps.size:
            candidates.append(CameraSyncCandidate(source, channel, timestamps, is_global))

    local_digital = dlc_file.folder_path / "digitalIn.events.mat"
    if gpio is not None:
        if local_digital.is_file() and dlc_file.folder_path not in (basepath, output_dir):
            raise ValueError(f"Conflicting epoch-local digital events: {local_digital}")
        records = np.atleast_1d(gpio["processinginfo"]["recordings"]).reshape(-1)
        for rec in records:
            if rec["recording"] != dlc_file.folder_name:
                continue
            lines = np.atleast_1d(rec["channel"])
            for line in np.unique(lines).astype(int):
                take = lines == line
                times = np.atleast_1d(rec["sessionSeconds"])[take]
                if not np.isfinite(times).any():
                    continue
                evidence = dict(ticks=np.atleast_1d(rec["deviceRtcMs"])[take],
                                eventIDs=np.atleast_1d(rec["eventIndex"])[take],
                                extrapolated=np.atleast_1d(rec["extrapolated"])[take].astype(bool),
                                times=times, driftEstimated=bool(rec["driftEstimated"]))
                candidates.append(CameraSyncCandidate("digital", line + 1, times[np.isfinite(times)], True, evidence))
        return candidates
    locations = ([output_dir] if output_dir is not None else []) + [dlc_file.folder_path, basepath]
    digital_path = next((path for folder in dict.fromkeys(locations)
                         for path in (folder / "digitalIn.events.mat", folder / f"{basename}.DigitalIn.events.mat")
                         if path.is_file()), None)
    if digital_path is not None:
        digital = loadmat(digital_path, simplify_cells=True).get("digitalIn")
        if not isinstance(digital, dict) or "timestampsOn" not in digital:
            raise ValueError(f"Invalid digitalIn.timestampsOn in {digital_path}")
        if digital.get("processinginfo", {}).get("sourceFormat") == "wildx_gpio":
            raise ValueError("WILDX digital input requires the matching AP clock and session layout")
        declared = digital.get("processinginfo", {}).get("timeReference")
        if declared and declared not in ("neural_session_seconds", "merged_neural_ap"):
            raise ValueError(f"Unsupported digital clock in {digital_path}")
        global_time = bool(declared) or digital_path != local_digital
        onsets = digital["timestampsOn"]
        for channel, _length in enumerate(_cell_lengths(onsets), start=1):
            add("digital", channel, _cell_item(onsets, channel - 1), global_time)
    else:
        local_dat = dlc_file.folder_path / "digitalin.dat"
        global_dat = ([output_dir / "digitalin.dat"] if output_dir is not None else []) + [basepath / "digitalin.dat"]
        dat_path = local_dat if local_dat.exists() else next((p for p in global_dat if p.exists()), None)
        if dat_path is not None and dat_path.stat().st_size:
            sr = _sampling_rate_from_xml(basepath, basename)
            raw = np.memmap(dat_path, dtype=np.uint16, mode="r")
            for bit in range(16):
                high = ((raw & np.uint16(1 << bit)) != 0).astype(np.int8)
                add("digital", bit + 1, np.flatnonzero(np.diff(high) == 1) / sr, dat_path != local_dat)

    local_pulses = _find_existing_mat(dlc_file.folder_path, dlc_file.folder_name, None, ".pulses.events.mat")
    generic_local = dlc_file.folder_path / "pulses.events.mat"
    if local_pulses is None and generic_local.exists():
        local_pulses = generic_local
    pulses_path = local_pulses or _find_existing_mat(basepath, basename, output_dir, ".pulses.events.mat")
    if pulses_path is not None:
        pulses = loadmat(pulses_path, simplify_cells=True).get("pulses")
        if not isinstance(pulses, dict):
            raise ValueError(f"Invalid pulses structure in {pulses_path}")
        channels = np.asarray(pulses.get("analogChannel", []), dtype=np.float64).reshape(-1)
        timestamps = np.asarray(pulses.get("timestamps", []), dtype=np.float64).reshape(-1, 2)
        if len(timestamps) != len(channels):
            raise ValueError(f"pulses.timestamps and analogChannel disagree in {pulses_path}")
        for channel in np.unique(channels):
            add("adc", int(channel), timestamps[channels == channel, 0], local_pulses is None)
    return candidates


def discover_camera_sync_candidates(
    basepath: Path, *, output_dir: Path | None = None, basename: str | None = None,
    dlc_files: list[DlcFile] | None = None, fallback_video_fps: float = 40.0,
    pulses_delta_range: float = 0.01,
) -> dict[str, tuple[list[CameraSyncCandidate], list[CameraSyncCandidate]]]:
    """Return recorded inputs and inputs matching each video's cadence/frame count."""
    basepath = Path(basepath)
    basename = basename or _basename(basepath)
    names, intervals = _load_mergepoints(basepath, basename, output_dir)
    by_folder = dict(zip(names, intervals, strict=True)) if names is not None and intervals is not None else {}
    found: dict[str, tuple[list[CameraSyncCandidate], list[CameraSyncCandidate]]] = {}
    files = dlc_files if dlc_files is not None else discover_dlc_files(basepath, output_dir=output_dir, basename=basename)
    gpio = prepare_gpio(basepath, output_dir or basepath, basename)
    for item in files:
        table = load_tracking_rows(item)
        fps = _read_video_fps(item.video_path) or fallback_video_fps
        candidates = camera_sync_candidates(
            basepath=basepath, basename=basename, output_dir=output_dir,
            dlc_file=item, merge_interval=by_folder.get(item.folder_name), gpio=gpio,
        )
        n = item.frame_range[1] - item.frame_range[0] if item.frame_range else int(table.frame_index[-1]) + 1
        matching = [match for c in candidates if (match := c.for_video(fps, n, pulses_delta_range)) is not None]
        found[item.folder_name] = (candidates, matching)
    return found


def _camera_trigger_mask(candidate: CameraSyncCandidate, fps: float, tolerance: float, *, leading_extra=False) -> np.ndarray:
    """Use identical repeat and cadence rules for channel selection and frame alignment."""
    gpio = candidate.gpio
    raw = candidate.timestamps if gpio is None else gpio["ticks"]
    if leading_extra:
        raw = raw[1:]
    if not raw.size or not np.isfinite(raw).all() or np.any(np.diff(raw) < 0):
        raise ValueError("Empty or reversed camera clock")
    profile = gpio is not None and fps == 40
    # Only one-tick repeats are covered by the explicitly confirmed 40 Hz profile.
    minimum = 2 if profile else (1 - tolerance) / fps
    keep = np.ones(len(raw), dtype=bool)
    if (profile or gpio is None) and np.any(np.diff(raw) < minimum):
        last = 0
        for index in range(1, len(raw)):
            if raw[index] - raw[last] < minimum:
                keep[index] = False
            else:
                last = index
    selected = np.flatnonzero(keep)
    if profile:
        cadence = np.isin(np.diff(raw[selected]), [24, 25, 26])
    else:
        cycles = np.diff(raw[selected]) * fps / (1000 if gpio is not None else 1)
        # Wired tolerance controls short repeats. Reject gaps compatible with missed frames.
        cadence = (cycles >= 1 - tolerance) & (cycles < 1.5)
    if not np.all(cadence):
        bad = int(np.flatnonzero(~cadence)[0])
        raise ValueError(f"Ambiguous camera correspondence near trigger {selected[bad]}. Check missing or extra pulses.")
    return np.r_[False, keep] if leading_extra else keep


def _pair_frames(candidate: CameraSyncCandidate, frames, fps, tolerance, *, terminal_extra=False,
                 leading_extra=False, span=None):
    """Match ordinals only on an unbroken trigger train. Retain original source IDs."""
    frames = np.asarray(frames, float).reshape(-1)
    if (not frames.size or not np.isfinite(frames).all() or np.any(frames != np.floor(frames))
            or np.any(frames < 0) or np.any(np.diff(frames) <= 0) or not np.isfinite(fps)
            or fps <= 0 or not 0 <= tolerance < 1):
        raise ValueError("Require increasing 0-based frame IDs, valid FPS and a fractional tolerance below 1")
    gpio = candidate.gpio
    ttl = candidate.timestamps if gpio is None else gpio["times"]
    if leading_extra and terminal_extra:
        raise ValueError("Only one extra camera trigger can be excluded")
    keep = _camera_trigger_mask(candidate, fps, tolerance, leading_extra=leading_extra)
    selected = np.flatnonzero(keep)
    start, stop = span or (0, int(frames[-1]) + 1)
    count = stop - start
    if len(selected) != count + int(terminal_extra):
        raise ValueError(f"Camera expects {count} frame triggers, found {len(selected)}. "
                         "Check source IDs and terminal trigger settings.")
    if terminal_extra:
        selected = selected[:-1]
    chosen = selected[frames.astype(np.int64) - start]
    ids = np.arange(len(ttl)) if gpio is None else gpio["eventIDs"]
    notes = []
    repeated = ~keep
    if leading_extra:
        repeated[0] = False
        notes.append("Excluded one initial camera trigger")
    if repeated.any():
        notes.append(f"Ignored {int(repeated.sum())} closely repeated triggers")
    if terminal_extra:
        notes.append("Excluded one terminal camera trigger")
    mapped = np.isfinite(ttl[chosen])
    if not mapped.any():
        raise ValueError("No video frame has a supported neural time")
    if not mapped.all():
        notes.append(f"Unmapped frames outside clock support: {int((~mapped).sum())}")
    if gpio is not None and not gpio["driftEstimated"]:
        notes.append("AP clock uses nominal rate. Drift not measured.")
    edge = gpio["extrapolated"][chosen] if gpio is not None else np.zeros(len(chosen), bool)
    if edge.any():
        notes.append(f"{int(edge.sum())} frames use the clock fit outside its observed span")
    audit = dict(timeExtrapolated=edge, frameIndex=frames, triggerIndex=ids[chosen], nativeTime=frames / fps,
                 timestamps=ttl[chosen], timeMapped=mapped, input=candidate.key,
                 rejectedTriggerIndex=ids[repeated], terminalExtra=terminal_extra,
                 leadingExtra=leading_extra, leadingTriggerIndex=int(ids[0]) if leading_extra else -1,
                 terminalTriggerIndex=int(ids[np.flatnonzero(keep)[-1]]) if terminal_extra else -1,
                 ordinalMatch=True, timingAccuracy="unmeasured")
    return audit, notes


def _match_recording(basepath, basename, output_dir, item, interval, table, fps, tolerance,
                     selection, adc, gpio, terminal_extra, first_trigger_confirmed, decision=None):
    candidates = camera_sync_candidates(
        basepath=basepath, basename=basename, output_dir=output_dir,
        dlc_file=item, merge_interval=interval, gpio=gpio,
    )
    if selection is None and adc is not None:
        selection = f"adc:{adc}"
    leading_extra = False
    if decision is not None:
        start, stop = item.frame_range or (0, int(table.frame_index[-1]) + 1)
        count = stop - start
        if item.frame_range is None and item.camera_frames is not None and count != item.camera_frames:
            raise ValueError(f"{item.folder_name}: tracking frame count disagrees with camera metadata.")
        if (len(table.frame_index) != count or table.frame_index[0] != start
                or np.any(np.diff(table.frame_index) != 1)):
            raise ValueError(f"{item.folder_name}: missing frame IDs. Review the source frame log.")
        matches = [m for c in candidates if (m := c.for_video(fps, count, tolerance)) is not None]
        if decision.authority == "lab" and len(matches) != 1:
            raise ValueError(f"{item.folder_name}: camera input is no longer unique")
        candidates = [m for m in matches if m.key == decision.signal and m.timing_stamp() == decision.stamp]
        leading_extra = decision.trim == "first"
        terminal_extra = decision.trim == "last"
        if decision.trim not in ("first", "last", "none") or decision.authority not in ("lab", "manual"):
            raise ValueError("Unknown camera timing decision")
        if (leading_extra and start) or (terminal_extra and item.frame_range and item.camera_frames != stop):
            raise ValueError("Cannot discard a trigger at an internal video boundary")
        first_trigger_confirmed = decision.authority == "manual"
    elif selection in ("auto", None):
        count = item.frame_range[1] - item.frame_range[0] if item.frame_range else int(table.frame_index[-1]) + 1
        candidates = [c for c in candidates if c.matches_video(fps, count, tolerance)]
    else:
        candidates = [c for c in candidates if c.key == selection]
    if len(candidates) != 1:
        raise ValueError(f"{item.folder_name}: expected one camera input, got {len(candidates)}. "
                         "Check events, camera FPS and the selected line.")
    chosen = candidates[0]
    if decision is not None:
        if decision.authority == "lab" and decision.trim != chosen.lab_trim:
            raise ValueError("Camera triggers changed during processing")
    elif chosen.gpio is not None and not first_trigger_confirmed:
        raise ValueError("Confirm that the first GPIO trigger matches the first source frame.")
    if terminal_extra and item.frame_range:
        # A selection may omit the end of the original recording.
        if item.camera_frames is None:
            raise ValueError("Set cameraFrameCount on the shared recording to identify its final trigger")
        terminal_extra = item.frame_range[1] == item.camera_frames
    audit, notes = _pair_frames(chosen, table.frame_index, fps, tolerance,
                                terminal_extra=terminal_extra, leading_extra=leading_extra, span=item.frame_range)
    times = audit["timestamps"]
    if interval is not None:
        start, stop = interval
        if not chosen.is_global:
            times += start
        valid = audit["timeMapped"]
        if np.any(times[valid] < start) or np.any(times[valid] >= stop):
            raise ValueError(f"{item.folder_name}: camera outside its AP interval")
    audit.update(recording=item.folder_name, tracking=str(item.path), video=str(item.video_path or ""),
                 firstTriggerConfirmed=bool(first_trigger_confirmed and not leading_extra),
                 alignmentAuthority=decision.authority if decision else "explicit_options",
                 timeInterpolated=False,
                 unavailableReason="unmapped clock or outside AP rows" if not audit["timeMapped"].all() else "")
    return audit, [f"{item.folder_name}: {note}" for note in notes]


def match_frames_to_ttl(
    ttl: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    fps: float,
    pulses_delta_range: float = 0.01,
    context: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, list[str]]:
    """Public wired-camera helper. Unidentified missing pulses cannot be repaired by truncation."""
    if len(x) != len(y):
        raise ValueError("Tracking rows disagree")
    candidate = CameraSyncCandidate("digital", 1, np.asarray(ttl, float).reshape(-1), False)
    audit, notes = _pair_frames(candidate, np.arange(len(x)), fps, pulses_delta_range)
    if context:
        notes = [f"{context}: {note}" for note in notes]
    return audit["timestamps"], np.asarray(x, float), np.asarray(y, float), "Matched frame IDs.", notes


def inspect_dlc_ttl_sync(
    basepath: Path,
    *,
    output_dir: Path | None = None,
    basename: str | None = None,
    dlc_files: list[DlcFile] | None = None,
    pulses_delta_range: float = 0.01,
    fallback_video_fps: float = 40.0,
    camera_adc_channel: int | None = None,
    camera_sync_selection: str | None = None,
    terminal_extra: bool = False,
    first_trigger_confirmed: bool = False,
) -> list[str]:
    """Check DLC row counts against camera TTL pulses without producing behavior output."""
    if camera_sync_selection == "video":
        return []
    basepath = Path(basepath).resolve()
    output_dir = Path(output_dir).resolve() if output_dir is not None else None
    basename = basename or _basename(basepath)
    files = list(dlc_files) if dlc_files is not None else discover_dlc_files(
        basepath,
        output_dir=output_dir,
        basename=basename,
    )

    foldernames, merge_timestamps = _load_mergepoints(basepath, basename, output_dir)
    merge_by_folder: dict[str, np.ndarray] = {}
    if foldernames is not None and merge_timestamps is not None:
        for idx, name in enumerate(foldernames):
            if idx < merge_timestamps.shape[0]:
                merge_by_folder[name] = merge_timestamps[idx, :]

    warnings_out: list[str] = []
    gpio = prepare_gpio(basepath, output_dir or basepath, basename)
    for dlc_file in files:
        table = load_tracking_rows(dlc_file)
        fps = _read_video_fps(dlc_file.video_path) or fallback_video_fps
        if fps is None or fps <= 0:
            raise ValueError(
                f"Could not determine video FPS for {dlc_file.folder_name}. "
                "Set the Behavior tab fallback video FPS."
            )
        _, warn = _match_recording(basepath, basename, output_dir, dlc_file,
                                   merge_by_folder.get(dlc_file.folder_name), table, fps,
                                   pulses_delta_range, camera_sync_selection, camera_adc_channel,
                                   gpio, terminal_extra, first_trigger_confirmed)
        warnings_out.extend(warn)
    return warnings_out


def _interpolate_short_gaps_1d(values: np.ndarray, timestamps: np.ndarray, max_gap_sec: float) -> np.ndarray:
    out = values.astype(np.float64, copy=True)
    if max_gap_sec <= 0 or out.size == 0:
        return out
    isnan = ~np.isfinite(out)
    if not np.any(isnan):
        return out
    n = out.size
    idx = 0
    while idx < n:
        if not isnan[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and isnan[idx]:
            idx += 1
        stop = idx
        left = start - 1
        right = stop
        if left < 0 or right >= n or not np.isfinite(out[left]) or not np.isfinite(out[right]):
            continue
        gap_duration = float(timestamps[right] - timestamps[left])
        if gap_duration <= max_gap_sec:
            out[start:stop] = np.interp(timestamps[start:stop], [timestamps[left], timestamps[right]], [out[left], out[right]])
    return out


def interpolate_short_gaps(values: np.ndarray, timestamps: np.ndarray, max_gap_sec: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return _interpolate_short_gaps_1d(arr, timestamps, max_gap_sec)
    out = arr.copy()
    for col in range(out.shape[1]):
        out[:, col] = _interpolate_short_gaps_1d(out[:, col], timestamps, max_gap_sec)
    return out


def interpolate_short_gaps_by_epoch(
    values: np.ndarray,
    timestamps: np.ndarray,
    max_gap_sec: float,
    epoch_mask: np.ndarray | None,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if epoch_mask is None:
        return interpolate_short_gaps(arr, timestamps, max_gap_sec)
    mask = np.asarray(epoch_mask).reshape(-1)
    if mask.size != np.asarray(timestamps).reshape(-1).size:
        return interpolate_short_gaps(arr, timestamps, max_gap_sec)
    out = arr.copy()
    for epoch_id in np.unique(mask):
        idx = np.flatnonzero(mask == epoch_id)
        if idx.size:
            out[idx] = interpolate_short_gaps(out[idx], np.asarray(timestamps)[idx], max_gap_sec)
    return out


def _speed_from_xy(timestamps: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    speed = np.full(t.shape, np.nan, dtype=np.float64)
    if t.size < 2:
        return np.zeros_like(t)
    dt = np.diff(t)
    dx = np.diff(x)
    dy = np.diff(y)
    valid = np.isfinite(dt) & (dt > 0) & np.isfinite(dx) & np.isfinite(dy)
    step_speed = np.full(dt.shape, np.nan, dtype=np.float64)
    step_speed[valid] = np.sqrt(dx[valid] ** 2 + dy[valid] ** 2) / dt[valid]
    speed[0] = 0.0 if np.isfinite(step_speed[0]) else np.nan
    speed[1:] = step_speed
    return speed


def _session_epochs(basepath: Path, basename: str, output_dir: Path | None) -> Any:
    path = _find_existing_mat(basepath, basename, output_dir, ".session.mat")
    if path is None:
        return np.empty((0,), dtype=object)
    loaded = loadmat(path, simplify_cells=True)
    session = loaded.get("session")
    if isinstance(session, dict) and "epochs" in session:
        return session["epochs"]
    return np.empty((0,), dtype=object)


def _as_row(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(1, -1)


def _matlab_field_name(name: str, *, max_len: int = 63) -> str:
    text = re.sub(r"\W", "_", str(name))
    if not text or not (text[0].isalpha() or text[0] == "_"):
        text = "x" + text
    return text[:max_len]


def _build_behavior_struct(
    *,
    basename: str,
    timestamps: np.ndarray,
    x_cm: np.ndarray,
    y_cm: np.ndarray,
    z_cm: np.ndarray,
    speed: np.ndarray,
    acceleration: np.ndarray,
    trials: np.ndarray,
    epochs: Any,
    notes: list[str],
    source: str,
    settings: dict[str, Any],
    x_field_names: list[str],
    y_field_names: list[str],
    pixel_to_cm_ratio: float,
) -> dict[str, Any]:
    position: dict[str, Any] = {
        "x": _as_row(x_cm[:, 0] if x_cm.ndim == 2 and x_cm.shape[1] else np.empty((0,))),
        "y": _as_row(y_cm[:, 0] if y_cm.ndim == 2 and y_cm.shape[1] else np.empty((0,))),
        "z": _as_row(z_cm[:, 0] if z_cm.ndim == 2 and z_cm.shape[1] else np.empty((0,))),
        "linearized": np.empty((1, 0), dtype=np.float64),
        "units": "cm",
    }
    keys = [_matlab_field_name(f"{name}_point") for name in x_field_names + y_field_names]
    if len(set(keys)) != len(keys) or any(not k[0].isalpha() for k in keys):
        raise ValueError("Keypoint labels collide or are invalid in MAT output")
    for idx, name in enumerate(x_field_names):
        if idx < x_cm.shape[1]:
            position[_matlab_field_name(f"{name}_point")] = _as_row(x_cm[:, idx])
    for idx, name in enumerate(y_field_names):
        if idx < y_cm.shape[1]:
            position[_matlab_field_name(f"{name}_point")] = _as_row(y_cm[:, idx])

    return {
        "sr": float(1.0 / np.nanmedian(np.diff(timestamps))) if timestamps.size > 1 else np.nan,
        "timestamps": _as_row(timestamps),
        "position": position,
        "speed": _as_row(speed),
        "acceleration": _as_row(acceleration),
        "trials": np.asarray(trials, dtype=np.float64).reshape(-1, 2) if np.asarray(trials).size else np.empty((0, 2)),
        "trialID": np.empty((0, 0), dtype=np.float64),
        "states": np.empty((1, 0), dtype=np.float64),
        "stateNames": np.empty((0,), dtype=object),
        "notes": np.asarray(notes, dtype=object),
        "epochs": epochs,
        "processinginfo": {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "function": "behavior.py",
            "source": source,
            "basename": basename,
            "pixel_to_cm_ratio": float(pixel_to_cm_ratio),
            "dlc_x_field_names": np.asarray(x_field_names, dtype=object),
            "dlc_y_field_names": np.asarray(y_field_names, dtype=object),
            "dlc_position_fields": np.asarray(
                [_matlab_field_name(f"{name}_point") for name in x_field_names]
                + [_matlab_field_name(f"{name}_point") for name in y_field_names],
                dtype=object,
            ),
            "varargin": settings,
        },
    }


def tracking_source_stamp(files: list[DlcFile]) -> tuple:
    """Bind GUI calibration and row masks to the input selection shown to the user."""
    return tuple((item.folder_name, item.frame_range, item.camera_frames, source_stamp(item.path),
                  source_stamp(item.video_path) if item.video_path else None) for item in files)


def _tracking_receipt(base, output, name, recordings, video_only, gpio):
    files = [] if video_only else [
        _find_existing_mat(base, name, output, ".MergePoints.events.mat"),
        _find_existing_mat(base, name, output, ".session.mat"),
    ]
    for record in recordings:
        files.extend([record.path, record.video_path])
        if not video_only and gpio is None:
            for directory in dict.fromkeys([record.folder_path, output, base]):
                for pattern in ("digitalIn.events.mat", "digitalin.dat", f"{name}.DigitalIn.events.mat",
                                f"{name}.pulses.events.mat", f"{record.folder_name}.pulses.events.mat",
                                "pulses.events.mat", f"{name}.xml"):
                    path = directory / pattern
                    if path.is_file():
                        files.append(path)
    return fingerprint([[(f.folder_name, str(f.path)) for f in recordings],
                        [source_stamp(p) for p in dict.fromkeys(files) if p is not None],
                        [gpio["processinginfo"][key] for key in ("inputFingerprint", "eventDigest")]
                        if gpio is not None else None])


def load_saved_behavior(path: Path) -> BehaviorProcessingResult:
    """Open a saved track for display without treating its inputs as revalidated."""
    saved = loadmat(path, simplify_cells=True)["behavior"]
    t = np.asarray(saved["timestamps"], float).reshape(-1)
    if (not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or any(np.size(saved["position"][k]) != len(t) for k in ("x", "y"))):
        raise ValueError("Existing tracking is inconsistent")
    info = saved.get("processinginfo", {})
    args = info.get("varargin", {})
    sync = info.get("synchronization", {})
    result = BehaviorProcessingResult(saved, path)
    if info.get("producer") != "PreprocessPipeline" or sync.get("schema") != 1:
        result.warnings.append("Legacy behavior. Timing source is unverified.")
        return result
    records = np.atleast_1d(sync["recordings"]).reshape(-1)
    mask = np.asarray(args["subSessionMask"]).reshape(-1)
    indices = np.asarray(sync["standardRowToSourceRow"]).reshape(-1)
    source_t = np.concatenate([np.atleast_1d(rec["timestamps"]) for rec in records])
    recording_id = np.concatenate([np.full(np.size(rec["frameIndex"]), i + 1) for i, rec in enumerate(records)])
    if sync["clock"] == "video":
        expected = np.arange(len(source_t))
    elif sync["clock"] == "neural_session_seconds":
        expected = np.flatnonzero(np.concatenate([np.atleast_1d(rec["timeMapped"]) for rec in records]))
    else:
        raise ValueError("Unknown saved behavior clock")
    if (not np.array_equal(indices, expected) or len(recording_id) != len(source_t)
            or not np.array_equal(mask, recording_id[expected]) or not np.array_equal(t, source_t[expected])
            or np.size(saved["speed"]) != len(t) or np.size(saved["acceleration"]) != len(t)
            or bool(args["synchronized_to_ephys"]) != (sync["clock"] != "video")):
        raise ValueError("Saved behavior disagrees with its frame correspondence")
    result.sub_session_mask = mask
    for rec in records:
        source = Path(str(rec["tracking"]))
        result.dlc_files.append(DlcFile(str(rec["recording"]), source.parent, source, 0))
    return result


def process_dlc_behavior(
    *,
    basepath: Path,
    output_dir: Path | None = None,
    basename: str | None = None,
    primary_coords: int = 1,
    primary_point: str | None = None,
    likelihood: float = 0.0,
    pulses_delta_range: float = 0.01,
    calibration_distance_cm: float | None = None,
    calibration_pixel_distance: float | None = None,
    pixel_to_cm_ratio: float | None = None,
    calibration_pixel_distances_by_folder: dict[str, float] | None = None,
    pixel_to_cm_ratios_by_folder: dict[str, float] | None = None,
    interpolate_gap_sec: float = 0.0,
    clean_mask: np.ndarray | None = None,
    fallback_video_fps: float | None = None,
    camera_adc_channel: int | None = None,
    camera_sync_selection: str | None = None,
    overwrite: bool = False,
    save_mat: bool = True,
    export_dir: Path | None = None,
    terminal_extra: bool = False,
    first_trigger_confirmed: bool = False,
    camera_decisions: dict[str, CameraDecision] | None = None,
    expected_tracking: tuple | None = None,
    excluded_frame_ids: dict[str, np.ndarray] | None = None,
) -> BehaviorProcessingResult:
    basepath = Path(basepath).resolve()
    basename = basename or _basename(basepath)
    if output_dir is None:
        raise ValueError("output_dir is required for behavior processing.")
    output_dir = Path(output_dir).resolve()
    from .behavior_output import require_local
    require_local(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    export_dir = Path(export_dir).resolve() if export_dir is not None else output_dir
    out_path = export_dir / f"{basename}.animal.behavior.mat"
    video_time = camera_sync_selection == "video"
    if save_mat and not video_time:
        from .mergepoints import prepare_behavior_timeline
        prepare_behavior_timeline(basepath, output_dir, basename)
    foldernames, merge_timestamps = (
        (None, None) if video_time else _load_mergepoints(basepath, basename, output_dir)
    )
    dlc_files = discover_dlc_files(basepath, output_dir=output_dir, basename=basename, video_only=video_time)
    if expected_tracking is not None and tracking_source_stamp(dlc_files) != expected_tracking:
        raise ValueError("Tracking files, videos or recording order changed. Select the basepath again and recalibrate.")
    if not dlc_files:
        raise FileNotFoundError(f"No keypoint tracking CSV/H5 files found under {basepath}")

    ratio_by_folder: dict[str, float] | None = None
    if pixel_to_cm_ratios_by_folder is not None:
        ratio_by_folder = {
            str(folder): float(ratio)
            for folder, ratio in pixel_to_cm_ratios_by_folder.items()
            if float(ratio) > 0
        }
    elif calibration_pixel_distances_by_folder is not None:
        if calibration_distance_cm is None or calibration_distance_cm <= 0:
            raise ValueError("calibration_distance_cm is required for centimeter behavior export.")
        ratio_by_folder = {
            str(folder): float(pixel_distance) / float(calibration_distance_cm)
            for folder, pixel_distance in calibration_pixel_distances_by_folder.items()
            if float(pixel_distance) > 0
        }
    else:
        if pixel_to_cm_ratio is None:
            if calibration_distance_cm is None or calibration_distance_cm <= 0:
                raise ValueError("calibration_distance_cm is required for centimeter behavior export.")
            if calibration_pixel_distance is None or calibration_pixel_distance <= 0:
                raise ValueError("calibration_pixel_distance is required for centimeter behavior export.")
            pixel_to_cm_ratio = float(calibration_pixel_distance) / float(calibration_distance_cm)
        if pixel_to_cm_ratio <= 0:
            raise ValueError(f"pixel_to_cm_ratio must be positive, got {pixel_to_cm_ratio}")
        ratio_by_folder = {dlc_file.folder_name: float(pixel_to_cm_ratio) for dlc_file in dlc_files}

    missing_ratios = [dlc_file.folder_name for dlc_file in dlc_files if dlc_file.folder_name not in ratio_by_folder]
    if missing_ratios:
        raise ValueError(
            "Calibration is missing for tracking epoch(s): "
            + ", ".join(missing_ratios)
        )
    ratio_values = np.asarray([ratio_by_folder[dlc_file.folder_name] for dlc_file in dlc_files], dtype=np.float64)
    if np.any(~np.isfinite(ratio_values)) or np.any(ratio_values <= 0):
        raise ValueError("All pixel-to-centimeter ratios must be positive finite values.")
    summary_pixel_to_cm_ratio = float(ratio_values[0]) if np.allclose(ratio_values, ratio_values[0]) else float(np.nanmedian(ratio_values))

    merge_by_folder: dict[str, np.ndarray] = {}
    if foldernames is not None and merge_timestamps is not None:
        for idx, name in enumerate(foldernames):
            if idx < merge_timestamps.shape[0]:
                merge_by_folder[name] = merge_timestamps[idx, :]

    all_t: list[np.ndarray] = []
    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_ratio_rows: list[np.ndarray] = []
    all_subsession_mask: list[np.ndarray] = []
    notes: list[str] = []
    warnings_out: list[str] = []
    x_field_names: list[str] = []
    y_field_names: list[str] = []
    video_offset = 0.0
    video_timing: list[dict[str, Any]] = []
    audits = []
    landmark_order = []
    gpio = None if video_time else prepare_gpio(basepath, output_dir, basename, overwrite=overwrite)
    receipt = _tracking_receipt(basepath, output_dir, basename, dlc_files, video_time, gpio)
    # GUI edits refer to original video frames. Legacy clean_mask refers to output rows.
    rejected = {}
    recording_names = {item.folder_name for item in dlc_files}
    for name, ids in (excluded_frame_ids or {}).items():
        ids = np.asarray(ids)
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0)
                or name not in recording_names):
            raise ValueError(f"Invalid source frame exclusions for {name}")
        rejected[name] = np.unique(ids.astype(np.int64))
    mask_key = hashlib.sha256(np.asarray(clean_mask, bool).tobytes()).hexdigest() if clean_mask is not None else None
    if rejected:
        mask_key = [mask_key, {name: hashlib.sha256(ids.tobytes()).hexdigest() for name, ids in rejected.items()}]
    if camera_decisions is not None and (video_time or set(camera_decisions) != recording_names):
        raise ValueError("Camera timing decisions do not match the recording selection")
    option_values = [
        int(primary_coords), primary_point, float(likelihood), float(pulses_delta_range),
        ratio_values.tolist(), float(interpolate_gap_sec), fallback_video_fps, camera_adc_channel,
        camera_sync_selection, bool(terminal_extra), bool(first_trigger_confirmed),
        mask_key,
    ]
    if camera_decisions:
        option_values.append({name: vars(item) for name, item in camera_decisions.items()})
    options = fingerprint(option_values)
    if out_path.is_file() and not overwrite and save_mat:
        result = load_saved_behavior(out_path)
        info = result.behavior.get("processinginfo", {})
        sync = info.get("synchronization", {})
        if (info.get("product") != "behavior" or info.get("basename") != basename
                or sync.get("inputFingerprint") != receipt or sync.get("optionsFingerprint") != options
                or sync.get("clock") != ("video" if video_time else "neural_session_seconds")):
            raise ValueError("Saved behavior differs from the requested inputs or settings. Use Load to inspect.")
        result.warnings.append("Reused matching tracking output")
        return result
    version = output_version(out_path, "behavior", overwrite=overwrite) if save_mat else None
    if video_time:
        notes.append(
            "Video time uses frame index / FPS. Videos are concatenated in folder-name order; "
            "recording gaps are unknown and timestamps are not synchronized to electrophysiology."
        )

    source_masks = []
    for dlc_file in dlc_files:
        table = _apply_likelihood_filter(load_tracking_rows(dlc_file), likelihood)
        primary_idx = resolve_dlc_primary_index(table, primary_coords=primary_coords, primary_point=primary_point)
        if not landmark_order:
            table = reorder_dlc_primary(table, primary_idx)
            landmark_order = table.point_names
        else:
            if set(landmark_order) != set(table.point_names):
                raise ValueError(f"Inconsistent tracking landmarks in {dlc_file.path}")
            order = [table.point_names.index(n) for n in landmark_order]
            table.x, table.y = table.x[:, order], table.y[:, order]
        recorded_fps = _read_video_fps(dlc_file.video_path)
        fps = recorded_fps or fallback_video_fps
        if fps is None or fps <= 0:
            raise ValueError(
                f"Could not determine video FPS for {dlc_file.folder_name}. "
                "Set the Behavior tab fallback video FPS."
            )
        merge_interval = merge_by_folder.get(dlc_file.folder_name)
        if video_time:
            frames = table.frame_index
            if (
                not np.isfinite(fps) or not np.all(np.isfinite(frames))
                or np.any(frames < 0) or np.any(frames != np.floor(frames))
                or np.any(np.diff(frames) <= 0)
            ):
                raise ValueError(
                    "Video time requires finite FPS and increasing nonnegative frame indices: "
                    f"{dlc_file.path}"
                )
            matched_t = frames / fps + video_offset
            matched_x, matched_y = table.x, table.y
            audit = dict(frameIndex=frames, nativeTime=frames / fps, timestamps=matched_t,
                         recording=dlc_file.folder_name, input="video", timeMapped=np.zeros(frames.size, bool),
                         video=str(dlc_file.video_path), tracking=str(dlc_file.path))
            note = f"video time, {fps:g} Hz, offset={video_offset:g} s"
            warn = []
            video_timing.append({
                "folder": dlc_file.folder_name,
                "video": str(dlc_file.video_path),
                "tracking": str(dlc_file.path),
                "fps": float(fps),
                "fps_source": "video_metadata" if recorded_fps else "fallback_video_fps",
                "offset_sec": video_offset,
                "frame_indices": frames.reshape(1, -1),
            })
            if matched_t.size:
                video_offset = float(matched_t[-1] + 1.0 / fps)
        else:
            audit, warn = _match_recording(basepath, basename, output_dir, dlc_file,
                                           merge_interval, table, fps, pulses_delta_range,
                                           camera_sync_selection, camera_adc_channel, gpio, terminal_extra,
                                           first_trigger_confirmed, camera_decisions[dlc_file.folder_name]
                                           if camera_decisions is not None else None)
            take = audit["timeMapped"]
            matched_t = audit["timestamps"][take]
            matched_x, matched_y = table.x[take], table.y[take]
            note = f"{audit['input']}, {len(matched_t)} of {len(take)} frames mapped"
        if rejected:
            ids = rejected.get(dlc_file.folder_name, np.empty(0, dtype=np.int64))
            drop = np.isin(audit["frameIndex"], ids)
            if np.count_nonzero(drop) != ids.size:
                raise ValueError(f"Excluded frames are outside the selected tracking data for {dlc_file.folder_name}")
            audit["excludedFrameIndex"] = ids
            source_masks.append(~drop)
        audits.append(audit)
        all_t.append(matched_t)
        all_x.append(matched_x)
        all_y.append(matched_y)
        all_ratio_rows.append(
            np.full(matched_t.shape, ratio_by_folder[dlc_file.folder_name], dtype=np.float64)
        )
        all_subsession_mask.append(np.full(matched_t.shape, len(all_subsession_mask) + 1, dtype=np.int32))
        notes.append(f"{dlc_file.folder_name}: {note}")
        warnings_out.extend(warn)
        if not x_field_names or len(table.x_field_names) > len(x_field_names):
            x_field_names = list(table.x_field_names)
            y_field_names = list(table.y_field_names)

    max_cols = max(arr.shape[1] for arr in all_x)
    total_rows = sum(arr.shape[0] for arr in all_x)
    timestamps = np.concatenate(all_t) if all_t else np.empty((0,), dtype=np.float64)
    pixel_to_cm_rows = np.concatenate(all_ratio_rows) if all_ratio_rows else np.empty((0,), dtype=np.float64)
    sub_session_mask = np.concatenate(all_subsession_mask) if all_subsession_mask else np.empty((0,), dtype=np.int32)
    x_pixels = np.full((total_rows, max_cols), np.nan, dtype=np.float64)
    y_pixels = np.full((total_rows, max_cols), np.nan, dtype=np.float64)
    row = 0
    for x_arr, y_arr in zip(all_x, all_y):
        n_rows, n_cols = x_arr.shape
        x_pixels[row : row + n_rows, :n_cols] = x_arr
        y_pixels[row : row + n_rows, :n_cols] = y_arr
        row += n_rows

    if not timestamps.size or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Tracking time must increase in the saved recording order")
    source_rows = np.concatenate([a["frameIndex"] for a in audits])
    mapped_rows = (np.arange(len(timestamps)) if video_time else
                   np.flatnonzero(np.concatenate([a["timeMapped"] for a in audits])))
    boundaries = np.r_[True, (np.diff(sub_session_mask) != 0) | (np.diff(source_rows[mapped_rows]) != 1)]
    runs = boundaries.cumsum()
    x_cm = x_pixels / pixel_to_cm_rows[:, None]
    y_cm = y_pixels / pixel_to_cm_rows[:, None]
    z_cm = np.empty((timestamps.size, 0), dtype=np.float64)

    # Long scorer prefixes can truncate the landmark and axis in MATLAB.
    fields = [_matlab_field_name(f"{name}_point") for name in x_field_names + y_field_names]
    if len(set(fields)) != len(fields):
        x_field_names = [f"{name}_x" for name in landmark_order]
        y_field_names = [f"{name}_y" for name in landmark_order]

    mask = np.ones(timestamps.size, dtype=bool)
    if rejected:
        # Match within each recording before discarding unmapped rows. Frame IDs can
        # repeat across recordings and can be sparse within a shared video range.
        mask = np.concatenate(source_masks)[mapped_rows]
    if clean_mask is not None:
        rows = np.asarray(clean_mask, dtype=bool).reshape(-1)
        if rows.size != timestamps.size:
            raise ValueError(f"clean_mask length {rows.size} does not match tracking length {timestamps.size}")
        mask &= rows
    if rejected or clean_mask is not None:
        x_cm[~mask, :] = np.nan
        y_cm[~mask, :] = np.nan
        notes.append(f"outlier_clean_mask: rejected_frames={int(np.sum(~mask))}")

    if interpolate_gap_sec > 0:
        before_nan = int(np.sum(~np.isfinite(x_cm)) + np.sum(~np.isfinite(y_cm)))
        x_cm = interpolate_short_gaps_by_epoch(x_cm, timestamps, interpolate_gap_sec, runs)
        y_cm = interpolate_short_gaps_by_epoch(y_cm, timestamps, interpolate_gap_sec, runs)
        after_nan = int(np.sum(~np.isfinite(x_cm)) + np.sum(~np.isfinite(y_cm)))
        notes.append(f"interpolated_short_gaps: filled_values={before_nan - after_nan}, threshold_sec={interpolate_gap_sec}")

    speed = _speed_from_xy(timestamps, x_cm[:, 0], y_cm[:, 0])
    speed[boundaries] = np.nan
    acceleration = np.r_[np.nan, np.diff(speed) / np.diff(timestamps)]
    trials = np.empty((0, 2), dtype=np.float64)  # Recording intervals are not task trials.
    epochs = np.empty((0,), dtype=object) if video_time else _session_epochs(basepath, basename, output_dir)
    settings = {
        "basepath": str(basepath),
        "output_dir": str(output_dir),
        "export_dir": str(export_dir),
        "primary_coords": int(primary_coords),
        "primary_point": "" if primary_point is None else str(primary_point),
        "likelihood": float(likelihood),
        "camera_adc_channel": 0 if camera_adc_channel is None else int(camera_adc_channel),
        "camera_sync_selection": camera_sync_selection or "legacy",
        "synchronized_to_ephys": not video_time,
        "pulses_delta_range": float(pulses_delta_range),
        "pixel_to_cm_ratio": summary_pixel_to_cm_ratio,
        "calibrationNames": np.asarray(list(ratio_by_folder), dtype=object),
        "calibrationRatios": np.asarray(list(ratio_by_folder.values()), dtype=float),
        "interpolate_gap_sec": float(interpolate_gap_sec),
        "fallback_video_fps": np.nan if fallback_video_fps is None else float(fallback_video_fps),
        "subSessionMask": sub_session_mask.reshape(1, -1),
        "subSessionNames": np.asarray([item.folder_name for item in dlc_files], dtype=object),
    }
    if all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", k) for k in ratio_by_folder):
        settings["pixel_to_cm_ratios_by_folder"] = ratio_by_folder
    if video_time:
        settings["timebase"] = "concatenated_video"
        settings["video_timing"] = np.asarray(video_timing, dtype=object)
    behavior = _build_behavior_struct(
        basename=basename,
        timestamps=timestamps,
        x_cm=x_cm,
        y_cm=y_cm,
        z_cm=z_cm,
        speed=speed,
        acceleration=acceleration,
        trials=trials,
        epochs=epochs,
        notes=notes,
        source=",".join(sorted({
            "keypoints_csv" if item.path.name.lower() == "keypoints.csv" else "deeplabcut"
            for item in dlc_files
        })),
        settings=settings,
        x_field_names=x_field_names,
        y_field_names=y_field_names,
        pixel_to_cm_ratio=summary_pixel_to_cm_ratio,
    )
    behavior["processinginfo"]["synchronization"] = dict(
        schema=1, clock="video" if video_time else "neural_session_seconds",
        recordings=np.asarray(audits, dtype=object), standardRowToSourceRow=mapped_rows,
        inputFingerprint=receipt, optionsFingerprint=options, indexBase=0, cleanMask=mask,
        accelerationUnits="cm/s^2", terminalExtra=any(r.get("terminalExtra", False) for r in audits),
        gpioFingerprint=gpio["processinginfo"]["inputFingerprint"] if gpio is not None else "",
    )
    if save_mat:
        if receipt != _tracking_receipt(basepath, output_dir, basename, dlc_files, video_time, gpio):
            raise ValueError("Tracking inputs changed while exporting")
        if gpio is not None:
            prepare_gpio(basepath, output_dir, basename, save=True, overwrite=overwrite,
                         expected=gpio["processinginfo"]["inputFingerprint"])
        publish(out_path, "behavior", behavior, version)
    return BehaviorProcessingResult(
        behavior=behavior,
        output_path=out_path,
        warnings=warnings_out,
        dlc_files=dlc_files,
        pixel_to_cm_ratio=summary_pixel_to_cm_ratio,
        clean_mask=mask,
        sub_session_mask=sub_session_mask,
    )


def calibration_ratio_from_line(pixel_distance: float, physical_distance_cm: float) -> float:
    if not math.isfinite(pixel_distance) or pixel_distance <= 0:
        raise ValueError("pixel_distance must be positive.")
    if not math.isfinite(physical_distance_cm) or physical_distance_cm <= 0:
        raise ValueError("physical_distance_cm must be positive.")
    return float(pixel_distance) / float(physical_distance_cm)
