from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import accumulate, pairwise
from pathlib import Path, PurePosixPath
import os
import struct
from tempfile import NamedTemporaryFile
from typing import Any
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from scipy.io import loadmat, savemat
from scipy.io.matlab import MatReadError, varmats_from_mat

from src.preprocess.wildx_np import independent_lf_clock
from src.preprocess.channel_layout import channel_map_geometry_sha256
from src.preprocess.intan_rhd import read_intan_rhd_header
from src.preprocess.io import (
    _find_local_intan_rhd, _group_channel_nodes, _parse_xml_channel_groups, _resolve_wild_merged_info,
    _validate_intan_recording, _xml_channel_count, build_acquisition_catalog, chanmap_exclusions, discover_subsessions,
    get_sampling_rate, load_xml_metadata,
)
from src.preprocess.state_scoring import _load_binary_lfp
from src.preprocess.session_lineage import matching_session_sources, read_aster_continuity, source_stamp
from src.preprocess.wildx_np import channel_map_data, session_recordings

from .anatomical_map import (
    anatomical_csv_layout, anatomical_source, channel_groups_from_chanmap_data, load_anatomical_map_csv,
)


ROLES = ("Ripple", "RippleNoise", "Theta", "SharpWave", "SlowWave", "DentateSpike", "DentateMolecular", "Bad")
EVENT_COLORS = ("#57d8b1", "#ffb75d", "#ff8290", "#88acf5", "#c7a4ec", "#88d0ed")


@dataclass(frozen=True)
class Contact:
    channel: int
    probe: int
    shank: int
    x: float
    y: float
    z: float
    name: str


@dataclass(frozen=True)
class SignalChunk:
    path: Path
    width: int
    columns: tuple[int, ...]
    samples: int


class _NoDatRecording(FileNotFoundError):
    pass


class DisplayFilterBoundaryError(ValueError):
    """Saved epoch boundaries cannot be used for filtered display."""


@dataclass(frozen=True)
class EventLane:
    name: str
    color: str
    timestamps: np.ndarray
    peaks: np.ndarray
    artifact: bool = False
    paired_peaks: np.ndarray | None = None
    unpaired_peaks: np.ndarray | None = None
    source_path: Path | None = None
    artifact_channels: frozenset[int] | None = None

    def in_window(self, first: float, last: float) -> tuple[np.ndarray, np.ndarray]:
        side = "left" if self.artifact else "right"
        stop = np.searchsorted(self.timestamps[:, 0], last, side=side)
        intervals = self.timestamps[:stop]
        peaks = self.peaks[
            np.searchsorted(self.peaks, first):np.searchsorted(self.peaks, last, side=side)
        ]
        overlaps = intervals[:, 1] > first if self.artifact else intervals[:, 1] >= first
        return intervals[overlaps], peaks

    def anchors(self) -> tuple[np.ndarray, np.ndarray]:
        """Use an in-interval peak, otherwise the midpoint, and retain point-only events."""
        anchors = self.timestamps.mean(axis=1)
        if self.paired_peaks is not None:
            anchors = np.where(np.isfinite(self.paired_peaks), self.paired_peaks, anchors)
        points = self.peaks if self.unpaired_peaks is None else self.unpaired_peaks
        return np.r_[anchors, points], np.vstack((self.timestamps, np.column_stack((points, points))))


def _channels(values: Any, count: int) -> list[int]:
    numbers = np.asarray(values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(numbers) & (numbers >= 1) & (numbers <= count)
                  & (numbers == np.floor(numbers))):
        raise ValueError(f"Session channel IDs must be integers in 1..{count}.")
    return list(dict.fromkeys(int(number) - 1 for number in numbers))


def _regions(session: dict, count: int) -> dict[int, str]:
    regions = {}
    for name, fields in session.get("brainRegions", {}).items():
        for channel in _channels(fields.get("channels", []), count):
            regions[channel] = f"{regions[channel]} / {name}" if channel in regions else name
    return regions


def _intervals(values: Any) -> np.ndarray:
    rows = _interval_rows(values)
    rows = rows[_valid_intervals(rows)]
    return rows[np.argsort(rows[:, 0], kind="stable")]


def _interval_rows(values: Any) -> np.ndarray:
    rows = np.asarray(values, dtype=float)
    if not rows.size:
        return rows.reshape(0, 2)
    rows = np.atleast_2d(rows)
    if rows.ndim != 2 or rows.shape[1] != 2:
        raise ValueError("Expected N × 2 timestamp intervals in seconds.")
    return rows


def _valid_intervals(rows: np.ndarray) -> np.ndarray:
    return np.isfinite(rows).all(axis=1) & (rows[:, 1] >= rows[:, 0])


def _session_struct(path: Path) -> dict:
    session = loadmat(path, simplify_cells=True, variable_names=["session"]).get("session")
    if not isinstance(session, dict):
        raise ValueError(f"{path.name} needs a scalar session structure.")
    return session


def _tag_fields(session: dict) -> dict:
    tags = session.get("channelTags", {})
    if isinstance(tags, np.ndarray) and not tags.size:
        return {}
    if not isinstance(tags, dict):
        raise ValueError("session.channelTags must be a scalar structure.")
    return tags


def _same_metadata(a: Any, b: Any) -> bool:
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
                and all(_same_metadata(a[key], b[key]) for key in a))
    left, right = np.asarray(a), np.asarray(b)
    if left.shape != right.shape:
        return False
    if left.dtype.kind == "O" or right.dtype.kind == "O":
        return all(_same_metadata(x, y) for x, y in zip(left.flat, right.flat)) if left.ndim else a == b
    return np.array_equal(left, right, equal_nan=left.dtype.kind in "fc" and right.dtype.kind in "fc")


def _check_lfp_precision(extra: dict) -> None:
    # Older CellExplorer sessions omit precision. The canonical .lfp format is int16.
    precision = extra.get("precision")
    if precision is None or (isinstance(precision, np.ndarray) and not precision.size):
        return
    try:
        valid = isinstance(precision, str) and np.dtype(precision.strip()) == np.dtype(np.int16)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("This viewer requires an int16 LFP.")


def _file_stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _event_payload(path: Path, field: str) -> dict:
    data = loadmat(path, simplify_cells=True)
    payload = data.get(field)
    if isinstance(payload, dict):
        return payload
    return next(
        (val for val in data.values() if isinstance(val, dict) and ("timestamps" in val or "peaks" in val)),
        {},
    )


class LfpRecording:
    np2_ports: tuple[int, ...] = ()
    np2_unconfirmed = False
    np2_metadata_stamps: tuple = ()

    def __init__(
        self, path: Path, chanmap: Path | None = None, *, xml_path: Path | None = None, load_events: bool = True,
        defer_events: bool = False,
    ) -> None:
        self.path = path.resolve()
        self.session_path = self.path.with_suffix(".session.mat")
        self.basename = self.path.stem
        session = _session_struct(self.session_path)
        extra = session["extracellular"]
        _check_lfp_precision(extra)
        if independent_lf_clock(self.path):
            load_events = False
        count = float(extra["nChannels"])
        self.rate = float(extra["srLfp"])
        if not np.isfinite(count) or count < 1 or not count.is_integer():
            raise ValueError("session.extracellular.nChannels must be a positive integer.")
        if not np.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("session.extracellular.srLfp must be positive and finite.")
        self.count = int(count)
        signal = _load_binary_lfp(self.path, self.count)
        self.chunks = [SignalChunk(self.path, self.count, tuple(range(self.count)), len(signal))]
        del signal
        self.basepath = self.path.parent
        self.source_kind = "LFP"
        self._configure_recording(session, xml_path, chanmap, load_events=load_events, use_saved_epochs=True,
                                  defer_events=defer_events)

    def _configure_recording(
        self, session: dict, xml_path: Path | None, chanmap: Path | None, *,
        hardware_map: dict | None = None, load_events: bool = True, use_saved_epochs: bool = False,
        defer_events: bool = False,
    ) -> None:
        self.sample_count = sum(chunk.samples for chunk in self.chunks)
        self.duration = self.sample_count / self.rate
        self.source_paths = tuple(dict.fromkeys(chunk.path for chunk in self.chunks))
        self.session_source_stamp = source_stamp(self.session_path) if self.session_path is not None else None
        self.general = session.get("general", {})
        if not isinstance(self.general, dict):
            raise ValueError("session.general must be a scalar structure.")
        self.extra = session.get("extracellular", {})
        self.source_tags = self.read_tags(session)
        self.source_role_fields = set(_tag_fields(session)) & set(ROLES)
        self.source_bad = set(self.source_tags["Bad"])
        self.xml_skipped: set[int] = set()
        self.xml_omitted: set[int] = set()
        self.map_bad: set[int] = set()
        self.map_layout: str | None = None
        self.normalized_chanmap: dict | None = None
        self.map_stamp: tuple[int, int] | None = None
        self.map_invalid = False
        identity = tuple(range(self.count))
        selections = {chunk.columns for chunk in self.chunks}
        self.nonidentity_channels = selections != {identity}
        self.pipeline_channel_ids: tuple[int, ...] | None = identity if not self.nonidentity_channels else None
        self.channel_mapping_issue = (
            "Load a complete chanMap to verify the Open Ephys channel numbering."
            if self.nonidentity_channels else None
        )
        self.xml_path = xml_path or self.basepath / f"{self.basename}.xml"
        if xml_path is not None and not self.xml_path.is_file():
            raise ValueError(f"Selected XML does not exist: {self.xml_path}")
        self.xml_stamp = _file_stamp(self.xml_path)
        self.notes: list[str] = []
        self.filter_edges: tuple[int, ...] | None = None
        self.epoch_names = getattr(self, "epoch_names", ())
        self.mergepoints_path = self.basepath / f"{self.basename}.MergePoints.events.mat" if use_saved_epochs else None
        self.mergepoints_stamp: tuple[int, int] | None = None
        self.filter_boundary_error: str | None = None
        if self.mergepoints_path is not None:
            try:
                self.mergepoints_stamp = _file_stamp(self.mergepoints_path)
                if self.mergepoints_stamp is not None:
                    self.filter_edges = self._load_file_filter_edges(self.mergepoints_path)
            except (OSError, KeyError, TypeError, ValueError, NotImplementedError, MatReadError) as exc:
                self.filter_boundary_error = f"Cannot verify MergePoints: {exc}"
                self.notes.append(self.filter_boundary_error)
        self.xml_groups = None
        self.xml_mapping_error: str | None = None
        if self.xml_stamp is not None:
            try:
                self.xml_groups = self.load_xml_exclusions()
            except ValueError as exc:
                if not self.nonidentity_channels:
                    raise
                self.xml_mapping_error = f"{exc} Use XML in final ephys coordinates."
                self.notes.append(self.xml_mapping_error)
        self.contacts: list[Contact] = []
        self.regions: dict[int, str] = {}
        try:
            self.regions = _regions(session, self.count)
        except (AttributeError, TypeError, ValueError) as exc:
            self.notes.append(f"Brain regions: {exc}")
        self.session_regions = self.regions.copy()
        self.csv_regions: dict[int, str] = {}
        self.anatomical_csv_complete = False
        self.anatomical_overrides: dict[int, str] | None = None
        self.anatomical_map_path: Path | None = None
        self.anatomical_map_issue = ""
        self.anatomical_csv_issue = ""
        self.anatomical_origin = self.basepath
        self.map_path: Path | None = None
        try:
            self.load_contacts(chanmap, hardware_map=hardware_map)
        except (OSError, KeyError, TypeError, ValueError, NotImplementedError, MatReadError) as exc:
            self.map_invalid = True
            self.pipeline_channel_ids = None
            self.channel_mapping_issue = f"Cannot verify chanMap channel numbering: {exc}"
            self.notes.append(f"Cannot load chanMap: {exc}")
        if self.xml_mapping_error is not None:
            self.pipeline_channel_ids = None
            self.channel_mapping_issue = self.xml_mapping_error
        epochs = session.get("epochs", [])
        self.session_epochs = [epoch for epoch in np.asarray(epochs, dtype=object).reshape(-1)
                               if isinstance(epoch, dict)]
        self.event_timeline_verified = load_events
        self.lanes: list[EventLane] = []
        self.artifact_stamps: dict[Path, list[int] | None] = {}
        self.deferred_event_session = {"epochs": session.get("epochs", [])} if load_events and defer_events else None
        if load_events and not defer_events:
            self.load_events(session)

    def _check_saved_event_timeline(self) -> None:
        if (not self.metadata_current() or
                (self.source_kind == "DAT" and not self.event_mergepoints_current())):
            raise ValueError("Recording metadata changed before the saved events could be linked.")

    def read_deferred_events(self, session: dict) -> tuple[list[EventLane], list[str], dict]:
        self._check_saved_event_timeline()
        snapshot = copy(self)
        snapshot.lanes, snapshot.notes, snapshot.artifact_stamps = [], [], {}
        snapshot.load_events(session)
        self._check_saved_event_timeline()
        return snapshot.lanes, snapshot.notes, snapshot.artifact_stamps

    def event_directory(self) -> Path:
        return self.session_path.parent if self.session_path is not None else self.basepath

    def read_artifact_updates(self, previous: dict) -> tuple[dict, dict, list[str]]:
        folder = self.event_directory()
        stamps, updates, notes = {}, {}, []
        for field, name, color in (
            ("artifactTTL", "Artifact TTL", 1), ("artifactHigh", "Artifact high", 2),
        ):
            path = folder / f"{self.basename}.{field}.events.mat"
            stamp = source_stamp(path)
            stamps[path] = stamp
            if stamp == previous.get(path):
                continue
            updates[path] = []
            if stamp is not None:
                try:
                    updates[path] = self._read_artifact_file(path, field, name, EVENT_COLORS[color])
                    if source_stamp(path) != stamp:
                        raise ValueError("Artifact file changed while it was being read.")
                except (OSError, TypeError, ValueError, NotImplementedError, OverflowError, MatReadError) as exc:
                    updates[path] = []
                    notes.append(f"{path.name}: {exc}")
        if updates:
            self._check_saved_event_timeline()
        return stamps, updates, notes

    def _read_artifact_file(self, path: Path, field: str, name: str, color) -> list[EventLane]:
        payload = _event_payload(path, field)
        return self._artifact_lanes(
            name, color, path, payload, _interval_rows(payload.get("timestamps", [])),
            np.asarray(payload.get("peaks", []), dtype=float).reshape(-1),
        )

    def _load_file_filter_edges(self, path: Path) -> tuple[int, ...]:
        data = loadmat(path, simplify_cells=True, variable_names=["MergePoints"])["MergePoints"]
        seconds = _interval_rows(data["timestamps"])
        if not seconds.size or not np.isfinite(seconds).all() or np.any(seconds[:, 1] <= seconds[:, 0]):
            raise ValueError("Expected positive, finite half-open epochs.")
        tolerance = 16 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(seconds))))
        if abs(seconds[0, 0]) > tolerance or not np.allclose(
            seconds[:-1, 1], seconds[1:, 0], rtol=0, atol=tolerance,
        ):
            raise ValueError("Epochs must start at zero and be consecutive.")
        if self.source_kind == "LFP" and len(seconds) > 1 and independent_lf_clock(self.path):
            raise ValueError("AP MergePoints do not verify the epoch boundaries of independently recorded LF.")
        if "timestamps_samples" in data:
            raw_rate = self.rate
            if self.source_kind == "LFP":
                raw_rate = float(self.extra.get("sr") or (
                    get_sampling_rate(self.xml_path) if self.xml_stamp is not None else 0
                ) or 0)
                if not np.isfinite(raw_rate) or raw_rate <= 0:
                    raise ValueError("The original acquisition rate is needed to verify the MergePoints samples.")
            samples = _interval_rows(data["timestamps_samples"])
            if (samples.shape != seconds.shape or not np.isfinite(samples).all()
                    or np.any(samples != np.rint(samples))
                    or not np.allclose(samples, seconds * raw_rate, rtol=0, atol=tolerance * raw_rate)):
                raise ValueError("The MergePoints seconds and acquisition sample indices disagree.")
        positions = seconds * self.rate
        sample_tolerance = tolerance * self.rate
        if self.source_kind == "DAT":
            if not np.allclose(positions, np.rint(positions), rtol=0, atol=sample_tolerance):
                raise ValueError("The MergePoints do not align to the DAT sample grid.")
            if abs(positions[-1, 1] - self.sample_count) > sample_tolerance:
                raise ValueError("The MergePoints duration differs from the DAT length.")
            internal = np.rint(positions[1:, 0])
        else:
            if abs(positions[-1, 1] - self.sample_count) > 1 + sample_tolerance:
                raise ValueError("The MergePoints duration differs from the LFP length by more than a sample.")
            # A half-open epoch starts at the first output sample at or after its start time.
            internal = np.ceil(positions[1:, 0] - sample_tolerance).clip(0, self.sample_count)
        labels = tuple(_epoch_basename(label) for label in np.asarray(data.get("foldernames", []), dtype=str).reshape(-1))
        if len(labels) == len(seconds):
            self.epoch_names = labels
        return tuple(dict.fromkeys((0, *(int(position) for position in internal), self.sample_count)))

    def display_filter_boundary_error(self) -> str | None:
        if self.filter_boundary_error is not None:
            return self.filter_boundary_error
        if self.mergepoints_path is not None:
            try:
                current = _file_stamp(self.mergepoints_path)
            except OSError:
                return "MergePoints cannot be read. Reload the Basepath preview."
            if current != self.mergepoints_stamp:
                return "MergePoints changed. Reload the Basepath preview."
        return None

    @staticmethod
    def _read_chunk_slice(chunk: SignalChunk, first: int, stop: int, columns: list[int]) -> np.ndarray:
        frame_bytes = 2 * chunk.width
        with chunk.path.open("rb") as handle:
            if os.fstat(handle.fileno()).st_size != chunk.samples * frame_bytes:
                raise ValueError(f"Recording length changed: {chunk.path.name}")
            handle.seek(first * frame_bytes)
            result = np.empty((stop - first, len(columns)), dtype=np.int16)
            block_frames = max(1, (8 * 1024 * 1024) // frame_bytes)
            for offset in range(0, stop - first, block_frames):
                frames = min(block_frames, stop - first - offset)
                data = np.fromfile(handle, dtype=np.int16, count=frames * chunk.width)
                if data.size != frames * chunk.width:
                    raise ValueError(f"Recording length changed while reading: {chunk.path.name}")
                result[offset:offset + frames] = data.reshape(-1, chunk.width)[:, columns]
        return result

    def read_samples(
        self, first: int, stop: int, channels: list[int], *,
        transform: Callable[[np.ndarray], np.ndarray] | None = None, padding: int = 0,
    ) -> np.ndarray:
        if transform is not None and (issue := self.display_filter_boundary_error()) is not None:
            raise DisplayFilterBoundaryError(issue)
        result = np.empty((stop - first, len(channels)), dtype=np.float32 if transform is not None else np.int16)
        offset = 0
        for chunk in self.chunks:
            end = offset + chunk.samples
            lo, hi = max(first, offset), min(stop, end)
            if lo < hi:
                columns = [chunk.columns[channel] for channel in channels]
                local_lo, local_hi = lo - offset, hi - offset
                if transform is None:
                    result[lo - first:hi - first] = self._read_chunk_slice(chunk, local_lo, local_hi, columns)
                else:
                    edges = self.filter_edges or (0, chunk.samples)
                    for start, stop_epoch in pairwise(edges):
                        if start >= local_hi:
                            break
                        epoch_lo, epoch_hi = max(local_lo, start), min(local_hi, stop_epoch)
                        if epoch_lo >= epoch_hi:
                            continue
                        padded_lo = max(start, epoch_lo - padding)
                        padded_hi = min(stop_epoch, epoch_hi + padding)
                        window = self._read_chunk_slice(chunk, padded_lo, padded_hi, columns)
                        result[epoch_lo + offset - first:epoch_hi + offset - first] = transform(window)[
                            epoch_lo - padded_lo:epoch_hi - padded_lo
                        ]
            if end >= stop:
                break
            offset = end
        return result

    def read_tags(self, session: dict) -> dict[str, list[int]]:
        fields = _tag_fields(session)
        tags = {}
        for role in ROLES:
            item = fields.get(role, {})
            if not isinstance(item, dict):
                raise ValueError(f"session.channelTags.{role} must be a scalar structure.")
            tags[role] = _channels(item.get("channels", []), self.count)
        return tags

    def signal_boundaries(self) -> tuple[int, ...]:
        if len(self.chunks) == 1:
            return self.filter_edges[1:-1] if self.filter_edges is not None and not self.filter_boundary_error else ()
        return tuple(accumulate(chunk.samples for chunk in self.chunks[:-1]))

    @property
    def protected(self) -> set[int]:
        return self.source_bad | self.xml_skipped | self.xml_omitted | self.map_bad

    def adopt_aster_session(self) -> bool:
        if self.session_path is None:
            return False
        continuation = read_aster_continuity(self.session_path)
        if continuation is None or continuation[0]["beforeStamp"] != self.session_source_stamp:
            return False
        _, session, current_stamp = continuation
        self.general = session["general"]
        self.extra = session["extracellular"]
        if not self.anatomical_map_issue:
            self.session_regions = _regions(session, self.count)
        self.set_anatomical_overrides(self.anatomical_overrides)
        self.session_source_stamp = current_stamp
        return True

    def metadata_current(self) -> bool:
        return (_file_stamp(self.xml_path) == self.xml_stamp
                and (self.map_path is None or _file_stamp(self.map_path) == self.map_stamp))

    def viewer_bad_from_pipeline(self, channels: list[int]) -> list[int]:
        selected = set(channels)
        return [ch for ch, pipeline_id in enumerate(self.pipeline_channel_ids or ()) if pipeline_id in selected]

    def pipeline_bad_from_viewer(self, channels: list[int] | set[int]) -> set[int]:
        if self.pipeline_channel_ids is None:
            raise ValueError(self.channel_mapping_issue or "The pipeline channel numbering is unavailable.")
        return {self.pipeline_channel_ids[ch] for ch in channels}

    def load_xml_exclusions(self) -> list[list[int]] | None:
        try:
            root = ET.parse(self.xml_path).getroot()
            width = _xml_channel_count(root)
            for description in ("anatomicalDescription", "spikeDetection"):
                for group in root.findall(f"{description}/channelGroups/group"):
                    for node in _group_channel_nodes(group):
                        int(node.text or "")
            anatomy, spikes, skipped = _parse_xml_channel_groups(root)
        except (ET.ParseError, ValueError) as exc:
            raise ValueError(f"Invalid {self.xml_path.name}: {exc}") from exc
        recorded = set(range(self.count))
        anatomy_ids = [ch for group in anatomy for ch in group]
        spike_ids = {ch for group in spikes for ch in group}
        if width is not None and width != self.count:
            raise ValueError(f"{self.xml_path.name} declares {width} channels; the LFP session declares {self.count}.")
        if not (set(anatomy_ids) | spike_ids | set(skipped)) <= recorded:
            raise ValueError(f"{self.xml_path.name} contains IDs outside the LFP channel range.")
        if anatomy_ids and (set(anatomy_ids) != recorded or len(anatomy_ids) != len(recorded)):
            raise ValueError(f"{self.xml_path.name} anatomical IDs do not match the LFP columns.")
        if width is None and not anatomy_ids:
            raise ValueError(f"{self.xml_path.name} does not identify the LFP channel layout.")
        self.xml_skipped = set(skipped)
        self.xml_omitted = recorded - spike_ids if spike_ids else set()
        return anatomy or None

    def assignment_conflicts(self, tags: dict[str, list[int]]) -> list[str]:
        bad = self.protected | set(tags["Bad"])
        conflicts = [f"{role} / Bad: {', '.join(map(str, sorted(overlap)))}"
                     for role in ROLES[:-1] if (overlap := bad.intersection(tags[role]))]
        overlap = set(tags["Ripple"]).intersection(tags["RippleNoise"])
        if overlap:
            conflicts.append(f"Ripple / Ripple noise: {', '.join(map(str, sorted(overlap)))}")
        return conflicts

    def validate_assignment_save(self, tags: dict[str, list[int]]) -> None:
        if self.session_path is None:
            raise ValueError("A matching session.mat is required to save a CellExplorer copy.")
        if self.channel_mapping_issue is not None:
            raise ValueError(self.channel_mapping_issue)
        if self.map_invalid:
            raise ValueError("Open a valid chanMap before saving assignments.")
        if _file_stamp(self.xml_path) != self.xml_stamp:
            raise ValueError("The session XML changed. Reopen the LFP before saving.")
        if self.map_path is not None and _file_stamp(self.map_path) != self.map_stamp:
            raise ValueError("The chanMap changed. Reopen the chanMap before saving.")
        name = self.general.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("The source session needs a nonempty general.name to save reopenable assignments.")
        conflicts = self.assignment_conflicts(tags)
        if conflicts:
            raise ValueError("Remove incompatible roles before saving (0-based channels):\n"
                             + "\n".join(conflicts))

    def cleared_roles(self, tags: dict[str, list[int]]) -> list[str]:
        return [role for role in ROLES[:-1] if role in self.source_role_fields and not tags[role]]

    def read_copy(self, path: Path, *, auto_source: str | None = None) -> dict[str, list[int]]:
        if self.channel_mapping_issue is not None:
            raise ValueError(self.channel_mapping_issue)
        if not self.metadata_current():
            raise ValueError("The recording metadata changed. Reload the Basepath preview first.")
        session = _session_struct(path)
        extra = session.get("extracellular", {})
        general = session.get("general", {})
        source_name = self.general.get("name")
        if (not isinstance(general, dict) or not isinstance(source_name, str) or not source_name.strip()
                or general.get("name") != source_name or not _same_metadata(extra, self.extra)):
            raise ValueError("The selected copy does not match this LFP session name and channel metadata.")
        tags = self.read_tags(session)
        info = loadmat(path, simplify_cells=True, variable_names=["preprocessLfpViewer"]).get("preprocessLfpViewer")
        original_auto_source = info.get("autoSource") if isinstance(info, dict) else None
        continued = None
        if auto_source is not None and original_auto_source != auto_source:
            continued = read_aster_continuity(self.session_path) if self.session_path is not None else None
            if not isinstance(original_auto_source, str) or not matching_session_sources(
                json.loads(original_auto_source), json.loads(auto_source), self.session_path, continued
            ):
                raise ValueError("This tag copy is not an automatic save for the current recording.")
        if ("basePath" in self.general
                and not _same_metadata(general.get("basePath"), self.general["basePath"])
                and (continued is None or not _same_metadata(general.get("basePath"), continued[0]["beforeBasePath"]))):
            raise ValueError("The selected copy points to a different source session folder.")
        if info is None:
            if set(tags["Bad"]) - self.protected:
                raise ValueError("The selected copy does not identify which extra Bad channels were assigned manually.")
            tags["Bad"] = []
        else:
            if not isinstance(info, dict) or info.get("version") != 1 or "manualBad" not in info:
                raise ValueError("The selected copy has invalid LFP Viewer assignment metadata.")
            layout = info.get("mapLayout")
            if isinstance(layout, np.ndarray) and not layout.size and layout.dtype.kind in "SU":
                layout = ""
            if not isinstance(layout, str) or (
                layout and (len(layout) != 64 or any(c not in "0123456789abcdef" for c in layout))
            ):
                raise ValueError("The selected copy has invalid chanMap layout metadata.")
            if layout and self.map_layout is None:
                raise ValueError("Open the chanMap used to save this copy before loading its assignments.")
            if not layout and self.map_layout is not None:
                raise ValueError("This copy was saved without a chanMap and cannot be applied with one loaded.")
            if layout != (self.map_layout or ""):
                raise ValueError("The selected copy was saved with a different chanMap layout.")
            manual = _channels(info["manualBad"], self.count)
            if set(tags["Bad"]) != set(manual) | self.protected:
                raise ValueError("The copy's Bad channels do not match the current exclusions and its manual Bad list.")
            tags["Bad"] = manual
        if auto_source is not None:
            original_length = info.get("contentLength")
            checksum = info.get("contentSHA256")
            if not isinstance(original_length, (int, np.integer)) or not isinstance(checksum, str):
                raise ValueError("The automatic tag copy has no valid integrity marker.")
            expected_marker = _copy_marker(_viewer_copy_info(self, tags, original_auto_source, original_length, checksum))
            with path.open("rb") as handle:
                if (original_length < 128 or original_length + len(expected_marker) != os.fstat(handle.fileno()).st_size
                        or _hash_prefix(handle, original_length) != checksum or handle.read() != expected_marker):
                    raise ValueError("The automatic tag copy was modified. Move it aside before saving new tags.")
        return tags

    def load_contacts(self, chosen: Path | None, *, hardware_map: dict | None = None) -> None:
        local = self.basepath
        candidates = (local / "chanMap.mat", local / f"{self.basename}.chanMap.mat")
        adjacent = next((p for p in candidates if p.is_file()), None)
        path = (chosen or adjacent) if hardware_map is None else None
        if path is None and hardware_map is None:
            self.notes.append("No adjacent chanMap. Use Load chanMap in Settings to link probe contacts.")
            return
        if _file_stamp(self.xml_path) != self.xml_stamp:
            raise ValueError("The session XML changed. Reopen the LFP before loading the chanMap.")
        path = path.resolve() if path is not None else None
        stamp = _file_stamp(path) if path is not None else None
        data = hardware_map if hardware_map is not None else loadmat(path)
        ids, _, _ = chanmap_exclusions(data, None)
        identity = tuple(range(self.count))
        selections = {chunk.columns for chunk in self.chunks}
        pipeline_ids = identity
        mapping_issue = None
        if self.nonidentity_channels and len(selections) != 1:
            raise ValueError("Open Ephys ephys columns differ across epochs. A shared channel map cannot be verified.")
        if set(ids) != set(identity):
            if not self.nonidentity_channels or set(ids) != set(self.chunks[0].columns):
                raise ValueError(f"chanMap must cover all {self.count} final or verified source ephys channels.")
            pipeline_ids = self.chunks[0].columns
            final_by_source = {source: final for final, source in enumerate(pipeline_ids)}
            ids = np.asarray([final_by_source[int(ch)] for ch in ids])
            data = {**data, "chanMap0ind": ids.reshape(-1, 1), "chanMap": (ids + 1).reshape(-1, 1)}
            if any(final_by_source.get(ch, ch) != ch for ch in self.xml_skipped | self.xml_omitted):
                mapping_issue = (
                    "This source-coordinate chanMap would remap XML exclusions to other channels. "
                    "Load a complete chanMap in final ephys coordinates."
                )
        xml = self.xml_path if self.xml_stamp is not None and self.xml_mapping_error is None else None
        try:
            ids, map_bad, _ = chanmap_exclusions(data, xml)
        except ET.ParseError as exc:
            raise ValueError(f"Invalid {self.xml_path.name}: {exc}") from exc
        self.pipeline_channel_ids = pipeline_ids if mapping_issue is None else None
        self.channel_mapping_issue = mapping_issue
        x, y = (np.asarray(data[key], dtype=float).reshape(-1) for key in ("xcoords", "ycoords"))
        z = np.asarray(data.get("zcoords", np.zeros(ids.size)), dtype=float).reshape(-1)
        probes = np.asarray(data.get("probe_ids", np.ones(ids.size)), dtype=float).reshape(-1)
        shanks = np.asarray(data.get("kcoords", np.ones(ids.size)), dtype=float).reshape(-1)
        names = np.asarray(data.get("contact_ids", np.full(ids.size, ""))).reshape(-1)
        if len(names) != ids.size:
            names = np.full(ids.size, "")
        if not all(len(col) == ids.size for col in (x, y, z, probes, shanks)):
            raise ValueError("chanMap geometry arrays must match the number of channel IDs.")
        if not np.all(np.isfinite(probes) & np.isfinite(shanks)
                      & (probes == np.floor(probes)) & (shanks == np.floor(shanks))):
            raise ValueError("chanMap probe and shank IDs must be finite integers.")
        if self.np2_ports and "probe_ids" in data:
            by_column = probes[np.argsort(ids)].reshape(len(self.np2_ports), -1)
            if (not np.all(by_column == by_column[:, :1])
                    or len(set(by_column[:, 0])) != len(self.np2_ports)):
                raise ValueError("chanMap probe groups disagree with the merged AP channel blocks.")
        contacts = [
            Contact(int(ch), int(probe), int(shank), float(px), float(py), float(pz), str(name).strip())
            for ch, probe, shank, px, py, pz, name in zip(ids, probes, shanks, x, y, z, names)
            if np.isfinite(px) and np.isfinite(py)
        ]
        layout = channel_map_geometry_sha256(data)
        attached = hardware_map is not None or (
            path is not None and adjacent is not None and path == adjacent.resolve()
        )
        if (path is not None and _file_stamp(path) != stamp) or _file_stamp(self.xml_path) != self.xml_stamp:
            raise ValueError("The XML or chanMap changed while loading the probe contacts.")
        self.contacts, self.map_path, self.map_layout, self.map_stamp = contacts, path, layout, stamp
        self.map_bad, self.map_invalid = map_bad, False
        self.normalized_chanmap = data
        coords = self.extra.get("chanCoords", {})
        if isinstance(coords, dict) and coords.get("source") == "PreprocessPipeline chanMap.mat":
            try:
                differs = np.zeros(ids.size, dtype=bool)
                for axis, values in (("x", x), ("y", y)):
                    saved = np.asarray(coords[axis], dtype=float).reshape(-1)
                    if len(saved) != self.count:
                        raise ValueError("session.mat coordinate count differs from chanMap.")
                    differs |= ~np.isclose(saved[ids], values, rtol=0, atol=1e-6, equal_nan=True)
                if differs.any():
                    raise ValueError(f"session.mat and chanMap coordinates differ for {int(differs.sum())} channels "
                                     f"(first 0-based IDs: {ids[differs][:6].tolist()}).")
            except (KeyError, TypeError, ValueError) as exc:
                self.anatomical_map_issue = str(exc)
                self.notes.append(self.anatomical_map_issue)
                self.session_regions = {}
                self.regions = {}
                return
        if attached:
            self.load_anatomical_map(local)

    def anatomical_groups(self):
        if self.normalized_chanmap is None or self.channel_mapping_issue:
            raise ValueError("A verified chanMap is required to identify anatomical channels.")
        data = self.normalized_chanmap
        wildx = str(np.asarray(data.get("recording_format", "")).reshape(-1)[0]) == "wildx_np"
        if not self.xml_groups and not wildx:
            raise ValueError("The matching session XML is required to align CSV rows to channel IDs.")
        return channel_groups_from_chanmap_data(data, anatomical_groups_0based=None if wildx else self.xml_groups)

    def bind_anatomical_origin(self, expected: Path | None) -> None:
        try:
            declared = anatomical_source(self.basepath)
            self.anatomical_origin = declared or self.basepath
            if declared is None or expected is None or declared == expected.resolve():
                return
            raise ValueError(f"{self.basepath} refers to {declared}, but the selected recording is {expected}.")
        except (OSError, ValueError, RuntimeError) as exc:
            self.anatomical_map_issue = str(exc)
            self.notes.append(self.anatomical_map_issue)
            self.session_regions = self.csv_regions = {}
            self.anatomical_map_path = None
            self.set_anatomical_overrides(None)

    def load_anatomical_map(self, folder: Path, *, separate: bool = False, source: Path | None = None) -> None:
        labels = folder / "anatomical_map.csv"
        if self.anatomical_map_issue:
            return
        try:
            label_stamp = _file_stamp(labels)
            if label_stamp is None:
                return
            groups = self.anatomical_groups()
            receipt = None
            if separate or labels.with_suffix(".layout.json").exists():
                origin = source or anatomical_source(self.basepath) or self.basepath
                groups, receipt = anatomical_csv_layout(labels, origin, self.map_layout, groups)
            elif self.xml_groups:
                fields = self.extra.get("electrodeGroups", {})
                channels = fields.get("channels") if isinstance(fields, dict) else None
                if channels is not None:
                    rows = (channels,) if len(groups) == 1 else channels
                    saved = [np.asarray(row).reshape(-1).tolist() for row in rows]
                    if saved != [[ch.channel for ch in group.channels] for group in groups]:
                        raise ValueError("XML and session.mat electrode group order differs. Cannot identify CSV rows.")
                if channels is None and self.xml_path.resolve().parent != folder.resolve():
                    sibling = folder / f"{folder.name}.xml"
                    if (not sibling.is_file()
                            or _parse_xml_channel_groups(ET.parse(sibling).getroot())[0] != self.xml_groups):
                        raise ValueError("The anatomical CSV requires matching XML channel group order.")
            loaded = load_anatomical_map_csv(labels, groups)
            if _file_stamp(labels) != label_stamp:
                raise ValueError("The anatomical CSV changed while loading its labels.")
            self.csv_regions = {ch - 1: region for ch, region in loaded.items()}
            self.anatomical_csv_complete = receipt is not None
            self.anatomical_map_path = labels
            self.anatomical_csv_issue = ""
            self.set_anatomical_overrides(self.anatomical_overrides)
        except (OSError, KeyError, UnicodeError, TypeError, ValueError, RuntimeError,
                ET.ParseError, NotImplementedError, MatReadError) as exc:
            self.anatomical_csv_issue = f"{labels}: {exc}"
            self.notes.append(self.anatomical_csv_issue)

    def set_anatomical_overrides(self, regions: dict[int, str] | None) -> None:
        self.anatomical_overrides = regions
        if regions is not None:
            self.regions = regions.copy()
        else:
            self.regions = self.csv_regions.copy() if self.anatomical_csv_complete else self.session_regions | self.csv_regions

    def _artifact_lanes(self, name, color, path, payload, rows, peaks):
        mode = payload.get("group_mode")
        coordinates = {value: index for index, value in enumerate(self.pipeline_channel_ids or ())}
        contacts = {contact.channel: (contact.probe, contact.shank) for contact in self.contacts}

        def integers(key, fields=payload):
            values = np.asarray(fields.get(key, []), dtype=float).reshape(-1)
            if not np.all(np.isfinite(values) & (values == np.floor(values)) & (np.abs(values) < 2**53)):
                raise ValueError(f"Invalid artifact {key}")
            return values.astype(int)

        def lane(scope, channels, selected):
            valid = selected & _valid_intervals(rows)
            stamps = rows[valid]
            order = np.argsort(stamps[:, 0], kind="stable")
            paired = len(peaks) == len(rows)
            marked = peaks[selected] if paired else peaks
            if stamps.size or np.isfinite(marked).any():
                return EventLane(
                    f"{name} · {scope}", color, stamps[order], np.sort(marked[np.isfinite(marked)]),
                    True, peaks[valid][order] if paired else None,
                    peaks[selected & ~valid & np.isfinite(peaks)] if paired else None,
                    path, channels,
                )
            return None

        all_rows = np.ones(len(rows), dtype=bool)
        selections = []
        try:
            explicit = "display_scope" in payload
            ids, groups = integers("channel_ids0"), integers("channel_group_ids")
            if (mode not in ("all", "probe", "shank") or not len(ids) or len(ids) != len(groups)
                    or len(set(ids)) != len(ids) or len(peaks) != len(rows)):
                raise ValueError("Missing or inconsistent artifact scope")
            if explicit:
                scope = payload["display_scope"]
                if (not isinstance(scope, dict) or integers("version", scope).tolist() != [1]
                        or scope.get("scope_type") != mode
                        or scope.get("interval_groups") != ("all_listed_groups" if name == "Artifact TTL" else "group_id")
                        or integers("recording_channel_id_base", scope).tolist() != [0]
                        or integers("dat_column_index_base", scope).tolist() != [0]
                        or not np.array_equal(ids, integers("recording_channel_ids", scope))
                        or not np.array_equal(groups, integers("group_ids", scope))):
                    raise ValueError("Unsupported or inconsistent saved artifact binding")
                columns = integers("dat_columns", scope)
                probes = integers("probe_ids", scope)
                shanks = integers("shank_ids", scope)
                full_order = integers("recording_channel_ids0")
                if (len(full_order) != self.count or len(set(full_order)) != self.count
                        or len(columns) != len(ids) or len(set(columns)) != len(ids)
                        or np.any(columns < 0) or np.any(columns >= self.count)
                        or not np.array_equal(full_order[columns], ids)
                        or np.any(ids < 0) or np.any(groups < 0)
                        or len(probes) != len(ids) or len(shanks) != len(ids)):
                    raise ValueError("Saved artifact binding does not match the recording columns")
                if self.nonidentity_channels or getattr(self, "raw_acquisition", False):
                    layouts = integers("raw_dat_columns_by_layout", scope).reshape(-1, self.count)
                    if not {chunk.columns for chunk in self.chunks}.issubset(map(tuple, layouts)):
                        raise ValueError("Saved artifact binding does not match the raw DAT layout")
                coordinates = dict(zip(ids, columns, strict=True))
                saved_contacts = dict(zip(columns, zip(probes, shanks, strict=True), strict=True))
            elif not set(ids).issubset(coordinates):
                raise ValueError("Missing recording channel coordinates")
            event_groups = integers("group_id")
            if not len(event_groups) and name == "Artifact TTL":
                # The saved TTL windows were applied to each listed group.
                event_groups = None
            elif len(event_groups) != len(rows):
                raise ValueError("Artifact group IDs do not match the intervals")
            shank_groups = {}
            if mode == "shank" and not explicit:
                full_order = integers("recording_channel_ids0")
                if not len(full_order) and len(ids) == len(coordinates):
                    full_order = ids  # No channels were excluded from the saved processing order.
                if (len(full_order) != len(coordinates) or set(full_order) != set(coordinates)
                        or any(coordinates[ch] not in contacts for ch in full_order)):
                    raise ValueError("Cannot verify the original shank numbering from the saved data")
                for ch in full_order:
                    pair = contacts[coordinates[ch]]
                    shank_groups.setdefault(pair, len(shank_groups))
            matched = np.zeros(len(rows), dtype=bool)
            for group in sorted(set(groups)):
                channels = frozenset(coordinates[ident] for ident in ids[groups == group])
                if mode == "all":
                    if group != 0:
                        continue
                    scope = "All groups"
                else:
                    if explicit:
                        pairs = {saved_contacts[channel] for channel in channels}
                        if any(
                            channel in contacts and (
                                contacts[channel][0] != saved_contacts[channel][0]
                                or (mode == "shank" and contacts[channel][1] != saved_contacts[channel][1])
                            )
                            for channel in channels
                        ):
                            continue
                        if any(probe < 0 or (mode == "shank" and shank < 0) for probe, shank in pairs):
                            continue
                    else:
                        pairs = {contacts.get(channel) for channel in channels}
                        if None in pairs:
                            continue
                    probes = {pair[0] for pair in pairs}
                    if len(probes) != 1 or (mode == "shank" and len(pairs) != 1):
                        continue
                    probe = next(iter(probes))
                    if not explicit:
                        expected_group = probe if mode == "probe" else shank_groups[next(iter(pairs))]
                        if group != expected_group:
                            continue
                    scope = f"P{probe}" if mode == "probe" else f"P{probe} S{next(iter(pairs))[1]}"
                selected = all_rows if event_groups is None else event_groups == group
                matched |= selected
                selections.append((scope, channels, selected))
            if not np.all(matched) or not selections:
                selections.append(("Scope unknown", None, ~matched))
        except (TypeError, ValueError, OverflowError):
            selections = [("Scope unknown", None, all_rows)]
        return [result for scope, channels, selected in selections if (result := lane(scope, channels, selected))]

    def load_events(self, session: dict) -> None:
        stem = f"{self.basename}."
        folder = self.event_directory()
        paths = sorted(folder.glob(f"{stem}*.events.mat"), key=lambda p: p.name.lower())
        primary = {"ripples": ("SWR", 0), "swr": ("SWR", 0), "artifactttl": ("Artifact TTL", 1),
                   "artifacthigh": ("Artifact high", 2)}
        for path in paths:
            field = path.name[len(stem):-len(".events.mat")]
            if field.lower() in {"mergepoints", "digitalin", "ripples", "swr", "deltawaves", "dentatespikes", "thetacycles"}:
                continue
            name, color = primary.get(field.lower(), (field, 3 + len(self.lanes) % 3))
            try:
                if field.lower() in {"artifactttl", "artifacthigh"}:
                    stamp = source_stamp(path)
                    lanes = self._read_artifact_file(path, field, name, EVENT_COLORS[color])
                    if source_stamp(path) != stamp:
                        raise ValueError("Artifact file changed while it was being read.")
                    self.artifact_stamps[path] = stamp
                    self.lanes.extend(lanes)
                    continue
                payload = _event_payload(path, field)
                rows = _interval_rows(payload.get("timestamps", []))
                peaks = np.asarray(payload.get("peaks", []), dtype=float).reshape(-1)
                valid = _valid_intervals(rows)
                stamps = rows[valid]
                order = np.argsort(stamps[:, 0], kind="stable")
                paired = peaks.size == len(rows)
                unpaired = peaks[~valid] if paired else peaks
                if peaks.size and rows.size and not paired:
                    self.notes.append(f"{path.name}: peak and interval counts differ; navigating both independently.")
                if stamps.size or np.isfinite(peaks).any():
                    self.lanes.append(EventLane(
                        name, EVENT_COLORS[color], stamps[order], np.sort(peaks[np.isfinite(peaks)]),
                        color in (1, 2), peaks[valid][order] if paired else None,
                        unpaired[np.isfinite(unpaired)], path.resolve(),
                    ))
            except (OSError, TypeError, ValueError, NotImplementedError, OverflowError, MatReadError) as exc:
                self.notes.append(f"{path.name}: {exc}")

        digital = next((p for p in [folder / "digitalIn.events.mat", *paths]
                        if p.is_file() and p.name.lower() in {
                            "digitalin.events.mat", f"{self.basename.lower()}.digitalin.events.mat"
                        }), None)
        if digital is not None:
            try:
                payload = loadmat(digital, variable_names=["digitalIn"])["digitalIn"]
                onsets = payload["timestampsOn"][0, 0].reshape(-1) if "timestampsOn" in payload.dtype.names else ()
                for channel, values in enumerate(payload["ints"][0, 0].reshape(-1)):
                    stamps = _intervals(np.asarray(values, dtype=float).T)
                    points = np.empty(0)
                    if not stamps.size and channel < len(onsets):
                        raw = np.asarray(onsets[channel], dtype=float).reshape(-1)
                        points = np.sort(raw[np.isfinite(raw)])
                    if stamps.size or points.size:
                        self.lanes.append(EventLane(
                            (f"GPIO {channel}" if points.size else f"Digital in {channel + 1}"),
                            EVENT_COLORS[3], stamps, points
                        ))
            except (OSError, KeyError, TypeError, ValueError, NotImplementedError, MatReadError) as exc:
                self.notes.append(f"{digital.name}: {exc}")

        sleep = folder / f"{self.basename}.SleepState.states.mat"
        if sleep.is_file():
            try:
                states = loadmat(sleep, simplify_cells=True)["SleepState"]["ints"]
                for index, name in enumerate(("WAKE", "NREM", "REM")):
                    stamps = _intervals(states.get(f"{name}state", []))
                    if stamps.size:
                        self.lanes.append(EventLane(name, EVENT_COLORS[3 + index], stamps, np.empty(0)))
            except (OSError, KeyError, TypeError, ValueError, NotImplementedError, MatReadError) as exc:
                self.notes.append(f"{sleep.name}: {exc}")
        epochs = session.get("epochs", [])
        for index, epoch in enumerate([epochs] if isinstance(epochs, dict) else epochs):
            if not isinstance(epoch, dict) or "startTime" not in epoch or "stopTime" not in epoch:
                continue
            try:
                stamps = _intervals([[epoch["startTime"], epoch["stopTime"]]])
                if stamps.size:
                    name = str(epoch.get("name", f"Epoch {index + 1}"))
                    self.lanes.append(EventLane(name, EVENT_COLORS[3 + index % 3], stamps, np.empty(0)))
            except (TypeError, ValueError) as exc:
                self.notes.append(f"Epoch {index + 1}: {exc}")


def _verified_width(value: Any) -> int:
    width = float(value)
    if not np.isfinite(width) or not width.is_integer() or width <= 0:
        raise ValueError("Recording channel count must be a positive integer.")
    return int(width)


def _verified_rate(rates: list[float]) -> float:
    if not rates or not all(np.isfinite(rate) and rate > 0 for rate in rates):
        raise ValueError("A positive acquisition sampling rate is required to display DAT. Load the matching XML.")
    if not all(np.isclose(rate, rates[0]) for rate in rates[1:]):
        raise ValueError("Acquisition sampling rates disagree across the selected metadata or epochs.")
    return rates[0]


def _epoch_basename(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/").rstrip("/")).name


def _aligned_dat_events(folder: Path, basename: str, names: list[str], chunks: list[SignalChunk], rate: float) -> bool:
    mergepoints = folder / f"{basename}.MergePoints.events.mat"
    if len(chunks) == 1 and not mergepoints.is_file():
        return True
    if not mergepoints.is_file():
        return False
    try:
        data = loadmat(mergepoints, simplify_cells=True, variable_names=["MergePoints"])["MergePoints"]
        recorded = [_epoch_basename(value) for value in np.asarray(data["foldernames"], dtype=str).reshape(-1)]
        actual = [_epoch_basename(value) for value in names]
        times = _interval_rows(data["timestamps"])
        samples = _interval_rows(data["timestamps_samples"]) if "timestamps_samples" in data else None
    except (OSError, KeyError, TypeError, ValueError, NotImplementedError, MatReadError):
        return False
    ends = np.cumsum([chunk.samples for chunk in chunks])
    expected = np.column_stack((np.r_[0, ends[:-1]], ends))
    if (not all(actual) or len(set(actual)) != len(actual) or recorded != actual
            or times.shape != expected.shape or not np.isfinite(times).all()):
        return False
    positions = times * rate
    tolerance = 32 * np.finfo(float).eps * max(1, int(ends[-1]))
    return (np.allclose(positions, expected, rtol=0, atol=tolerance)
            and (samples is None or np.array_equal(samples, expected)))


def is_merged_ap_preview(paths):
    """The merged NP2 captures use AP row receipts instead of the NP1 probe manifest."""
    return (bool(paths) and all(p.name == "neuropixels_ap.dat" for p in paths)
            and all(not (p.parent / "neuropixels_probes.txt").exists() for p in paths))


def verify_preview_order(paths):
    if is_merged_ap_preview(paths):
        from ..wildx_sync import ordered_ap_sources

        if ordered_ap_sources([p.parent for p in paths], ()) != paths:
            raise ValueError("WILD-X AP epochs must remain in recording order.")
    else:
        session_recordings(paths)


def _merged_ap_preview(paths):
    """Verify the stored columns for display only. Do not infer NP1 gain or electrode geometry."""
    from ..mergepoints import merged_ap_layout
    from ..wildx_np import _read_key_values
    from ..wildx_sync import file_digest, metadata

    stamps = []

    def evidence(path):
        stamps.append((path, source_stamp(path)))
        return path

    for path in paths:
        for name in ("recording_settings.json", "recording_start_utc.json", "first_sample_timestamps.json",
                     "dat_merge.json", "np2_merge_status.txt", "neuropixels_probes.txt",
                     "np2_sd_export_status.txt", "neuropixels_np2usb_status.txt", "adc_calibration.json"):
            evidence(path.parent / name)
    verify_preview_order(paths)
    rate, width, counts, ports = merged_ap_layout(paths)
    serials, selections = {}, {}
    unconfirmed = False
    have_probe_info = False
    for path, rows in zip(paths, counts, strict=True):
        folder = path.parent
        merge = folder / "dat_merge.json"
        usb = folder / "np2_merge_status.txt"
        if merge.is_file() == usb.is_file():
            raise ValueError(f"Expected one WILD-X AP merge receipt in {folder}")
        if merge.is_file():
            if metadata(merge)["physical_probe_order"] != ports:
                raise ValueError(f"AP port order disagrees with the SD merge in {folder}")
        else:
            status = _read_key_values(usb)
            if (status.get("file") != path.name or status.get("merge_complete") != "True"
                    or status.get("sample_encoding") != "np2_signed_nominal_v1"
                    or status.get("channel_order") != "ascending physical probe; contiguous hardware channels 0..383 per probe"
                    or int(status["rows"]) != rows or int(status["channels"]) != width
                    or float(status["sample_hz"]) != rate):
                raise ValueError(f"AP layout disagrees with the USB merge in {folder}")

        manifest = evidence(folder / "probe_info.json")
        if manifest.is_file():
            info = metadata(manifest)
            active = [p for p in info["probes"] if p["active"]]
            if (info.get("format") != "neuropixels.probe_info" or info.get("schema_version") != 1
                    or sorted(p["physical_port"] for p in active) != ports):
                raise ValueError(f"Active probe ports disagree with AP columns in {folder}")
            have_probe_info = True
            for probe in active:
                port = probe["physical_port"]
                identity = probe.get("identity") or {}
                serial = identity.get("serial")
                if serial and serials.setdefault(port, serial) != serial:
                    raise ValueError(f"Different probes at physical port {port} in {folder}")
                unconfirmed |= (not serial or not identity.get("available")
                                or probe.get("configuration_state") != "device_confirmed_requested")
                if probe.get("imro_file") != f"probe_{port}.imro":
                    raise ValueError(f"Unexpected electrode selection file for port {port} in {folder}")
        else:
            # Identity can be shared across the session. Verify the actual selection in every epoch.
            unconfirmed = True
        for port in ports:
            imro = folder / f"probe_{port}.imro"
            if not imro.is_file() or not imro.stat().st_size:
                raise ValueError(f"Missing probe selection for port {port} in {folder}")
            digest = file_digest(evidence(imro))
            if selections.setdefault(port, digest) != digest:
                raise ValueError(f"Different electrode selections at port {port} in {folder}")
    if not have_probe_info:
        raise ValueError("At least one selected WILD-X recording needs probe_info.json.")
    if any(source_stamp(p) != stamp for p, stamp in stamps):
        raise ValueError("WILD-X metadata changed during preview. Reload the recording.")
    return rate, width, counts, tuple(ports), unconfirmed, tuple(stamps)


class DatRecording(LfpRecording):
    def __init__(
        self, basepath: Path, *, xml_path: Path | None = None, chanmap: Path | None = None,
        order: list[str] | None = None, exclusions: list[str] | None = None, order_is_default: bool = False,
        probe_assignments: list[dict] | None = None, preview_paths: list[Path] | None = None,
        defer_events: bool = False,
    ) -> None:
        self.basepath = basepath
        self.basename = basepath.name
        self.source_kind = "DAT"
        adjacent_xml = basepath / f"{self.basename}.xml"
        xml_path = xml_path or (adjacent_xml if adjacent_xml.is_file() else None)
        self.explicit_subsession_selection = bool(exclusions or (order and not order_is_default))
        # Browse already resolved and validated the complete candidate list.
        # The runtime still independently discovers and verifies Run inputs.
        paths = preview_paths if preview_paths is not None else discover_subsessions(
            basepath, sort_files=True, alt_sort=None, ignore_folders=[],
            subsession_order=order, subsession_exclusions=exclusions,
            subsession_order_is_default=order_is_default, timeline_only=True,
        )
        self.raw_acquisition = bool(paths)
        direct = basepath / f"{self.basename}.dat"
        if not paths and order:
            raise ValueError("The requested epoch order has no matching acquisition files in this Basepath.")
        if not paths and not direct.is_file():
            raise _NoDatRecording(f"No acquisition DAT or {direct.name} in {basepath}.")

        widths: list[int] = []
        rates: list[float] = []
        if xml_path is not None:
            try:
                xml = load_xml_metadata(xml_path)
            except ValueError:
                width = _xml_channel_count(ET.parse(xml_path).getroot())
                rate = get_sampling_rate(xml_path)
                if width is not None:
                    widths.append(_verified_width(width))
                if rate is not None:
                    rates.append(float(rate))
            else:
                widths.append(_verified_width(xml.n_channels))
                rates.append(float(xml.sr))

        session_candidate = basepath / f"{self.basename}.session.mat"
        session = {}
        session_error = None
        if session_candidate.is_file():
            try:
                session = _session_struct(session_candidate)
            except (OSError, TypeError, ValueError, NotImplementedError, MatReadError) as exc:
                session_error = f"{session_candidate.name}: {exc}"
        extra = session.get("extracellular", {})
        session_width = _verified_width(extra["nChannels"]) if "nChannels" in extra else None
        session_rate = float(extra["sr"]) if "sr" in extra else None
        session_name = session.get("general", {}).get("name")
        names_match = session_name == self.basename
        if session_name and not names_match:
            session_error = f"{session_candidate.name} does not identify this Basepath."
            session_width = session_rate = None
        hardware_map = None
        if paths:
            intan_header = None
            ordinary_intan = []
            requires_width = False
            unverified_epochs = []
            xml_width, xml_rate = bool(widths), bool(rates)
            for path in paths:
                if path.is_dir() or path.name == "neuropixels_ap.dat":
                    continue
                requires_width = True
                wild = _resolve_wild_merged_info(path.parent)
                if wild is not None:
                    widths.append(_verified_width(wild.ephys_num_channels))
                    rates.append(float(wild.ephys_sampling_frequency))
                    continue
                ordinary_intan.append(path)
                rhd = _find_local_intan_rhd(path.parent)
                if rhd is not None:
                    try:
                        intan_header = read_intan_rhd_header(rhd)
                    except (OSError, ValueError, struct.error) as exc:
                        raise ValueError(f"Cannot read acquisition metadata in {rhd.name}: {exc}") from exc
                    widths.append(_verified_width(intan_header.num_amplifier_channels))
                    rates.append(float(intan_header.amplifier_sample_rate))
                else:
                    unverified_epochs.append(path.parent.name)
            needs_session_width = bool(unverified_epochs) and not xml_width
            needs_session_rate = bool(unverified_epochs) and not xml_rate
            if needs_session_width and session_width is not None:
                widths.append(session_width)
            if needs_session_rate and session_rate is not None:
                rates.append(session_rate)
            if (needs_session_width and session_width is None) or (needs_session_rate and session_rate is None):
                raise ValueError("Load matching acquisition metadata for epochs without an Intan header: "
                                 + ", ".join(unverified_epochs))
            if not widths and requires_width and session_width is not None:
                widths.append(session_width)
            if requires_width and not widths:
                raise ValueError("Cannot verify raw DAT channel count. Load the matching XML or acquisition metadata.")
            if len(set(widths)) > 1:
                raise ValueError("Acquisition channel counts disagree across the selected metadata or epochs.")
            if is_merged_ap_preview(paths):
                (rate, self.count, counts, self.np2_ports, self.np2_unconfirmed,
                 self.np2_metadata_stamps) = _merged_ap_preview(paths)
                if widths and widths[0] != self.count:
                    raise ValueError("AP and session channel counts differ.")
                rates.append(rate)
                columns = tuple(range(self.count))
                self.chunks = [SignalChunk(p.resolve(), self.count, columns, n)
                               for p, n in zip(paths, counts, strict=True)]
                names = [f"{p.parent.parent.name}/{p.parent.name}" if p.parent.name.startswith("segment_")
                         else p.parent.name for p in paths]
            elif ordinary_intan == paths:
                # The signal pane does not export auxiliary, ADC or digital
                # streams. Retain Intan width and clock checks, reserving the
                # full acquisition catalog for processing and richer formats.
                self.count = widths[0]
                columns = tuple(range(self.count))
                self.chunks = [
                    SignalChunk(
                        path if preview_paths is not None else path.resolve(), self.count, columns,
                        _validate_intan_recording(path, n_channels=self.count, dtype="int16"),
                    )
                    for path in paths
                ]
                names = [path.parent.name for path in paths]
            else:
                catalog = build_acquisition_catalog(paths, widths[0] if widths else 0, "int16", intan_header)
                if len(set(catalog.source_types)) > 1:
                    raise ValueError("Combined previews require a single acquisition format.")
                self.count = _verified_width(catalog.amplifier_channels)
                if widths and self.count != widths[0] and catalog.source_type != "openephys":
                    raise ValueError("Verified metadata and the acquisition catalog disagree on the DAT channel count.")
                rates.extend(float(rate) for rate in catalog.ephys_sampling_frequencies_by_subsession if rate is not None)
                self.chunks = []
                for path, samples, width, indices in zip(
                    catalog.amplifier_paths, catalog.sample_counts, catalog.source_total_channels,
                    catalog.ephys_channel_indices_by_subsession, strict=True,
                ):
                    columns = tuple(indices) if indices is not None else tuple(range(width))
                    if (len(columns) != self.count or len(set(columns)) != len(columns)
                            or any(ch < 0 or ch >= width for ch in columns) or samples <= 0):
                        raise ValueError(f"Unsafe acquisition channel mapping or empty epoch: {path}")
                    self.chunks.append(SignalChunk(path.resolve(), width, columns, samples))
                names = list(catalog.subsession_names)
                if catalog.source_type == "wildx_np":
                    self.np_recordings = session_recordings(paths)
                    hardware_map = channel_map_data(self.np_recordings[0], probe_assignments=probe_assignments)
        else:
            if session_width is not None:
                widths.append(session_width)
            if len(set(widths)) != 1:
                raise ValueError(f"{direct.name} needs a matching XML or session.mat with an unambiguous channel count.")
            if session_rate is not None:
                rates.append(session_rate)
            _check_lfp_precision(extra)
            self.count = widths[0]
            signal = _load_binary_lfp(direct, self.count)
            self.chunks = [SignalChunk(direct, self.count, tuple(range(self.count)), len(signal))]
            del signal
            names = [basepath.name]
        if not rates and session_rate is not None:
            rates.append(session_rate)
        self.rate = _verified_rate(rates)
        self.epoch_names = tuple(names)
        self.acquisition_clock_verified = bool(paths and not needs_session_width and not needs_session_rate)
        self.path = self.chunks[0].path
        expected_samples = sum(chunk.samples for chunk in self.chunks)
        samples_match = ("nSamples" in extra and extra["nSamples"] == expected_samples) or (
            not paths and "nSamples" not in extra
        )
        if paths and (needs_session_width or needs_session_rate) and not samples_match:
            raise ValueError("The session metadata does not verify the total sample count of the raw DAT epochs.")
        self.dat_event_mergepoints = basepath / f"{self.basename}.MergePoints.events.mat"
        self._dat_event_mergepoints_identity = self.event_mergepoints_identity()
        epoch_order_matches = not paths or _aligned_dat_events(basepath, self.basename, names, self.chunks, self.rate)
        epoch_order_matches = epoch_order_matches and self.event_mergepoints_current()
        if self.explicit_subsession_selection and self._dat_event_mergepoints_identity is None:
            epoch_order_matches = False
        # Older MATLAB edit controls rounded the displayed value to six
        # significant digits. Trust the independently verified epoch grid.
        rounded_samples = (
            not samples_match and self.acquisition_clock_verified and epoch_order_matches
            and self._dat_event_mergepoints_identity is not None
            and extra.get("nSamples") == float(f"{expected_samples:.6g}")
        )
        metadata_matches = (bool(session) and names_match and (samples_match or rounded_samples)
                            and session_width == self.count and session_rate is not None
                            and np.isclose(session_rate, self.rate))
        if self.explicit_subsession_selection and not epoch_order_matches:
            metadata_matches = False
        self.session_path = session_candidate if metadata_matches else None
        aligned = metadata_matches and epoch_order_matches
        view_session = session if metadata_matches else {}
        if self.explicit_subsession_selection and not metadata_matches and (
            bool(session) and names_match and session_width == self.count
            and session_rate is not None and np.isclose(session_rate, self.rate)
        ):
            view_session = {"channelTags": session.get("channelTags", {})}
        if rounded_samples and metadata_matches:
            view_session = {**session, "epochs": []}
        self._configure_recording(
            view_session, xml_path, chanmap, hardware_map=hardware_map,
            load_events=aligned, use_saved_epochs=not paths, defer_events=defer_events,
        )
        if self.np2_ports:
            self.notes.append("WILD-X merged AP preview in ADC counts. Electrode positions come from the session chanMap.")
            if self.np2_unconfirmed:
                self.notes.append("The device did not confirm all probe identities or electrode selections.")
        if self.session_path is None:
            self.notes.append("No matching session.mat. CellExplorer session-copy actions are unavailable.")
            if session_error is not None:
                self.notes.append(session_error)
        elif not aligned:
            self.notes.append("Saved event timing is unavailable because the raw epoch order cannot be verified.")


    def event_mergepoints_identity(self) -> tuple[int, int, int, int] | None:
        try:
            info = self.dat_event_mergepoints.stat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def event_mergepoints_current(self) -> bool:
        return self.event_mergepoints_identity() == self._dat_event_mergepoints_identity


def open_basepath_recording(
    basepath: Path, *, xml_path: Path | None = None, chanmap: Path | None = None, order: list[str] | None = None,
    exclusions: list[str] | None = None, order_is_default: bool = False,
    probe_assignments: list[dict] | None = None, preview_paths: list[Path] | None = None,
    defer_events: bool = False,
) -> LfpRecording:
    basepath = basepath.resolve(strict=True)
    try:
        return DatRecording(basepath, xml_path=xml_path, chanmap=chanmap, order=order,
                            exclusions=exclusions, order_is_default=order_is_default,
                            probe_assignments=probe_assignments, preview_paths=preview_paths, defer_events=defer_events)
    except _NoDatRecording:
        lfp = basepath / f"{basepath.name}.lfp"
        if not lfp.is_file() or not lfp.with_suffix(".session.mat").is_file():
            raise
        recording = LfpRecording(lfp, chanmap, xml_path=xml_path, defer_events=defer_events)
        if recording.general.get("name", basepath.name) != basepath.name:
            raise ValueError("The saved LFP session metadata belongs to a different recording.")
        return recording


# MATLAB v5 elements. Keep unchanged fields and independent variables byte-for-byte,
# including object payloads, logical flags and cell dimensions.
_MI_INT8 = 1
_MI_INT32 = 5
_MI_MATRIX = 14
_MI_COMPRESSED = 15
_MX_STRUCT = 2


def _elements(data: bytes) -> list[tuple[int, bytes, bytes]]:
    parts = []
    offset = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Truncated MATLAB data element.")
        code, size = struct.unpack_from("<II", data, offset)
        if code >> 16:
            kind, size = code & 0xFFFF, code >> 16
            if size > 4:
                raise ValueError("Invalid inline MATLAB data element.")
            start, end = offset + 4, offset + 8
        else:
            kind, start = code, offset + 8
            pad = 0 if kind == _MI_COMPRESSED else (-size) % 8
            end = start + size + pad
        if end > len(data):
            raise ValueError("Truncated MATLAB data element.")
        parts.append((kind, data[start:start + size], data[offset:end]))
        offset = end
    return parts


def _element(kind: int, payload: bytes) -> bytes:
    pad = 0 if kind == _MI_COMPRESSED else (-len(payload)) % 8
    return struct.pack("<II", kind, len(payload)) + payload + bytes(pad)


def _matrix(data: bytes) -> list[tuple[int, bytes, bytes]]:
    outer = _elements(data)
    if len(outer) != 1 or outer[0][0] != _MI_MATRIX:
        raise ValueError("Expected a MATLAB matrix element.")
    return _elements(outer[0][1])


def _named_struct(data: bytes) -> tuple[bytes, dict[str, bytes]]:
    parts = _matrix(data)
    if (len(parts) < 5 or len(parts[0][1]) != 8 or parts[0][1][0] != _MX_STRUCT
            or parts[1][1] != struct.pack("<ii", 1, 1)):
        raise ValueError("Expected a MATLAB scalar structure. Source metadata is untouched.")
    if parts[3][0] != _MI_INT32 or len(parts[3][1]) != 4 or parts[4][0] != _MI_INT8:
        raise ValueError("Invalid MATLAB structure field names.")
    width = struct.unpack("<I", parts[3][1])[0]
    names_bytes = parts[4][1]
    if not width or len(names_bytes) != width * (len(parts) - 5):
        raise ValueError("Invalid MATLAB structure field widths.")
    names = [names_bytes[i:i + width].split(b"\0", 1)[0].decode("ascii")
             for i in range(0, len(names_bytes), width)]
    if len(set(names)) != len(names) or any(part[0] != _MI_MATRIX for part in parts[5:]):
        raise ValueError("Invalid or duplicate MATLAB structure fields.")
    return b"".join(part[2] for part in parts[:3]), dict(zip(names, (part[2] for part in parts[5:])))


def _pack_struct(prefix: bytes, fields: dict[str, bytes]) -> bytes:
    names = [name.encode("ascii") for name in fields]
    width = max((len(name) for name in names), default=0) + 1
    return _element(
        _MI_MATRIX,
        prefix + _element(_MI_INT32, struct.pack("<I", width))
        + _element(_MI_INT8, b"".join(name.ljust(width, b"\0") for name in names))
        + b"".join(fields.values()),
    )


def _field(value: Any) -> bytes:
    buffer = BytesIO()
    savemat(buffer, {"field": value}, long_field_names=True)
    parts = _matrix(buffer.getvalue()[128:])
    return _element(_MI_MATRIX, parts[0][2] + parts[1][2] + _element(_MI_INT8, b"")
                    + b"".join(part[2] for part in parts[3:]))


def _set_channels(data: bytes | None, channels: list[int]) -> bytes:
    numbers = np.asarray([ch + 1 for ch in channels], dtype=np.float64).reshape(1, -1)
    if data is None:
        return _field({"channels": numbers})
    prefix, fields = _named_struct(data)
    fields["channels"] = _field(numbers)
    return _pack_struct(prefix, fields)


def _copy_marker(info: dict) -> bytes:
    buffer = BytesIO()
    savemat(buffer, {"preprocessLfpViewer": info})
    return buffer.getvalue()[128:]


def _hash_prefix(handle, length: int) -> str:
    digest = sha256()
    handle.seek(0)
    while length > 0:
        block = handle.read(min(length, 1024 * 1024))
        if not block:
            raise ValueError("The tag copy ended before its integrity marker.")
        digest.update(block)
        length -= len(block)
    return digest.hexdigest()


def _viewer_copy_info(recording, tags, auto_source=None, length=None, checksum=None) -> dict:
    info = {
        "version": 1,
        "manualBad": np.asarray([ch + 1 for ch in tags["Bad"]], dtype=np.float64),
        "mapLayout": recording.map_layout or "",
    }
    if auto_source is not None:
        info.update(autoSource=auto_source, contentLength=np.int64(length), contentSHA256=checksum)
    return info


def _session_fields(source):
    with source.open("rb") as handle:
        header = handle.read(128)
        if len(header) != 128 or header[126:] != b"IM" or header[124:126] != b"\0\x01":
            raise ValueError("Saving requires a little-endian MATLAB v5–v7.2 session file.")
        if header[116:124] not in (bytes(8), b" " * 8):
            raise ValueError("This MAT file has a subsystem offset that cannot be preserved in a resized copy.")
        handle.seek(0)
        variables = varmats_from_mat(handle)

    matches = [buffer for name, buffer in variables if name == "session"]
    if len(matches) != 1:
        raise ValueError("The source needs exactly one session variable.")
    if any(name == "preprocessLfpViewer" for name, _ in variables):
        raise ValueError("The source session already contains reserved LFP Viewer copy metadata.")
    original = matches[0].getvalue()[128:]
    outer = _elements(original)
    if len(outer) != 1:
        raise ValueError("Invalid MATLAB session variable.")
    compressed = outer[0][0] == _MI_COMPRESSED
    payload = zlib.decompress(outer[0][1]) if compressed else original
    prefix, fields = _named_struct(payload)
    return header, variables, compressed, prefix, fields


def set_np2_lfp_rate(source: Path, rate: float, *, overwrite: bool) -> dict:
    """Update only the local session rate, preserving other MATLAB fields verbatim."""
    from ..behavior_output import require_local
    from ..io import atomic_write_path
    from ..paths import reject_links

    require_local(source)
    reject_links(source)
    stamp = source_stamp(source)
    session = _session_struct(source)
    extra = session["extracellular"]
    if not extra.get("segmentedOnly") or "recordingSegments" not in extra:
        raise ValueError("Expected a verified segmented NP2 session.")
    old = extra.get("srLfp")
    if old is not None and np.size(old) and str(old).strip():
        if float(old) == rate:
            return session
        if not overwrite:
            raise ValueError("Local session has a different LFP rate. Review the rate or select local overwrite.")
    header, variables, compressed, prefix, fields = _session_fields(source)
    extra_prefix, extra_fields = _named_struct(fields["extracellular"])
    extra_fields["srLfp"] = _field(float(rate))
    fields["extracellular"] = _pack_struct(extra_prefix, extra_fields)
    payload = _pack_struct(prefix, fields)
    if compressed:
        payload = _element(_MI_COMPRESSED, zlib.compress(payload))

    def write(path):
        with path.open("wb") as handle:
            handle.write(header)
            for name, buffer in variables:
                handle.write(payload if name == "session" else buffer.getbuffer()[128:])

    def validate(path):
        if source_stamp(source) != stamp or float(_session_struct(path)["extracellular"]["srLfp"]) != rate:
            raise ValueError("Session changed during LFP preparation. Reload the recording.")

    atomic_write_path(source, write, validator=validate)
    extra["srLfp"] = rate
    return session


def save_session_copy(recording: LfpRecording, destination: Path, tags: dict[str, list[int]], *,
                      auto_source: str | None = None) -> None:
    """Publish a separate Level 5 MAT only once, after fully writing its temporary file."""
    recording.validate_assignment_save(tags)
    source = recording.session_path
    destination = destination.resolve()
    if destination.exists() or destination == source.resolve():
        raise FileExistsError(f"Choose a new filename. Existing file is protected: {destination}")
    if not destination.name.lower().endswith(".session.mat") or ":" in destination.name:
        raise ValueError("Use a new filename ending in .session.mat.")
    # Re-read the live metadata before copying and reject external changes to roles.
    source_stat = source.stat()
    current = _session_struct(source)
    if (recording.read_tags(current) != recording.source_tags
            or (set(_tag_fields(current)) & set(ROLES)) != recording.source_role_fields):
        raise ValueError("The source channel tags changed. Reopen the LFP before copying.")
    live_extra = current["extracellular"]
    if not _same_metadata(live_extra, recording.extra) or not _same_metadata(
        current.get("general", {}), recording.general
    ):
        raise ValueError("The source LFP metadata changed. Reopen the LFP before copying.")
    header, variables, compressed, prefix, fields = _session_fields(source)
    tag_data = fields.get("channelTags")
    try:
        tag_prefix, tag_fields = _named_struct(tag_data if tag_data is not None else _field({}))
    except ValueError:
        if tag_data is None or not (
            isinstance(current["channelTags"], np.ndarray) and not current["channelTags"].size
        ):
            raise
        tag_prefix, tag_fields = _named_struct(_field({}))
    for role in ROLES:
        channels = tags[role]
        if role == "Bad":
            channels = list(dict.fromkeys(recording.source_tags["Bad"] + sorted(recording.protected) + channels))
        if role != "Bad" and not channels:
            tag_fields.pop(role, None)
        elif channels != recording.source_tags[role]:
            tag_fields[role] = _set_channels(tag_fields.get(role), channels)
    fields["channelTags"] = _pack_struct(tag_prefix, tag_fields)
    payload = _pack_struct(prefix, fields)
    if compressed:
        payload = _element(_MI_COMPRESSED, zlib.compress(payload))
    end_stat = source.stat()
    if (end_stat.st_size, end_stat.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
        raise ValueError("The source session changed during copying. Reopen the LFP before saving.")

    temp_path = None
    try:
        with NamedTemporaryFile(dir=destination.parent, suffix=".mat", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(header)
            for name, buffer in variables:
                handle.write(payload if name == "session" else buffer.getbuffer()[128:])
            length = handle.tell()
            checksum = _hash_prefix(handle, length) if auto_source is not None else None
            handle.write(_copy_marker(_viewer_copy_info(recording, tags, auto_source, length, checksum)))
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
