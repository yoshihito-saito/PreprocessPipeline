from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
import spikeinterface.extractors as se

from .artifact_removal import detect_high_amplitude_artifacts, remove_artifacts
from .interval_artifacts import merge_trigger_windows
from .io import atomic_savemat
from .events import export_analog_digital_events, materialize_intermediate_dat
from .behavior import _find_video_file, _read_video_fps
from .io import (
    build_acquisition_catalog,
    _openephys_adc_epochs,
    discover_subsessions,
    ensure_rhd,
    ensure_xml,
    load_session_xml_metadata,
    load_xml_metadata,
    print_catalog_summary,
    resolve_basepath_and_basename,
    resolve_local_output_dir,
    save_params_and_manifest,
)
from .intan_rhd import read_intan_rhd_header
from .mergepoints import catalog_mergepoints, save_mergepoints_events_mat
from .recording import (
    apply_preprocessing,
    apply_artifact_group_mode,
    attach_probe_and_remove_bad_channels,
    apply_transform_to_selected_channels_preserve_shape,
    concatenate_recordings_si,
    load_binary_recording,
    load_subsession_recordings,
    preprocess_selected_channels_preserve_shape,
    select_recording_channels,
    zero_selected_channels_preserve_shape,
    write_concatenated_dat_analogin,
    write_concatenated_dat_digitalin,
    write_concatenated_dat,
    write_lfp,
)
from .session import build_session_struct, save_session_mat
from .metafile import PreprocessConfig, PreprocessResult
from .sorting_stage import run_sorting_stage
from .sorter_runner import execute_sorting_job
from .state_scoring import run_state_scoring
from .wildx_np import (
    has_wildx_np_marker, session_recordings, prepare_session_metadata,
    nominal_gain_to_uV, write_recorded_lfp, channel_map_data,
)


def _make_tree_world_rw(root: Path) -> None:
    # Persistent runs may adopt pre-existing outputs.  Recursive chmod would
    # mutate those immutable artifacts (and potentially a linked acquisition
    # tree), so permissions are left to the creator's umask/ACL policy.
    del root


def _normalize_artifact_ttl_channel(channel: int) -> int:
    ch = int(channel)
    if 0 <= ch < 16:
        return ch
    raise ValueError(
        "artifact_TTL_channel must be a 0-based digital bit index within [0, 15]."
    )


def _resolve_highamp_n_jobs(config: PreprocessConfig) -> int:
    explicit_n_jobs = config.highamp_n_jobs
    if explicit_n_jobs not in (None, -1):
        return int(explicit_n_jobs)

    inherited_n_jobs = (config.job_kwargs or {}).get("n_jobs")
    if inherited_n_jobs is not None:
        return int(inherited_n_jobs)

    return -1


def _catalog_source_types(catalog) -> list[str]:
    n_subsessions = len(catalog.amplifier_paths)
    source_types = getattr(catalog, "source_types", None)
    if not source_types:
        return [str(catalog.source_type) for _ in range(n_subsessions)]
    if len(source_types) != n_subsessions:
        raise ValueError(
            "catalog.source_types must align with catalog.amplifier_paths: "
            f"{len(source_types)} != {n_subsessions}"
        )
    return [str(source_type) for source_type in source_types]


def _catalog_analogin_source_paths(catalog) -> list[Path | None]:
    n_subsessions = len(catalog.amplifier_paths)
    analogin_source_paths = getattr(catalog, "analogin_source_paths", None)
    if analogin_source_paths:
        if len(analogin_source_paths) != n_subsessions:
            raise ValueError(
                "catalog.analogin_source_paths must align with catalog.amplifier_paths: "
                f"{len(analogin_source_paths)} != {n_subsessions}"
            )
        return [Path(p) if p is not None else None for p in analogin_source_paths]

    return [
        (p.parent / "analogin.dat") if (p.parent / "analogin.dat").exists() else None
        for p in catalog.amplifier_paths
    ]


def _catalog_analogin_source_num_channels(catalog, source_types: list[str]) -> list[int | None] | None:
    source_adc_channels = getattr(catalog, "source_adc_channels", None)
    source_total_channels = getattr(catalog, "source_total_channels", None)
    if not source_adc_channels and not source_total_channels:
        return None
    n_subsessions = len(catalog.amplifier_paths)
    if len(source_adc_channels) != n_subsessions or len(source_total_channels) != n_subsessions:
        raise ValueError("catalog source channel metadata must align with catalog.amplifier_paths")

    out: list[int | None] = []
    for idx, source_type in enumerate(source_types):
        adc_channels = int(source_adc_channels[idx])
        if source_type == "openephys":
            out.append(int(source_total_channels[idx]) if adc_channels > 0 else None)
        else:
            out.append(adc_channels if adc_channels > 0 else None)
    return out


def _catalog_analogin_channel_indices(catalog, source_types: list[str]) -> list[list[int] | None] | None:
    indices = getattr(catalog, "adc_channel_indices_by_subsession", None)
    if not indices:
        return None
    n_subsessions = len(catalog.amplifier_paths)
    if len(indices) != n_subsessions:
        raise ValueError(
            "catalog.adc_channel_indices_by_subsession must align with catalog.amplifier_paths: "
            f"{len(indices)} != {n_subsessions}"
        )
    return [
        [int(ch) for ch in indices[idx]] if source_type == "openephys" and indices[idx] else None
        for idx, source_type in enumerate(source_types)
    ]


def _catalog_analogin_destination_indices(catalog) -> list[list[int] | None] | None:
    mappings = getattr(catalog, "adc_output_indices_by_subsession", None)
    if not mappings:
        return None
    n_subsessions = len(catalog.amplifier_paths)
    if len(mappings) != n_subsessions:
        raise ValueError("catalog.adc_output_indices_by_subsession must align with catalog.amplifier_paths")
    source_adc_channels = getattr(catalog, "source_adc_channels", None)
    source_indices = getattr(catalog, "adc_channel_indices_by_subsession", None)
    if not source_adc_channels or len(source_adc_channels) != n_subsessions:
        raise ValueError(
            "catalog.source_adc_channels must align with populated ADC destination mappings"
        )
    if not source_indices or len(source_indices) != n_subsessions:
        raise ValueError(
            "catalog.adc_channel_indices_by_subsession must align with populated ADC destination mappings"
        )

    output_channels = int(catalog.board_adc_channels)
    normalized: list[list[int] | None] = []
    for idx, raw_mapping in enumerate(mappings):
        source_count = int(source_adc_channels[idx])
        mapping = [] if raw_mapping is None else [int(ch) for ch in raw_mapping]
        raw_indices = source_indices[idx]
        indices = [] if raw_indices is None else [int(ch) for ch in raw_indices]
        if len(indices) != source_count or len(mapping) != source_count:
            raise ValueError(
                "ADC source indices and destination mappings must match source_adc_channels "
                f"for subsession {idx}: count={source_count}, source_indices={indices}, "
                f"destinations={mapping}"
            )
        if len(set(mapping)) != len(mapping) or any(ch < 0 or ch >= output_channels for ch in mapping):
            raise ValueError(
                f"ADC destination mappings must be unique indices in [0, {output_channels - 1}] "
                f"for subsession {idx}: {mapping}"
            )
        normalized.append(mapping if source_count > 0 else None)
    return normalized


def _catalog_aligned_optional_values(catalog, field: str) -> list[float | int | None] | None:
    values = getattr(catalog, field, None)
    if not values:
        return None
    n_subsessions = len(catalog.amplifier_paths)
    if len(values) != n_subsessions:
        raise ValueError(
            f"catalog.{field} must align with catalog.amplifier_paths: "
            f"{len(values)} != {n_subsessions}"
        )
    return list(values)


def _catalog_analogin_source_sample_counts(catalog) -> list[int | None]:
    values = _catalog_aligned_optional_values(catalog, "analog_sample_counts_by_subsession")
    if values is None:
        return [int(value) for value in catalog.sample_counts]
    return [None if value is None else int(value) for value in values]


def _catalog_analogin_source_sampling_frequencies(
    catalog,
    source_types: list[str],
    *,
    intan_sampling_frequency: float,
) -> list[float | None]:
    values = _catalog_aligned_optional_values(
        catalog, "analog_sampling_frequencies_by_subsession"
    )
    if values is None:
        values = [None for _ in source_types]
    return [
        (
            float(values[idx])
            if values[idx] is not None
            else (
                float(intan_sampling_frequency)
                if source_type == "intan"
                else None
            )
        )
        for idx, source_type in enumerate(source_types)
    ]


def _analog_output_sample_counts(
    catalog,
    source_types: list[str],
    source_sample_counts: list[int | None],
    *,
    ephys_sampling_frequency: float,
    analog_sampling_frequency: float,
) -> list[int]:
    output: list[int] = []
    for idx, source_type in enumerate(source_types):
        source_count = source_sample_counts[idx]
        if source_type == "wild" and source_count is not None:
            output.append(int(source_count))
        else:
            output.append(
                int(
                    round(
                        int(catalog.sample_counts[idx])
                        * float(analog_sampling_frequency)
                        / float(ephys_sampling_frequency)
                    )
                )
            )
    return output


def _catalog_openephys_ttl_inputs(
    catalog,
    source_types: list[str],
) -> tuple[list[Path | None] | None, list[int] | None]:
    if not any(source_type == "openephys" for source_type in source_types):
        return None, None

    n_subsessions = len(catalog.amplifier_paths)
    if len(catalog.sample_counts) != n_subsessions:
        raise ValueError(
            "catalog.sample_counts must align with catalog.amplifier_paths: "
            f"{len(catalog.sample_counts)} != {n_subsessions}"
        )

    ttl_event_paths = getattr(catalog, "ttl_event_paths", [])
    if len(ttl_event_paths) != n_subsessions:
        raise ValueError(
            "catalog.ttl_event_paths must be per-subsession when any Open Ephys source is present: "
            f"{len(ttl_event_paths)} != {n_subsessions}"
        )

    aligned_ttl_paths = [
        (Path(ttl_event_paths[idx]) if ttl_event_paths[idx] is not None else None)
        if source_type == "openephys"
        else None
        for idx, source_type in enumerate(source_types)
    ]
    return aligned_ttl_paths, [int(n) for n in catalog.sample_counts]


def _ephys_channel_selections(
    ephys_channel_indices_by_subsession: list[list[int] | None] | None,
    *,
    final_num_channels: int,
) -> list[list[int]]:
    if not ephys_channel_indices_by_subsession:
        return []
    selections: list[list[int]] = []
    n_final = int(final_num_channels)
    for idx, selection in enumerate(ephys_channel_indices_by_subsession):
        if selection is None:
            continue
        normalized = [int(ch) for ch in selection]
        if len(normalized) != n_final:
            raise ValueError(
                "Open Ephys ephys channel selection must match the final ephys channel count: "
                f"subsession={idx}, selected={len(normalized)}, final={n_final}"
            )
        if len(set(normalized)) != len(normalized):
            raise ValueError(
                "Open Ephys ephys channel selection contains duplicate source channels: "
                f"subsession={idx}"
            )
        selections.append(normalized)
    return selections


def _chanmap_payload_channel_indices(payload: dict[str, object]) -> np.ndarray | None:
    if "chanMap0ind" in payload:
        return np.asarray(payload["chanMap0ind"]).reshape(-1).astype(np.int64)
    if "chanMap" in payload:
        return np.asarray(payload["chanMap"]).reshape(-1).astype(np.int64) - 1
    return None


def _filter_chanmap_payload(
    payload: dict[str, object],
    *,
    raw_channel_indices: np.ndarray,
    keep_mask: np.ndarray,
) -> dict[str, object]:
    filtered_payload: dict[str, object] = {}
    for key, value in payload.items():
        arr = np.asarray(value)
        if arr.size == raw_channel_indices.size:
            filtered_payload[key] = arr.reshape(-1)[keep_mask].reshape(-1, 1)
        else:
            filtered_payload[key] = value
    return filtered_payload


def _prepare_effective_chanmap_for_final_channel_space(
    *,
    chanmap_mat_path: Path | None,
    output_dir: Path,
    final_num_channels: int,
    ephys_channel_indices_by_subsession: list[list[int] | None] | None,
    overwrite: bool = True,
    basename: str | None = None,
) -> tuple[Path | None, dict[int, int] | None]:
    if chanmap_mat_path is None:
        return None, None
    source_chanmap = Path(chanmap_mat_path)
    if not source_chanmap.is_file():
        raise FileNotFoundError(f"Selected chanMap does not exist: {source_chanmap}")
    canonical_path = Path(output_dir) / "chanMap.mat"
    # A newly staged acquisition map can still need channel-ID remapping.
    # That adaptation is safe before any processed recording exists.
    sidecars = {"analogin.dat", "digitalin.dat", "auxiliary.dat", "supply.dat", "time.dat"}
    processed_recording_exists = any(
        path.name not in sidecars and not path.name.endswith("_raw.dat")
        for path in Path(output_dir).glob("*.dat")
    )
    staged_input = source_chanmap.resolve() == canonical_path.resolve() and not processed_recording_exists

    def save_coordinates(payload: dict[str, object]) -> None:
        from .io import save_cell_explorer_chan_coords

        save_cell_explorer_chan_coords(
            chanmap_data=payload, output_dir=output_dir,
            basename=basename or Path(output_dir).name,
            overwrite=overwrite or staged_input,
        )

    def publish(payload: dict[str, object]) -> None:
        from .channel_layout import assert_channel_map_geometry
        from .io import atomic_savemat

        if canonical_path.is_file() and not overwrite and not staged_input:
            existing = loadmat(canonical_path)
            assert_channel_map_geometry(
                payload, existing, context=f"Existing preprocessing map {canonical_path}",
            )
            masks = []
            for data in (payload, existing):
                ids = np.asarray(data["chanMap0ind"] if "chanMap0ind" in data else np.asarray(data["chanMap"]) - 1).reshape(-1)
                mask = np.asarray(data.get("connected", np.ones(ids.size)), dtype=float).reshape(-1)
                if mask.size != ids.size or not np.all(np.isfinite(mask)):
                    raise ValueError("chanMap connected mask must have one finite value per channel")
                masks.append((mask > 0)[np.argsort(ids)])
            if not np.array_equal(*masks):
                raise ValueError("Existing chanMap exclusions changed; regenerate preprocessing")
            save_coordinates(payload)
            return
        atomic_savemat(canonical_path, payload, required_key="chanMap")
        save_coordinates(payload)

    n_final = int(final_num_channels)
    selections = _ephys_channel_selections(
        ephys_channel_indices_by_subsession,
        final_num_channels=n_final,
    )
    identity = list(range(n_final))
    if not selections or all(selection == identity for selection in selections):
        if source_chanmap.resolve() != canonical_path.resolve():
            loaded = loadmat(str(source_chanmap))
            payload = {key: value for key, value in loaded.items() if not key.startswith("__")}
            publish(payload)
            return canonical_path, None
        save_coordinates(loadmat(source_chanmap))
        return source_chanmap, None

    loaded = loadmat(str(source_chanmap))
    payload = {key: value for key, value in loaded.items() if not key.startswith("__")}
    remapped_payload, source_to_final = remap_acquisition_chanmap(payload, selections, n_final, source_chanmap)
    if remapped_payload is None:
        return source_chanmap, None
    publish(remapped_payload)
    return canonical_path, source_to_final


def remap_acquisition_chanmap(payload, selections, n_final, source_chanmap):
    """Apply the preprocessing column convention without publishing a new map."""
    raw_channels = _chanmap_payload_channel_indices(payload)
    if raw_channels is None:
        return None, None
    if raw_channels.size == 0:
        raise ValueError(f"chanMap has no channel entries: {source_chanmap}")

    compact_valid = (raw_channels >= 0) & (raw_channels < n_final)
    compact_values = set(range(n_final))
    compact_raw_values = {int(ch) for ch in raw_channels[compact_valid].tolist()}
    compact_covers_final = compact_values.issubset(compact_raw_values)

    if compact_covers_final:
        keep_mask = compact_valid
        final_channels = raw_channels[keep_mask].astype(np.int64)
        source_to_final: dict[int, int] | None = None
    else:
        unique_selections = {tuple(selection) for selection in selections}
        source_selection = selections[0]
        source_to_final = {int(ch): idx for idx, ch in enumerate(source_selection)}
        source_valid = np.asarray([int(ch) in source_to_final for ch in raw_channels], dtype=bool)
        compact_subset = bool(np.all(compact_valid))
        source_subset = bool(np.all(source_valid))

        if compact_subset and source_subset:
            raise ValueError(
                "Cannot safely interpret chanMap channel coordinates for non-prefix Open Ephys "
                "ephys selection. The chanMap is a subset of both the final ephys channel space "
                "and the source acquisition-board channel space. Use a full final-channel chanMap "
                "or a full source-coordinate chanMap."
            )
        if not source_subset:
            invalid_preview = ", ".join(str(int(ch)) for ch in raw_channels[~source_valid][:10])
            raise ValueError(
                "chanMap channel indices do not match the final ephys channel space or the "
                "Open Ephys source channel selection. Invalid source indices: "
                f"{invalid_preview}"
            )
        if len(unique_selections) != 1:
            raise ValueError(
                "Cannot remap source-coordinate chanMap because Open Ephys ephys channel "
                "selections differ across subepochs."
            )
        keep_mask = source_valid
        final_channels = np.asarray(
            [source_to_final[int(ch)] for ch in raw_channels[keep_mask]],
            dtype=np.int64,
        )

    if final_channels.size == 0:
        raise ValueError(f"No chanMap contacts remain after Open Ephys ephys channel remapping: {source_chanmap}")

    remapped_payload = _filter_chanmap_payload(
        payload,
        raw_channel_indices=raw_channels,
        keep_mask=keep_mask,
    )
    remapped_payload["chanMap0ind"] = final_channels.reshape(-1, 1)
    remapped_payload["chanMap"] = final_channels.astype(np.float64).reshape(-1, 1) + 1.0

    return remapped_payload, source_to_final


def _normalize_reject_channels_for_final_channel_space(
    reject_channels_0based: list[int],
    source_to_final_channel: dict[int, int] | None,
) -> list[int]:
    if not source_to_final_channel:
        return sorted(set(int(ch) for ch in reject_channels_0based))
    return sorted(
        set(
            source_to_final_channel.get(int(ch), int(ch))
            for ch in reject_channels_0based
        )
    )


def _save_artifact_events_mat(
    *,
    output_path: Path,
    struct_name: str,
    timestamps_sec: np.ndarray,
    peaks_sec: np.ndarray,
    duration_sec: np.ndarray,
    extra_fields: dict[str, np.ndarray | float | int | str] | None = None,
) -> Path:
    payload: dict[str, np.ndarray | float | int | str] = {
        "timestamps": np.asarray(timestamps_sec, dtype=np.float64).reshape(-1, 2),
        "peaks": np.asarray(peaks_sec, dtype=np.float64).reshape(-1, 1),
        "duration": np.asarray(duration_sec, dtype=np.float64).reshape(-1, 1),
    }
    if extra_fields:
        payload.update(extra_fields)
    return atomic_savemat(output_path, {struct_name: payload}, required_key=struct_name)


def _artifact_display_scope(
    recording, channels: list[int], mode: str, raw_channel_selections: list[list[int] | None] | None,
    *, shared_intervals: bool = False,
) -> dict:
    """Bind processed groups to their hardware IDs and interleaved binary columns."""
    groups = recording.get_property("group")
    if groups is None:
        return {}
    recording_ids = [int(channel) for channel in recording.get_channel_ids()]
    by_channel = {channel: column for column, channel in enumerate(recording_ids)}
    columns = [by_channel[channel] for channel in channels]
    channel_ids = np.asarray(channels, dtype=np.int64)
    channel_groups = np.asarray(groups, dtype=np.int64)[columns]
    # Recorded probe and shank identifiers are copied from the effective chanMap.
    # A recording-wide group does not require geometry, so unknown IDs are -1.
    probes = recording.get_property("artifact_group_probe")
    shanks = recording.get_property("artifact_shank_id")
    unknown = np.full(len(recording_ids), -1, dtype=np.int64)
    identity = tuple(range(len(recording_ids)))
    raw_layouts = list(dict.fromkeys(
        identity if selection is None else tuple(selection)
        for selection in (raw_channel_selections or [None])
    ))
    return {
        "group_mode": mode,
        "recording_channel_ids0": np.asarray(recording_ids, dtype=np.int64),
        "channel_ids0": channel_ids,
        "channel_group_ids": channel_groups,
        "display_scope": {
            "version": 1,
            "scope_type": mode,
            "interval_groups": "all_listed_groups" if shared_intervals else "group_id",
            "recording_channel_id_base": 0,
            "dat_column_index_base": 0,
            "group_ids": channel_groups,
            "recording_channel_ids": channel_ids,
            "probe_ids": np.asarray(probes if probes is not None else unknown, dtype=np.int64)[columns],
            "shank_ids": np.asarray(shanks if shanks is not None else unknown, dtype=np.int64)[columns],
            "dat_columns": np.asarray(columns, dtype=np.int64),
            # Each row maps the final DAT columns (in order) to original acquisition columns.
            "raw_dat_columns_by_layout": np.asarray(raw_layouts, dtype=np.int64),
        },
    }


def _artifact_windows_from_peaks(
    peaks_sec: np.ndarray,
    *,
    ms_before: float,
    ms_after: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    peaks = np.asarray(peaks_sec, dtype=np.float64).reshape(-1)
    if peaks.size == 0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    before_s = float(ms_before) / 1000.0
    after_s = float(ms_after) / 1000.0
    starts = np.maximum(peaks - before_s, 0.0)
    ends = peaks + after_s
    timestamps = np.column_stack((starts, ends))
    duration = ends - starts
    return timestamps, peaks, duration


def _load_artifact_event_peaks_sec(event_path: Path, struct_name: str) -> np.ndarray:
    loaded = loadmat(event_path, simplify_cells=True)
    event_struct = loaded.get(struct_name)
    if not isinstance(event_struct, dict):
        raise ValueError(f"Invalid {struct_name} structure in {event_path}")
    peaks = event_struct.get("peaks")
    if peaks is None:
        raise ValueError(f"{struct_name}.peaks is missing in {event_path}")
    peaks_sec = np.asarray(peaks, dtype=np.float64).reshape(-1)
    return peaks_sec[np.isfinite(peaks_sec)]


def _load_highamp_frames_by_group(
    event_path: Path,
    *,
    sampling_frequency: float,
    group_mode: str,
) -> dict[int, list[int]]:
    loaded = loadmat(event_path, simplify_cells=True)
    event_struct = loaded.get("artifactHigh")
    if not isinstance(event_struct, dict):
        raise ValueError(f"Invalid artifactHigh structure in {event_path}")

    peaks = event_struct.get("peaks")
    if peaks is None:
        raise ValueError(f"artifactHigh.peaks is missing in {event_path}")
    peaks_sec = np.asarray(peaks, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(peaks_sec)
    frames = np.rint(peaks_sec[finite_mask] * float(sampling_frequency)).astype(np.int64)

    if group_mode == "all":
        return {0: np.unique(frames).astype(int).tolist()}

    group_ids = event_struct.get("group_id")
    if group_ids is None:
        raise ValueError(
            f"artifactHigh.group_id is missing in {event_path}; cannot reuse grouped "
            f"artifact events for artifact_highamp_group_mode='{group_mode}'."
        )
    group_ids_arr = np.asarray(group_ids).reshape(-1)
    if group_ids_arr.size != peaks_sec.size:
        raise ValueError(
            f"artifactHigh.group_id length ({group_ids_arr.size}) does not match "
            f"artifactHigh.peaks length ({peaks_sec.size}) in {event_path}."
        )
    group_ids_arr = group_ids_arr[finite_mask].astype(np.int64)

    by_group: dict[int, list[int]] = {}
    for gid in np.unique(group_ids_arr):
        by_group[int(gid)] = np.unique(frames[group_ids_arr == gid]).astype(int).tolist()
    return by_group


def _load_highamp_intervals_by_group(
    event_path: Path, *, sampling_frequency: float, group_mode: str
) -> dict[int, np.ndarray]:
    event_struct = loadmat(event_path, simplify_cells=True).get("artifactHigh")
    if not isinstance(event_struct, dict) or "timestamps" not in event_struct:
        raise ValueError(f"Invalid artifactHigh intervals in {event_path}")
    timestamps = np.asarray(event_struct["timestamps"], dtype=np.float64).reshape(-1, 2)
    if not np.all(np.isfinite(timestamps)):
        raise ValueError(f"Non-finite artifactHigh intervals in {event_path}")
    intervals = np.rint(timestamps * sampling_frequency).astype(np.int64)
    if group_mode == "all":
        return {0: intervals}
    group_ids = np.asarray(event_struct.get("group_id", []), dtype=np.int64).reshape(-1)
    if len(group_ids) != len(intervals):
        raise ValueError(f"artifactHigh.group_id length does not match intervals in {event_path}")
    return {int(gid): intervals[group_ids == gid] for gid in np.unique(group_ids)}


def run_preprocess_session(
    config: PreprocessConfig, *, sorter_for_disk_check: str | None = None,
    session_products_only: bool = False, refresh_metadata: bool = False, progress=None,
) -> PreprocessResult:
    if session_products_only:
        # Independent session / LFP work never rewrites the spike run or its inventory.
        if sorter_for_disk_check:
            raise ValueError("A standalone session job cannot include sorting.")
        config = replace(
            config, save_concatenated_dat=False, save_raw=False, do_preprocess=False,
            artifact_ttl_group_mode="none", artifact_highamp_group_mode="none",
            sorter=None, save_manifest_json=False, export_intermediate_dat=False,
        )
    replace_metadata = config.overwrite and (not session_products_only or refresh_metadata)
    step_idx = 0
    total_steps = 17

    def _step(label: str) -> None:
        nonlocal step_idx
        step_idx += 1
        print(f"[Step {step_idx}/{total_steps}] {label}")

    valid_modes = {"none", "all", "probe", "shank"}
    ttl_group_mode = str(config.artifact_ttl_group_mode).lower()
    highamp_group_mode = str(config.artifact_highamp_group_mode).lower()
    if ttl_group_mode not in valid_modes:
        raise ValueError(
            f"artifact_ttl_group_mode must be one of {sorted(valid_modes)}. Got: {config.artifact_ttl_group_mode}"
        )
    if highamp_group_mode not in valid_modes:
        raise ValueError(
            "artifact_highamp_group_mode must be one of "
            f"{sorted(valid_modes)}. Got: {config.artifact_highamp_group_mode}"
        )

    ttl_artifact_enabled = ttl_group_mode != "none"
    highamp_artifact_enabled = highamp_group_mode != "none"
    highamp_n_jobs = _resolve_highamp_n_jobs(config)

    _step("Make session metafile context")
    basepath, basename = resolve_basepath_and_basename(config.basepath)
    output_dir = resolve_local_output_dir(basepath, basename, config)
    from .segments import describe_segments, validate_dat_mode
    from .transfer import reusable_dat_files

    if session_products_only:
        from .behavior_output import require_local
        from .paths import require_separate_paths

        require_local(output_dir)
        require_separate_paths(output_dir, basepath)
    else:
        validate_dat_mode(config, output_dir, basename, sorter_for_disk_check)
    # Persistent workers carry their own inventory. Direct runs publish the
    # same evidence via the legacy manifest.
    reused_dat = reusable_dat_files(output_dir, basename, config.overwrite) if config.save_manifest_json else None
    subsession_paths = discover_subsessions(
        basepath=basepath, sort_files=config.sort_files, alt_sort=config.alt_sort,
        ignore_folders=config.ignore_folders, subsession_order=config.subsession_order,
        subsession_exclusions=config.subsession_exclusions,
        subsession_order_is_default=config.subsession_order_is_default,
    )
    if not subsession_paths:
        raise FileNotFoundError(f"No subsession dat files found under {basepath}")
    # NP receipts determine the actual stream width/rate before XML is read.
    np_recordings = session_recordings(subsession_paths) if has_wildx_np_marker(basepath) else []
    if np_recordings:
        if config.analog_inputs:
            raise ValueError("WILDX analog inputs require the dedicated IMU reader. Disable analog export.")
        if config.artifact_ttl_group_mode != "none" or config.artifact_highamp_group_mode != "none":
            raise ValueError("WILD-NP artifact interpolation requires a separate segment-aware adapter; disable artifact removal")
        if config.state_score:
            raise ValueError("WILDX NP state scoring requires verified AP/LF time alignment")
        if np.dtype(config.dtype) != np.dtype("int16"):
            raise ValueError("WILDX NP output currently requires INT16 storage")
        xml_path, np_chanmap = prepare_session_metadata(
            np_recordings, output_dir=output_dir, basename=basename,
            reject_channels=config.reject_channels, overwrite=replace_metadata,
            source_basepath=basepath, ignore_folders=config.ignore_folders, lfp_fs=config.lfp_fs,
            probe_assignments=config.probe_assignments)
        config = replace(config, xml_path=xml_path, chanmap_mat_path=np_chanmap,
                         dtype="int16", gain_to_uV=nominal_gain_to_uV(np_recordings[0], "ap"),
                         offset_to_uV=0.,
                         sorter_partition_mode="probe")
        print(f"Detected acquisition: wildx_np; {np_recordings[0].num_channels} saved columns; "
              f"AP {np_recordings[0].sampling_frequency:g} Hz; nominal gain {config.gain_to_uV:g} uV/count")

    xml_path = ensure_xml(
        basepath,
        output_dir,
        basename,
        explicit_xml_path=config.xml_path,
        overwrite=replace_metadata,
    )
    rhd_path = None if np_recordings else ensure_rhd(
        basepath,
        output_dir,
        basename,
        use_first_child_match=bool(config.rhd_use_first_child_match),
        overwrite=replace_metadata,
        subsession_paths=subsession_paths if config.subsession_order and not config.subsession_order_is_default else None,
    )
    xml_meta = load_xml_metadata(xml_path)
    session_xml_meta = load_session_xml_metadata(xml_path)
    intan_header = None
    if rhd_path is not None and rhd_path.exists():
        try:
            intan_header = read_intan_rhd_header(rhd_path)
        except Exception as exc:
            print(f"Warning: failed to parse info.rhd ({rhd_path}): {exc}")

    _step("Discover input recordings")
    print("Subsession file order:")
    for idx, path in enumerate(subsession_paths, start=1):
        try:
            display_path = path.relative_to(basepath)
        except Exception:
            display_path = path
        print(f"  [{idx}] {display_path}")
    catalog = build_acquisition_catalog(
        amplifier_paths=subsession_paths,
        n_amplifier_channels=int(xml_meta.n_channels),
        dtype=config.dtype,
        intan_header=intan_header,
    )
    source_subsession_paths = [path.resolve() for path in catalog.amplifier_paths]
    if reused_dat is not None:
        manifest_path = output_dir / "preprocessSession_manifest.json"
        if manifest_path.is_file():
            inventory = json.loads(manifest_path.read_text(encoding="utf-8"))
            recorded_sources = inventory.get("source_subsession_paths")
            if recorded_sources is not None or (basepath / "multi_day_manifest.json").is_file():
                previous = [Path(path) for path in (recorded_sources or inventory.get("subsession_paths", []))]
            else:
                previous = [Path(path).resolve() for path in inventory.get("subsession_paths", [])]
            if previous != source_subsession_paths:
                raise ValueError("Existing DATs use a different subsession selection or order. Use Overwrite or a new output.")
        elif config.subsession_order:
            raise ValueError("Cannot verify the subsession order of existing DATs. Use Overwrite or a new output.")
    print_catalog_summary(catalog)
    catalog_source_types = _catalog_source_types(catalog)
    source_ephys_rates = _catalog_aligned_optional_values(
        catalog, "ephys_sampling_frequencies_by_subsession"
    )
    openephys_ttl_paths, openephys_sample_counts = _catalog_openephys_ttl_inputs(
        catalog,
        catalog_source_types,
    )
    if (
        any(source_type == "openephys" for source_type in catalog_source_types)
        and catalog.source_type != "openephys"
        and catalog.sampling_frequency is not None
        and not np.isclose(float(catalog.sampling_frequency), float(xml_meta.sr))
    ):
        raise ValueError(
            "Mixed Intan/Open Ephys recordings must share the XML sampling rate: "
            f"xml={xml_meta.sr}, openephys={catalog.sampling_frequency}"
        )

    # Neurocode-compatible behavior: Intan uses XML-derived amplifier metadata.
    if catalog.source_type in {"openephys", "wildx_np"}:
        effective_sr = float(catalog.sampling_frequency if catalog.sampling_frequency is not None else xml_meta.sr)
        effective_n_channels = int(catalog.amplifier_channels)
        digital_sr = effective_sr
    else:
        effective_sr = float(xml_meta.sr)
        effective_n_channels = int(xml_meta.n_channels)
        digital_sr = effective_sr
        if intan_header is not None:
            digital_sr = float(intan_header.board_dig_in_sample_rate)

    if source_ephys_rates is not None:
        mismatched_rates = [
            (catalog.subsession_names[idx], float(rate))
            for idx, rate in enumerate(source_ephys_rates)
            if rate is not None and not np.isclose(float(rate), effective_sr)
        ]
        if mismatched_rates:
            raise ValueError(
                "Recording sampling frequency disagrees with the XML/common timebase: "
                f"expected={effective_sr}, sources={mismatched_rates}"
            )

    intan_analog_sr = (
        float(intan_header.board_adc_sample_rate)
        if intan_header is not None
        else effective_sr
    )
    # WILD merged analogin.dat has its own fixed 1250 Hz timebase.  When WILD
    # and another acquisition type are mixed, normalize every analog epoch to
    # this rate before concatenation.
    analog_sr = 1250.0 if "wild" in catalog_source_types else (
        effective_sr if catalog.source_type == "openephys" else intan_analog_sr
    )

    # Discover only the selected inputs before admitting large output writes.
    # Persistent Runs execute sorting separately, but must reserve its space
    # here so preprocessing cannot consume the room needed by KiloSort.
    from .disk_space import preprocess_space_components, require_disk_space

    require_disk_space(
        output_dir,
        preprocess_space_components(
            config, catalog, output_dir=output_dir, basename=basename,
            n_channels=effective_n_channels, sampling_frequency=effective_sr,
            analog_sampling_frequency=analog_sr,
            sorter=sorter_for_disk_check or config.sorter,
        ),
        stage="Preprocessing",
    )

    _step("Build merge points")
    merge_data = catalog_mergepoints(catalog, effective_sr, dtype=config.dtype, np_recordings=np_recordings)
    ephys_channel_indices_by_subsession = getattr(catalog, "ephys_channel_indices_by_subsession", None)
    if not ephys_channel_indices_by_subsession:
        ephys_channel_indices_by_subsession = None
    recordings = load_subsession_recordings(
        dat_paths=catalog.amplifier_paths,
        sampling_frequency=effective_sr,
        num_channels=effective_n_channels,
        dtype=config.dtype,
        gain_to_uV=config.gain_to_uV,
        offset_to_uV=config.offset_to_uV,
        recording_paths=catalog.recording_paths,
        recording_stream_names=catalog.recording_stream_names,
        ephys_channel_indices_by_subsession=ephys_channel_indices_by_subsession,
    )
    segments = None
    if not np_recordings and np.dtype(config.dtype) == np.dtype("<i2"):
        segments = describe_segments(catalog, merge_data, effective_sr, effective_n_channels, recordings)
    mergepoints_path = output_dir / f"{basename}.MergePoints.events.mat"
    save_mergepoints_events_mat(mergepoints_path, merge_data, overwrite=replace_metadata)

    ttl_channel_0based: int | None = None
    if ttl_artifact_enabled:
        if config.artifact_TTL_channel is None:
            raise ValueError(
                "artifact_ttl_group_mode != 'none' requires artifact_TTL_channel to be specified."
            )
        ttl_channel_0based = _normalize_artifact_ttl_channel(config.artifact_TTL_channel)

    # Build sidecar dat/events early so TTL artifact removal can reuse digitalIn.events.mat
    # instead of re-parsing digitalin binary separately.
    _step("Prepare sidecar dat files")
    intermediate_dat_paths: dict[str, Path] = {}
    if not np_recordings and (config.export_intermediate_dat or config.analog_inputs):
        analog_ch = (
            int(catalog.board_adc_channels)
            if int(catalog.board_adc_channels) > 0
            else 1
        )
        analog_sidecar_paths = _catalog_analogin_source_paths(catalog)
        analog_source_num_channels = _catalog_analogin_source_num_channels(catalog, catalog_source_types)
        analog_source_channel_indices = _catalog_analogin_channel_indices(catalog, catalog_source_types)
        analog_destination_channel_indices = _catalog_analogin_destination_indices(catalog)
        analog_source_sample_counts = _catalog_analogin_source_sample_counts(catalog)
        analog_source_sampling_frequencies = _catalog_analogin_source_sampling_frequencies(
            catalog,
            catalog_source_types,
            intan_sampling_frequency=intan_analog_sr,
        )
        analog_output_sample_counts = _analog_output_sample_counts(
            catalog,
            catalog_source_types,
            analog_source_sample_counts,
            ephys_sampling_frequency=effective_sr,
            analog_sampling_frequency=analog_sr,
        )
        analog_concat = write_concatenated_dat_analogin(
            dat_paths=analog_sidecar_paths,
            output_dat_path=output_dir / "analogin.dat",
            sampling_frequency=analog_sr,
            num_channels=analog_ch,
            overwrite=config.overwrite,
            job_kwargs=config.job_kwargs,
            sample_counts=analog_output_sample_counts,
            source_sample_counts=analog_source_sample_counts,
            source_sampling_frequencies=analog_source_sampling_frequencies,
            source_num_channels=analog_source_num_channels,
            source_channel_indices=analog_source_channel_indices,
            destination_channel_indices=analog_destination_channel_indices,
        )
        if analog_concat is not None:
            intermediate_dat_paths["analogin"] = analog_concat

    if not np_recordings and (config.export_intermediate_dat or config.digital_inputs or ttl_artifact_enabled):
        digital_word_ch = (
            int(catalog.board_digital_word_channels)
            if int(catalog.board_digital_word_channels) > 0
            else 1
        )
        digital_sidecar_paths = [
            (p.parent / "digitalin.dat") if (p.parent / "digitalin.dat").exists() else None
            for p in catalog.amplifier_paths
        ]
        digital_concat = write_concatenated_dat_digitalin(
            dat_paths=digital_sidecar_paths,
            output_dat_path=output_dir / "digitalin.dat",
            sampling_frequency=digital_sr,
            num_channels=digital_word_ch,
            overwrite=config.overwrite,
            job_kwargs=config.job_kwargs,
            sample_counts=catalog.sample_counts,
        )
        if digital_concat is not None:
            intermediate_dat_paths["digitalin"] = digital_concat

    if config.export_intermediate_dat:
        sidecar_paths = materialize_intermediate_dat(
            output_dir=output_dir,
            basename=basename,
            analogin_paths=[],
            digitalin_paths=[],
            auxiliary_paths=catalog.auxiliary_paths,
            supply_paths=catalog.supply_paths,
            time_paths=catalog.time_paths,
            sample_counts=catalog.sample_counts,
            overwrite=config.overwrite,
        )
        intermediate_dat_paths.update(sidecar_paths)

    analog_num_channels = (
        int(catalog.board_adc_channels)
        if int(catalog.board_adc_channels) > 0
        else 1
    )
    digital_word_channels = (
        int(catalog.board_digital_word_channels)
        if int(catalog.board_digital_word_channels) > 0
        else 1
    )
    digital_inputs_for_export = not np_recordings and bool(config.digital_inputs or ttl_artifact_enabled)
    # An explicit digital export includes every line even when one is also used for artifacts.
    digital_channels_for_export = (
        [ttl_channel_0based] if ttl_channel_0based is not None and not config.digital_inputs else None
    )

    camera_fps_by_epoch = None
    if config.analog_inputs and config.camera_sync_auto:
        camera_fps_by_epoch = [
            _read_video_fps(_find_video_file(basepath / name)) or config.camera_fps
            for idx, name in enumerate(catalog.subsession_names)
            if catalog_source_types[idx] == "openephys" and catalog.source_adc_channels[idx] > 0
        ]
    _step("Export analog/digital events")
    analog_event_paths, digital_event_paths = export_analog_digital_events(
        output_dir=output_dir,
        basename=basename,
        analog_inputs=config.analog_inputs,
        analog_channels=None,
        analog_num_channels=analog_num_channels,
        analog_active_channels_1based=(
            [int(ch) + 1 for ch in catalog.board_adc_native_orders]
            if catalog.board_adc_native_orders
            else None
        ),
        digital_inputs=digital_inputs_for_export,
        digital_channels=digital_channels_for_export,
        digital_word_channels=digital_word_channels,
        digital_active_channels_1based=(
            [int(ch) + 1 for ch in catalog.board_digital_input_native_orders]
            if catalog.board_digital_input_native_orders
            else None
        ),
        sr=effective_sr,
        analog_sr=analog_sr,
        digital_sr=digital_sr,
        analog_dat_path=intermediate_dat_paths.get("analogin"),
        digital_dat_path=intermediate_dat_paths.get("digitalin"),
        merge_timestamps_sec=merge_data.timestamps_sec,
        overwrite=config.overwrite,
        openephys_ttl_paths=openephys_ttl_paths,
        openephys_sample_counts=openephys_sample_counts,
        openephys_adc_epochs=(
            _openephys_adc_epochs(catalog, analog_output_sample_counts)
            if config.analog_inputs and any(t == "openephys" for t in catalog_source_types)
            else None
        ),
        camera_adc_channel=config.camera_adc_channel,
        camera_sync_auto=config.camera_sync_auto, camera_fps=config.camera_fps,
        camera_pulses_delta_range=config.camera_pulses_delta_range,
        camera_fps_by_epoch=camera_fps_by_epoch,
    )
    if np_recordings and config.digital_inputs:
        from .gpio import prepare_gpio

        if prepare_gpio(basepath, output_dir, basename, save=True, overwrite=config.overwrite,
                        require_local=True) is None:
            raise ValueError("Missing WILDX recording order for digital export")
        digital_event_paths = [output_dir / "digitalIn.events.mat"]

    _step("Load and concatenate amplifier dat")
    effective_chanmap_mat_path, reject_channel_remap = _prepare_effective_chanmap_for_final_channel_space(
        chanmap_mat_path=config.chanmap_mat_path,
        output_dir=output_dir,
        final_num_channels=effective_n_channels,
        ephys_channel_indices_by_subsession=ephys_channel_indices_by_subsession,
        overwrite=replace_metadata,
        basename=basename,
    )
    recording_concat = concatenate_recordings_si(recordings)

    _step("Save raw dat (optional)")
    raw_dat_path: Path | None = None
    if config.save_raw:
        raw_dat_path = output_dir / f"{basename}_raw.dat"
        write_concatenated_dat(
            recording=recording_concat,
            output_dat_path=raw_dat_path,
            dtype=config.dtype,
            overwrite=config.overwrite,
            job_kwargs=config.job_kwargs,
        )

    recording_base = recording_concat
    if raw_dat_path is not None:
        recording_base = load_binary_recording(
            dat_path=raw_dat_path,
            sampling_frequency=effective_sr,
            num_channels=effective_n_channels,
            dtype=config.dtype,
            gain_to_uV=config.gain_to_uV,
            offset_to_uV=config.offset_to_uV,
        )

    _step("Attach probe and mark bad channels")
    manual_reject_channels_0based = _normalize_reject_channels_for_final_channel_space(
        config.reject_channels,
        reject_channel_remap,
    )
    xml_rejected = set(xml_meta.skipped_channels_0based)
    if session_xml_meta.spike_groups_0based:
        included = {ch for group in session_xml_meta.spike_groups_0based for ch in group}
        xml_rejected.update(set(range(int(xml_meta.n_channels))) - included)
    xml_rejected_final = _normalize_reject_channels_for_final_channel_space(
        sorted(xml_rejected), reject_channel_remap)
    if np_recordings:
        recording_base.annotate(recording_format="wildx_np",
                                wildx_np_sample_counts=[r.sample_count for r in np_recordings])
    recording_raw, bad_0, bad_1 = attach_probe_and_remove_bad_channels(
        recording=recording_base,
        chanmap_mat_path=effective_chanmap_mat_path,
        reject_channels_0based=sorted(set(manual_reject_channels_0based + xml_rejected_final)),
    )

    if list(recording_raw.get_channel_ids()) != list(recording_base.get_channel_ids()):
        raise ValueError("Preprocessing requires geometry for every binary column; a partial chanMap would change the saved dat layout")

    if hasattr(recording_raw, "get_channel_ids"):
        channel_ids_for_processing = [int(ch) for ch in recording_raw.get_channel_ids()]
    else:
        channel_ids_for_processing = list(range(effective_n_channels))

    excluded = set(bad_0)
    good_columns = [i for i, ch in enumerate(channel_ids_for_processing) if ch not in excluded]
    good_channels_0based = [channel_ids_for_processing[i] for i in good_columns]
    recording_preprocessed = recording_raw
    artifact_ttl_timestamps_sec = np.empty(0, dtype=np.float64)
    artifact_high_timestamps_sec = np.empty(0, dtype=np.float64)
    artifact_high_group_ids = np.empty(0, dtype=np.int64)
    _step("Run CMR preprocess (optional)")
    existing_high_events_path = output_dir / f"{basename}.artifactHigh.events.mat"
    reuse_high_events = highamp_artifact_enabled and existing_high_events_path.exists() and not config.overwrite
    # A common reference requests the full bandpass window for each good-column
    # run. Without a reference, filtering the runs separately limits peak memory.
    filter_in_highamp = (
        highamp_artifact_enabled
        and not (ttl_artifact_enabled or reuse_high_events)
        and str(config.reference).strip().lower() in {"local", "global"}
        and len(good_columns) > 1
        and good_columns[-1] - good_columns[0] + 1 > len(good_columns)
    )
    if config.do_preprocess and (config.save_concatenated_dat or ttl_artifact_enabled or highamp_artifact_enabled):
        filter_options = dict(
            bandpass_min_hz=config.bandpass_min_hz,
            bandpass_max_hz=config.bandpass_max_hz,
            reference=config.reference,
            local_radius_um=config.local_radius_um,
        )
        if filter_in_highamp:
            # Assign groups on a separate full-width view before selecting good
            # channels so even a completely excluded shank retains its ID slot.
            recording_preprocessed = select_recording_channels(recording_raw, channel_ids_for_processing)
        elif hasattr(recording_raw, "get_channel_ids"):
            recording_preprocessed = preprocess_selected_channels_preserve_shape(
                recording_raw=recording_raw,
                selected_channel_ids=good_channels_0based,
                **filter_options,
            )
        else:
            recording_preprocessed = apply_preprocessing(recording_raw=recording_raw, **filter_options)
    if (ttl_artifact_enabled or highamp_artifact_enabled) and not config.do_preprocess:
        raise ValueError(
            "Artifact removal requires CMR output. Set do_preprocess=True when "
            "artifact_ttl_group_mode or artifact_highamp_group_mode is not 'none'."
        )
    _step("Run TTL artifact removal (optional)")
    if ttl_artifact_enabled:
        existing_ttl_events_path = output_dir / f"{basename}.artifactTTL.events.mat"
        if existing_ttl_events_path.exists() and not config.overwrite:
            print(f"Reusing TTL artifact events and applying removal: {existing_ttl_events_path}")
            ttl_peaks_sec = _load_artifact_event_peaks_sec(existing_ttl_events_path, "artifactTTL")
            if ttl_peaks_sec.size == 0:
                raise ValueError(
                    "artifact_ttl_group_mode != 'none' but existing artifactTTL.events.mat "
                    f"contains no peaks: {existing_ttl_events_path}"
                )
            artifact_ttl_timestamps_sec = np.unique(ttl_peaks_sec.astype(np.float64))
            artifact_ttl = np.unique(
                np.rint(artifact_ttl_timestamps_sec * float(effective_sr)).astype(np.int64)
            ).tolist()

            recording_for_ttl = apply_artifact_group_mode(
                recording_preprocessed,
                chanmap_mat_path=effective_chanmap_mat_path,
                mode=ttl_group_mode,
            )

            recording_preprocessed = apply_transform_to_selected_channels_preserve_shape(
                recording_raw=recording_for_ttl,
                selected_channel_ids=good_channels_0based,
                transform_fn=lambda rec_sel: remove_artifacts(
                    recording_in=rec_sel,
                    artifact_per_group=artifact_ttl,
                    by_group=(ttl_group_mode != "all"),
                    ms_before=config.artifact_TTL_ms_before,
                    ms_after=config.artifact_TTL_ms_after,
                    mode=config.artifact_TTL_mode,
                )[0],
            )
            intermediate_dat_paths["artifact_ttl_events"] = existing_ttl_events_path
        else:
            ttl_events_path = next((p for p in digital_event_paths if "digitalIn.events.mat" in p.name), None)
            if ttl_events_path is None:
                raise ValueError(
                    "artifact_ttl_group_mode != 'none' but digitalIn.events.mat was not generated. "
                    "Check digitalin availability and TTL channel settings."
                )
            loaded_digital = loadmat(ttl_events_path, simplify_cells=True)
            digital_in = loaded_digital.get("digitalIn")
            if not isinstance(digital_in, dict):
                raise ValueError(f"Invalid digitalIn structure in {ttl_events_path}")

            timestamps_on = digital_in.get("timestampsOn")
            if timestamps_on is None:
                raise ValueError(f"timestampsOn is missing in {ttl_events_path}")
            timestamps_off = digital_in.get("timestampsOff")
            if ttl_channel_0based is None:
                raise ValueError("Internal error: TTL channel was not initialized.")

            ttl_ch_1based = int(ttl_channel_0based) + 1
            try:
                ttl_sec_on = np.asarray(timestamps_on[ttl_ch_1based - 1], dtype=np.float64).reshape(-1)
            except Exception as exc:
                raise ValueError(
                    f"Failed to read timestampsOn for TTL channel {ttl_ch_1based} from {ttl_events_path}"
                ) from exc
            ttl_sec = ttl_sec_on[np.isfinite(ttl_sec_on)]
            source_label = "digitalIn.timestampsOn"
            if config.artifact_TTL_include_offset:
                if timestamps_off is None:
                    raise ValueError(
                        "artifact_TTL_include_offset=True but timestampsOff is missing in "
                        f"{ttl_events_path}."
                    )
                try:
                    ttl_sec_off = np.asarray(timestamps_off[ttl_ch_1based - 1], dtype=np.float64).reshape(-1)
                except Exception as exc:
                    raise ValueError(
                        f"Failed to read timestampsOff for TTL channel {ttl_ch_1based} from {ttl_events_path}"
                    ) from exc
                if not np.isfinite(ttl_sec_off).any():
                    raise ValueError("This TTL line has no recorded falling edges. Disable offset removal.")
                ttl_sec = np.concatenate((ttl_sec, ttl_sec_off[np.isfinite(ttl_sec_off)])).astype(
                    np.float64, copy=False
                )
                source_label = "digitalIn.timestampsOn+timestampsOff"
            if ttl_sec.size == 0:
                raise ValueError(
                    "artifact_ttl_group_mode != 'none' but no TTL events were detected for "
                    f"artifact_TTL_channel={ttl_channel_0based} "
                    f"(include_offset={bool(config.artifact_TTL_include_offset)})."
                )
            artifact_ttl_timestamps_sec = np.unique(ttl_sec.astype(np.float64))
            artifact_ttl = np.unique(np.rint(ttl_sec * float(effective_sr)).astype(np.int64)).tolist()

            recording_for_ttl = apply_artifact_group_mode(
                recording_preprocessed,
                chanmap_mat_path=effective_chanmap_mat_path,
                mode=ttl_group_mode,
            )

            recording_preprocessed = apply_transform_to_selected_channels_preserve_shape(
                recording_raw=recording_for_ttl,
                selected_channel_ids=good_channels_0based,
                transform_fn=lambda rec_sel: remove_artifacts(
                    recording_in=rec_sel,
                    artifact_per_group=artifact_ttl,
                    by_group=(ttl_group_mode != "all"),
                    ms_before=config.artifact_TTL_ms_before,
                    ms_after=config.artifact_TTL_ms_after,
                    mode=config.artifact_TTL_mode,
                )[0],
            )
            ttl_timestamps, ttl_peaks, ttl_duration_sec = _artifact_windows_from_peaks(
                artifact_ttl_timestamps_sec,
                ms_before=config.artifact_TTL_ms_before,
                ms_after=config.artifact_TTL_ms_after,
            )
            ttl_events_path = _save_artifact_events_mat(
                output_path=output_dir / f"{basename}.artifactTTL.events.mat",
                struct_name="artifactTTL",
                timestamps_sec=ttl_timestamps,
                peaks_sec=ttl_peaks,
                duration_sec=ttl_duration_sec,
                extra_fields={
                    "channel": float(int(ttl_ch_1based)),
                    "source": source_label,
                    **_artifact_display_scope(
                        recording_for_ttl, good_channels_0based, ttl_group_mode,
                        ephys_channel_indices_by_subsession, shared_intervals=True,
                    ),
                },
            )
            intermediate_dat_paths["artifact_ttl_events"] = ttl_events_path

    _step("Run high-amplitude artifact removal (optional)")
    if highamp_artifact_enabled:
        if reuse_high_events:
            print(f"Reusing high-amplitude artifact events and applying removal: {existing_high_events_path}")
            event_struct = loadmat(existing_high_events_path, simplify_cells=True).get("artifactHigh")
            if not isinstance(event_struct, dict):
                raise ValueError(f"Invalid artifactHigh structure in {existing_high_events_path}")
            stored_merge_intervals = bool(
                np.asarray(event_struct.get("merged_intervals", False)).reshape(-1)[0]
            )
            if stored_merge_intervals != config.highamp_merge_intervals:
                raise ValueError(
                    "Existing artifactHigh.events.mat uses a different interval-merging setting. "
                    "Set overwrite=True to regenerate it."
                )
            if config.highamp_merge_intervals:
                highamp_events_by_group = _load_highamp_intervals_by_group(
                    existing_high_events_path,
                    sampling_frequency=effective_sr,
                    group_mode=highamp_group_mode,
                )
                has_events = any(len(intervals) for intervals in highamp_events_by_group.values())
            else:
                highamp_events_by_group = _load_highamp_frames_by_group(
                    existing_high_events_path,
                    sampling_frequency=effective_sr,
                    group_mode=highamp_group_mode,
                )
                has_events = any(len(frames) for frames in highamp_events_by_group.values())
            if not has_events:
                raise ValueError(f"Existing artifactHigh.events.mat contains no events: {existing_high_events_path}")

            recording_for_highamp = apply_artifact_group_mode(
                recording_preprocessed,
                chanmap_mat_path=effective_chanmap_mat_path,
                mode=highamp_group_mode,
            )

            recording_preprocessed = apply_transform_to_selected_channels_preserve_shape(
                recording_raw=recording_for_highamp,
                selected_channel_ids=good_channels_0based,
                transform_fn=lambda rec_sel: remove_artifacts(
                    recording_in=rec_sel,
                    artifact_per_group=highamp_events_by_group,
                    by_group=(highamp_group_mode != "all"),
                    ms_before=config.highamp_ms_before,
                    ms_after=config.highamp_ms_after,
                    mode=config.highamp_mode,
                    use_intervals=config.highamp_merge_intervals,
                )[0],
            )
            intermediate_dat_paths["artifact_high_events"] = existing_high_events_path
        else:
            highamp_frames_by_group: dict[int, list[int]] = {}
            highamp_intervals_by_group: dict[int, np.ndarray] = {}

            recording_for_highamp = apply_artifact_group_mode(
                recording_preprocessed,
                chanmap_mat_path=effective_chanmap_mat_path,
                mode=highamp_group_mode,
            )

            def _apply_highamp_artifacts(rec_sel):
                if filter_in_highamp:
                    raw_offsets = rec_sel.get_channel_offsets()
                    rec_sel = apply_preprocessing(recording_raw=rec_sel, **filter_options)
                    # SI resets filtered offsets to integer zero. Preserve the
                    # dtype promotion from the original merge with raw columns.
                    if raw_offsets is not None:
                        offsets = rec_sel.get_channel_offsets()
                        rec_sel.set_channel_offsets(offsets.astype(np.result_type(offsets, raw_offsets), copy=False))
                detected = detect_high_amplitude_artifacts(
                    rec_sel,
                    by_group=(highamp_group_mode != "all"),
                    estimate_windows=config.highamp_estimate_windows,
                    estimate_window_s=config.highamp_estimate_window_s,
                    threshold_sigma=config.highamp_threshold_sigma,
                    seed=config.highamp_seed,
                    chunk_s=config.highamp_chunk_s,
                    dead_time_ms=config.highamp_dead_time_ms,
                    n_jobs=highamp_n_jobs,
                )
                for gid, frames in detected.items():
                    highamp_frames_by_group[int(gid)] = [int(x) for x in frames]
                    if config.highamp_merge_intervals:
                        highamp_intervals_by_group[int(gid)] = merge_trigger_windows(
                            frames,
                            sampling_frequency=effective_sr,
                            num_samples=rec_sel.get_total_samples(),
                            ms_before=config.highamp_ms_before,
                            ms_after=config.highamp_ms_after,
                        )
                return remove_artifacts(
                    recording_in=rec_sel,
                    artifact_per_group=(
                        highamp_intervals_by_group if config.highamp_merge_intervals else detected
                    ),
                    by_group=(highamp_group_mode != "all"),
                    ms_before=config.highamp_ms_before,
                    ms_after=config.highamp_ms_after,
                    mode=config.highamp_mode,
                    use_intervals=config.highamp_merge_intervals,
                )[0]

            recording_preprocessed = apply_transform_to_selected_channels_preserve_shape(
                recording_raw=recording_for_highamp,
                selected_channel_ids=good_channels_0based,
                transform_fn=_apply_highamp_artifacts,
            )
            if config.highamp_merge_intervals:
                intervals_with_group = sorted(
                    (int(start), int(stop), gid)
                    for gid, intervals in highamp_intervals_by_group.items()
                    for start, stop in intervals
                )
                high_timestamps = np.asarray(
                    [(start, stop) for start, stop, _ in intervals_with_group], dtype=np.float64
                ).reshape(-1, 2) / float(effective_sr)
                artifact_high_group_ids = np.asarray(
                    [gid for _, _, gid in intervals_with_group], dtype=np.int64
                )
                high_peaks = high_timestamps.mean(axis=1)
                high_duration_sec = high_timestamps[:, 1] - high_timestamps[:, 0]
            else:
                if highamp_frames_by_group:
                    pairs = sorted(
                        (frame, gid)
                        for gid, frames in highamp_frames_by_group.items()
                        for frame in frames
                    )
                    if pairs:
                        artifact_high_frames = np.asarray([p[0] for p in pairs], dtype=np.int64)
                        artifact_high_group_ids = np.asarray([p[1] for p in pairs], dtype=np.int64)
                        artifact_high_timestamps_sec = artifact_high_frames.astype(np.float64) / float(effective_sr)
                high_timestamps, high_peaks, high_duration_sec = _artifact_windows_from_peaks(
                    artifact_high_timestamps_sec,
                    ms_before=config.highamp_ms_before,
                    ms_after=config.highamp_ms_after,
                )
            high_events_path = _save_artifact_events_mat(
                output_path=output_dir / f"{basename}.artifactHigh.events.mat",
                struct_name="artifactHigh",
                timestamps_sec=high_timestamps,
                peaks_sec=high_peaks,
                duration_sec=high_duration_sec,
                extra_fields={
                    "group_id": artifact_high_group_ids.reshape(-1, 1),
                    "source": "detect_high_amplitude_artifacts",
                    "merged_intervals": int(config.highamp_merge_intervals),
                    **_artifact_display_scope(
                        recording_for_highamp, good_channels_0based, highamp_group_mode,
                        ephys_channel_indices_by_subsession,
                    ),
                },
            )
            intermediate_dat_paths["artifact_high_events"] = high_events_path

    _step("Write final dat output (optional)")
    if config.zero_bad and bad_0 and hasattr(recording_preprocessed, "get_channel_ids"):
        recording_preprocessed = zero_selected_channels_preserve_shape(
            recording_raw=recording_preprocessed,
            selected_channel_ids=bad_0,
        )
    output_n_channels = (
        int(recording_preprocessed.get_num_channels())
        if hasattr(recording_preprocessed, "get_num_channels")
        else int(effective_n_channels)
    )
    dat_path = None
    if config.save_concatenated_dat:
        dat_path = output_dir / f"{basename}.dat"
        write_concatenated_dat(
            recording=recording_preprocessed,
            output_dat_path=dat_path,
            dtype=config.dtype,
            overwrite=config.overwrite,
            job_kwargs=config.job_kwargs,
        )

    _step("Write LFP output (optional)")
    lfp_path: Path | None = None
    if config.make_lfp:
        if progress:
            progress("LFP generation", "Checking LFP inputs")
        lfp_path = output_dir / f"{basename}.lfp"
        if np_recordings:
            write_recorded_lfp(np_recordings, output_path=lfp_path, lfp_fs=config.lfp_fs,
                               overwrite=config.overwrite, job_kwargs=config.job_kwargs, progress=progress)
            print(f"Recorded LF resampled to {config.lfp_fs:g} Hz in AP storage units; "
                  "AP/LF time alignment is unverified (see .lfp_metadata.json)")
        else:
            write_lfp(
                recording_raw=recording_base,
                lfp_path=lfp_path,
                lfp_fs=config.lfp_fs,
                dtype=config.dtype,
                overwrite=config.overwrite,
                job_kwargs=config.job_kwargs, progress=progress,
            )

    _step("Build session.mat")
    session_sr_lfp = float(config.lfp_fs) if config.make_lfp else (
        xml_meta.sr_lfp if xml_meta.sr_lfp is not None else config.lfp_fs
    )
    session_struct = build_session_struct(
        source_basepath=basepath,
        local_basepath=output_dir,
        session_basepath_mode=config.session_basepath_mode,
        basename=basename,
        dat_path=dat_path,
        dat_dtype=config.dtype,
        sr=effective_sr,
        sr_lfp=session_sr_lfp,
        n_channels=output_n_channels,
        bad_channels_1based=bad_1,
        merge_data=merge_data,
        xml_meta=session_xml_meta,
    )
    if segments is not None:
        session_struct["extracellular"].update(
            recordingSegments=segments,
            segmentedOnly=not config.save_concatenated_dat and not (
                session_products_only and (output_dir / f"{basename}.dat").is_file()
            ),
            leastSignificantBit=float(recordings[0].get_channel_gains()[0]),
        )
    if np_recordings:
        np_geometry = channel_map_data(np_recordings[0], config.reject_channels,
                                       probe_assignments=config.probe_assignments)
        session_struct["extracellular"]["chanCoords"] = {
            "x": np_geometry["xcoords"], "y": np_geometry["ycoords"],
            "layout": "custom", "source": "WILDX NP1 applied sites with configured probe x offsets"}
        session_struct["extracellular"]["leastSignificantBit"] = config.gain_to_uV
        session_struct["extracellular"]["lfpLeastSignificantBit"] = config.gain_to_uV
        session_struct["extracellular"]["sourceLfpLeastSignificantBit"] = nominal_gain_to_uV(np_recordings[0], "lfp")
        session_struct["extracellular"]["lfpApAlignmentVerified"] = False
        session_struct["extracellular"]["gainCalibrationApplied"] = False
        session_struct["extracellular"]["adcCalibrationStatus"] = "unknown from saved metadata"
        session_struct["extracellular"]["amplitudeScale"] = "nominal uV per AP storage count; derived LF uses the same units"
        session_struct["extracellular"]["adcBits"] = 10
        session_struct["extracellular"]["storageBits"] = 16
    session_mat_path = output_dir / f"{basename}.session.mat"
    save_session_mat(session_mat_path, session_struct, overwrite=replace_metadata)

    def _load_pulses_struct(paths: list[Path], basename_local: str) -> dict | None:
        pulses_candidates = [
            output_dir / f"{basename_local}.pulses.events.mat",
            *paths,
        ]
        for p in pulses_candidates:
            if not p.exists():
                continue
            if "pulses.events.mat" not in p.name:
                continue
            try:
                loaded = loadmat(p, simplify_cells=True)
            except Exception:
                continue
            pulses = loaded.get("pulses")
            if isinstance(pulses, dict):
                return pulses
        return None

    state_score_paths: list[Path] = []
    state_score_figure_paths: list[Path] = []
    _step("Run state scoring (optional)")
    if config.state_score:
        pulses_struct = _load_pulses_struct(analog_event_paths, basename)
        state_score_result = run_state_scoring(
            basepath=output_dir,
            basename=basename,
            session_struct=session_struct,
            pulses=pulses_struct,
            config=config, progress=progress,
        )
        state_score_paths = [
            state_score_result.emg_mat_path,
            state_score_result.sleepscore_lfp_mat_path,
            state_score_result.sleep_state_mat_path,
            state_score_result.sleep_state_episodes_mat_path,
        ]
        state_score_figure_paths = list(state_score_result.figure_paths)

    _step("Run spike sorter (optional)")
    result = PreprocessResult(
        basepath=basepath,
        basename=basename,
        local_output_dir=output_dir,
        dat_path=dat_path,
        lfp_path=lfp_path,
        session_mat_path=session_mat_path,
        mergepoints_mat_path=mergepoints_path,
        analog_event_paths=analog_event_paths,
        digital_event_paths=digital_event_paths,
        intermediate_dat_paths=intermediate_dat_paths,
        n_channels=output_n_channels,
        sr=effective_sr,
        sr_lfp=config.lfp_fs if config.make_lfp else None,
        bad_channels_0based=bad_0,
        bad_channels_1based=bad_1,
        subsession_paths=catalog.amplifier_paths,
        subsession_sample_counts=(
            merge_data.firstlasttimepoints_samples[:, 1].astype(int).tolist()
        ),
        sorter=None,
        sorter_output_dir=None,
        sorter_output_dirs=[],
        sorter_partition_manifest_path=None,
        state_score_paths=state_score_paths,
        state_score_figure_paths=state_score_figure_paths,
        gain_to_uV=config.gain_to_uV if np_recordings else None,
        offset_to_uV=config.offset_to_uV if np_recordings else None,
        recording_format="wildx_np" if np_recordings else ("segments" if dat_path is None else None),
    )

    if session_products_only:
        return result

    if config.sorter:
        result = run_sorting_stage(
            replace(config, chanmap_mat_path=effective_chanmap_mat_path),
            result, execute_job=execute_sorting_job,
        )

    _step("Save manifest and return")

    save_params_and_manifest(
        config=config,
        result=result,
        output_dir=output_dir,
        script_path=Path(__file__).resolve(),
        reused_dat=reused_dat,
        source_subsession_paths=source_subsession_paths,
    )
    _make_tree_world_rw(output_dir)
    return result
