from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import loadmat

from src.preprocess.io import _infer_sample_count_from_binary, build_channel_map_data, chanmap_exclusions, find_rhd_source, discover_subsessions
from src.preprocess.wildx_np import (
    has_wildx_np_marker, session_recordings, channel_map_data,
    nominal_gain_to_uV, ensure_separate_output, discover_wildx_np_recordings, verified_probe_serial,
)
from src.preprocess.paths import resolve_project_path
from src.preprocess.recording import _local_reference_channels_without_neighbors
from src.execution.models import StageName

from .config_model import (
    PipelineGuiSettings,
    REPO_ROOT,
    RunMode,
    postprocess_output_folder_for_sorting,
)


@dataclass(frozen=True)
class CheckResult:
    label: str
    status: str
    detail: str

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _check_path(label: str, path: Path | None, *, must_be_dir: bool = False) -> CheckResult:
    if path is None:
        return CheckResult(label, "error", "not set")
    if not path.exists():
        return CheckResult(label, "error", f"not found: {path}")
    if must_be_dir and not path.is_dir():
        return CheckResult(label, "error", f"not a directory: {path}")
    return CheckResult(label, "ok", str(path))


def _chanmap_bad_channel_check(settings: PipelineGuiSettings, chanmap_path: Path) -> CheckResult:
    try:
        _, chanmap_bad, xml_bad = chanmap_exclusions(
            loadmat(chanmap_path), settings.resolved_xml_path(),
            basepath=settings.preprocess_source_path or settings.basepath_path,
        )
    except Exception as exc:
        return CheckResult("chanMap bad channels", "error", f"could not inspect chanMap bad channels: {exc}")
    gui_bad = sorted(set(int(ch) for ch in settings.preprocess.reject_channels))
    excluded = sorted(set(gui_bad) | chanmap_bad | xml_bad)
    return CheckResult(
        "chanMap bad channels", "ok",
        f"excluded={excluded}; GUI={gui_bad}, XML={sorted(xml_bad)}, chanMap={sorted(chanmap_bad)}",
    )


def _repo_relative_path(text: str) -> Path | None:
    stripped = text.strip()
    if not stripped:
        return None
    path = Path(stripped).expanduser()
    if not path.is_absolute():
        path = resolve_project_path(path, root=REPO_ROOT)
    return path.resolve()


def _has_openephys_recording(basepath: Path) -> bool:
    for child in sorted(basepath.iterdir()):
        if not child.is_dir():
            continue
        recording_root = child / "Record Node 101" / "experiment1" / "recording1"
        if (recording_root / "structure.oebin").exists():
            return True
    if (basepath / "structure.oebin").exists():
        return True
    return False


def _local_cmr_check(settings: PipelineGuiSettings, *, apply_preprocess: bool | None = None) -> CheckResult | None:
    p = settings.preprocess
    enabled = p.do_preprocess if apply_preprocess is None else apply_preprocess
    if not enabled or str(p.reference).strip().lower() != "local":
        return None
    basepath = settings.preprocess_source_path or settings.basepath_path
    if basepath is None:
        return None

    resolved_map = settings.resolved_chanmap_path()
    use_existing = bool(settings.chanmap_path.strip()) or apply_preprocess is not None or (
        resolved_map is not None and resolved_map.is_file()
    )
    try:
        if use_existing:
            path = settings.postprocess_chanmap_path() if apply_preprocess is not None else resolved_map
            data = loadmat(path) if path is not None else None
        elif has_wildx_np_marker(basepath):
            recordings = session_recordings(discover_subsessions(
                basepath, sort_files=True, alt_sort=None, ignore_folders=[],
                subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
                subsession_order_is_default=settings.subsession_order_is_default))
            data = channel_map_data(recordings[0], p.reject_channels, probe_assignments=p.probe_assignments)
        else:
            data = build_channel_map_data(
                basepath=basepath,
                basename=settings.basename,
                probe_assignments=p.probe_assignments,
                reject_channels=p.reject_channels,
                xml_path=settings.resolved_xml_path(),
                emit_warnings=False,
            )
    except Exception as exc:
        if use_existing:
            return CheckResult("Local CMR radius", "error", f"could not inspect selected chanMap geometry: {exc}")
        chanmap_path = settings.resolved_chanmap_path()
        if chanmap_path is not None and chanmap_path.exists():
            try:
                data = loadmat(chanmap_path)
            except Exception:
                return CheckResult("Local CMR radius", "warn", f"could not inspect chanMap geometry: {exc}")
        else:
            return CheckResult("Local CMR radius", "warn", f"could not inspect chanMap geometry: {exc}")

    if data is None:
        return None

    try:
        x = np.asarray(data["xcoords"]).reshape(-1)
        y = np.asarray(data["ycoords"]).reshape(-1)
        z = np.asarray(data["zcoords"]).reshape(-1) if "zcoords" in data else None
        connected = np.asarray(data["connected"], dtype=float).reshape(-1) > 0
        device_ch = np.asarray(
            data["chanMap0ind"] if "chanMap0ind" in data else np.asarray(data["chanMap"]) - 1
        ).reshape(-1).astype(int)
        n = x.size
        sizes = {x.size, y.size, connected.size, device_ch.size}
        if z is not None:
            sizes.add(z.size)
        if len(sizes) != 1:
            raise ValueError("chanMap coordinates, connected mask and channel IDs must have equal lengths")
        rejected = set(p.reject_channels)
        if str(np.asarray(data.get("recording_format", "")).reshape(-1)[0]) != "wildx_np":
            if use_existing:
                _, _, xml_bad = chanmap_exclusions(
                    data, settings.resolved_xml_path(),
                    basepath=settings.preprocess_source_path or settings.basepath_path,
                )
                rejected.update(xml_bad)
            else:
                rejected.update(settings.xml_excluded_channels(device_ch.tolist()))
        connected = connected & ~np.isin(device_ch, list(rejected))
    except (KeyError, OSError, ValueError, SyntaxError) as exc:
        return CheckResult("Local CMR radius", "error", f"could not inspect chanMap geometry: {exc}")
    if n <= 1:
        return None

    x = x[:n][connected[:n]]
    y = y[:n][connected[:n]]
    if z is not None:
        z = z[:n][connected[:n]]
    channel_ids = device_ch[:n][connected[:n]].astype(int).tolist()
    if len(channel_ids) <= 1:
        return None

    locations = np.column_stack((x, y, z)) if z is not None and np.any(z != 0) else np.column_stack((x, y))
    is_np = str(np.asarray(data.get("recording_format", "")).reshape(-1)[0]) == "wildx_np"
    groups = (np.asarray(data["probe_ids"]).reshape(-1)[connected] if is_np
              else np.zeros(len(channel_ids), dtype=int))
    isolated = []
    for group in np.unique(groups):
        mask = groups == group
        isolated.extend(_local_reference_channels_without_neighbors(
            channel_ids=np.asarray(channel_ids)[mask].tolist(), locations=locations[mask],
            local_radius_um=tuple(p.local_radius_um)))
    if not isolated:
        return CheckResult("Local CMR radius", "ok", f"all connected channels have local references within {tuple(p.local_radius_um)} um")

    diffs = locations[:, None, :] - locations[None, :, :]
    dist = np.sqrt(np.sum(diffs * diffs, axis=2))
    dist[groups[:, None] != groups[None, :]] = np.inf
    np.fill_diagonal(dist, np.inf)
    nearest = {
        ch: float(np.nanmin(dist[i]))
        for i, ch in enumerate(channel_ids)
        if ch in set(isolated) and np.isfinite(np.nanmin(dist[i]))
    }
    suggested_max = max(nearest.values()) if nearest else None
    shown = ", ".join(str(ch) for ch in isolated[:20])
    suffix = ", ..." if len(isolated) > 20 else ""
    suggestion = (
        f" Increase CMR radius max to at least {suggested_max:.0f} um, or use global/none."
        if suggested_max is not None
        else " Use global/none or add more reference channels."
    )
    return CheckResult(
        "Local CMR radius",
        "error",
        f"channels with no local reference in {tuple(p.local_radius_um)} um: {shown}{suffix}.{suggestion}",
    )


def postprocess_binary_identity(settings: PipelineGuiSettings) -> tuple | None:
    """Validate the exact binary selected by the Postprocess configuration."""
    from src.preprocess.session_lineage import source_stamp

    if settings.postprocess.noise_label_only or settings.postprocess_is_skipped():
        return None
    config = settings.to_postprocess_config()
    path = config.dat_path
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Select the recording binary corresponding to this sorting: {path or 'not set'}")
    if config.num_channels is None:
        raise ValueError("Cannot verify the selected Postprocess DAT without its channel count.")
    before = source_stamp(path)
    if not _infer_sample_count_from_binary(
        path, n_channels=config.num_channels, dtype=config.dtype, offset=config.binary_offset,
    ):
        raise ValueError(f"Postprocess DAT contains no complete frames: {path}")
    if before is None or before != source_stamp(path):
        raise ValueError(f"Postprocess DAT changed during validation: {path}")
    return path.resolve(), config.num_channels, np.dtype(config.dtype).str, config.binary_offset, tuple(before)


def run_preflight(settings: PipelineGuiSettings, mode: RunMode) -> list[CheckResult]:
    checks: list[CheckResult] = []
    basepath = settings.basepath_path
    output_dir = settings.local_output_dir
    if mode in ("all", "preprocess", "preprocess_postprocess"):
        from ..segments import validate_settings
        try:
            validate_settings(settings)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            checks.append(CheckResult("Segmented recording", "error", str(exc)))
    try:
        chanmap_path = (
            settings.postprocess_chanmap_path()
            if mode in ("postprocess", "noise_label") else settings.resolved_chanmap_path()
        )
    except (OSError, ValueError, SyntaxError) as exc:
        chanmap_path = None
        checks.append(CheckResult("Recording metadata", "error", str(exc)))

    prior = None
    if mode in ("sorting", "sorting_postprocess"):
        from ..products import sorting_input

        try:
            prior = sorting_input(settings)
            checks.append(CheckResult("Existing spike DAT", "ok", str(prior.dat_path)))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            checks.append(CheckResult("Existing spike DAT", "error", str(exc)))
    checks.append(_check_path("Basepath", basepath, must_be_dir=True))
    if (
        mode in ("all", "preprocess", "preprocess_postprocess")
        and settings.existing_session_dir
        and settings.preprocess_source_path is None
    ):
        checks.append(
            CheckResult(
                "Raw source provenance",
                "warn",
                "no readable raw basepath is recorded; completed Stages may be reused, "
                "but a preprocess rerun will be rejected",
            )
        )
    source = settings.preprocess_source_path
    if mode in ("all", "preprocess", "preprocess_postprocess") and output_dir is not None:
        from src.preprocess.multiday import _common_parent, _safe_name, active_multi_day_sessions, check_multiday_outputs

        try:
            if source is not None:
                ensure_separate_output(output_dir, source)
            if settings.multi_day_enabled and settings.multi_day_session_paths:
                sessions = list(map(Path, settings.multi_day_session_paths))
                selected = list(map(Path, settings.multi_day_selected_subepoch_paths))
                active = active_multi_day_sessions(sessions, selected)
                if not active:
                    raise ValueError("No selected epochs belong to the Multi-day session folders.")
                server = _common_parent(active) / _safe_name(settings.multi_day_name)
                check_multiday_outputs(sessions, output_dir, server)
        except (ValueError, OSError) as exc:
            checks.append(CheckResult("Local output", "error", str(exc)))
    if output_dir is None:
        checks.append(CheckResult("Local output", "error", "basepath is required first"))
    elif not any(check.label == "Local output" for check in checks):
        checks.append(CheckResult("Local output", "ok" if output_dir.parent.exists() else "warn", str(output_dir)))

    selected_paths = None
    if mode in ("all", "preprocess", "preprocess_postprocess") and not settings.multi_day_enabled and source is not None and (
        settings.subsession_order or settings.subsession_exclusions
    ):
        try:
            selected_paths = discover_subsessions(
                source, sort_files=True, alt_sort=None, ignore_folders=[],
                subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
                subsession_order_is_default=settings.subsession_order_is_default,
            )
        except (OSError, ValueError) as exc:
            checks.append(CheckResult("Subsession selection", "error", str(exc)))
        else:
            checks.append(CheckResult("Subsession selection", "ok", f"{len(selected_paths)} recordings selected"))

    np_recordings = []
    if basepath is not None:
        acquisition_root = source or basepath
        if mode in ("all", "preprocess", "preprocess_postprocess") and has_wildx_np_marker(acquisition_root):
            try:
                np_recordings = session_recordings(selected_paths if selected_paths is not None else discover_subsessions(
                    acquisition_root, sort_files=True, alt_sort=None, ignore_folders=[],
                    subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
                    subsession_order_is_default=settings.subsession_order_is_default))
                first = np_recordings[0]
                _, excluded = discover_wildx_np_recordings(basepath)
                connected = np.asarray(channel_map_data(
                    first, settings.preprocess.reject_channels,
                    probe_assignments=settings.preprocess.probe_assignments)["connected"]).reshape(-1)
                checks.append(CheckResult("Acquisition format", "ok",
                                          f"WILD-NP: {first.num_channels} saved columns, "
                                          f"{int(connected.sum())} active; AP {first.sampling_frequency:g} Hz; "
                                          f"{len(np_recordings)} epochs, {len(excluded)} excluded attempts; probe partitions"))
                checks.append(CheckResult("NP nominal units", "ok",
                                          f"AP {nominal_gain_to_uV(first, 'ap'):g} uV/count; "
                                          f"source LF {nominal_gain_to_uV(first, 'lfp'):g} uV/count at {first.lfp_sampling_frequency:.12g} Hz; "
                                          f"derived LFP {settings.preprocess.lfp_fs:g} Hz in AP storage units"))
                incomplete = sum(r.metadata["complete"] != "True" for r in np_recordings)
                unknown_identity = sum(not all(verified_probe_serial(p) for p in r.probes)
                                       for r in np_recordings)
                checks.append(CheckResult("NP provenance", "warn",
                                          f"{incomplete} incomplete saved prefixes; {unknown_identity} epochs lack confirmed probe identity. "
                                          "Nominal gain only; ADC calibration and AP/PC/LFP synchronization are unverified."))
                pp = settings.preprocess
                if pp.run_sorter and str(pp.sorter).lower() != "kilosort4":
                    checks.append(CheckResult("NP sorter", "error", "Select kilosort4; NP uses independent probe partitions"))
                if pp.remove_ttl_artifacts or pp.remove_highamp_artifacts:
                    checks.append(CheckResult("NP artifact interpolation", "error", "Disable artifact removal for this NP route"))
                if settings.preprocess.analog_inputs:
                    checks.append(CheckResult("WILDX NP analog export", "error",
                                              "Disable analog inputs. Use Behavior for WILDX IMU."))
                if settings.preprocess.state_score:
                    checks.append(CheckResult("WILDX NP state scoring", "error",
                                              "Disable state scoring until AP/LF time alignment is verified"))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                checks.append(CheckResult("WILDX NP metadata", "error", str(exc)))
        xml = prior.dat_path.with_suffix(".xml") if prior is not None else settings.resolved_xml_path()
        checks.append(
            CheckResult(
                "Session XML",
                "ok" if np_recordings or (xml is not None and xml.exists()) else "error",
                "generated from WILDX NP applied settings in the Stage worker" if np_recordings else (
                    str(xml) if xml is not None and xml.exists() else "not set. Load XML before running."),
            )
        )
        has_open_ephys = (any((path / "structure.oebin").is_file() for path in selected_paths)
                          if selected_paths is not None else _has_openephys_recording(basepath))
        if not np_recordings and not has_open_ephys:
            rhd_root = source if selected_paths is not None and source is not None else basepath
            rhd_scope = selected_paths if settings.custom_subsession_selection else None
            rhd = find_rhd_source(rhd_root, rhd_root.name, subsession_paths=rhd_scope)
            if rhd is None and output_dir is not None and rhd_scope is None:
                local_rhd = output_dir / f"{basepath.name}.rhd"
                if local_rhd.exists():
                    rhd = local_rhd
            checks.append(
                CheckResult(
                    "Intan info.rhd",
                    "ok" if rhd is not None and rhd.exists() else "warn",
                    str(rhd) if rhd is not None and rhd.exists() else "not found in basepath or direct child folders",
                )
            )

    if mode != "noise_label":
        workspace_text = settings.execution.workspace.strip()
        if workspace_text:
            workspace = Path(workspace_text).expanduser()
            existing_parent = workspace
            while not existing_parent.exists() and existing_parent != existing_parent.parent:
                existing_parent = existing_parent.parent
            writable = existing_parent.exists() and os.access(existing_parent, os.W_OK)
            checks.append(
                CheckResult(
                    "Persistent Run workspace",
                    "ok" if writable else "error",
                    str(workspace) if writable else f"not creatable from: {existing_parent}",
                )
            )
            requested_backend = settings.execution.requested_backend.strip().lower()
            if requested_backend != "local":
                temp_root = Path(tempfile.gettempdir()).resolve()
                try:
                    obvious_local_temp = workspace.resolve().is_relative_to(temp_root)
                except OSError:
                    obvious_local_temp = False
                if obvious_local_temp:
                    checks.append(
                        CheckResult(
                            "Slurm workspace visibility",
                            "warn",
                            f"{workspace} is under node-local temporary storage; select a shared filesystem",
                        )
                    )
        else:
            checks.append(CheckResult("Persistent Run workspace", "error", "not set"))
        for stage, resource in (
            (StageName.PREPROCESS, settings.execution.preprocess),
            (StageName.SORTING, settings.execution.sorting),
            (StageName.POSTPROCESS, settings.execution.postprocess),
        ):
            try:
                resource.to_resource_spec().validate(stage=stage)
            except ValueError as exc:
                checks.append(CheckResult(f"{stage.value} resources", "error", str(exc)))
            else:
                checks.append(
                    CheckResult(
                        f"{stage.value} resources",
                        "ok",
                        f"CPU={resource.cpus}, RAM={resource.memory_mb} MiB, "
                        "walltime="
                        + (
                            "partition default"
                            if resource.walltime_minutes is None
                            else f"{resource.walltime_minutes} min"
                        )
                        + f", GPU={resource.gpu_count}",
                    )
                )
        if mode in ("all", "preprocess", "preprocess_postprocess"):
            if chanmap_path is None:
                checks.append(CheckResult("chanMap", "warn", "not set"))
            else:
                checks.append(
                    CheckResult(
                        "chanMap",
                        "ok" if chanmap_path.exists() else "warn",
                        str(chanmap_path) if chanmap_path.exists() else f"will be generated or expected at: {chanmap_path}",
                    )
                )
                if not np_recordings:
                    if chanmap_path.is_file():
                        checks.append(_chanmap_bad_channel_check(settings, chanmap_path))
                    elif settings.chanmap_path.strip():
                        checks.append(CheckResult("chanMap", "error", f"Selected map not found: {chanmap_path}"))
        local_cmr = _local_cmr_check(
            settings,
            apply_preprocess=settings.postprocess.apply_preprocess if mode == "postprocess" else None,
        )
        if mode not in ("sorting", "sorting_postprocess") and local_cmr is not None and (
            mode == "postprocess" or settings.preprocess.save_concatenated_dat
            or settings.preprocess.remove_ttl_artifacts or settings.preprocess.remove_highamp_artifacts
        ):
            checks.append(local_cmr)
        sorter = (
            settings.preprocess.sorter
            if mode in ("all", "preprocess", "sorting", "sorting_postprocess") and settings.preprocess.run_sorter
            else None
        )
        if sorter and sorter.lower() != "disabled":
            sorter_path = _repo_relative_path(settings.preprocess.sorter_path)
            sorter_config = _repo_relative_path(settings.preprocess.sorter_config_path)
            checks.append(_check_path("Sorter path", sorter_path, must_be_dir=True))
            checks.append(_check_path("Sorter config", sorter_config))
            if "kilosort" in sorter.lower() and sorter.lower() != "kilosort4":
                matlab_text = (
                    settings.execution.matlab_path or settings.preprocess.matlab_path
                ).strip()
                if matlab_text:
                    checks.append(_check_path("MATLAB path", Path(matlab_text).expanduser()))
                else:
                    checks.append(CheckResult("MATLAB path", "ok", "auto-detect from PATH"))

    if mode == "preprocess_postprocess":
        try:
            target = settings.postprocess_sorting_folder()
            checks.append(_check_path("Existing sorting result", target, must_be_dir=True))
        except (OSError, ValueError) as exc:
            checks.append(CheckResult("Existing sorting result", "error", str(exc)))
    if mode in ("postprocess", "noise_label"):
        phy = settings.postprocess.sorting_phy_folder.strip()
        try:
            skipped = settings.postprocess_is_skipped()
            sorting_folder = Path(phy) if phy else settings.postprocess_sorting_folder()
        except (OSError, ValueError) as exc:
            skipped, sorting_folder = False, None
            checks.append(CheckResult("Sorting metadata", "error", str(exc)))
        if phy:
            checks.append(_check_path("Postprocess sorting folder", Path(phy), must_be_dir=True))
        elif sorting_folder is not None:
            checks.append(
                CheckResult(
                    "Postprocess sorting folder",
                    "ok",
                    f"default: {sorting_folder}",
                )
            )
        elif skipped:
            checks.append(CheckResult("Postprocess sorting folder", "ok", "all partitions were skipped: no active channels"))
        else:
            checks.append(
                CheckResult(
                    "Postprocess sorting folder",
                    "error",
                    "select a sorting folder or run sorting first",
                )
            )

        if skipped:
            checks.append(CheckResult("Postprocess outcome", "ok", "nothing to postprocess; existing older sorting outputs will not be reused"))
        elif mode == "noise_label" or settings.postprocess.noise_label_only:
            if sorting_folder is not None:
                post_output = postprocess_output_folder_for_sorting(sorting_folder)
                metrics_path = post_output / "quality_metrics.csv"
                mapping_path = post_output / "cluster_si_unit_ids.tsv"
                if metrics_path.exists() and mapping_path.exists():
                    checks.append(CheckResult("Noise labeling metrics", "ok", str(metrics_path)))
                else:
                    missing = metrics_path if not metrics_path.exists() else mapping_path
                    checks.append(
                        CheckResult(
                            "Noise labeling metrics",
                            "error",
                            f"not found: {missing}. Run full postprocess once before using noise-labeling only.",
                        )
                    )
            else:
                checks.append(CheckResult("Noise labeling metrics", "error", "sorting folder is required first"))
        elif settings.basename:
            if chanmap_path is None or not chanmap_path.exists():
                checks.append(
                    CheckResult(
                        "chanMap",
                        "error",
                        f"not found: {chanmap_path or 'not set'}. Load chanMap.mat before postprocessing.",
                    )
                )
            else:
                checks.append(CheckResult("chanMap", "ok", str(chanmap_path)))
                checks.append(_chanmap_bad_channel_check(settings, chanmap_path))

            try:
                binary = postprocess_binary_identity(settings)
                dat_path = binary[0] if binary is not None else None
            except (OSError, TypeError, ValueError, SyntaxError, OverflowError) as exc:
                dat_path = None
                checks.append(CheckResult("Recording metadata", "error", str(exc)))
            if dat_path is not None and dat_path.exists():
                detail = str(dat_path)
                if settings.postprocess.apply_preprocess:
                    detail += " (raw recording; preprocessing will be applied before postprocess)"
                else:
                    detail += " (treated as already preprocessed)"
                checks.append(CheckResult("basename.dat", "ok", detail))
            else:
                checks.append(
                    CheckResult(
                        "basename.dat",
                        "error",
                        f"not found: {dat_path or 'not set'}. Select the recording binary corresponding to this sorting.",
                    )
                )

            if sorting_folder is not None:
                post_output = postprocess_output_folder_for_sorting(sorting_folder)
                if post_output.exists() and not settings.postprocess.overwrite:
                    checks.append(
                        CheckResult(
                            "Postprocess output",
                            "warn",
                            f"existing output may be reused/skipped because overwrite is off: {post_output}",
                        )
                    )
                analyzer_cache = post_output / "analyzer_cache"
                if analyzer_cache.exists():
                    checks.append(
                        CheckResult(
                            "Analyzer cache",
                            "warn",
                            f"existing analyzer cache found: {analyzer_cache}",
                        )
                    )
        else:
            checks.append(CheckResult("basename.dat", "error", "basepath is required to resolve local_root/<basename>/<basename>.dat"))
    elif mode in ("all", "sorting_postprocess"):
        checks.append(CheckResult("Postprocess target", "ok", "will use sorter output from this run"))

    if settings.preprocess.overwrite or settings.postprocess.overwrite:
        checks.append(CheckResult("Overwrite", "warn", "one or more overwrite options are enabled"))
    else:
        checks.append(CheckResult("Overwrite", "ok", "overwrite disabled"))

    return checks
