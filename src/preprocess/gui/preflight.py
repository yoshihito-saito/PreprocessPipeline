from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import loadmat

from src.preprocess.io import build_channel_map_data, find_rhd_source, discover_subsessions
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
    _xml_metadata_from_path,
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


def _bad_channels_from_chanmap(path: Path) -> list[int]:
    data = loadmat(path)
    connected = np.asarray(data.get("connected", []), dtype=float).reshape(-1)
    if connected.size == 0:
        raise ValueError("connected field is missing or empty")
    if not np.all(np.isfinite(connected)):
        raise ValueError("connected mask must be finite")
    connected = connected > 0
    device_ch = np.asarray(
        data["chanMap0ind"] if "chanMap0ind" in data else np.asarray(data["chanMap"]) - 1,
        dtype=float,
    ).reshape(-1)
    if len(connected) != len(device_ch):
        raise ValueError("connected mask and channel IDs must have equal lengths")
    if not np.all(np.isfinite(device_ch) & (device_ch >= 0) & (device_ch == np.floor(device_ch))):
        raise ValueError("channel IDs must be nonnegative integers")
    if len(np.unique(device_ch)) != len(device_ch):
        raise ValueError("duplicate channel IDs")
    if "chanMap" in data and not np.array_equal(np.asarray(data["chanMap"]).reshape(-1) - 1, device_ch):
        raise ValueError("chanMap and chanMap0ind disagree")
    return sorted(device_ch[~connected].astype(int).tolist())


def _chanmap_bad_channel_check(settings: PipelineGuiSettings, chanmap_path: Path) -> CheckResult:
    try:
        chanmap_bad = _bad_channels_from_chanmap(chanmap_path)
        data = loadmat(chanmap_path)
        channel_ids = np.asarray(data["chanMap0ind"] if "chanMap0ind" in data else np.asarray(data["chanMap"]) - 1).reshape(-1)
        xml_bad = sorted(settings.xml_excluded_channels(channel_ids.tolist()))
    except Exception as exc:
        return CheckResult("chanMap bad channels", "error", f"could not inspect chanMap bad channels: {exc}")
    gui_bad = sorted(set(int(ch) for ch in settings.preprocess.reject_channels))
    excluded = sorted(set(gui_bad) | set(chanmap_bad) | set(xml_bad))
    return CheckResult(
        "chanMap bad channels", "ok",
        f"excluded={excluded}; GUI={gui_bad}, XML={xml_bad}, chanMap={chanmap_bad}",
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
    basepath = settings.basepath_path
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
                subsession_order=settings.subsession_order))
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


def _terasort_checks(
    settings: PipelineGuiSettings, chanmap_path: Path | None,
    sorter_path: Path | None, sorter_config: Path | None,
) -> list[CheckResult]:
    """Waveform length and 3-D neighborhood preview for the TeraSort route."""
    from src.preprocess.channel_layout import load_channel_layout
    from src.preprocess.sorter_runner import _load_params
    from src.preprocess.terasort_runner import (
        normalize_terasort_config, terasort_geometry, terasort_neighborhood_summary,
    )

    if sorter_config is None or not sorter_config.is_file():
        return []
    try:
        params = normalize_terasort_config(_load_params(sorter_config))
    except (OSError, ValueError, TypeError) as exc:
        return [CheckResult("TeraSort config", "error", str(exc))]
    checks: list[CheckResult] = []
    mode = params["mode"]
    try:
        sampling_frequency, num_channels = _xml_metadata_from_path(settings.resolved_xml_path())
    except Exception:
        sampling_frequency, num_channels = None, None
    nt = int(params.get("nt", 61))
    if sampling_frequency:
        duration_ms = 1000.0 * nt / sampling_frequency
        suggested = int(round(sampling_frequency * 0.002)) // 2 * 2 + 1
        if 1.8 <= duration_ms <= 2.3:
            checks.append(CheckResult("TeraSort nt", "ok", f"nt={nt} spans {duration_ms:.2f} ms at {sampling_frequency:g} Hz"))
        else:
            checks.append(CheckResult(
                "TeraSort nt", "warn",
                f"nt={nt} spans {duration_ms:.2f} ms at {sampling_frequency:g} Hz; "
                f"nt={suggested} gives about 2 ms"))
    if chanmap_path is None or not chanmap_path.exists():
        return checks
    try:
        raw = loadmat(chanmap_path, simplify_cells=True)
        ids = np.asarray(raw["chanMap0ind"] if "chanMap0ind" in raw else np.asarray(raw["chanMap"]) - 1).reshape(-1)
        layout = load_channel_layout(chanmap_path, int(num_channels or (ids.max() + 1)))
        device_ch = np.asarray(layout["chanMap0ind"]).reshape(-1).astype(int)
        rejected = set(settings.preprocess.reject_channels)
        if str(np.asarray(layout.get("recording_format", "")).reshape(-1)[0]) != "wildx_np":
            rejected.update(settings.xml_excluded_channels(device_ch.tolist()))
        active = sorted(int(ch) for ch, on in zip(device_ch, layout["connected"]) if on and int(ch) not in rejected)
        if not active:
            return checks
        neighborhood = {key: params[key] for key in ("same_face_min_channels", "same_face_radius_um") if key in params}
        geometry = terasort_geometry(layout, active, neighborhood)
    except (KeyError, OSError, ValueError, TypeError, IndexError) as exc:
        checks.append(CheckResult("TeraSort geometry", "error", f"could not build TeraSort geometry: {exc}"))
        return checks
    probe_geometry = geometry["geometry"]
    if "z_um" not in probe_geometry and "face" not in probe_geometry:
        checks.append(CheckResult("TeraSort geometry", "ok", f"planar XY, {len(active)} active channels"))
        return checks
    faces = len(set(probe_geometry.get("face", [])))
    described = f"3-D XYZ, {len(active)} active channels" + (f", {faces} face labels" if faces else "")
    if mode == "kilosort4":
        level = "warn" if params["ks4_backend"] == "cublas" else "ok"
        note = ("; the cuBLAS backend has not been validated with 3-D geometry" if level == "warn" else "")
        checks.append(CheckResult(
            "TeraSort geometry", level,
            f"{described}; Kilosort4 4.1.7 runs with TeraSort's XYZ patch{note}"))
        return checks
    try:
        summary = terasort_neighborhood_summary(
            geometry, sorter_path if sorter_path is not None and sorter_path.is_dir() else None)
    except ValueError as exc:
        checks.append(CheckResult("TeraSort neighborhoods", "error", str(exc)))
        return checks
    except Exception as exc:  # The preview must not block an otherwise valid run.
        checks.append(CheckResult("TeraSort neighborhoods", "warn", f"{described}; preview unavailable: {exc}"))
        return checks
    if summary is None:
        checks.append(CheckResult("TeraSort neighborhoods", "ok", f"{described}; preview needs the TeraSort source folder"))
        return checks
    detail = f"{described}; neighborhood width {summary['width']} of 32"
    if "same_face_min_channels" in summary:
        detail += (
            f"; {summary.get('reached_same_face_target', 0)} of {summary.get('double_sided_templates', 0)} "
            f"double-sided contacts reach {summary['same_face_min_channels']} same-face sites within "
            f"{summary['same_face_radius_um']:g} um")
    checks.append(CheckResult("TeraSort neighborhoods", "ok", detail))
    return checks


def run_preflight(settings: PipelineGuiSettings, mode: RunMode) -> list[CheckResult]:
    checks: list[CheckResult] = []
    basepath = settings.basepath_path
    output_dir = settings.local_output_dir
    try:
        chanmap_path = (
            settings.postprocess_chanmap_path()
            if mode in ("postprocess", "noise_label") else settings.resolved_chanmap_path()
        )
    except (OSError, ValueError, SyntaxError) as exc:
        chanmap_path = None
        checks.append(CheckResult("Recording metadata", "error", str(exc)))

    checks.append(_check_path("Basepath", basepath, must_be_dir=True))
    if (
        mode in ("all", "preprocess")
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
    if output_dir is None:
        checks.append(CheckResult("Local output", "error", "basepath is required first"))
    else:
        checks.append(CheckResult("Local output", "ok" if output_dir.parent.exists() else "warn", str(output_dir)))

    if basepath is not None:
        np_recordings = []
        if mode in ("all", "preprocess") and has_wildx_np_marker(basepath):
            try:
                np_recordings = session_recordings(discover_subsessions(
                    basepath, sort_files=True, alt_sort=None, ignore_folders=[],
                    subsession_order=settings.subsession_order))
                first = np_recordings[0]
                if output_dir is not None:
                    ensure_separate_output(output_dir, basepath)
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
                if pp.run_sorter and str(pp.sorter).lower() not in {"kilosort4", "terasort"}:
                    checks.append(CheckResult("NP sorter", "error", "Select kilosort4 or terasort; NP uses independent probe partitions"))
                if pp.remove_ttl_artifacts or pp.remove_highamp_artifacts:
                    checks.append(CheckResult("NP artifact interpolation", "error", "Disable artifact removal for this NP route"))
                if settings.preprocess.analog_inputs or settings.preprocess.digital_inputs:
                    checks.append(CheckResult("WILDX NP sensor export", "error",
                                              "Disable analog/digital export; the mixed sensor stream needs its own decoder"))
                if settings.preprocess.state_score:
                    checks.append(CheckResult("WILDX NP state scoring", "error",
                                              "Disable state scoring until AP/LF time alignment is verified"))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                checks.append(CheckResult("WILDX NP metadata", "error", str(exc)))
        xml = settings.resolved_xml_path()
        checks.append(
            CheckResult(
                "Session XML",
                "ok" if np_recordings or (xml is not None and xml.exists()) else "error",
                "generated from WILDX NP applied settings in the Stage worker" if np_recordings else (
                    str(xml) if xml is not None and xml.exists() else "not set. Load XML before running."),
            )
        )
        if not np_recordings and not _has_openephys_recording(basepath):
            rhd = find_rhd_source(basepath, basepath.name)
            if rhd is None and output_dir is not None:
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

    if mode in ("all", "preprocess", "postprocess"):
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
        if mode in ("all", "preprocess"):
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
        local_cmr = _local_cmr_check(
            settings,
            apply_preprocess=settings.postprocess.apply_preprocess if mode == "postprocess" else None,
        )
        if local_cmr is not None:
            checks.append(local_cmr)
        sorter = (
            settings.preprocess.sorter
            if mode in ("all", "preprocess") and settings.preprocess.run_sorter
            else None
        )
        if sorter and sorter.lower() != "disabled":
            sorter_path = _repo_relative_path(settings.preprocess.sorter_path)
            sorter_config = _repo_relative_path(settings.preprocess.sorter_config_path)
            checks.append(_check_path("Sorter path", sorter_path, must_be_dir=sorter.lower() != "terasort"))
            checks.append(_check_path("Sorter config", sorter_config))
            if sorter.lower() == "terasort":
                checks.extend(_terasort_checks(settings, chanmap_path, sorter_path, sorter_config))
            if "kilosort" in sorter.lower() and sorter.lower() != "kilosort4":
                matlab_text = (
                    settings.execution.matlab_path or settings.preprocess.matlab_path
                ).strip()
                if matlab_text:
                    checks.append(_check_path("MATLAB path", Path(matlab_text).expanduser()))
                else:
                    checks.append(CheckResult("MATLAB path", "ok", "auto-detect from PATH"))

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
                        f"not found: {chanmap_path or 'not set'}. Load or generate chanMap before postprocess.",
                    )
                )
            else:
                checks.append(CheckResult("chanMap", "ok", str(chanmap_path)))
                checks.append(_chanmap_bad_channel_check(settings, chanmap_path))

            try:
                dat_path = settings.postprocess_dat_path()
                settings.to_postprocess_config()
            except (OSError, ValueError, SyntaxError) as exc:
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
    elif mode == "all":
        checks.append(CheckResult("Postprocess target", "ok", "will use sorter output from this run"))

    if settings.preprocess.overwrite or settings.postprocess.overwrite:
        checks.append(CheckResult("Overwrite", "warn", "one or more overwrite options are enabled"))
    else:
        checks.append(CheckResult("Overwrite", "ok", "overwrite disabled"))

    return checks
