from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
from types import UnionType
from typing import Any, Iterator, Literal, get_args, get_origin, get_type_hints

from src.postprocess import PostprocessConfig
from src.preprocess import PreprocessConfig
from src.preprocess.io import load_session_xml_metadata, load_xml_metadata
from src.phy_metadata import read_phy_params, resolve_phy_dat_path
from src.sorting_manifest import all_partitions_skipped
from src.preprocess.paths import find_project_root, resolve_project_path
from src.preprocess.wildx_np import has_wildx_np_marker
from src.worker_defaults import default_worker_count, normalize_worker_count
from src.execution.models import (
    AnalysisConfig,
    BackendName,
    ExecutionConfig,
    RequestedBackend,
    ResourceSpec,
    StageName,
)
from src.execution.store import RunStore, atomic_write_bytes, atomic_write_json


RunMode = Literal["all", "preprocess", "postprocess", "noise_label", "sorting",
                  "sorting_postprocess", "preprocess_postprocess"]


def spike_run_mode(preprocess: bool, sorting: bool, postprocess: bool) -> RunMode | None:
    # The legacy "preprocess" route includes sorting only when run_sorter is set.
    if preprocess:
        if postprocess:
            return "all" if sorting else "preprocess_postprocess"
        return "preprocess"
    if sorting:
        return "sorting_postprocess" if postprocess else "sorting"
    return "postprocess" if postprocess else None


NOTEBOOK_NOISE_THRESHOLDS = {
    "isi_violations_ratio_gt": 5.0,
    "isi_violations_count_gt": 50.0,
    "presence_ratio_lt": 0.1,
    "snr_lt": 2.0,
    "amplitude_median_lt": 15.0,
    "amplitude_median_gt": 500.0,
    "firing_rate_lt": 0.01,
}

SORTING_OUTPUT_PATTERNS = (
    "Kilosort_*",
    "Kilosort2_5_*",
    "Kilosort2.5_*",
    "Kilosort4_*",
)
REPO_ROOT = find_project_root(Path(__file__))
DEFAULT_LOCAL_WORKING_DIR = REPO_ROOT / "preprocess_tmp"


def default_local_working_dir(*, create: bool = True) -> Path:
    path = DEFAULT_LOCAL_WORKING_DIR.resolve()
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def parse_int_list(text: str) -> list[int]:
    stripped = text.strip()
    if not stripped:
        return []
    values: list[int] = []
    for part in stripped.replace("\n", ",").split(","):
        item = part.strip()
        if not item:
            continue
        values.append(int(item))
    return values


def parse_float_pair(text: str, *, default: tuple[float, float]) -> tuple[float, float]:
    stripped = text.strip()
    if not stripped:
        return default
    parts = [p.strip() for p in stripped.replace(";", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError("Expected exactly two comma-separated numeric values.")
    return (float(parts[0]), float(parts[1]))


def _path_or_none(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    return Path(text).expanduser() if text else None


def _repo_path_or_none(value: str | Path | None) -> Path | None:
    path = _path_or_none(value)
    if path is None:
        return None
    if not path.is_absolute():
        path = resolve_project_path(path, root=REPO_ROOT)
    return path.resolve()


def latest_sorting_folder(root: Path | None) -> Path | None:
    if root is None or not root.exists() or not root.is_dir():
        return None
    if all_partitions_skipped(root / "sorter_partition_manifest.json"):
        return None
    manifest = root / "sorter_partition_manifest.json"
    if manifest.exists():
        partitions = json.loads(manifest.read_text(encoding="utf-8")).get("partitions")
        if not isinstance(partitions, list):
            raise ValueError(f"Invalid sorter partition manifest: {manifest}")
        completed: list[Path] = []
        for partition in partitions:
            if not isinstance(partition, dict) or partition.get("status") != "completed":
                continue
            folder_text = str(partition.get("output_folder") or "").strip()
            folder = Path(folder_text).expanduser().resolve() if folder_text else None
            if (
                folder is None or folder.parent != root.resolve() or not folder.is_dir()
                or not any(folder.match(pattern) for pattern in SORTING_OUTPUT_PATTERNS)
                or "_spi" in folder.name or ".preserved-" in folder.name
            ):
                raise ValueError(f"Invalid completed sorting folder in {manifest}: {folder_text}")
            completed.append(folder)
        return max(completed, key=lambda folder: folder.stat().st_mtime) if completed else None
    candidates = [
        p.resolve()
        for pattern in SORTING_OUTPUT_PATTERNS
        for p in root.glob(pattern)
        if p.is_dir() and "_spi" not in p.name and ".preserved-" not in p.name
    ]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def latest_sorting_folder_from_roots(roots: list[Path | None]) -> Path | None:
    for root in roots:
        if root is not None and all_partitions_skipped(root / "sorter_partition_manifest.json"):
            return None
        candidate = latest_sorting_folder(root)
        if candidate is not None:
            return candidate
        if root is not None and (root / "sorter_partition_manifest.json").exists():
            return None
    return None


def postprocess_output_folder_for_sorting(sorting_folder: Path) -> Path:
    run_root = sorting_folder.parent if sorting_folder.name == "sorter_output" else sorting_folder
    return (run_root.parent / f"{run_root.name}_spi").resolve()


def _session_xml_path(basepath: Path | None, basename: str) -> Path | None:
    if basepath is None or not basename:
        return None
    xml_path = basepath / f"{basename}.xml"
    return xml_path if xml_path.exists() else None


def _postprocess_xml_metadata(basepath: Path | None, basename: str) -> tuple[float | None, int | None]:
    xml_path = _session_xml_path(basepath, basename)
    if xml_path is None:
        return None, None
    meta = load_xml_metadata(xml_path)
    return float(meta.sr), int(meta.n_channels)


def _xml_metadata_from_path(xml_path: Path | None) -> tuple[float | None, int | None]:
    if xml_path is None or not xml_path.exists():
        return None, None
    meta = load_xml_metadata(xml_path)
    return float(meta.sr), int(meta.n_channels)


def _looks_like_processed_session(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    basename = path.name
    primary = path / f"{basename}.dat"
    supporting = (
        path / f"{basename}.session.mat",
        path / "preprocess_run.yaml",
        path / "preprocessSession_manifest.json",
        path / "sorter_partition_manifest.json",
    )
    if primary.is_file():
        has_receipt = any(item.exists() for item in supporting) or any(
            item.is_dir() for pattern in SORTING_OUTPUT_PATTERNS for item in path.glob(pattern)
        )
        return has_receipt and not _raw_recording_is_present(path)
    # A missing DAT alone never identifies a processed recording. Require the
    # segmented contract, an output receipt and a separate original recording.
    if (not supporting[0].is_file() or not any(p.is_file() for p in supporting[1:3])
            or _raw_recording_is_present(path)):
        return False
    from ..segments import read_segments

    try:
        source = _source_from_existing_session(path)
        root = path.resolve()
        if source is None or source.is_relative_to(root) or root.is_relative_to(source):
            return False
        info = read_segments(path, require_omitted=True)
        return all(Path(row["path"]).resolve().is_relative_to(source) for row in info["segments"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        return False


def _raw_recording_is_present(path: Path) -> bool:
    if ((path / "structure.oebin").exists()
            or any(path.glob("*/Record Node */experiment*/recording*/structure.oebin"))
            or any(path.glob("Record Node */experiment*/recording*/structure.oebin"))):
        return True
    if ((path / "amplifier.dat").exists() or (path / "continuous.dat").exists()
            or (path / "neuropixels_ap.dat").exists()):
        return True
    return any(
        child.is_dir()
        and (
            (child / "amplifier.dat").exists()
            or (child / "continuous.dat").exists()
            or (child / "structure.oebin").exists()
            or (child / "neuropixels_ap.dat").exists()
        )
        for child in path.iterdir()
    ) or has_wildx_np_marker(path)


def _recorded_session_sources(path: Path) -> Iterator[tuple[Path, Path]]:
    """Yield source references with their receipts, even when the source is offline."""
    final_record = path / "preprocess_run.yaml"
    if final_record.exists():
        try:
            import yaml

            try:
                payload = yaml.safe_load(final_record.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                raise RuntimeError(f"Cannot read the original recording reference in {final_record.name}: {exc}") from exc
            payload = {} if payload is None else payload
            if not isinstance(payload, dict) or any(
                payload.get(key) is not None and not isinstance(payload[key], dict) for key in ("inputs", "analysis")
            ):
                raise RuntimeError(f"The original recording reference in {final_record.name} is malformed.")
            candidates = (
                payload.get("source_basepath"),
                (payload.get("inputs") or {}).get("source_basepath"),
                (payload.get("analysis") or {}).get("source_basepath"),
            )
            for value in candidates:
                if value:
                    yield Path(str(value)).expanduser(), final_record
        except (OSError, TypeError, ValueError):
            pass

    active_record = path / ".pipeline-active-run.json"
    if active_record.exists():
        try:
            claim = json.loads(active_record.read_text(encoding="utf-8"))
            run_dir = str(claim.get("run_dir") or "").strip()
            if run_dir:
                analysis_path = Path(run_dir).expanduser() / "analysis_config.json"
                analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
                saved = analysis.get("settings") or {}
                value = str(saved.get("source_basepath") or saved.get("basepath") or "").strip()
                if value:
                    yield Path(value).expanduser(), analysis_path
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    legacy_manifest = path / "preprocessSession_manifest.json"
    if legacy_manifest.exists():
        try:
            payload = json.loads(legacy_manifest.read_text(encoding="utf-8"))
            value = str(payload.get("basepath") or "").strip()
            if value:
                yield Path(value).expanduser(), legacy_manifest
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    legacy_params = path / "preprocessSession_params.json"
    if legacy_params.exists():
        try:
            payload = json.loads(legacy_params.read_text(encoding="utf-8"))
            value = str(payload.get("basepath") or "").strip()
            if value:
                yield Path(value).expanduser(), legacy_params
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass


def _source_from_existing_session(path: Path) -> Path | None:
    for source, _receipt in _recorded_session_sources(path):
        try:
            if source.is_dir():
                return source.resolve()
        except OSError:
            continue
    if _raw_recording_is_present(path):
        return path.resolve()
    return None


def resolve_existing_session_settings(settings: "PipelineGuiSettings") -> bool:
    """Resolve a processed folder selected through the existing Basepath field."""

    selected = settings.basepath_path
    if (settings.existing_session_dir and settings.source_basepath and selected is not None
            and Path(settings.source_basepath).resolve() == selected.resolve()
            and Path(settings.existing_session_dir).resolve().parent == settings.local_root_path.resolve()
            and Path(settings.existing_session_dir).resolve() != selected.resolve()):
        return True  # Explicit resume with a separate, possibly renamed output.
    if settings.multi_day_enabled or selected is None or not _looks_like_processed_session(selected):
        settings.existing_session_dir = ""
        settings.source_basepath = ""
        return False
    from ..behavior_output import shared_path

    if shared_path(selected):
        # A processed Basepath on Storage is an input, never a Run destination.
        settings.existing_session_dir = ""
        settings.source_basepath = ""
        return False
    settings.existing_session_dir = str(selected.resolve())
    source = _source_from_existing_session(selected)
    if source == selected.resolve():
        settings.existing_session_dir = ""
        settings.source_basepath = ""
        return False
    settings.source_basepath = str(source) if source is not None else ""
    return True



def _validate_config_value(value: Any, expected: Any, name: str) -> None:
    """Validate the serialized settings shape before any GUI state is changed."""
    if expected is Any:
        return
    origin, args = get_origin(expected), get_args(expected)
    if is_dataclass(expected) and isinstance(value, expected):
        for key, annotation in get_type_hints(expected).items():
            _validate_config_value(getattr(value, key), annotation, f"{name}.{key}")
        return
    if origin is UnionType and type(value) in args:
        if value is not None:
            _validate_config_value(value, type(value), name)
        return
    if origin is Literal and value in args:
        return
    if origin is list and isinstance(value, list):
        for item in value:
            _validate_config_value(item, args[0], name)
        return
    if origin is tuple and isinstance(value, (tuple, list)) and len(value) == len(args):
        for item, annotation in zip(value, args, strict=True):
            _validate_config_value(item, annotation, name)
        return
    if origin is dict and isinstance(value, dict):
        for key, item in value.items():
            _validate_config_value(key, args[0], name)
            _validate_config_value(item, args[1], name)
        return
    if expected is float and type(value) in (int, float) and -math.inf < value < math.inf:
        return
    if expected is int and type(value) is int and -(2**31) <= value < 2**31:
        return
    if expected is bool and type(value) is bool:
        return
    if expected is str and isinstance(value, str) and "\x00" not in value:
        return
    raise ValueError(f"Invalid setting {name}: expected {expected}")


@dataclass
class PreprocessGuiSettings:
    analog_inputs: bool = False
    digital_inputs: bool = True
    save_raw: bool = False
    do_preprocess: bool = True
    bandpass_min_hz: float = 500.0
    bandpass_max_hz: float = 8000.0
    reference: str = "local"
    local_radius_um: tuple[float, float] = (20.0, 200.0)
    make_lfp: bool = True
    lfp_fs: float = 1250.0
    state_score: bool = True
    sw_channels: list[int] = field(default_factory=list)
    theta_channels: list[int] = field(default_factory=list)
    state_ignore_manual: bool = False
    state_save_lfp_mat: bool = True
    state_sticky_trigger: bool = False
    state_winparms: tuple[float, float] = (2.0, 15.0)
    emg_th_alpha: float = 1.0
    useEMG_NREM: bool = True
    state_min_state_length: float = 6.0
    state_microarousal_sec: float = 100.0
    state_block_wake_to_rem: bool = True
    remove_ttl_artifacts: bool = False
    artifact_ttl_group_mode: str = "none"
    artifact_ttl_channel: int = 0
    artifact_ttl_include_offset: bool = False
    artifact_ttl_ms_before: float = 0.5
    artifact_ttl_ms_after: float = 2.0
    artifact_ttl_mode: str = "linear"
    remove_highamp_artifacts: bool = False
    artifact_highamp_group_mode: str = "shank"
    highamp_threshold_sigma: float = 10.0
    highamp_dead_time_ms: float = 1.0
    highamp_ms_before: float = 2.0
    highamp_ms_after: float = 2.0
    highamp_mode: str = "linear"
    highamp_merge_intervals: bool = False
    reject_channels: list[int] = field(default_factory=list)
    # With no selected map, explicit assignments request template generation;
    # empty assignments use an existing source map or derive from XML.
    probe_assignments: list[dict[str, Any]] = field(default_factory=list)
    run_sorter: bool = True
    sorter: str | None = "Kilosort"
    sorter_partition_mode: Literal["all", "probe", "shank"] = "all"
    sorter_path: str = str(Path("sorter") / "KiloSort1")
    sorter_config_path: str = str(Path("sorter") / "Kilosort1_config.yaml")
    matlab_path: str = ""
    preprocess_worker_count: int = field(default_factory=default_worker_count)
    sorter_worker_count: int = field(default_factory=default_worker_count)
    save_concatenated_dat: bool = True
    export_intermediate_dat: bool = True
    overwrite: bool = False


@dataclass
class PostprocessGuiSettings:
    sorting_phy_folder: str = ""
    sorting_search_root: str = ""
    dat_path: str = ""
    cell_explorer_sorting_folders: list[str] = field(default_factory=list)
    astersort_labels: list[str] = field(default_factory=lambda: ["good"])
    apply_preprocess: bool = False
    exclude_cluster_groups: list[str] = field(default_factory=lambda: ["noise"])
    duplicate_censored_period_ms: float = 0.5
    merge_censor_ms: float = 0.5
    duplicate_threshold: float = 0.5
    merge_min_spikes: int = 100
    merge_corr_diff_thresh: float = 0.25
    merge_template_diff_thresh: float = 0.25
    split_contamination: float = 0.05
    split_threshold_mode: str = "adaptive_chi2"
    split_wf_threshold: float = 0.2
    split_wf_n_chans: int = 10
    split_amp_mad_scale: float = 10.0
    skip_pc_metrics: bool = True
    noise_label_only: bool = False
    noise_thresholds: dict[str, float] = field(
        default_factory=lambda: dict(NOTEBOOK_NOISE_THRESHOLDS)
    )
    overwrite: bool = False
    worker_count: int = field(default_factory=default_worker_count)


@dataclass
class BehaviorGuiSettings:
    enabled: bool = False
    tracking: bool = True
    imu: bool = False
    fusion: bool = False
    lab_camera: bool = False
    primary_coords: int = 2
    primary_point: str = ""
    likelihood: float = 0.0
    pulses_delta_range: float = 0.01
    calibration_distance_cm: float = 100.0
    calibration_pixel_distance: float = 0.0
    interpolate_gap_sec: float = 0.0
    fallback_video_fps: float = 40.0
    clean_tracker_jumps: bool = True
    overwrite: bool = False
    camera_adc_channel: int = 0
    camera_sync_selection: str = "auto"


@dataclass
class StageResourceGuiSettings:
    cpus: int = field(default_factory=default_worker_count)
    memory_mb: int = 256 * 1024
    walltime_minutes: int | None = None
    gpu_count: int = 0
    gpu_gres_type: str = ""
    gpu_constraint: str = ""
    partition: str = ""
    account: str = ""
    qos: str = ""
    reservation: str = ""

    def to_resource_spec(self) -> ResourceSpec:
        spec = ResourceSpec(
            cpus=int(self.cpus),
            memory_mb=int(self.memory_mb),
            walltime_minutes=(
                None
                if self.walltime_minutes is None
                else int(self.walltime_minutes)
            ),
            gpu_count=int(self.gpu_count),
            gpu_gres_type=self.gpu_gres_type.strip(),
            gpu_constraint=self.gpu_constraint.strip(),
            partition=self.partition.strip(),
            account=self.account.strip(),
            qos=self.qos.strip(),
            reservation=self.reservation.strip(),
        )
        return spec


def _sorting_resource_defaults() -> StageResourceGuiSettings:
    return StageResourceGuiSettings(memory_mb=512 * 1024, gpu_count=1)


@dataclass
class ExecutionGuiSettings:
    requested_backend: str = RequestedBackend.AUTO.value
    workspace: str = ""
    matlab_path: str = ""
    shared_workspace_acknowledged: bool = False
    require_sacct: bool = True
    preprocess: StageResourceGuiSettings = field(default_factory=StageResourceGuiSettings)
    sorting: StageResourceGuiSettings = field(default_factory=_sorting_resource_defaults)
    postprocess: StageResourceGuiSettings = field(default_factory=StageResourceGuiSettings)

    def to_execution_config(self, *, resolved_backend: BackendName) -> ExecutionConfig:
        workspace = self.workspace.strip()
        if not workspace:
            raise ValueError("A persistent Run workspace is required")
        config = ExecutionConfig(
            requested_backend=RequestedBackend(self.requested_backend.lower()),
            resolved_backend=resolved_backend,
            workspace=str(Path(workspace).expanduser().resolve()),
            matlab_path=self.matlab_path.strip(),
            shared_workspace_acknowledged=bool(self.shared_workspace_acknowledged),
            require_sacct=bool(self.require_sacct),
            resources={
                "preprocess": self.preprocess.to_resource_spec(),
                "sorting": self.sorting.to_resource_spec(),
                "postprocess": self.postprocess.to_resource_spec(),
            },
        )
        config.validate()
        return config


@dataclass
class PipelineGuiSettings:
    basepath: str = ""
    local_root: str = ""
    # Runtime-resolved paths for an existing processed session selected in the
    # unchanged Basepath field. They are persisted in a Run snapshot but are
    # not additional GUI controls.
    source_basepath: str = ""
    existing_session_dir: str = ""
    xml_path: str = ""
    chanmap_path: str = ""
    multi_day_enabled: bool = False
    multi_day_session_paths: list[str] = field(default_factory=list)
    multi_day_selected_subepoch_paths: list[str] = field(default_factory=list)
    multi_day_name: str = ""
    subsession_order: list[str] = field(default_factory=list)
    preprocess: PreprocessGuiSettings = field(default_factory=PreprocessGuiSettings)
    behavior: BehaviorGuiSettings = field(default_factory=BehaviorGuiSettings)
    postprocess: PostprocessGuiSettings = field(default_factory=PostprocessGuiSettings)
    execution: ExecutionGuiSettings = field(default_factory=ExecutionGuiSettings)
    lfp_detection_targets: list[str] = field(default_factory=list)
    subsession_exclusions: list[str] = field(default_factory=list)
    multi_day_subepoch_order: list[str] = field(default_factory=list)
    subsession_order_is_default: bool = False

    @property
    def custom_subsession_selection(self) -> bool:
        return bool(self.subsession_exclusions or (self.subsession_order and not self.subsession_order_is_default))

    @property
    def basepath_path(self) -> Path | None:
        return _path_or_none(self.basepath)

    @property
    def preprocess_source_path(self) -> Path | None:
        source = _path_or_none(self.source_basepath)
        if source is not None:
            return source
        if self.existing_session_dir:
            return None
        return self.basepath_path

    @property
    def local_root_path(self) -> Path:
        return _path_or_none(self.local_root) or default_local_working_dir()

    @property
    def basename(self) -> str:
        if self.multi_day_enabled and self.multi_day_name.strip():
            return self.multi_day_name.strip()
        basepath = self.basepath_path
        return basepath.name if basepath is not None else ""

    @property
    def local_output_dir(self) -> Path | None:
        existing = _path_or_none(self.existing_session_dir)
        if existing is not None:
            return existing.resolve()
        if not self.basename:
            return None
        return (self.local_root_path / self.basename).resolve()

    def postprocess_dat_path(self) -> Path | None:
        explicit = _path_or_none(self.postprocess.dat_path)
        if explicit is not None:
            return explicit.resolve()
        if self.postprocess_is_skipped():
            return None
        sorting = self.postprocess_sorting_folder()
        if sorting is not None:
            sorting_dat = resolve_phy_dat_path(sorting)
            if sorting_dat is not None:
                return sorting_dat
            run_root = sorting.parent if sorting.name == "sorter_output" else sorting
            session_roots = {
                root.resolve() for root in (self.local_output_dir, self.basepath_path) if root is not None
            }
            if run_root.parent.resolve() not in session_roots:
                return None
        elif self.postprocess.sorting_search_root.strip():
            return None
        basename = self.basename
        if not basename:
            return None
        candidates: list[Path] = []
        output_dir = self.local_output_dir
        if output_dir is not None:
            candidates.append(output_dir / f"{basename}.dat")
        basepath = self.basepath_path
        if basepath is not None:
            candidates.append(basepath / f"{basename}.dat")
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0] if candidates else None

    def postprocess_sorting_folder(self) -> Path | None:
        explicit = _path_or_none(self.postprocess.sorting_phy_folder)
        if explicit is not None:
            return explicit
        if self.postprocess_is_skipped():
            return None
        search_root = _path_or_none(self.postprocess.sorting_search_root)
        if search_root is not None:
            return latest_sorting_folder(search_root)
        return latest_sorting_folder_from_roots([self.local_output_dir, self.basepath_path])

    def postprocess_is_skipped(self) -> bool:
        if self.postprocess.sorting_phy_folder.strip():
            return False
        explicit_root = _path_or_none(self.postprocess.sorting_search_root)
        roots = [explicit_root] if explicit_root is not None else [self.local_output_dir, self.basepath_path]
        for root in roots:
            if root is None:
                continue
            manifest = root / "sorter_partition_manifest.json"
            if manifest.exists():
                return all_partitions_skipped(manifest)
        return False

    def postprocess_chanmap_path(self) -> Path | None:
        explicit = _path_or_none(self.chanmap_path)
        if explicit is not None:
            return explicit
        dat_path = self.postprocess_dat_path()
        return dat_path.parent / "chanMap.mat" if dat_path is not None else None

    def xml_excluded_channels(self, channel_ids: list[int] | None = None) -> set[int]:
        """Apply XML skips and nonempty spike-detection membership to channel IDs."""
        xml_path = self.resolved_xml_path()
        if xml_path is None or not xml_path.exists():
            return set()
        metadata = load_session_xml_metadata(xml_path)
        excluded = set(metadata.skipped_channels_0based)
        if metadata.spike_groups_0based:
            included = {ch for group in metadata.spike_groups_0based for ch in group}
            candidates = (
                channel_ids if channel_ids is not None
                else [ch for group in metadata.anatomical_groups_0based for ch in group]
            )
            excluded.update(int(ch) for ch in candidates if ch not in included)
        return excluded

    def resolved_chanmap_path(self) -> Path | None:
        explicit = _path_or_none(self.chanmap_path)
        if explicit is not None:
            return explicit
        if self.preprocess.probe_assignments:
            # Geometry edits clear the selected map and request generation.
            return None
        output_dir = self.local_output_dir
        basepath = self.preprocess_source_path or self.basepath_path
        # A cached template must never supersede the recorded electrode geometry.
        for root in (basepath, output_dir):
            if root is not None:
                for name in ("chanMap.mat", f"{root.name}.chanMap.mat"):
                    if (root / name).is_file():
                        return root / name
        root = output_dir or basepath
        return root / "chanMap.mat" if root is not None else None

    def resolved_xml_path(self) -> Path | None:
        explicit = _path_or_none(self.xml_path)
        if explicit is not None:
            return explicit
        basename = self.basename
        if not basename:
            return None
        for root in (self.local_output_dir, self.preprocess_source_path, self.basepath_path):
            if root is None:
                continue
            candidate = root / f"{basename}.xml"
            if candidate.exists():
                return candidate
        return None

    def to_preprocess_config(self) -> PreprocessConfig:
        basepath = self.preprocess_source_path
        if basepath is None:
            raise ValueError("basepath is required.")

        p = self.preprocess
        sorter = p.sorter if p.run_sorter and p.sorter and p.sorter.lower() != "disabled" else None
        ttl_group_mode = p.artifact_ttl_group_mode if p.remove_ttl_artifacts else "none"
        highamp_group_mode = p.artifact_highamp_group_mode if p.remove_highamp_artifacts else "none"
        return PreprocessConfig(
            basepath=basepath,
            localpath=(
                self.local_output_dir.parent
                if self.existing_session_dir and self.local_output_dir is not None
                else self.local_root_path
            ),
            subsession_order=[] if self.multi_day_enabled else list(self.subsession_order),
            subsession_exclusions=[] if self.multi_day_enabled else list(self.subsession_exclusions),
            subsession_order_is_default=not self.multi_day_enabled and self.subsession_order_is_default,
            save_raw=p.save_raw,
            save_concatenated_dat=p.save_concatenated_dat,
            export_intermediate_dat=p.export_intermediate_dat,
            analog_inputs=p.analog_inputs,
            camera_adc_channel=self.behavior.camera_adc_channel or None,
            camera_sync_auto=self.behavior.camera_sync_selection == "auto",
            camera_fps=self.behavior.fallback_video_fps,
            camera_pulses_delta_range=self.behavior.pulses_delta_range,
            digital_inputs=p.digital_inputs,
            do_preprocess=p.do_preprocess,
            bandpass_min_hz=p.bandpass_min_hz,
            bandpass_max_hz=p.bandpass_max_hz,
            reference=p.reference,
            local_radius_um=p.local_radius_um,
            artifact_ttl_group_mode=ttl_group_mode,  # type: ignore[arg-type]
            artifact_TTL_channel=p.artifact_ttl_channel,
            artifact_TTL_include_offset=p.artifact_ttl_include_offset,
            artifact_TTL_ms_before=p.artifact_ttl_ms_before,
            artifact_TTL_ms_after=p.artifact_ttl_ms_after,
            artifact_TTL_mode=p.artifact_ttl_mode,
            artifact_highamp_group_mode=highamp_group_mode,  # type: ignore[arg-type]
            highamp_threshold_sigma=p.highamp_threshold_sigma,
            highamp_estimate_windows=500,
            highamp_estimate_window_s=1.0,
            highamp_seed=0,
            highamp_chunk_s=1.0,
            highamp_dead_time_ms=p.highamp_dead_time_ms,
            highamp_ms_before=p.highamp_ms_before,
            highamp_ms_after=p.highamp_ms_after,
            highamp_mode=p.highamp_mode,
            highamp_merge_intervals=p.highamp_merge_intervals,
            highamp_n_jobs=normalize_worker_count(p.preprocess_worker_count),
            make_lfp=p.make_lfp,
            lfp_fs=p.lfp_fs,
            state_score=p.state_score,
            sw_channels=list(p.sw_channels) if p.sw_channels else None,
            theta_channels=list(p.theta_channels) if p.theta_channels else None,
            state_ignore_manual=p.state_ignore_manual,
            state_save_lfp_mat=p.state_save_lfp_mat,
            state_sticky_trigger=p.state_sticky_trigger,
            state_winparms=tuple(p.state_winparms),
            state_block_wake_to_rem=p.state_block_wake_to_rem,
            state_min_state_length=p.state_min_state_length,
            state_microarousal_sec=p.state_microarousal_sec,
            emg_th_alpha=p.emg_th_alpha,
            useEMG_NREM=p.useEMG_NREM,
            chanmap_mat_path=self.resolved_chanmap_path(),
            xml_path=self.resolved_xml_path(),
            reject_channels=list(p.reject_channels),
            probe_assignments=list(p.probe_assignments),
            matlab_path=_path_or_none(p.matlab_path),
            matlab_max_workers=normalize_worker_count(p.sorter_worker_count),
            sorter=sorter,
            sorter_path=_repo_path_or_none(p.sorter_path) if sorter else None,
            sorter_config_path=_repo_path_or_none(p.sorter_config_path) if sorter else None,
            sorter_partition_mode=p.sorter_partition_mode,  # type: ignore[arg-type]
            overwrite=p.overwrite,
            job_kwargs={
                "pool_engine": "process",
                "n_jobs": normalize_worker_count(p.preprocess_worker_count),
                "chunk_duration": "1s",
                "progress_bar": True,
                "max_threads_per_worker": 1,
            },
        )

    def to_postprocess_config(self) -> PostprocessConfig:
        pp = self.postprocess
        basename = self.basename
        dat_path = self.postprocess_dat_path()
        chanmap_path = self.postprocess_chanmap_path()
        sampling_frequency, num_channels = _xml_metadata_from_path(self.resolved_xml_path())
        sorting_phy_folder = self.postprocess_sorting_folder()
        dtype = "int16"
        binary_offset = 0
        if sorting_phy_folder is not None and dat_path is not None:
            sorting_dat = resolve_phy_dat_path(sorting_phy_folder)
            if sorting_dat is not None and sorting_dat.resolve() == dat_path.resolve():
                params = read_phy_params(sorting_phy_folder)
                for name, xml_value in (("sample_rate", sampling_frequency), ("n_channels_dat", num_channels)):
                    if name in params and xml_value is not None and params[name] != xml_value:
                        raise ValueError(
                            f"XML and sorting {name} disagree for the selected binary: "
                            f"XML={xml_value}, sorting={params[name]}. Select the correct XML/recording pair."
                        )
                dtype = str(params.get("dtype", dtype))
                binary_offset = int(params.get("offset", 0))
                sampling_frequency = params.get("sample_rate", sampling_frequency)
                num_channels = params.get("n_channels_dat", num_channels)
        sorting_search_root = _path_or_none(pp.sorting_search_root)
        local_output_dir = self.local_output_dir
        if sorting_search_root is None:
            for root in (local_output_dir, self.basepath_path):
                if root is not None and (root / "sorter_partition_manifest.json").exists():
                    sorting_search_root = root
                    break

        return PostprocessConfig(
            local_output_root=local_output_dir,
            sorting_phy_folder=sorting_phy_folder,
            sorting_search_root=sorting_search_root,
            dat_path=dat_path,
            xml_path=self.resolved_xml_path(),
            dtype=dtype,
            binary_offset=binary_offset,
            sampling_frequency=sampling_frequency,
            num_channels=num_channels,
            chanmap_mat_path=(
                chanmap_path
                if self.chanmap_path.strip() or (chanmap_path is not None and chanmap_path.exists())
                else None
            ),
            reject_channels=list(self.preprocess.reject_channels),
            apply_preprocess=pp.apply_preprocess,
            bandpass_min_hz=self.preprocess.bandpass_min_hz,
            bandpass_max_hz=self.preprocess.bandpass_max_hz,
            reference=self.preprocess.reference,
            local_radius_um=self.preprocess.local_radius_um,
            exclude_cluster_groups=list(pp.exclude_cluster_groups),
            duplicate_censored_period_ms=pp.duplicate_censored_period_ms,
            merge_censor_ms=pp.merge_censor_ms,
            duplicate_threshold=pp.duplicate_threshold,
            merge_min_spikes=pp.merge_min_spikes,
            merge_corr_diff_thresh=pp.merge_corr_diff_thresh,
            merge_template_diff_thresh=pp.merge_template_diff_thresh,
            split_contamination=pp.split_contamination,
            split_threshold_mode=pp.split_threshold_mode,
            split_wf_threshold=pp.split_wf_threshold,
            split_wf_n_chans=pp.split_wf_n_chans,
            split_amp_mad_scale=pp.split_amp_mad_scale,
            skip_pc_metrics=pp.skip_pc_metrics,
            noise_label_only=pp.noise_label_only,
            noise_thresholds=dict(pp.noise_thresholds),
            overwrite=pp.overwrite,
            job_kwargs={"n_jobs": normalize_worker_count(pp.worker_count), "progress_bar": True},
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "PipelineGuiSettings":
        data = json.loads(text)
        preprocess_data = data.pop("preprocess", {})
        if not isinstance(preprocess_data, dict):
            raise ValueError("Invalid setting preprocess: expected an object")
        if "worker_count" in preprocess_data:
            legacy_worker_count = preprocess_data.pop("worker_count")
            preprocess_data.setdefault("preprocess_worker_count", legacy_worker_count)
            preprocess_data.setdefault("sorter_worker_count", legacy_worker_count)
        requested_preprocess_cpus = int(
            preprocess_data.get("preprocess_worker_count", default_worker_count())
        )
        requested_sorting_cpus = int(
            preprocess_data.get("sorter_worker_count", default_worker_count())
        )
        preprocess = PreprocessGuiSettings(**preprocess_data)
        preprocess.preprocess_worker_count = normalize_worker_count(preprocess.preprocess_worker_count)
        preprocess.sorter_worker_count = normalize_worker_count(preprocess.sorter_worker_count)
        behavior_data = data.pop("behavior", {})
        behavior_fields = {item.name for item in fields(BehaviorGuiSettings)}
        behavior = BehaviorGuiSettings(
            **{key: value for key, value in behavior_data.items() if key in behavior_fields}
        )
        postprocess_data = data.pop("postprocess", {})
        requested_postprocess_cpus = int(postprocess_data.get("worker_count", default_worker_count()))
        postprocess = PostprocessGuiSettings(**postprocess_data)
        postprocess.worker_count = normalize_worker_count(postprocess.worker_count)
        has_execution = "execution" in data
        execution_data = data.pop("execution", {})
        execution = ExecutionGuiSettings(
            requested_backend=execution_data.pop("requested_backend", RequestedBackend.AUTO.value),
            workspace=execution_data.pop("workspace", ""),
            matlab_path=execution_data.pop("matlab_path", preprocess.matlab_path),
            shared_workspace_acknowledged=execution_data.pop("shared_workspace_acknowledged", False),
            require_sacct=execution_data.pop("require_sacct", True),
            preprocess=StageResourceGuiSettings(**execution_data.pop("preprocess", {})),
            sorting=StageResourceGuiSettings(**execution_data.pop("sorting", {"memory_mb": 512 * 1024, "gpu_count": 1})),
            postprocess=StageResourceGuiSettings(**execution_data.pop("postprocess", {})),
        )
        if not has_execution:
            execution.preprocess.cpus = max(1, requested_preprocess_cpus)
            execution.sorting.cpus = max(1, requested_sorting_cpus)
            execution.postprocess.cpus = max(1, requested_postprocess_cpus)
        settings = cls(
            **data,
            preprocess=preprocess,
            behavior=behavior,
            postprocess=postprocess,
            execution=execution,
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        _validate_config_value(self, type(self), "settings")

    def save(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PipelineGuiSettings":
        return cls.from_json(path.read_text(encoding="utf-8"))



def verify_recorded_source(output: Path, expected: Path | None) -> Path | None:
    """Compare the declared source paths independently of filesystem availability."""
    expected = expected.resolve() if expected is not None else None
    selected = expected
    matched = False
    original_receipt = None
    for source, receipt in _recorded_session_sources(output):
        source = source.resolve()
        if selected is None:
            selected, original_receipt = source, receipt
        elif source != selected:
            origin = original_receipt.name if original_receipt is not None else "the selected original recording"
            raise ValueError(
                f"Conflicting source references for {output}: {receipt.name} names {source}, "
                f"but {origin} names {selected}."
            )
        matched = True
    return selected if matched else None


def verify_config_output(settings: PipelineGuiSettings) -> Path | None:
    """Check a pinned output before restoring an explicitly selected config."""
    if not settings.existing_session_dir:
        return None
    output = Path(settings.existing_session_dir).expanduser().resolve()
    selected = settings.basepath_path
    if selected is None or not output.is_dir():
        raise ValueError(f"Saved output is unavailable or has no selected recording: {output}")
    selected = selected.resolve()
    if settings.multi_day_enabled:
        manifest_path = output / "multi_day_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sources = [Path(value).resolve() for value in manifest["source_sessions"]]
        configured = [Path(value).expanduser().resolve() for value in settings.multi_day_session_paths]
        if (manifest.get("name") != settings.basename or sources != configured or selected not in sources):
            raise ValueError(f"Saved output does not match the selected multi-day recording: {output}")
        saved_selection = settings.multi_day_selected_subepoch_paths
        if saved_selection and (
            {Path(value).expanduser().resolve() for value in saved_selection} !=
            {Path(row["source_subepoch_path"]).resolve() for row in manifest["subepochs"]}
        ):
            raise ValueError(f"Saved output does not match the selected multi-day epochs: {output}")
        return output

    expected = settings.preprocess_source_path
    if expected is None and selected != output:
        expected = selected
    source = verify_recorded_source(output, expected)
    if source is None and expected is not None and settings.basename:
        from scipy.io import loadmat

        if _raw_recording_is_present(output):
            raise ValueError(f"The saved output contains acquisition files and has no original-source receipt: {output}.")
        names = dict.fromkeys((settings.basename, output.name))
        for name in names:
            session_file = output / f"{name}.session.mat"
            if not session_file.is_file():
                continue
            session = loadmat(session_file, simplify_cells=True, variable_names=["session"]).get("session")
            general = session.get("general") if isinstance(session, dict) else None
            if isinstance(general, dict) and general.get("name") in names:
                original = general.get("basePath")
                if isinstance(original, str) and Path(original).expanduser().is_dir():
                    source = Path(original).expanduser().resolve()
                    break
    if expected is None and selected == output and _looks_like_processed_session(output):
        # A processed-only selection is valid even if its acquisition was archived.
        settings.source_basepath = str(source) if source is not None and source.is_dir() else ""
        return output
    if source is not None and not source.is_dir():
        raise ValueError(f"The saved original recording is unavailable: {source} (output: {output}).")
    if (expected is None or source is None or source == output or source != expected.resolve()
            or (selected != output and selected != source)):
        raise ValueError(f"Saved output cannot be matched to the selected original recording: {output}")
    settings.source_basepath = str(source)
    return output


def session_config_path(settings: PipelineGuiSettings) -> Path:
    if settings.local_output_dir is None:
        raise ValueError("Select a session before editing or saving its configuration")
    return settings.local_output_dir / "config" / "pipeline_gui.json"


def prepare_session_sorter_config(
    settings: PipelineGuiSettings, *, missing_source_default: str | None = None
) -> Path | None:
    """Seed an editable session copy once; never overwrite existing edits."""
    text = settings.preprocess.sorter_config_path.strip()
    if not text or not settings.preprocess.run_sorter:
        return None
    source = resolve_project_path(Path(text).expanduser(), root=REPO_ROOT).resolve()
    target = session_config_path(settings).parent / source.name
    if not target.exists():
        if not source.exists() and missing_source_default is not None:
            source = resolve_project_path(
                Path(missing_source_default).expanduser(), root=REPO_ROOT
            ).resolve()
        data = source.read_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(target, data)
    settings.preprocess.sorter_config_path = str(target.resolve())
    return target


def save_session_settings(
    settings: PipelineGuiSettings, *, execution: ExecutionConfig | None = None
) -> None:
    path = session_config_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(settings.to_json())
    if execution is not None:
        payload["execution"] = asdict(_gui_execution_from_snapshot(execution))
    atomic_write_json(path, payload)


def _repair_xml_only_resume_change(settings: PipelineGuiSettings, store: RunStore) -> bool:
    """Repair the known map-loading bug only with matching prior output evidence."""
    from src.execution.session import stage_fingerprints

    failures = sorted((store.run_dir / "stages" / "preprocess").glob("attempt-*/failure.json"))
    if not failures:
        return False
    failure = json.loads(failures[-1].read_text(encoding="utf-8"))
    if "no compatible persistent output contract" not in str(failure.get("message", "")):
        return False
    contract_path = settings.local_output_dir / ".preprocess-output-contract.json"
    if not contract_path.exists():
        return False
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    analysis = store.load_analysis()
    xml = settings.resolved_xml_path()
    if xml is None or not xml.is_file():
        return False
    if hashlib.sha256(xml.read_bytes()).hexdigest() != analysis.artifact_sha256.get("xml"):
        return False
    current = set(settings.preprocess.reject_channels)
    xml_bad = set(settings.xml_excluded_channels())
    run = store.load_run()
    previous_paths = list(run.get("previous_run_dirs") or [])
    if run.get("previous_run_dir"):
        previous_paths.insert(0, run["previous_run_dir"])
    for path in dict.fromkeys(previous_paths):
        previous = RunStore(Path(path))
        if not (previous.run_dir / "analysis_config.json").exists():
            continue
        prior = previous.load_analysis()
        if stage_fingerprints(prior)["preprocess"] != contract.get("stage_fingerprint"):
            continue
        prior_manual = list(prior.settings.get("preprocess", {}).get("reject_channels", []))
        added = current - set(prior_manual)
        if not added or not set(prior_manual).issubset(current) or not added.issubset(xml_bad):
            continue
        candidate = json.loads(settings.to_json())
        candidate["preprocess"]["reject_channels"] = prior_manual
        identity = AnalysisConfig.create(candidate, artifact_sha256=analysis.artifact_sha256)
        if stage_fingerprints(identity)["preprocess"] == contract.get("stage_fingerprint"):
            settings.preprocess.reject_channels = prior_manual
            return True
    return False


def _editable_resume_settings(
    settings: PipelineGuiSettings, session_dir: Path, store: RunStore | None = None
) -> PipelineGuiSettings:
    path = session_dir / "config" / "pipeline_gui.json"
    repaired = False
    if path.exists():
        settings = PipelineGuiSettings.load(path)
        settings.local_root = str(session_dir.parent)
        settings.existing_session_dir = str(session_dir)
    elif store is not None:
        repaired = _repair_xml_only_resume_change(settings, store)
    prepare_session_sorter_config(settings)
    if repaired:
        save_session_settings(settings)
    return settings


@dataclass(frozen=True)
class LocalSessionResume:
    settings: PipelineGuiSettings
    run_dir: Path | None
    metadata_source: str


def _gui_execution_from_snapshot(execution: ExecutionConfig) -> ExecutionGuiSettings:
    def _resource(stage: StageName) -> StageResourceGuiSettings:
        return StageResourceGuiSettings(**execution.resource_for(stage).to_dict())

    return ExecutionGuiSettings(
        requested_backend=execution.requested_backend.value,
        workspace=execution.workspace,
        matlab_path=execution.matlab_path,
        shared_workspace_acknowledged=execution.shared_workspace_acknowledged,
        require_sacct=execution.require_sacct,
        preprocess=_resource(StageName.PREPROCESS),
        sorting=_resource(StageName.SORTING),
        postprocess=_resource(StageName.POSTPROCESS),
    )


def _settings_from_resume_snapshots(
    *,
    session_dir: Path,
    analysis: AnalysisConfig,
    execution: ExecutionConfig,
) -> PipelineGuiSettings:
    settings = PipelineGuiSettings.from_json(json.dumps(analysis.settings))
    settings.execution = _gui_execution_from_snapshot(execution)
    settings.preprocess.preprocess_worker_count = normalize_worker_count(
        execution.resource_for(StageName.PREPROCESS).cpus
    )
    settings.preprocess.sorter_worker_count = normalize_worker_count(
        execution.resource_for(StageName.SORTING).cpus
    )
    settings.postprocess.worker_count = normalize_worker_count(
        execution.resource_for(StageName.POSTPROCESS).cpus
    )
    settings.local_root = str(session_dir.parent)
    # The selected output directory is authoritative for recovery.  In
    # particular, a completed session may have been moved to user-selected
    # storage whose directory name is unrelated to its recording or multi-day
    # basename.  Keep the scientific basename from the immutable analysis
    # snapshot, while pinning output discovery to the selected directory.
    settings.existing_session_dir = str(session_dir)

    if settings.multi_day_enabled:
        if not settings.multi_day_name.strip() or not settings.multi_day_session_paths:
            raise ValueError("Saved multi-day settings are incomplete")
    if settings.local_output_dir != session_dir:
        raise ValueError(
            "Recovered settings do not resolve to the selected local session: "
            f"{settings.local_output_dir} != {session_dir}"
        )
    return settings


def _legacy_session_resume(session_dir: Path) -> LocalSessionResume | None:
    """Recover settings only; output adoption remains the Run controller's job."""
    gui_path = session_dir / "config" / "pipeline_gui.json"
    params_path = session_dir / "preprocessSession_params.json"
    manifest_path = session_dir / "preprocessSession_manifest.json"
    if not any(path.exists() for path in (gui_path, params_path, manifest_path)):
        return None

    if gui_path.exists():
        settings = PipelineGuiSettings.load(gui_path)
        if not settings.basepath.strip() or settings.basename != session_dir.name:
            raise ValueError("Saved GUI settings do not match the selected session basename")
        if settings.multi_day_enabled and not settings.multi_day_session_paths:
            raise ValueError("Saved multi-day settings are incomplete")
        if not settings.multi_day_enabled and settings.source_basepath.strip():
            if Path(settings.source_basepath).name != settings.basename:
                raise ValueError("Saved source and output basenames do not match")
            # The GUI recollects basepath but has no source_basepath widget.
            settings.basepath = settings.source_basepath
        metadata_source = "config/pipeline_gui.json"
    else:
        if not params_path.is_file() or not manifest_path.is_file():
            raise ValueError(
                "Legacy recovery requires both preprocessSession_params.json and "
                "preprocessSession_manifest.json. Load the original GUI config if available."
            )
        params = json.loads(params_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(params, dict) or not isinstance(manifest, dict):
            raise ValueError("Legacy parameters and manifest must be JSON objects")
        source = str(params.get("basepath") or "").strip()
        manifest_source = str(manifest.get("basepath") or "").strip()
        if (
            not source or not manifest_source
            or Path(source).expanduser().resolve() != Path(manifest_source).expanduser().resolve()
            or manifest.get("basename") != session_dir.name
            or Path(source).name != session_dir.name
        ):
            raise ValueError("Legacy parameters and manifest do not identify the selected session")

        # Most producer fields have the same name as their GUI counterpart.
        # TTL fields predate the GUI's lower-case names.
        aliases = {
            "artifact_ttl_channel": "artifact_TTL_channel",
            "artifact_ttl_include_offset": "artifact_TTL_include_offset",
            "artifact_ttl_ms_before": "artifact_TTL_ms_before",
            "artifact_ttl_ms_after": "artifact_TTL_ms_after",
            "artifact_ttl_mode": "artifact_TTL_mode",
        }
        derived_fields = {
            "remove_ttl_artifacts", "remove_highamp_artifacts", "run_sorter",
            "probe_assignments", "preprocess_worker_count", "sorter_worker_count", "overwrite",
        }
        path_fields = {"sorter_path", "sorter_config_path", "matlab_path"}
        preprocess: dict[str, Any] = {}
        missing: list[str] = []
        for item in fields(PreprocessGuiSettings):
            if item.name in derived_fields:
                continue
            key = aliases.get(item.name, item.name)
            if key in params:
                preprocess[item.name] = params[key]
            elif item.name not in path_fields and item.name != "save_concatenated_dat":
                missing.append(key)
        if missing:
            raise ValueError(
                "Legacy parameters lack settings needed for automatic recovery: "
                + ", ".join(missing)
                + ". Load the original GUI config instead."
            )
        for name in path_fields:
            preprocess[name] = str(params.get(name) or "")
        for name in ("sw_channels", "theta_channels", "reject_channels"):
            preprocess[name] = list(preprocess[name] or [])
        preprocess["artifact_ttl_channel"] = preprocess["artifact_ttl_channel"] or 0
        preprocess["remove_ttl_artifacts"] = preprocess["artifact_ttl_group_mode"] != "none"
        preprocess["remove_highamp_artifacts"] = preprocess["artifact_highamp_group_mode"] != "none"
        preprocess["run_sorter"] = bool(
            preprocess["sorter"] and str(preprocess["sorter"]).lower() != "disabled"
        )
        preprocess["preprocess_worker_count"] = normalize_worker_count(
            (params.get("job_kwargs") or {}).get("n_jobs")
        )
        preprocess["sorter_worker_count"] = normalize_worker_count(params.get("matlab_max_workers"))
        settings = PipelineGuiSettings.from_json(json.dumps({
            "basepath": source,
            "subsession_order": list(params.get("subsession_order") or []),
            "subsession_exclusions": list(params.get("subsession_exclusions") or []),
            "subsession_order_is_default": bool(params.get("subsession_order_is_default", False)),
            "xml_path": str(params.get("xml_path") or ""),
            "chanmap_path": str(params.get("chanmap_mat_path") or ""),
            "preprocess": preprocess,
        }))
        multiday_path = session_dir / "multi_day_manifest.json"
        if multiday_path.exists():
            multiday = json.loads(multiday_path.read_text(encoding="utf-8"))
            sessions = multiday.get("source_sessions")
            subepochs = multiday.get("subepochs")
            if (
                multiday.get("name") != session_dir.name
                or not isinstance(sessions, list) or len(sessions) < 2
                or not all(isinstance(path, str) and path.strip() for path in sessions)
                or not isinstance(subepochs, list) or not subepochs
                or not all(
                    isinstance(item, dict) and isinstance(item.get("source_subepoch_path"), str)
                    and item["source_subepoch_path"].strip()
                    for item in subepochs
                )
            ):
                raise ValueError("Legacy multi-day manifest has incomplete session/subepoch selections")
            settings.multi_day_enabled = True
            settings.multi_day_name = session_dir.name
            settings.multi_day_session_paths = sessions
            settings.multi_day_selected_subepoch_paths = [
                item["source_subepoch_path"] for item in subepochs
            ]
        metadata_source = "preprocessSession_params.json + preprocessSession_manifest.json"

    settings.local_root = str(session_dir.parent)
    settings.existing_session_dir = str(session_dir)
    # Loading legacy settings must not carry a producer's old overwrite=True
    # into a new Run. It does not certify that any existing output is complete.
    settings.preprocess.overwrite = False
    settings.postprocess.overwrite = False
    settings.behavior.overwrite = False
    for attribute, name in (("xml_path", f"{settings.basename}.xml"), ("chanmap_path", "chanMap.mat")):
        local_path = session_dir / name
        if local_path.is_file() and (attribute != "chanmap_path" or not settings.chanmap_path.strip()):
            setattr(settings, attribute, str(local_path))
    return LocalSessionResume(settings, None, metadata_source)


def has_behavior_products(folder: Path) -> bool:
    return any((folder / name).is_file() for name in (
        f"{folder.name}.MergePoints.events.mat", f"{folder.name}.animal.behavior.mat",
        f"{folder.name}.IMU.timeseries.mat", "digitalIn.events.mat",
    ))


def load_local_session_resume(session_dir: Path) -> LocalSessionResume:
    """Load saved settings from a persistent or legacy local session output."""
    session_dir = Path(session_dir).expanduser().resolve()
    if not session_dir.is_dir():
        raise NotADirectoryError(f"Local session folder does not exist: {session_dir}")

    claim_path = session_dir / ".pipeline-active-run.json"
    claim = None
    if claim_path.exists():
        try:
            claim = json.loads(claim_path.read_text(encoding="utf-8"))
            claim_session = str(claim.get("session_dir") or "").strip()
            if claim_session and Path(claim_session).expanduser().resolve() != session_dir:
                raise ValueError("Active-session marker belongs to a different output folder")
            if claim.get("kind") == "manual":
                # Curation leases protect writes, but do not prevent reading
                # saved settings. Keep the lease intact, including stale leases.
                claim = claim.get("previous_claim")
                if claim is not None and not isinstance(claim, dict):
                    raise ValueError("Manual-session marker has an invalid previous claim")
        except Exception as exc:
            raise ValueError(
                f"Cannot recover the persistent Run referenced by {claim_path}: {exc}"
            ) from exc

    if claim is not None:
        try:
            if claim.get("kind", "run") != "run":
                raise ValueError("the active-session marker is not a persistent Run")
            run_text = str(claim.get("run_dir") or "").strip()
            if not run_text:
                raise ValueError("the active-session marker has no Run directory")
            run_dir = Path(run_text).expanduser().resolve()
            store = RunStore(run_dir)
            run = store.load_run()
            claim_session = str(claim.get("session_dir") or "").strip()
            if claim_session and Path(claim_session).expanduser().resolve() != session_dir:
                raise ValueError(
                    "Active-session marker belongs to a different output folder"
                )
            claim_run_id = str(claim.get("run_id") or "").strip()
            recorded_run_id = str(run.get("run_id") or "").strip()
            if claim_run_id and claim_run_id != recorded_run_id:
                raise ValueError("Active-session marker Run ID does not match run.json")
            recorded_output = Path(str(run.get("session_output_dir") or "")).expanduser().resolve()
            if recorded_output != session_dir:
                raise ValueError(
                    "Run output folder does not match the selected local session: "
                    f"{recorded_output} != {session_dir}"
                )
            analysis = store.load_analysis()
            recorded_hash = str(run.get("analysis_sha256") or "").strip()
            if recorded_hash and recorded_hash != analysis.sha256:
                raise ValueError(
                    "Run analysis hash does not match its immutable settings snapshot"
                )
            settings = _settings_from_resume_snapshots(
                session_dir=session_dir,
                analysis=analysis,
                execution=store.load_execution(),
            )
            settings = _editable_resume_settings(settings, session_dir, store)
            return LocalSessionResume(settings, run_dir, "persistent_run")
        except Exception as exc:
            raise ValueError(
                f"Cannot recover the persistent Run referenced by {claim_path}: {exc}"
            ) from exc

    final_record = session_dir / "preprocess_run.yaml"
    if final_record.exists():
        try:
            import yaml

            record = yaml.safe_load(final_record.read_text(encoding="utf-8")) or {}
            recorded_output = Path(str(record.get("session_output_dir") or "")).expanduser().resolve()
            if recorded_output != session_dir:
                raise ValueError(
                    "Completed Run output folder does not match the selected local session: "
                    f"{recorded_output} != {session_dir}"
                )
            settings = _settings_from_resume_snapshots(
                session_dir=session_dir,
                analysis=AnalysisConfig.from_dict(dict(record["analysis"])),
                execution=ExecutionConfig.from_dict(dict(record["execution"])),
            )
            settings = _editable_resume_settings(settings, session_dir)
            return LocalSessionResume(settings, None, "preprocess_run.yaml")
        except Exception as exc:
            raise ValueError(f"Cannot recover completed Run metadata from {final_record}: {exc}") from exc

    try:
        recovered = _legacy_session_resume(session_dir)
        if recovered is not None:
            return recovered
    except Exception as exc:
        raise ValueError(f"Cannot recover legacy session settings from {session_dir}: {exc}") from exc

    if has_behavior_products(session_dir):
        raise FileNotFoundError(
            "This folder contains session data but no Ephys run to resume.\n"
            f"Choose the original {session_dir.name} recording as Basepath and set Local work to "
            f"{session_dir.parent}. Open Behavior to load available results."
        )
    raise FileNotFoundError(
        "The selected folder has neither .pipeline-active-run.json nor preprocess_run.yaml: "
        f"{session_dir}. No config/pipeline_gui.json or legacy preprocessSession "
        "parameter/manifest JSON was found. Select the session output folder, "
        "or load the original GUI config."
    )
