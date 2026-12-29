from __future__ import annotations

import csv
from copy import deepcopy
import hashlib
import argparse
import json
import os
import re
import signal
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import tempfile
import time
import uuid
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from .background import start_background_read
from .task_progress import TaskProgress
from .behavior_views import IMU_LABEL, BehaviorViews, result_location
from .run_monitor import (
    ArtifactProgress, LogChunk, LogCursor, artifact_progress_frames, force_stop_scope,
    read_progress_state, read_run_progress, retry_attempt_pending, run_action_identity, selected_attempt_view,
)

from PySide6.QtCore import (
    QEventLoop, QFileSystemWatcher, QPointF, QProcess, QProcessEnvironment,
    QRectF, QSignalBlocker, QStandardPaths, Qt, QTimer, QUrl, Signal,
)
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPalette, QPen, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QProgressDialog,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from src import __version__
from src.preprocess.wildx_imu import export_imu
from src.preprocess.behavior_output import require_local
from src.preprocess.mergepoints import prepare_behavior_timeline
from src.preprocess.behavior import (
    _find_existing_mat,
    load_saved_behavior,
    dlc_point_names,
    discover_dlc_files,
    discover_camera_sync_candidates,
    default_neural_timing,
    CameraDecision,
    load_video_preview,
    tracking_background,
    calibration_ratio_from_line,
    load_tracking_rows,
    low_confidence,
    resolve_dlc_primary_index,
    interpolate_short_gaps_by_epoch,
    process_dlc_behavior,
    tracking_source_stamp,
)
from src.preprocess.io import (
    _apply_explicit_subsession_order,
    _resolve_subsession_entry,
    chanmap_exclusions,
    discover_subsessions,
    load_session_xml_metadata,
    save_cell_explorer_chan_coords,
    set_paths_world_rw,
)
from src.preprocess.transfer import (
    BACKUPS, CONTRACT, MANIFEST, RUN, check_working_tree, file_digest, fingerprint, generated_dat, inventory,
    is_multiday_recovery, local_receipts, remove_inventory, replacement_plan, same_metadata,
    stored_dat_digests, valid_contract, verified_backups,
    COPY_RECORD, CopyItem, OutputChanges, review_copy, verify_copy_items,
)
from src.preprocess.multiday import (
    MULTI_DAY_MANIFEST, MULTI_DAY_SELECTED_SUBEPOCHS_CSV, _common_parent, active_multi_day_sessions,
    default_multi_day_name, discover_multi_day_subepochs,
)
from src.preprocess.wildx_np import (
    has_wildx_np_marker, session_recordings, prepare_session_metadata,
    channel_map_data,
)
from src.preprocess.neuropixels_geometry import NP1_GEOMETRY_NAME, np1_site_geometry
from src.preprocess.paths import find_project_root, reject_links, require_separate_paths, resolve_project_path
from src.phy_metadata import phy_params_path, resolve_phy_dat_path
from src.worker_defaults import default_worker_count, normalize_worker_count
from src.execution.backends import SlurmCapabilities, detect_slurm_capabilities
from src.execution.controller import create_run, resolve_backend
from src.execution.models import BackendName, RequestedBackend, StageName, StageStatus
from src.execution.store import RunStore, atomic_write_text, read_json

from .config_model import (
    SORTING_OUTPUT_PATTERNS,
    BehaviorGuiSettings,
    PipelineGuiSettings,
    PostprocessGuiSettings,
    PreprocessGuiSettings,
    ExecutionGuiSettings,
    StageResourceGuiSettings,
    RunMode,
    parse_float_pair,
    parse_int_list,
    postprocess_output_folder_for_sorting,
    resolve_existing_session_settings,
    verify_config_output,
    verify_recorded_source,
    has_behavior_products,
    load_local_session_resume,
    prepare_session_sorter_config,
)
from .anatomical_map import (
    ANATOMICAL_SOURCE_FILES,
    AnatomicalChannelGroup,
    AnatomicalMapError,
    anatomical_csv_layout,
    channel_groups_from_chanmap_data,
    is_atlaxis_anatomical_csv,
    load_anatomical_map_csv,
    parse_anatomical_map_csv,
    parse_atlaxis_anatomical_csv,
    save_bound_anatomical_csv,
)
from .preflight import CheckResult, postprocess_binary_identity, run_preflight
from .run_pipeline import ERROR_PREFIX, RESULT_PREFIX

if TYPE_CHECKING:
    from .lfp_viewer import LfpViewer


REPO_ROOT = find_project_root(Path(__file__))
CONFIG_DIR = REPO_ROOT / "config"
PUBLIC_DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "preprocess_gui_default_config.json"
LOCAL_DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "preprocess_gui_default_config.local.json"
VENDORED_CELLEXPLORER_ROOT = REPO_ROOT / "external" / "CellExplorer"
MATLAB_SUPPORT_ROOT = REPO_ROOT / "external" / "matlab"
ANATOMICAL_MAP_FILENAME = "anatomical_map.csv"


def _resolve_cell_explorer_source_basepath(
    settings: PipelineGuiSettings,
    local_output_dir: Path,
) -> Path:
    """Resolve the raw waveform root, preferring authoritative multi-day staging."""
    local_output_dir = Path(local_output_dir).expanduser().resolve()
    manifest_path = local_output_dir / MULTI_DAY_MANIFEST
    if not manifest_path.exists():
        source = settings.preprocess_source_path or settings.basepath_path
        if source is None:
            raise ValueError("Cannot resolve the CellExplorer source basepath.")
        return Path(source).expanduser().resolve()

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot read the multi-day manifest for CellExplorer: {manifest_path}"
        ) from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid multi-day manifest object: {manifest_path}")
    if manifest.get("schema_version") != 1:
        raise ValueError(
            "Unsupported multi-day manifest schema for CellExplorer: "
            f"{manifest.get('schema_version')!r} ({manifest_path})"
        )

    manifest_name = str(manifest.get("name") or "").strip()
    if manifest_name != local_output_dir.name:
        raise ValueError(
            "Multi-day manifest name does not match the selected local session: "
            f"manifest={manifest_name or '<missing>'}, session={local_output_dir.name}"
        )

    server_text = str(manifest.get("server_basepath") or "").strip()
    if not server_text:
        raise ValueError(
            f"Multi-day manifest is missing server_basepath: {manifest_path}"
        )
    server_basepath = Path(server_text).expanduser()
    if not server_basepath.is_dir():
        raise FileNotFoundError(
            f"Multi-day staging root is missing: {server_basepath}"
        )

    subepochs = manifest.get("subepochs")
    if not isinstance(subepochs, list) or not subepochs:
        raise ValueError(
            f"Multi-day manifest has no subepochs: {manifest_path}"
        )
    missing: list[Path] = []
    for index, entry in enumerate(subepochs, start=1):
        if not isinstance(entry, dict):
            raise ValueError(
                f"Invalid multi-day subepoch entry {index}: {manifest_path}"
            )
        staged_text = str(entry.get("staged_subepoch_path") or "").strip()
        staged_name = Path(staged_text).name if staged_text else ""
        if not staged_name:
            raise ValueError(
                f"Multi-day subepoch entry {index} is missing staged_subepoch_path: "
                f"{manifest_path}"
            )
        staged_path = server_basepath / staged_name
        if not staged_path.is_dir():
            missing.append(staged_path)
    if missing:
        preview = ", ".join(str(path) for path in missing[:3])
        suffix = "" if len(missing) <= 3 else f", ... ({len(missing)} missing)"
        raise FileNotFoundError(
            "Multi-day staged subepochs required by CellExplorer are missing: "
            f"{preview}{suffix}"
        )
    return server_basepath.resolve()


def _default_config_path() -> Path:
    override = os.environ.get("PREPROCESS_GUI_DEFAULT_CONFIG")
    if override:
        return Path(override).expanduser()
    if LOCAL_DEFAULT_CONFIG_PATH.exists():
        return LOCAL_DEFAULT_CONFIG_PATH
    return PUBLIC_DEFAULT_CONFIG_PATH


DEFAULT_CONFIG_PATH = _default_config_path()


def _default_config_has_backend_choice(path: Path = DEFAULT_CONFIG_PATH) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    execution = payload.get("execution") if isinstance(payload, dict) else None
    return isinstance(execution, dict) and "requested_backend" in execution


def _has_slurm_server_commands(
    capabilities: SlurmCapabilities, *, require_sacct: bool
) -> bool:
    required = (
        capabilities.sbatch,
        capabilities.squeue,
        capabilities.scancel,
        capabilities.sacct if require_sacct else True,
    )
    return all(required)

SORTER_DEFAULTS: dict[str, tuple[str, str]] = {
    "Kilosort": ("sorter/KiloSort1", "sorter/Kilosort1_config.yaml"),
    "Kilosort2_5": ("sorter/Kilosort2.5", "sorter/Kilosort2.5_config.yaml"),
    "kilosort4": ("sorter/Kilosort4", "sorter/Kilosort4_config.yaml"),
    "disabled": ("", ""),
}

NOISE_THRESHOLD_FIELDS = (
    ("firing_rate_lt", "firing rate <= Hz"),
    ("isi_violations_ratio_gt", "ISI violation ratio >"),
    ("isi_violations_count_gt", "ISI violation count >"),
    ("presence_ratio_lt", "presence ratio <"),
    ("snr_lt", "SNR <"),
    ("amplitude_median_lt", "amplitude median abs < uV"),
    ("amplitude_median_gt", "amplitude median abs > uV"),
)


def _settings_as_parameter_defaults(settings: PipelineGuiSettings) -> PipelineGuiSettings:
    defaults = PipelineGuiSettings.from_json(settings.to_json())
    defaults.basepath = ""
    defaults.local_root = ""
    defaults.source_basepath = ""
    defaults.existing_session_dir = ""
    defaults.xml_path = ""
    defaults.chanmap_path = ""
    defaults.multi_day_enabled = False
    defaults.multi_day_name = ""
    defaults.multi_day_session_paths = []
    defaults.multi_day_selected_subepoch_paths = []
    defaults.multi_day_subepoch_order = []
    defaults.subsession_order = []
    defaults.subsession_exclusions = []
    defaults.subsession_order_is_default = False
    defaults.preprocess.reject_channels = []
    defaults.preprocess.probe_assignments = []
    defaults.preprocess.matlab_path = ""
    defaults.execution.matlab_path = ""
    defaults.execution.workspace = ""
    defaults.execution.shared_workspace_acknowledged = False
    defaults.postprocess.sorting_phy_folder = ""
    defaults.postprocess.sorting_search_root = ""
    defaults.postprocess.dat_path = ""
    defaults.postprocess.cell_explorer_sorting_folders = []
    return defaults


def _last_settings_path() -> Path:
    folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    return Path(folder) / "preprocess-pipeline-last-settings.json"


def _local_work_history_path() -> Path:
    # The console and desktop launchers can have different Qt application names.
    folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    if not folder:
        raise OSError("No user-local settings directory")
    return Path(folder) / "PreprocessPipeline" / "last-local-work.txt"


def _local_work_folder(text: str) -> Path:
    path = Path(text.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError("Choose an absolute local folder.")
    require_local(path)
    if not path.is_dir():
        raise ValueError(f"Folder is unavailable: {path}")
    return path


def _is_common_sorter_path(text: str) -> bool:
    """Only the repository's sorter assets are known to be reusable defaults."""
    if not text:
        return True
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    sorter_root = REPO_ROOT / "sorter"
    return (Path(os.path.abspath(candidate)).is_relative_to(sorter_root)
            and candidate.resolve().is_relative_to(sorter_root.resolve()))


def _last_session_independent_settings(settings: PipelineGuiSettings) -> PipelineGuiSettings:
    defaults = _settings_as_parameter_defaults(settings)
    default_path, default_config = SORTER_DEFAULTS.get(defaults.preprocess.sorter, ("", ""))
    if not _is_common_sorter_path(defaults.preprocess.sorter_path):
        defaults.preprocess.sorter_path = default_path
    if not _is_common_sorter_path(defaults.preprocess.sorter_config_path):
        defaults.preprocess.sorter_config_path = default_config
    defaults.preprocess.sw_channels = []
    defaults.preprocess.theta_channels = []
    defaults.preprocess.remove_ttl_artifacts = False
    defaults.preprocess.artifact_ttl_group_mode = "none"
    defaults.preprocess.artifact_ttl_channel = 0
    # The optional extra raw copy must be requested for this session.
    defaults.preprocess.save_concatenated_dat = True
    defaults.preprocess.save_raw = False
    defaults.preprocess.overwrite = False
    defaults.postprocess.overwrite = False
    defaults.behavior.camera_adc_channel = 0
    defaults.behavior.camera_sync_selection = "auto"
    defaults.behavior.lab_camera = False
    defaults.behavior.calibration_pixel_distance = 0.0
    defaults.behavior.overwrite = False
    return defaults


def _load_default_settings(path: Path = DEFAULT_CONFIG_PATH) -> PipelineGuiSettings:
    return PipelineGuiSettings.load(path) if path.exists() else PipelineGuiSettings()


def _save_default_settings(settings: PipelineGuiSettings, path: Path = DEFAULT_CONFIG_PATH) -> Path:
    defaults = _settings_as_parameter_defaults(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    defaults.save(path)
    return path


def _default_output_storage_dir(settings: PipelineGuiSettings) -> Path | None:
    basepath = settings.basepath_path
    if basepath is None:
        return None
    if settings.multi_day_enabled and settings.multi_day_name.strip():
        local = settings.local_output_dir
        if local is not None and (local / MULTI_DAY_MANIFEST).is_file():
            reject_links(local / MULTI_DAY_MANIFEST)
            metadata = read_json(local / MULTI_DAY_MANIFEST)
            server = Path(metadata.get("server_basepath") or "")
            if (not server.is_absolute() or server.name != local.name
                    or metadata.get("name") != local.name
                    or [Path(p).resolve() for p in metadata.get("source_sessions", [])]
                    != [Path(p).resolve() for p in settings.multi_day_session_paths]):
                raise ValueError(f"Cannot verify multi-day destination for {local}")
            reject_links(server)
            return server
        sessions = list(map(Path, settings.multi_day_session_paths))
        active = active_multi_day_sessions(sessions, list(map(Path, settings.multi_day_selected_subepoch_paths)))
        return _common_parent(active) / settings.multi_day_name.strip() if active else None
    return basepath


def _guard_output_tree(root: Path, settings: PipelineGuiSettings, *, deleting: bool) -> dict:
    """Never treat a recording or a parent of one as disposable working space."""
    root = root.resolve(strict=True)
    for original in (settings.preprocess_source_path, *map(Path, settings.multi_day_session_paths)):
        if original is not None:
            require_separate_paths(root, original)

    check_working_tree(root, settings.basename, deleting=deleting)
    if deleting:
        if not settings.local_root_path.is_dir() or not root.parent.samefile(settings.local_root_path):
            raise ValueError(f"Cannot verify local output ownership: {root}")
        return local_receipts(root, None if settings.multi_day_enabled else settings.preprocess_source_path)
    return {}


def _delete_verified_output(root: Path, settings: PipelineGuiSettings, identity: os.stat_result,
                            *, verified: dict[Path, tuple] | None = None) -> None:
    if not os.path.samestat(identity, root.stat()):
        raise ValueError(f"Local output directory changed during transfer: {root}")
    _guard_output_tree(root, settings, deleting=True)
    if verified is None or inventory(root) != verified:
        raise ValueError(f"Missing verification or local inventory changed. Retaining {root}")
    remove_inventory(verified)


def _move_local_output_to_storage(
    settings: PipelineGuiSettings,
    *,
    move_dat: bool,
    overwrite: bool,
    clean_after_move: bool,
    destination_dir: Path | None = None,
    source_dir: Path | None = None,
    source_basename: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
    transfer_progress: Callable[[str, int, int], None] | None = None,
    confirmed: tuple[CopyItem, ...] | None = None,
) -> dict[str, Any]:
    local_output_dir = source_dir or settings.local_output_dir
    basename = source_basename or settings.basename
    storage_dir = destination_dir or _default_output_storage_dir(settings)
    if storage_dir is None or not basename:
        raise ValueError("A storage destination and basename are required.")
    if local_output_dir is None:
        raise ValueError("local output directory cannot be resolved.")

    if Path(basename).name != basename or basename in (".", ".."):
        raise ValueError(f"Invalid session basename: {basename}")
    if settings.existing_session_dir:
        reject_links(Path(settings.existing_session_dir))
    else:
        reject_links(settings.local_root_path / basename)
    reject_links(local_output_dir)
    reject_links(storage_dir)
    src_root = local_output_dir.resolve()
    dst_root = storage_dir.expanduser().resolve()

    if confirmed is not None or clean_after_move:
        require_local(src_root)
    if confirmed is None and (src_root / COPY_RECORD).is_file():
        original = _default_output_storage_dir(settings) if settings.multi_day_enabled else settings.preprocess_source_path
        rows, _ = review_copy(src_root, dst_root, basename, original, overwrite=overwrite, include_dat=move_dat)
        confirmed = tuple(row for row in rows if row.eligible)
        if not confirmed:
            return {"basepath": str(dst_root), "storage_dir": str(dst_root), "local_output_dir": str(src_root),
                    "moved": [], "skipped": [{"name": row.source.name, "reason": row.note} for row in rows],
                    "inventory": {"move": [], "retain": []}, "cleaned": False, "overwrite": overwrite,
                    "move_dat": move_dat}
    if confirmed is not None:
        if not confirmed:
            raise ValueError("No eligible outputs selected.")
        verify_copy_items(src_root, dst_root, basename, confirmed, overwrite=overwrite, include_dat=move_dat)
        selected = {row.source for row in confirmed}
        lfp = src_root / f"{basename}.lfp"
        sidecar = lfp.with_suffix(".lfp_metadata.json")
        if sidecar.exists() and ((lfp in selected) != (sidecar in selected)):
            raise ValueError("Select the WILD-X LFP and its timing metadata together.")
        if clean_after_move:
            if any(item.name != COPY_RECORD and item not in selected for item in src_root.iterdir()):
                raise ValueError("Partial copy retains local files. Clear Delete local after verified copy.")

    source_identity = src_root.stat()
    initial = inventory(src_root) if clean_after_move else {}
    storage_identity = dst_root.stat() if dst_root.exists() else None

    copied_bytes = total_bytes = 0
    report_progress = progress_callback is not None or transfer_progress is not None

    def _report(message: str, stage: str = "Preparing") -> None:
        if transfer_progress is not None:
            transfer_progress(stage, copied_bytes, total_bytes)
        if progress_callback is not None:
            progress_callback(f"[transfer] {message}")
        if report_progress:
            reject_links(src_root)
            reject_links(dst_root)
            if not os.path.samestat(source_identity, src_root.stat()) or (
                storage_identity is not None and not os.path.samestat(storage_identity, dst_root.stat())
            ):
                raise ValueError(f"Transfer root changed. Inspect {src_root} and {dst_root}")

    _report(f"Starting copy to storage: {src_root} -> {dst_root}")
    if not src_root.exists() or not src_root.is_dir():
        raise FileNotFoundError(f"Local output directory does not exist: {src_root}")
    require_separate_paths(src_root, dst_root)
    if settings.multi_day_enabled:
        for original in settings.multi_day_session_paths:
            require_separate_paths(dst_root, Path(original))
    if destination_dir is None and settings.multi_day_enabled:
        dst_root.mkdir(parents=False, exist_ok=True)
        storage_identity = dst_root.stat()
    if not dst_root.exists() or not dst_root.is_dir():
        raise NotADirectoryError(
            f"Storage destination does not exist or is not a directory: {dst_root}"
        )
    # A persistent Run marker associates this output folder with immutable Run
    # records, which can live in an external workspace.  Relocating only the
    # session tree would leave those records inconsistent, so reject before
    # staging or changing either tree rather than mutating the Run in place.
    claim_path = src_root / ".pipeline-active-run.json"
    if claim_path.exists():
        raise ValueError(
            "Cannot move an output folder with .pipeline-active-run.json. "
            "Resume or resolve the persistent Run before moving its outputs."
        )

    manifest = _guard_output_tree(src_root, settings, deleting=clean_after_move)
    original = _default_output_storage_dir(settings) if settings.multi_day_enabled else settings.preprocess_source_path
    backup_items = (verified_backups(src_root, basename, allow_partial=not clean_after_move)
                    if confirmed is None else {})
    session_xml_name = f"{basename}.xml"
    destination_xml = dst_root / session_xml_name
    reject_links(destination_xml)
    destination_has_xml = destination_xml.exists()
    if destination_has_xml and not destination_xml.is_file():
        raise FileExistsError(f"Expected a regular session XML. Preserving {destination_xml}")
    excluded: dict[str, str] = {
        COPY_RECORD: "local copy history",
        BACKUPS: "only verified backups retired after copy" if backup_items else "unverified backups retained",
        CONTRACT: "local recovery contract",
        f"{basename}.rhd": "input metadata already belongs in basepath",
        "@eaDir": "system metadata folder",
    }
    if not move_dat:
        excluded[f"{basename}.dat"] = "move basename.dat is off"

    move_items: list[tuple[Path, Path]] = []
    skipped: list[dict[str, str]] = []
    duplicates: dict[Path, Path] = {}
    dat_inputs: dict[Path, tuple] = {}
    reuse_trees: set[Path] = set()
    prior_dat = stored_dat_digests(dst_root) if overwrite and confirmed is None else {}
    from src.execution.session import preprocess_products

    figure_dirs = {p.parent for p in preprocess_products(src_root, basename) if p.parent != src_root}
    _report("Scanning output inventory")
    if confirmed is not None:
        move_items = [(row.source, row.target) for row in confirmed]
    for child in sorted(src_root.iterdir() if confirmed is None else (), key=lambda p: p.name.lower()):
        reason = excluded.get(child.name)
        if is_multiday_recovery(child):
            reason = "multi-day recovery material retained locally"
        target = dst_root / child.name
        if (settings.multi_day_enabled and child.name in (MULTI_DAY_MANIFEST, MULTI_DAY_SELECTED_SUBEPOCHS_CSV)
                and target.exists()):
            reject_links(target)
            if not same_metadata(child, target, basename):
                raise FileExistsError(f"Multi-day metadata differs. Preserving {target}")
            duplicates[child] = target
            skipped.append({"name": child.name, "reason": "identical multi-day metadata"})
            continue
        if reason is None and child.name == session_xml_name and destination_has_xml:
            reason = "destination session XML already exists"
        elif (
            reason is None
            and child.suffix.lower() == ".xml"
            and child.name != session_xml_name
        ):
            reason = "input metadata XML stays local"
        elif reason is None and child.suffix.lower() == ".rhd":
            reason = "input metadata/raw source file stays local"
        if clean_after_move and child.name == f"{basename}.rhd" and not (dst_root / child.name).exists():
            reason = None
        if reason is not None:
            if clean_after_move:
                other = dst_root / child.name
                if child.name == BACKUPS and backup_items:
                    reason = "verified local output backups scheduled for removal"
                elif child.name == CONTRACT and valid_contract(child, src_root):
                    reason = "verified local recovery contract scheduled for removal"
                elif child.name == f"{basename}.dat" and generated_dat(child, manifest):
                    reason = "regenerable working DAT excluded and scheduled for removal"
                    dat_inputs = {Path(p).resolve(): fingerprint(Path(p).resolve()) for p in manifest["subsession_paths"]}
                elif child.name in (session_xml_name, f"{basename}.rhd") and other.is_file():
                    reject_links(other)
                    if not same_metadata(child, other, basename):
                        raise ValueError(f"Untransferred metadata differs. Retaining {child}")
                    duplicates[child] = other
                else:
                    raise ValueError(f"Unverified or untransferred item. Retaining {child}")
            skipped.append({"name": child.name, "reason": reason})
            continue
        if (overwrite and child.is_dir() and target.is_dir()
                and (any(child.match(pattern) for pattern in SORTING_OUTPUT_PATTERNS)
                     or child.name.endswith("_spi"))):
            reject_links(target)
            reuse_trees.add(target)
        if (overwrite and child.is_file() and child.suffix.lower() == ".dat" and target.is_file()):
            reject_links(target)
            if child.name not in prior_dat and file_digest(child) == file_digest(target):
                duplicates[child] = target
                skipped.append({"name": child.name, "reason": "identical existing binary preserved"})
                continue
        if overwrite and (child.name == "config" or child in figure_dirs) and child.is_dir() and target.is_dir():
            reject_links(target)
            move_items.extend((item, target / item.name) for item in child.iterdir())
        else:
            move_items.append((child, target))

    # Place recovery records last so they can reuse the verified binary hashes.
    move_items.sort(key=lambda pair: pair[0].name in (RUN, MANIFEST))
    conflicts = [dst for _src, dst in move_items if dst not in reuse_trees and (dst.exists() or dst.is_symlink())]
    if confirmed is not None:
        expected = {row.target for row in confirmed if row.action == "Replace"}
        if set(conflicts) != expected:
            raise FileExistsError("Storage changed after confirmation. Review the copy again.")
    if conflicts and not overwrite:
        shown = "\n".join(str(path) for path in conflicts[:20])
        suffix = "\n..." if len(conflicts) > 20 else ""
        raise FileExistsError(
            "Destination already exists. Existing items preserved:\n"
            f"{shown}{suffix}"
        )

    replacements = replacement_plan(src_root, dst_root, basename, conflicts, original, prior_dat) if conflicts else {}
    if confirmed is not None:
        verify_copy_items(src_root, dst_root, basename, confirmed, overwrite=overwrite, include_dat=move_dat)
    if not move_items and clean_after_move:
        raise ValueError(f"No outputs to verify. Retaining {src_root}")

    def _path_size(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())

    def _content_signature(path: Path, *, phase: str = "") -> tuple[tuple[str, str, str], ...]:
        """Return a content-aware, symlink-safe inventory rooted at *path*."""
        entries: list[tuple[str, str, str]] = []
        if phase:
            _report(f"{phase}: {path.name}", "Verifying")
        last_progress = time.monotonic()

        def digest(file_path: Path) -> str:
            nonlocal last_progress
            hasher = hashlib.sha256()
            verified_bytes = 0
            file_bytes = file_path.stat().st_size if report_progress else 0
            with file_path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(block)
                    if phase and report_progress:
                        verified_bytes += len(block)
                        now = time.monotonic()
                        if now - last_progress >= 1.0:
                            percent = 100.0 * verified_bytes / file_bytes if file_bytes else 100.0
                            relative = file_path.relative_to(path) if file_path != path else path.name
                            _report(
                                f"{phase}: {path.name} / {relative} {percent:.1f}% "
                                f"({verified_bytes:,} / {file_bytes:,} bytes)", "Verifying",
                            )
                            last_progress = now
            return hasher.hexdigest()

        def visit(item: Path, relative: Path) -> None:
            reject_links(item)
            if item.is_dir():
                entries.append((relative.as_posix(), "directory", ""))
                for child in sorted(item.iterdir(), key=lambda candidate: candidate.name):
                    visit(child, relative / child.name)
            elif item.is_file():
                entries.append((relative.as_posix(), "file", digest(item)))
            else:
                raise ValueError(f"Unsupported output item for transactional move: {item}")

        visit(path, Path("."))
        return tuple(entries)

    def _relocate(value: Any) -> Any:
        if isinstance(value, dict):
            # Original inputs and the external execution workspace stay put.
            fixed = {"source_basepath", "basepath", "multi_day_session_paths", "workspace",
                     "local_root", "localpath", "subsession_paths"}
            return {key: item if key in fixed else _relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_relocate(item) for item in value]
        if isinstance(value, str):
            path = Path(value)
            if path.is_relative_to(src_root) and ".." not in path.parts:
                return str(dst_root / path.relative_to(src_root))
        return value

    def _rewrite_relocated_paths(path: Path) -> None:
        reject_links(path)
        if not path.is_file() or (path.name not in {RUN, "params.py"} and path.suffix.lower() != ".json"):
            return
        text = path.read_text(encoding="utf-8", errors="surrogateescape")
        if path.name == RUN or path.suffix.lower() == ".json":
            import yaml

            payload = yaml.safe_load(text) if path.name == RUN else json.loads(text)
            if path.name == RUN and not isinstance(payload, (dict, list, type(None))):
                raise ValueError(f"Invalid recovery record: {path}")
            updated = _relocate(payload)
            if path.name in (RUN, MANIFEST) and isinstance(updated, dict):
                updated["relocated_to_storage"] = True
                # A new receipt only vouches for binaries verified in this transfer.
                updated["storage_dat_sha256"] = {
                    dst.name: signature[0][2] for dst, signature in staged_signatures.items()
                    if dst.parent == dst_root and dst.suffix.lower() == ".dat" and signature[0][1] == "file"
                }
            if updated == payload:
                return
            rewritten = yaml.safe_dump(updated, sort_keys=False) if path.name == RUN else json.dumps(updated, indent=2)
        else:
            pattern = r"""(?<![\w./\\])""" + re.escape(str(src_root)) + r"""(?=[/\\'"]|$)"""
            rewritten = re.sub(pattern, lambda _: str(dst_root), text)
            if rewritten == text:
                return
        # Only a private staged copy may be rewritten, never a linked file.
        reject_links(path)
        if path.stat().st_nlink != 1:
            raise ValueError(f"Unexpected hard link in staging: {path}")
        with path.open("r+b") as handle:
            handle.write(rewritten.encode("utf-8", errors="surrogateescape"))
            handle.truncate()

    inventory_move = [{"name": str(src.relative_to(src_root)), "bytes": _path_size(src)}
                      for src, _dst in move_items]

    total_bytes = sum(item["bytes"] for item in inventory_move)
    last_copy_progress = time.monotonic()

    def _report_copy(path: Path, *, force: bool = False) -> None:
        nonlocal last_copy_progress
        if not report_progress:
            return
        now = time.monotonic()
        if force or now - last_copy_progress >= 1.0:
            percent = 100.0 * copied_bytes / total_bytes if total_bytes else 100.0
            _report(
                f"Copying {percent:.1f}% ({copied_bytes:,} / {total_bytes:,} bytes): "
                f"{path.relative_to(src_root)}", "Copying",
            )
            last_copy_progress = now

    created: dict[Path, os.stat_result] = {}
    published: dict[Path, os.stat_result] = {}

    def check_staged(path: Path) -> None:
        reject_links(path)
        if path not in created or not os.path.samestat(created[path], path.stat()):
            raise ValueError(f"Staging item changed or is not owned by this transfer: {path}")

    def _copy_with_progress(source: Path, dst: Path) -> None:
        nonlocal copied_bytes
        reject_links(source)
        check_staged(dst.parent)
        if source.is_dir():
            dst.mkdir()
            created[dst] = dst.stat()
            for child in source.iterdir():
                _copy_with_progress(child, dst / child.name)
            return
        if not source.is_file():
            raise ValueError(f"Unsupported transfer item: {source}")
        with source.open("rb") as source_handle, Path(dst).open("xb") as destination_handle:
            created[dst] = dst.stat()
            for block in iter(lambda: source_handle.read(8 * 1024 * 1024), b""):
                destination_handle.write(block)
                copied_bytes += len(block)
                _report_copy(source)
        check_staged(dst)

    _report(f"Ready to copy {len(move_items)} item(s), {total_bytes:,} bytes")
    reject_links(dst_root)
    staging: Path | None = None
    for _attempt in range(10):
        candidate = dst_root / f".{basename}.move-staging-{uuid.uuid4().hex}"
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        staging = candidate
        created[staging] = staging.stat()
        break
    if staging is None:
        raise FileExistsError(f"Could not allocate a unique move staging directory under {dst_root}")
    moved: list[dict[str, str]] = []
    staged_signatures: dict[Path, tuple[tuple[str, str, str], ...]] = {}
    publication_skipped_sources: set[Path] = set()
    backups: dict[Path, Path] = {}
    source_signatures = {}
    staged_paths: dict[Path, Path] = {}

    def verify_reused_tree(target: Path) -> None:
        for relative, kind, digest in staged_signatures[target]:
            path = target / relative
            reject_links(path)
            if ((kind == "file" and (not path.is_file() or file_digest(path) != digest))
                    or (kind == "directory" and not path.is_dir())):
                raise FileExistsError(f"Preserving changed sorting output: {path}")

    def publish(staged: Path, target: Path) -> None:
        check_staged(staged)
        reject_links(target)
        if staged.is_dir():
            target.mkdir()
            published[target] = target.stat()
            for child in list(staged.iterdir()):
                publish(child, target / child.name)
            check_staged(staged)
            staged.rmdir()
            return
        try:
            os.link(staged, target)
        except FileExistsError:
            raise
        except OSError:
            if confirmed is not None and os.name == "nt":
                # Windows rename is no-clobber. Avoid a partially written public
                # file when an SMB destination cannot create hard links.
                check_staged(staged)
                reject_links(target)
                os.rename(staged, target)
                published[target] = target.stat()
                return
            with staged.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
        published[target] = target.stat()
        check_staged(staged)
        staged.unlink()

    try:
        # Stage a byte-for-byte copy before modifying either canonical tree.
        for index, (src, dst) in enumerate(move_items):
            staged = staging / src.name if src.parent == src_root else staging / f"{index}-{src.name}"
            staged_paths[src] = staged
            _report(f"Copying item: {src.name}", "Copying")
            _copy_with_progress(src, staged)
            _report_copy(src, force=True)
            # First prove that the raw copy is exact.  Metadata rewriting below
            # is intentional and therefore validated separately.
            source_signatures[src] = _content_signature(src, phase="Verifying source")
            if source_signatures[src] != _content_signature(
                staged, phase="Verifying staged copy"
            ):
                raise IOError(f"Staged transfer validation failed for {src}")
            _report(f"Updating recovery paths: {src.name}", "Updating paths")
            for candidate in [staged, *staged.rglob("*")] if staged.is_dir() else [staged]:
                check_staged(candidate)
                _rewrite_relocated_paths(candidate)
            # A binary was already verified above and cannot contain relocated metadata.
            if staged.is_file() and staged.suffix.lower() in {".dat", ".lfp", ".mat"}:
                staged_signatures[dst] = source_signatures[src]
            else:
                staged_signatures[dst] = _content_signature(staged, phase="Verifying prepared output")

        # A previously copied sorter tree can contain manual curation. Only
        # compare the expected paths and never update or remove its children.
        for target in reuse_trees:
            verify_reused_tree(target)
            staged = staged_paths[src_root / target.name]
            for relative, kind, _ in reversed(staged_signatures[target]):
                path = staged / relative
                check_staged(path)
                if kind == "directory":
                    path.rmdir()
                else:
                    path.unlink()
            skipped.append({"name": target.name, "reason": "verified sorting output already present"})

        # Journal before moving anything. Backups are outside the staged items
        # and survive interrupts, failed publication and failed restoration.
        for src, dst in move_items:
            if dst in reuse_trees:
                continue
            staged = staged_paths[src]
            _report(f"Publishing to storage: {dst.name}", "Publishing")
            if confirmed is not None:
                row = next(item for item in confirmed if item.target == dst)
                verify_copy_items(src_root, dst_root, basename, (row,), overwrite=overwrite, include_dat=move_dat)
                if src.is_file() and dst in replacements and _content_signature(src) != source_signatures[src]:
                    raise ValueError(f"Local output changed before publication: {src}")
                if not dst.parent.exists() and dst.parent.parent == dst_root:
                    reject_links(dst.parent)
                    dst.parent.mkdir()
                reject_links(dst)
                if not os.path.samestat(storage_identity, dst_root.stat()):
                    raise ValueError("Storage directory changed during transfer.")
            if dst in replacements:
                check_staged(staging)
                if dst.stat().st_nlink != 1 or fingerprint(dst) != replacements[dst]:
                    raise ValueError(f"Destination changed before replacement: {dst}")
                backup = staging / f".prior-{uuid.uuid4().hex}"
                backups[dst] = backup
                os.replace(dst, backup)
                if fingerprint(backup) != replacements[dst]:
                    raise ValueError(f"Unexpected backup identity: {backup}")
            try:
                publish(staged, dst)
            except FileExistsError:
                reject_links(dst)
                if src.name != session_xml_name or not staged.is_file() or not dst.is_file():
                    raise
                if clean_after_move:
                    if not same_metadata(src, dst, basename):
                        raise ValueError(f"Late XML differs. Retaining {src}")
                    duplicates[src] = dst
                publication_skipped_sources.add(src)
                skipped.append({"name": src.name, "reason": "destination session XML appeared during transfer"})
                check_staged(staged)
                staged.unlink()
                continue
            moved.append({"name": dst.name, "path": str(dst), "bytes": _path_size(dst)})

        for src, dst in move_items:
            if src in publication_skipped_sources or dst in reuse_trees:
                continue
            if _content_signature(dst, phase="Verifying storage output") != staged_signatures[dst]:
                raise IOError(f"Published transfer validation failed for {dst}")

        for target, identity in published.items():
            reject_links(target)
            if not os.path.samestat(identity, target.stat()) or (
                target.is_file() and target.stat().st_nlink != 1
            ):
                continue
            set_paths_world_rw([target])
    except BaseException as exc:
        for dst, backup in reversed(backups.items()):
            try:
                reject_links(dst)
                reject_links(backup)
                if not backup.exists() or fingerprint(backup) != replacements[dst]:
                    continue
                if dst.exists():
                    if dst not in published or not os.path.samestat(published[dst], dst.stat()):
                        continue
                    if _content_signature(dst) != staged_signatures[dst]:
                        continue
                os.replace(backup, dst)
            except (OSError, ValueError):
                # Leave the only surviving prior copy for manual recovery.
                continue
        message = (
            f"Copy interrupted. Source retained at {src_root}. Inspect partial outputs at "
            f"{dst_root} and staging at {staging} before retrying."
        )
        if progress_callback is not None:
            progress_callback(f"[transfer] {message}")
        if isinstance(exc, Exception):
            raise OSError(f"{message} {exc}") from exc
        raise

    # No callback may intervene between the final checks and removal.
    if clean_after_move:
        _report(f"Deleting verified local output: {src_root}", "Cleaning up")
    try:
        check_staged(staging)
        if clean_after_move or backups or (backup_items and move_items):
            if storage_identity is None or not os.path.samestat(storage_identity, dst_root.stat()):
                raise ValueError(f"Storage changed: {dst_root}")
            for src, dst in move_items:
                if src in duplicates:
                    continue
                if dst in reuse_trees:
                    verify_reused_tree(dst)
                if (_content_signature(src) != source_signatures[src]
                        or (dst not in reuse_trees and _content_signature(dst) != staged_signatures[dst])):
                    raise ValueError(f"Transfer changed: {src} -> {dst}")
            for src, dst in duplicates.items():
                reject_links(dst)
                if not dst.is_file() or file_digest(src) != file_digest(dst):
                    raise ValueError(f"Unverified duplicate: {src}")
            for dst, identity in published.items():
                if not os.path.samestat(identity, dst.stat()):
                    raise ValueError(f"Storage item changed: {dst}")
        if clean_after_move:
            if dat_inputs and manifest.get("dat_evidence") and not generated_dat(src_root / f"{basename}.dat", manifest):
                raise ValueError("Unchecked DAT or original recording changed during transfer")
            if any(fingerprint(p) != identity for p, identity in dat_inputs.items()):
                raise ValueError("Original DAT inputs changed during transfer")
            _delete_verified_output(src_root, settings, source_identity, verified=initial)
        elif backup_items and move_items:
            _guard_output_tree(src_root, settings, deleting=True)
            if verified_backups(src_root, basename, allow_partial=True) != backup_items:
                raise ValueError(f"Backup inventory changed: {src_root / BACKUPS}")
            remove_inventory(backup_items)
        remove_inventory({backup: replacements[dst] for dst, backup in backups.items()})
        staging.rmdir()
    except (OSError, ValueError) as exc:
        raise OSError(
            f"Cleanup stopped. Inspect local files at {src_root}, storage at {dst_root} "
            f"and recovery files at {staging}: {exc}"
        ) from exc

    cleaned = clean_after_move
    if progress_callback is not None:
        progress_callback(f"[transfer] Copy to storage complete: {dst_root}; local output deleted: {cleaned}")
    return {
        "basepath": str(dst_root),
        "storage_dir": str(dst_root),
        "local_output_dir": str(src_root),
        "moved": moved,
        "skipped": skipped,
        "inventory": {
            "move": [
                item
                for item in inventory_move
                if (src_root / item["name"]) not in publication_skipped_sources
            ],
            "retain": skipped,
            "delete_local": clean_after_move,
        },
        "overwrite": overwrite,
        "move_dat": move_dat,
        "clean_after_move": clean_after_move,
        "cleaned": cleaned,
    }


def _move_local_output_to_basepath(
    settings: PipelineGuiSettings, *, move_dat: bool, overwrite: bool, clean_after_move: bool
) -> dict[str, Any]:
    """Backward-compatible wrapper for the former fixed-basepath operation."""
    return _move_local_output_to_storage(
        settings,
        move_dat=move_dat,
        overwrite=overwrite,
        clean_after_move=clean_after_move,
    )


class NoWheelComboBox(QComboBox):
    def wheelEvent(self, event: Any) -> None:
        event.ignore()


class NoWheelSpinBox(QSpinBox):
    def wheelEvent(self, event: Any) -> None:
        event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event: Any) -> None:
        event.ignore()


class HorizontalOnlyScrollArea(QScrollArea):
    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        content = self.widget()
        if content is None:
            return
        content.resize(
            max(content.minimumSizeHint().width(), self.viewport().width()),
            self.viewport().height(),
        )


class ChanMapCanvas(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(214, 165)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(10.0, 4.8), facecolor="#101216")
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(210, 160)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._ax: Any | None = None
        self._full_limits: dict[Any, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._points_by_axes: dict[Any, dict[str, np.ndarray]] = {}
        self._np_markers: list[tuple[Any, float, float]] = []
        self._face_labels: list[tuple[Any, Any]] = []
        self._face_info: dict[tuple[int, int], str] = {}
        self._drag_start: tuple[float, float] | None = None
        self._pan_start: tuple[float, float, tuple[float, float], tuple[float, float]] | None = None
        self._selection_patch: Rectangle | None = None
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_button_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_button_release)
        self.canvas.mpl_connect("draw_event", self._update_display_sizes)
        layout.addWidget(self.canvas, 1)
        self.show_empty()

    def show_empty(self, message: str = "Load chanMap.mat") -> None:
        self._points_by_axes.clear()
        self._full_limits.clear()
        self._np_markers.clear()
        self._face_labels.clear()
        self._face_info.clear()
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.065, right=0.985, bottom=0.10, top=0.94)
        self._ax = ax
        self._drag_start = None
        self._pan_start = None
        self._selection_patch = None
        ax.set_facecolor("#101216")
        ax.text(0.5, 0.5, message, ha="center", va="center", color="#d4d4d4", wrap=True)
        ax.set_axis_off()
        self.canvas.draw_idle()
        self.canvas.setToolTip("")

    def load_chanmap(self, path: Path) -> None:
        if not path.exists():
            self.show_empty(f"chanMap not found: {path}")
            return
        self.render_chanmap(loadmat(path), source=path)

    def _draw_face_pairs(self, ax, data, x, y, probes, channels, connected, finite):
        """Split only coincident XY sites with two distinct Z values on one probe."""
        paired = np.zeros_like(finite)
        z = np.asarray(data.get("zcoords", []), dtype=float).reshape(-1)
        if not z.size:
            return paired
        if z.size != x.size:
            raise ValueError("chanMap Z coordinates and channel IDs must have equal lengths.")
        groups = {}
        for i in np.flatnonzero(finite & np.isfinite(z)):
            groups.setdefault((probes[i], x[i], y[i]), []).append(i)
        pairs = [sorted(indices, key=z.__getitem__) for indices in groups.values()
                 if len(indices) == 2 and z[indices[0]] != z[indices[1]]]
        if not pairs:
            return paired

        # Atlaxis specifies physical faces in contact_ids. Without that metadata,
        # label by actual Z order rather than guessing an anatomical orientation.
        ids = np.asarray(data.get("contact_ids", [])).reshape(-1)
        named = ids.size == x.size and all(
            "_front_" in str(ids[a]).lower() and "_back_" in str(ids[b]).lower()
            for a, b in pairs
        )
        names = ("Front", "Back") if named else ("Lower Z", "Higher Z")
        colors = ("#63dfed", "#ffb35c")
        excluded_color = "#ff696f"
        for side, indices in enumerate(np.asarray(pairs).T):
            levels = np.unique(z[indices])
            suffix = f"  (Z = {levels[0]:g} µm)" if levels.size == 1 else ""
            ax.scatter([], [], c=colors[side], s=30, linewidths=0, label=names[side] + suffix)
        show_labels = np.count_nonzero(finite) <= 256
        for a, b in pairs:
            paired[[a, b]] = True
            face_colors = [color if connected[i] else excluded_color for i, color in zip((a, b), colors)]
            ax.plot(x[a], y[a], marker="o", markersize=9, fillstyle="left",
                    markerfacecolor=face_colors[0], markerfacecoloralt=face_colors[1],
                    markeredgecolor="#252525", markeredgewidth=0.4, linestyle="none", zorder=2)
            lines = [f"Probe {probes[a]} | x={x[a]:g} µm | y={y[a]:g} µm | 0-based channels"]
            labels = []
            for side, i in enumerate((a, b)):
                state = "active" if connected[i] else "excluded"
                lines.append(f"{names[side]} | channel {channels[i]} | z={z[i]:g} µm | {state}")
                if show_labels:
                    labels.append(ax.annotate(
                        str(channels[i]), (x[i], y[i]), xytext=(-7 if side == 0 else 7, 0),
                        textcoords="offset points", fontsize=8, va="center",
                        ha="right" if side == 0 else "left", color=face_colors[side],
                        clip_on=True, zorder=4,
                    ))
            if labels:
                self._face_labels.append(tuple(labels))
            for i in (a, b):
                self._face_info[probes[i], channels[i]] = "\n".join(lines)
        if np.any(paired & ~connected):
            ax.scatter([], [], c=excluded_color, s=30, linewidths=0, label="Excluded")
        return paired

    def render_chanmap(self, data: dict[str, Any], *, source: Path | str) -> None:
        x = np.asarray(data["xcoords"], dtype=float).reshape(-1)
        y = np.asarray(data["ycoords"], dtype=float).reshape(-1)
        kcoords = np.asarray(data.get("kcoords", np.ones_like(x))).reshape(-1)
        probe_ids = np.asarray(data.get("probe_ids", np.ones_like(x))).reshape(-1).astype(int)
        connected = np.asarray(data["connected"], dtype=float).reshape(-1) > 0
        device_ch = np.asarray(
            data["chanMap0ind"] if "chanMap0ind" in data else np.asarray(data["chanMap"]).reshape(-1) - 1
        ).reshape(-1).astype(int)

        n = min(len(x), len(y), len(kcoords), len(probe_ids), len(connected), len(device_ch))
        x, y, kcoords = x[:n], y[:n], kcoords[:n]
        probe_ids, connected, device_ch = probe_ids[:n], connected[:n], device_ch[:n]
        site_ids = np.asarray(data.get("site_ids", np.full(n, -1))).reshape(-1)[:n].astype(int)
        profile = str(np.asarray(data.get("geometry_profile", "")).reshape(-1)[0])
        is_np1 = profile == NP1_GEOMETRY_NAME
        unique_probes = sorted(set(probe_ids.tolist()))
        finite = np.isfinite(x) & np.isfinite(y)

        self._np_markers.clear()
        self._face_labels.clear()
        self._face_info.clear()
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.065, right=0.985, bottom=0.10, top=0.94)
        ax.set_title("Probe layout", color="#f5f5f5", fontsize=11)
        self._ax = ax
        self._drag_start = None
        self._pan_start = None
        self._selection_patch = None
        self._full_limits.clear()
        self._points_by_axes.clear()
        palette = [
            "#80deea", "#b39ddb", "#a5d6a7", "#ffcc80", "#90caf9",
            "#ce93d8", "#c5e1a5", "#f48fb1", "#bcaaa4", "#fff59d",
            "#9fa8da", "#ffab91", "#b0bec5", "#81c784", "#64b5f6",
            "#e6ee9c", "#f8bbd0", "#d7ccc8", "#b2dfdb", "#d1c4e9",
        ]
        color_by_probe = {probe: palette[index % len(palette)] for index, probe in enumerate(unique_probes)}
        ax.set_facecolor("#101216")
        point_xy = [np.column_stack((x[finite], y[finite]))]
        point_channels = [device_ch[finite]]
        point_probes = [probe_ids[finite]]
        point_sites = [site_ids[finite]]
        point_connected = [connected[finite]]
        inactive_label = "Inactive sites"

        if is_np1:
            geometry = np1_site_geometry()
            for port in unique_probes:
                known = (finite & (probe_ids == port) & (site_ids >= 0)
                         & (site_ids < len(geometry["site_ids"])))
                if not np.any(known):
                    continue
                # Locate the complete physical catalog from a recorded site.
                first = int(np.flatnonzero(known)[0])
                offset = x[first] - geometry["xcoords"][site_ids[first]]
                gx = geometry["xcoords"] + offset
                gy = geometry["ycoords"]
                inactive = ~np.isin(geometry["site_ids"], site_ids[known & connected])
                dots = ax.scatter(
                    gx[inactive], gy[inactive], c="#78818f", s=1, linewidths=0,
                    clip_on=True, zorder=1, label=inactive_label,
                )
                self._np_markers.append((dots, 10., 1.1))
                inactive_label = "_nolegend_"
                unrecorded = ~np.isin(geometry["site_ids"], site_ids[known])
                count = int(np.count_nonzero(unrecorded))
                point_xy.append(np.column_stack((gx[unrecorded], gy[unrecorded])))
                point_channels.append(np.full(count, -1, dtype=int))
                point_probes.append(np.full(count, port, dtype=int))
                point_sites.append(geometry["site_ids"][unrecorded])
                point_connected.append(np.zeros(count, dtype=bool))

        paired = np.zeros_like(finite) if is_np1 else self._draw_face_pairs(
            ax, data, x, y, probe_ids, device_ch, connected, finite
        )
        for port in unique_probes:
            active = finite & ~paired & connected & (probe_ids == port)
            if not is_np1 and not np.any(active):
                continue
            dots = ax.scatter(
                x[active], y[active], c=color_by_probe[port], s=1 if is_np1 else 35,
                edgecolor="none" if is_np1 else "#252525",
                linewidth=0 if is_np1 else 0.25, clip_on=True, zorder=2,
                label=f"Probe {port}",
            )
            if is_np1:
                self._np_markers.append((dots, 7., 1.5))
        excluded = finite & ~paired & ~connected
        if np.any(excluded) and not is_np1:
            ax.scatter(
                x[excluded], y[excluded], c="#ff6b6b", marker="x", s=48,
                linewidth=1.4, clip_on=True, zorder=3,
                label="_nolegend_" if np.any(paired & ~connected) else "Excluded",
            )
        if not is_np1 and np.count_nonzero(finite) <= 256:
            for point in np.flatnonzero(finite & ~paired):
                ax.annotate(
                    str(int(device_ch[point])), (x[point], y[point]),
                    xytext=(0, 4), textcoords="offset points", fontsize=7,
                    ha="center", color="#e5e7eb" if connected[point] else "#f87171",
                    clip_on=True, zorder=4,
                )
        ax.legend(loc="upper right", facecolor="#252525", edgecolor="#555555",
                  labelcolor="#e5e7eb", fontsize=9, markerscale=1.5, borderaxespad=0.8,
                  ncol=3 if np.any(paired) else 1)
        ax.set_xlabel("x (um)", color="#d4d4d4")
        ax.set_ylabel("y (um)", color="#d4d4d4")
        ax.tick_params(colors="#a3a3a3", labelsize=9)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        for spine in ax.spines.values():
            spine.set_color("#505050")
        # Fill the axes area and preserve equal units by expanding the view limits.
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_axisbelow(True)
        ax.grid(True, alpha=0.18, color="#737373")
        xy = np.concatenate(point_xy, axis=0)
        if xy.size:
            x_min, y_min = np.min(xy, axis=0)
            x_max, y_max = np.max(xy, axis=0)
            x_pad = max(20., (x_max - x_min) * 0.12)
            y_pad = max(40., (y_max - y_min) * 0.04)
            ax.set_xbound(x_min - x_pad, x_max + x_pad)
            ax.set_ybound(y_min - y_pad, y_max + y_pad)
        self._full_limits[ax] = (tuple(ax.get_xlim()), tuple(ax.get_ylim()))
        self._points_by_axes[ax] = {
            "xy": xy, "channels": np.concatenate(point_channels),
            "probes": np.concatenate(point_probes), "sites": np.concatenate(point_sites),
            "connected": np.concatenate(point_connected),
        }
        self.canvas.setToolTip("")
        self.canvas.draw_idle()

    def _fit_face_labels(self, renderer: Any) -> bool:
        """Keep both IDs together. Reveal crowded pairs on zoom or hover."""
        if not self._face_labels:
            return False
        ax = self._ax
        centers = ax.transData.transform([left.xy for left, _ in self._face_labels])
        font = self._face_labels[0][0].get_fontproperties()
        digit, height, _ = renderer.get_text_width_height_descent("0", font, False)
        occupied = [ax.get_legend().get_window_extent(renderer)]
        changed = False
        pad = renderer.points_to_pixels(7) + 2
        for (px, py), labels in zip(centers, self._face_labels):
            left = px - pad - digit * len(labels[0].get_text())
            right = px + pad + digit * len(labels[1].get_text())
            bounds = Bbox.from_extents(left, py - height / 2 - 2, right, py + height / 2 + 2)
            visible = (ax.bbox.contains(left, py) and ax.bbox.contains(right, py)
                       and not bounds.count_overlaps(occupied))
            if visible:
                occupied.append(bounds)
            for label in labels:
                if label.get_visible() != visible:
                    label.set_visible(visible)
                    changed = True
        return changed

    def _update_display_sizes(self, event: Any) -> None:
        # Atlaxis-style marker diameters in coordinate units, with a small
        # pixel minimum for the full-shaft view. These are display sizes only.
        changed = self._fit_face_labels(event.renderer)
        for dots, diameter_um, minimum_pixels in self._np_markers:
            transform = dots.axes.transData
            origin, unit = transform.transform([[0., 0.], [1., 0.]])
            pixels_per_um = float(np.linalg.norm(unit - origin))
            diameter = max(minimum_pixels, diameter_um * pixels_per_um)
            area = (diameter * 72. / self.figure.dpi) ** 2
            sizes = dots.get_sizes()
            if sizes.size != 1 or not np.isclose(sizes[0], area):
                dots.set_sizes([area])
                changed = True
        if changed:
            # Schedule after draw_event; Qt suppresses draw_idle during a draw.
            QTimer.singleShot(0, self.canvas.draw_idle)

    def _on_scroll(self, event: Any) -> None:
        ax = event.inaxes
        if ax not in self._full_limits or event.xdata is None or event.ydata is None:
            return
        step = float(getattr(event, "step", 0.0) or 0.0)
        if not step:
            step = 1. if event.button == "up" else -1. if event.button == "down" else 0.
        if not step:
            return
        scale = 0.8 ** step
        left, right = ax.get_xlim()
        bottom, top = ax.get_ylim()
        if min(right - left, top - bottom) * scale <= 1e-12:
            return
        center = float(event.xdata)
        ax.set_xbound(center + (left - center) * scale, center + (right - center) * scale)
        center = float(event.ydata)
        ax.set_ybound(center + (bottom - center) * scale, center + (top - center) * scale)
        self.canvas.draw_idle()

    def _on_button_press(self, event: Any) -> None:
        ax = event.inaxes
        if ax not in self._full_limits:
            return
        self._ax = ax
        if event.dblclick:
            self.reset_view()
            return
        if event.button == 3:
            self._pan_start = (float(event.x), float(event.y), tuple(ax.get_xlim()), tuple(ax.get_ylim()))
            return
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return
        self._drag_start = (float(event.xdata), float(event.ydata))
        if self._selection_patch is not None:
            self._selection_patch.remove()
        self._selection_patch = Rectangle(
            self._drag_start, 0, 0, facecolor="#ef4b2d22", edgecolor="#ef4b2d", linewidth=1.2,
        )
        ax.add_patch(self._selection_patch)
        self.canvas.draw_idle()

    def _on_motion(self, event: Any) -> None:
        ax = self._ax
        if self._pan_start is not None and ax is not None and event.x is not None and event.y is not None:
            x0, y0, xlim, ylim = self._pan_start
            dx = (float(event.x) - x0) * (xlim[1] - xlim[0]) / ax.bbox.width
            dy = (float(event.y) - y0) * (ylim[1] - ylim[0]) / ax.bbox.height
            ax.set_xbound(xlim[0] - dx, xlim[1] - dx)
            ax.set_ybound(ylim[0] - dy, ylim[1] - dy)
            self.canvas.draw_idle()
        elif self._drag_start is not None and self._selection_patch is not None:
            if event.inaxes is not ax or event.xdata is None or event.ydata is None:
                return
            x0, y0 = self._drag_start
            x1, y1 = float(event.xdata), float(event.ydata)
            self._selection_patch.set_x(min(x0, x1))
            self._selection_patch.set_y(min(y0, y1))
            self._selection_patch.set_width(abs(x1 - x0))
            self._selection_patch.set_height(abs(y1 - y0))
            self.canvas.draw_idle()
        else:
            self._show_channel_info(event)

    def _show_channel_info(self, event: Any) -> None:
        ax = event.inaxes
        points = self._points_by_axes.get(ax)
        text = ""
        if points is not None and points["xy"].size and event.x is not None and event.y is not None:
            xy = points["xy"]
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            visible = ((xy[:, 0] >= xlim[0]) & (xy[:, 0] <= xlim[1])
                       & (xy[:, 1] >= ylim[0]) & (xy[:, 1] <= ylim[1]))
            candidates = np.flatnonzero(visible)
            if candidates.size:
                screen = ax.transData.transform(xy[candidates])
                distance = np.sum((screen - [event.x, event.y]) ** 2, axis=1)
                closest = int(np.argmin(distance))
                if distance[closest] <= 64.:
                    point = int(candidates[closest])
                    site = int(points["sites"][point])
                    site_text = f" | site {site}" if site >= 0 else ""
                    channel = int(points["channels"][point])
                    pair = self._face_info.get((points["probes"][point], channel))
                    if pair:
                        self.canvas.setToolTip(pair)
                        return
                    channel_text = f"channel {channel} (0-based)" if channel >= 0 else "no recorded channel"
                    state = ("active" if points["connected"][point]
                             else "excluded" if channel >= 0 else "inactive / unrecorded")
                    text = (
                        f"Probe {points['probes'][point]} | {channel_text}"
                        f"{site_text} | x={xy[point, 0]:g} um | y={xy[point, 1]:g} um | {state}"
                    )
        self.canvas.setToolTip(text)

    def _on_button_release(self, event: Any) -> None:
        if self._pan_start is not None:
            self._pan_start = None
            return
        ax = self._ax
        if ax is None or self._drag_start is None or self._selection_patch is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.xdata, event.ydata
        self._selection_patch.remove()
        self._selection_patch = None
        self._drag_start = None
        if event.inaxes is ax and x1 is not None and y1 is not None:
            x1, y1 = float(x1), float(y1)
            if abs(x1 - x0) > 1e-9 and abs(y1 - y0) > 1e-9:
                ax.set_xbound(min(x0, x1), max(x0, x1))
                ax.set_ybound(min(y0, y1), max(y0, y1))
        self.canvas.draw_idle()

    def reset_view(self) -> None:
        if self._selection_patch is not None:
            self._selection_patch.remove()
            self._selection_patch = None
        self._drag_start = None
        self._pan_start = None
        for ax, (xlim, ylim) in self._full_limits.items():
            ax.set_xbound(*xlim)
            ax.set_ybound(*ylim)
        self.canvas.setToolTip("")
        self.canvas.draw_idle()


class BrainRegionProbeWidget(QWidget):
    def __init__(
        self,
        groups: list[AnatomicalChannelGroup],
        channel_regions: dict[int, str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._groups = list(groups)
        self._channel_regions = dict(channel_regions)
        self._selected_channels: set[int] = set()
        self._drag_preview_channels: set[int] = set()
        self._dot_hits: dict[int, tuple[float, float, float]] = {}
        self._drag_start: QPointF | None = None
        self._drag_current: QPointF | None = None
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.setMinimumWidth(980)
        self.setMinimumHeight(520)
        self.setMouseTracking(True)

    @property
    def selected_channels(self) -> set[int]:
        return set(self._selected_channels)

    @property
    def channel_regions(self) -> dict[int, str]:
        return dict(self._channel_regions)

    def assign_region(self, name: str) -> None:
        label = name.strip()
        if not label:
            return
        for channel in self._selected_channels:
            self._channel_regions[channel] = label
        self.update()

    def clear_region(self) -> None:
        for channel in self._selected_channels:
            self._channel_regions.pop(channel, None)
        self.update()

    def region_names(self) -> list[str]:
        return sorted({label for label in self._channel_regions.values() if label.strip()})

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101216"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._dot_hits = {}

        channels = self._geometry_channels()
        if not channels:
            painter.setPen(QPen(QColor("#8a9099")))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No channel groups")
            return

        title_height = 28
        view = self._geometry_view(channels)
        radius = max(3.5, min(7.0, view["scale"] * 20.0))

        painter.setPen(QPen(QColor("#d6dde8")))
        painter.drawText(QRectF(0, 0, self.width(), title_height), Qt.AlignmentFlag.AlignCenter, "Brain Regions")

        painter.setPen(QPen(QColor("#252b34")))
        painter.drawRect(QRectF(view["x_origin"], view["y_origin"], view["draw_width"], view["draw_height"]))

        group_centers: dict[int, list[float]] = {}
        for group_id, _channel, x, _y in channels:
            group_centers.setdefault(group_id, []).append(self._to_canvas(x, view["y_min"], view).x())
        small_font = painter.font()
        small_font.setPointSizeF(7.0)
        painter.setFont(small_font)
        for group_id, positions in group_centers.items():
            x_center = sum(positions) / max(1, len(positions))
            painter.setPen(QPen(QColor("#303743")))
            painter.drawLine(
                int(x_center),
                int(view["y_origin"]),
                int(x_center),
                int(view["y_origin"] + view["draw_height"]),
            )
            painter.setPen(QPen(QColor("#9aa4b2")))
            painter.drawText(
                QRectF(x_center - 16, view["y_origin"] - 16, 32, 12),
                Qt.AlignmentFlag.AlignCenter,
                f"G{group_id}",
            )

        label_font = painter.font()
        label_font.setPointSizeF(6.5)
        painter.setFont(label_font)
        for _group_id, channel, x, y in channels:
            point = self._to_canvas(x, y, view)
            label = self._channel_regions.get(channel, "")
            selected = channel in self._selected_channels or channel in self._drag_preview_channels
            painter.setBrush(QColor(self._region_color(label)))
            pen = QPen(QColor("#facc15") if selected else QColor("#c3ccd8"))
            pen.setWidth(3 if selected else 1)
            painter.setPen(pen)
            painter.drawEllipse(point, radius, radius)
            self._dot_hits[channel] = (point.x(), point.y(), radius + 7)

            painter.setPen(QPen(QColor("#b8c7da")))
            painter.drawText(
                QRectF(point.x() + radius + 1, point.y() - 6, 28, 11),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                str(channel - 1),
            )
            if label:
                painter.setPen(QPen(QColor("#9bd1ff")))
                painter.drawText(
                    QRectF(point.x() + radius + 22, point.y() - 6, 56, 11),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    label,
                )

        if self._drag_start is not None and self._drag_current is not None:
            rect = QRectF(self._drag_start, self._drag_current).normalized()
            painter.setPen(QPen(QColor("#facc15"), 1, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(250, 204, 21, 40))
            painter.drawRect(rect)

    def wheelEvent(self, event: Any) -> None:  # noqa: N802
        channels = self._geometry_channels()
        if not channels:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return

        old_view = self._geometry_view(channels)
        old_zoom = self._zoom
        zoom_factor = 1.15 ** (delta / 120.0)
        new_zoom = min(24.0, max(0.5, old_zoom * zoom_factor))
        if abs(new_zoom - old_zoom) < 1e-6:
            return

        cursor = event.position()
        scale_ratio = new_zoom / old_zoom
        new_origin_x = cursor.x() - (cursor.x() - old_view["x_origin"]) * scale_ratio
        new_origin_y = cursor.y() - (cursor.y() - old_view["y_origin"]) * scale_ratio
        centered_view = self._geometry_view(channels, zoom=new_zoom, pan=QPointF(0.0, 0.0))
        self._zoom = new_zoom
        self._pan = QPointF(
            new_origin_x - centered_view["x_origin"],
            new_origin_y - centered_view["y_origin"],
        )
        self.update()
        event.accept()

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        channel = self._channel_at(event.position().x(), event.position().y())
        modifiers = event.modifiers()
        if channel is not None:
            if modifiers & Qt.KeyboardModifier.ControlModifier:
                if channel in self._selected_channels:
                    self._selected_channels.remove(channel)
                else:
                    self._selected_channels.add(channel)
            else:
                self._selected_channels = {channel}
            self._drag_preview_channels.clear()
            self._drag_start = None
            self._drag_current = None
            self.update()
            return
        self._drag_start = event.position()
        self._drag_current = event.position()
        self._drag_preview_channels.clear()
        if not (modifiers & Qt.KeyboardModifier.ControlModifier):
            self._selected_channels.clear()
        self.update()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        if self._drag_start is None:
            return
        self._drag_current = event.position()
        self._drag_preview_channels = self._channels_in_rect(QRectF(self._drag_start, self._drag_current).normalized())
        self.update()

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._drag_start is not None and self._drag_current is not None:
            rect = QRectF(self._drag_start, self._drag_current).normalized()
            if rect.width() > 3 or rect.height() > 3:
                self._selected_channels |= self._channels_in_rect(rect)
        self._drag_start = None
        self._drag_current = None
        self._drag_preview_channels.clear()
        self.update()

    def _channels_in_rect(self, rect: QRectF) -> set[int]:
        selected: set[int] = set()
        for channel, (cx, cy, radius) in self._dot_hits.items():
            hit_rect = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)
            if rect.intersects(hit_rect) or rect.contains(QPointF(cx, cy)):
                selected.add(channel)
        return selected

    def _channel_at(self, x: float, y: float) -> int | None:
        best_channel: int | None = None
        best_distance = float("inf")
        for channel, (cx, cy, radius) in self._dot_hits.items():
            distance = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            if distance <= radius and distance < best_distance:
                best_channel = channel
                best_distance = distance
        return best_channel

    def _geometry_channels(self) -> list[tuple[int, int, float, float]]:
        return [
            (group.group_id, channel_info.channel, channel_info.x, channel_info.y)
            for group in self._groups
            for channel_info in group.channels
            if np.isfinite(channel_info.x) and np.isfinite(channel_info.y)
        ]

    def _geometry_view(
        self,
        channels: list[tuple[int, int, float, float]],
        *,
        zoom: float | None = None,
        pan: QPointF | None = None,
    ) -> dict[str, float]:
        zoom_value = self._zoom if zoom is None else zoom
        pan_value = self._pan if pan is None else pan
        margin = 22
        title_height = 28
        plot_rect = QRectF(
            margin,
            title_height + 8,
            max(1, self.width() - 2 * margin),
            max(1, self.height() - title_height - margin - 8),
        )
        xs = [x for _group_id, _channel, x, _y in channels]
        ys = [y for _group_id, _channel, _x, y in channels]
        x_min = min(xs)
        x_max = max(xs)
        y_min = min(ys)
        y_max = max(ys)
        x_range = max(1.0, x_max - x_min)
        y_range = max(1.0, y_max - y_min)
        x_pad = max(20.0, x_range * 0.04)
        y_pad = max(20.0, y_range * 0.04)
        x_min -= x_pad
        x_max += x_pad
        y_min -= y_pad
        y_max += y_pad
        x_range = max(1.0, x_max - x_min)
        y_range = max(1.0, y_max - y_min)
        scale = min(plot_rect.width() / x_range, plot_rect.height() / y_range) * zoom_value
        draw_width = x_range * scale
        draw_height = y_range * scale
        x_origin = plot_rect.left() + (plot_rect.width() - draw_width) / 2 + pan_value.x()
        y_origin = plot_rect.top() + (plot_rect.height() - draw_height) / 2 + pan_value.y()
        return {
            "x_min": x_min,
            "y_min": y_min,
            "scale": scale,
            "draw_width": draw_width,
            "draw_height": draw_height,
            "x_origin": x_origin,
            "y_origin": y_origin,
        }

    def _to_canvas(self, x: float, y: float, view: dict[str, float]) -> QPointF:
        px = view["x_origin"] + (x - view["x_min"]) * view["scale"]
        py = view["y_origin"] + view["draw_height"] - (y - view["y_min"]) * view["scale"]
        return QPointF(px, py)

    def _region_color(self, label: str) -> str:
        if not label:
            return "#808080"
        palette = [
            "#80deea",
            "#ffcc80",
            "#a5d6a7",
            "#f48fb1",
            "#90caf9",
            "#ce93d8",
            "#fff59d",
            "#bcaaa4",
            "#b0bec5",
            "#d1c4e9",
        ]
        labels = sorted({value for value in self._channel_regions.values() if value.strip()})
        return palette[labels.index(label) % len(palette)] if label in labels else "#808080"


class BrainRegionEditorDialog(QDialog):
    def __init__(
        self,
        groups: list[AnatomicalChannelGroup],
        channel_regions: dict[int, str],
        default_save_path: Path,
        parent: QWidget | None = None,
        *,
        save_regions: Callable[[Path, dict[int, str]], Path],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit anatomical map")
        self.resize(1280, 740)
        self.setMinimumSize(1120, 680)
        self.setStyleSheet(
            """
            QDialog { background: #101216; color: #d6dde8; }
            QLabel { color: #d6dde8; }
            QListWidget {
                background: #151922;
                color: #d6dde8;
                border: 1px solid #303743;
                selection-background-color: #31425f;
            }
            QPushButton {
                background: #34373d;
                color: #f0f3f7;
                border: 1px solid #4b515b;
                border-radius: 4px;
                padding: 6px 10px;
            }
            QPushButton:hover { background: #404651; }
            QPushButton:pressed { background: #2b3038; }
            """
        )
        self.groups = groups
        self.default_save_path = default_save_path
        self._save_regions = save_regions
        self.viewer = BrainRegionProbeWidget(groups, channel_regions)
        self.region_list = QListWidget()
        self.status = QLabel(f"Default save: {default_save_path}")
        self.status.setWordWrap(True)

        layout = QHBoxLayout(self)
        left = QVBoxLayout()
        left.addWidget(self.viewer, 1)

        controls = QHBoxLayout()
        assign_button = QPushButton("Assign Region")
        assign_button.clicked.connect(self._assign_region)
        clear_button = QPushButton("Clear Region")
        clear_button.clicked.connect(self._clear_region)
        help_button = QPushButton("Help")
        help_button.clicked.connect(self._show_help)
        controls.addWidget(assign_button)
        controls.addWidget(clear_button)
        controls.addWidget(help_button)
        controls.addStretch(1)
        left.addLayout(controls)
        layout.addLayout(left, 1)

        side = QVBoxLayout()
        side.addWidget(QLabel("Assigned regions"))
        side.addWidget(self.region_list, 1)
        save_as = QPushButton("Save anatomical map as CSV")
        save_as.clicked.connect(self._save_as_csv)
        side.addWidget(save_as)
        side.addWidget(self.status)
        dialog_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel)
        dialog_buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self._apply)
        dialog_buttons.rejected.connect(self.reject)
        side.addWidget(dialog_buttons)
        layout.addLayout(side)
        self._refresh_region_list()

    @property
    def channel_regions(self) -> dict[int, str]:
        return self.viewer.channel_regions

    def _assign_region(self) -> None:
        selected = self.viewer.selected_channels
        if not selected:
            return
        value, ok = QInputDialog.getText(
            self,
            "Assign Region",
            f"Region name for {len(selected)} selected channel(s)",
        )
        if not ok:
            return
        self.viewer.assign_region(value)
        self._refresh_region_list()

    def _clear_region(self) -> None:
        if not self.viewer.selected_channels:
            return
        self.viewer.clear_region()
        self._refresh_region_list()

    def _refresh_region_list(self) -> None:
        self.region_list.clear()
        self.region_list.addItems(self.viewer.region_names())

    def _save_as_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save anatomical_map.csv",
            str(self.default_save_path),
            "CSV files (*.csv);;All files (*)",
        )
        if path:
            self._write_regions(Path(path))

    def _apply(self) -> None:
        if self._write_regions(self.default_save_path):
            self.accept()

    def _write_regions(self, path: Path) -> bool:
        try:
            saved = self._save_regions(path, self.channel_regions)
        except (OSError, KeyError, TypeError, ValueError, SyntaxError, RuntimeError, MatReadError) as exc:
            QMessageBox.critical(self, "Anatomical map", str(exc))
            return False
        self.status.setText(f"Saved anatomical map: {saved}")
        return True

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            "How to Use Brain Regions",
            "\n".join(
                [
                    "Click a channel to select one channel.",
                    "Ctrl+click to add or remove individual channels.",
                    "Drag an empty area to select a block of channels.",
                    "Assign Region writes the label to all selected channels.",
                    "Clear Region keeps those channels blank when the saved map is reopened.",
                    "Save anatomical map as CSV writes the pyNeuroscope-compatible anatomical_map.csv.",
                    "Displayed channel numbers are 0-based; saved CellExplorer channels are 1-based.",
                ]
            ),
        )


class CalibrationFrameCanvas(QWidget):
    def __init__(self, on_distance: Any) -> None:
        super().__init__()
        self._on_distance = on_distance
        self._drag_start: tuple[float, float] | None = None
        self._line: Any | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(5.0, 3.2), facecolor="#101216")
        self.canvas = FigureCanvas(self.figure)
        self._ax = self.figure.add_subplot(111)
        self._ax.set_axis_off()
        self._ax.text(0.5, 0.5, "Load a video frame", ha="center", va="center", color="#d4d4d4")
        self.canvas.mpl_connect("button_press_event", self._on_button_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_button_release)
        layout.addWidget(self.canvas)

    def show_frame(self, frame: np.ndarray, *, title: str) -> None:
        self.figure.clear()
        self._ax = self.figure.add_subplot(111)
        self._ax.imshow(frame)
        self._ax.set_title(title, color="#f5f5f5")
        self._ax.set_axis_off()
        self._drag_start = None
        self._line = None
        self.canvas.draw_idle()

    def _on_button_press(self, event: Any) -> None:
        if event.inaxes is not self._ax or event.xdata is None or event.ydata is None:
            return
        self._drag_start = (float(event.xdata), float(event.ydata))
        if self._line is not None:
            self._line.remove()
        self._line = self._ax.plot([event.xdata, event.xdata], [event.ydata, event.ydata], color="#ef4b2d", linewidth=2)[0]
        self.canvas.draw_idle()

    def _on_motion(self, event: Any) -> None:
        if self._drag_start is None or self._line is None:
            return
        if event.inaxes is not self._ax or event.xdata is None or event.ydata is None:
            return
        x0, y0 = self._drag_start
        self._line.set_data([x0, float(event.xdata)], [y0, float(event.ydata)])
        self.canvas.draw_idle()

    def _on_button_release(self, event: Any) -> None:
        if self._drag_start is None or event.xdata is None or event.ydata is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = float(event.xdata), float(event.ydata)
        distance = float(np.hypot(x1 - x0, y1 - y0))
        self._drag_start = None
        if distance > 0:
            self._on_distance(distance)
        self.canvas.draw_idle()


def _points_near_closed_polyline(points: np.ndarray, polygon: np.ndarray, margin: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    polygon = np.asarray(polygon, dtype=np.float64)
    if points.size == 0 or polygon.shape[0] < 2 or margin <= 0:
        return np.zeros(points.shape[0], dtype=bool)
    closed = np.vstack([polygon, polygon[0]])
    margin_sq = float(margin) ** 2
    near = np.zeros(points.shape[0], dtype=bool)
    for start, stop in zip(closed[:-1], closed[1:]):
        segment = stop - start
        denom = float(np.dot(segment, segment))
        if denom <= 0:
            closest = np.broadcast_to(start, points.shape)
        else:
            t = np.clip(((points - start) @ segment) / denom, 0.0, 1.0)
            closest = start + t[:, None] * segment
        distances_sq = np.sum((points - closest) ** 2, axis=1)
        near |= distances_sq <= margin_sq
    return near


def _points_in_closed_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    polygon = np.asarray(polygon, dtype=np.float64)
    if points.size == 0 or polygon.shape[0] < 3:
        return np.zeros(points.shape[0], dtype=bool)
    x = points[:, 0]
    y = points[:, 1]
    finite = np.isfinite(x) & np.isfinite(y)
    inside = np.zeros(points.shape[0], dtype=bool)
    poly_x = polygon[:, 0]
    poly_y = polygon[:, 1]
    j = polygon.shape[0] - 1
    for i in range(polygon.shape[0]):
        yi = poly_y[i]
        yj = poly_y[j]
        crosses_y = finite & ((yi > y) != (yj > y))
        if np.any(crosses_y):
            xi = poly_x[i]
            xj = poly_x[j]
            x_intersection = (xj - xi) * (y[crosses_y] - yi) / (yj - yi) + xi
            selected = np.flatnonzero(crosses_y)
            inside[selected] ^= x[selected] < x_intersection
        j = i
    return inside


class BehaviorTrackCanvas(QWidget):
    """Edit one recording in source pixels. Time alignment never changes its frame IDs."""

    scaleChanged = Signal()

    def __init__(self, table=None, fps=None, *, frame=None, video=None, distance_cm=100.0):
        super().__init__()
        self.table = table
        self.fps = fps
        self.background = frame
        self.frame_shape = frame.shape[:2] if frame is not None else None
        self._video = video
        self._image = None
        self._pending_image = None
        self._scale_line = []
        self._draft = None
        self.distance_cm = distance_cm
        self.pixel_distance = 0.0
        self.pixels_per_cm = None
        # One ordered history per point, with (x, y) vertices and (x0, y0, x1, y1) rectangles.
        self._actions = {}
        self._point = ""
        self._view = None
        self._drag_start = None
        self._selection_patch = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(7, 5), facecolor="#101216")
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.summary)
        if table is None:
            return

        self.hint = QLabel()
        self.hint.setObjectName("hintLabel")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.edit_tools = QWidget()
        row = QHBoxLayout(self.edit_tools)
        row.setContentsMargins(0, 0, 0, 0)
        self.set_scale = QPushButton("Set scale")
        self.set_scale.clicked.connect(self._begin_scale)
        row.addWidget(self.set_scale)
        self.keep = QPushButton("Keep area")
        self.exclude = QPushButton("Exclude area")
        self.undo = QPushButton("Undo")
        self.reset = QPushButton("Reset")
        self.apply = QPushButton("Apply")
        self.apply.setObjectName("primaryButton")
        for button in (self.keep, self.exclude):
            button.setCheckable(True)
            button.setAutoExclusive(True)
            row.addWidget(button)
        self.keep.setChecked(True)
        self.keep.toggled.connect(self._update_hint)
        self.undo.clicked.connect(self._undo)
        self.reset.clicked.connect(self._reset)
        self.apply.setCheckable(True)
        self.apply.toggled.connect(self._render)
        row.addStretch(1)
        self.show_background = QCheckBox("Background")
        self.show_background.setChecked(frame is not None)
        self.show_background.toggled.connect(self._toggle_background)
        row.addWidget(self.show_background)
        self.show_background.setVisible(frame is not None)
        for button in (self.undo, self.reset, self.apply):
            row.addWidget(button)
        layout.addWidget(self.edit_tools)

        self.scale_tools = QWidget()
        scale_row = QHBoxLayout(self.scale_tools)
        scale_row.setContentsMargins(0, 0, 0, 0)
        self.known_distance = NoWheelDoubleSpinBox()
        self.known_distance.setDecimals(3)
        self.known_distance.setRange(0.001, 1_000_000.0)
        self.known_distance.setSuffix(" cm")
        scale_row.addWidget(QLabel("Known distance"))
        scale_row.addWidget(self.known_distance)
        scale_row.addStretch(1)
        self.clear_scale = QPushButton("Reset scale")
        cancel = QPushButton("Cancel")
        self.use_scale = QPushButton("Apply scale")
        self.use_scale.setObjectName("primaryButton")
        self.clear_scale.clicked.connect(self._reset_scale)
        cancel.clicked.connect(self._end_scale)
        self.use_scale.clicked.connect(self._apply_scale)
        for button in (self.clear_scale, cancel, self.use_scale):
            scale_row.addWidget(button)
        self.scale_tools.hide()
        layout.addWidget(self.scale_tools)
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("button_release_event", self._release)

    def _start_background(self):
        if self._video is None or self.background is None:
            return
        video, self._video = self._video, None
        frames = self.table.frame_index
        if len(frames) < 3:
            return
        count = min(9, len(frames))
        # Sample the center of each bin so a truncated last frame cannot spoil the preview.
        ids = frames[((np.arange(count) + 0.5) * len(frames) / count).astype(int)]
        shape = self.frame_shape
        self.show_background.setToolTip("Showing the first frame while the median background loads.")
        future = start_background_read(lambda: tracking_background(video, ids, shape))
        self._pending_image = future
        self.destroyed.connect(future.cancel)
        self._image_timer = QTimer(self)
        self._image_timer.timeout.connect(self._finish_background)
        self._image_timer.start(100)

    def _finish_background(self):
        if not self._pending_image.done():
            return
        self._image_timer.stop()
        future, self._pending_image = self._pending_image, None
        try:
            image = future.result()
        except Exception as exc:
            self.show_background.setToolTip(f"Showing the first frame. Median background unavailable: {exc}")
            return
        if image is None:
            self.show_background.setToolTip("Showing the first frame. Median background unavailable.")
            return
        self.show_background.setToolTip("Median of frames sampled across this recording.")
        self.background = image
        if self._image is not None:
            self._image.set_data(image)
            self.canvas.draw_idle()

    def _toggle_background(self, visible):
        if self._image is not None:
            self._image.set_visible(visible)
            self.canvas.draw_idle()

    def _begin_scale(self):
        self._cancel_drag()
        self._draft = self._scale_line.copy()
        self.known_distance.setValue(self.distance_cm)
        self.clear_scale.setVisible(bool(self._scale_line))
        self.edit_tools.hide()
        self.scale_tools.show()
        self._draw_measurement()

    def _draw_measurement(self):
        if self.background is None and self._point:
            idx = resolve_dlc_primary_index(self.table, primary_point=self._point)
            x, y = self.table.x[:, idx], self.table.y[:, idx]
        else:
            x = y = np.empty(0)
        self._draw(x, y, None, None, "px")
        if self._draft:
            self.ax.plot(*np.asarray(self._draft).T, "o-", color="#ffd65a", markersize=7,
                         markeredgecolor="#212121", lw=2.0)
        measured = len(self._draft) == 2
        self.use_scale.setEnabled(measured)
        self.summary.setText(f"Measured distance   {self._line_length():.1f} px" if measured
                             else "Click the second endpoint." if self._draft else "Click the first endpoint.")
        self.hint.setText("Enter the real distance between the two points. Click again to start a new line.")
        self.canvas.draw_idle()

    def _line_length(self):
        return float(np.linalg.norm(np.subtract(*self._draft)))

    def _apply_scale(self):
        self.pixel_distance = self._line_length()
        self.distance_cm = self.known_distance.value()
        self.pixels_per_cm = calibration_ratio_from_line(self.pixel_distance, self.distance_cm)
        self._scale_line = self._draft
        self._end_scale()
        self.scaleChanged.emit()

    def _reset_scale(self):
        self._scale_line = []
        self.pixels_per_cm = None
        self.pixel_distance = 0.0
        self._end_scale()
        self.scaleChanged.emit()

    def _end_scale(self):
        self._draft = None
        self.scale_tools.hide()
        self.edit_tools.show()
        self._render()

    def show_message(self, message):
        self._cancel_drag()
        self._image = None
        self.ax.clear()
        self.ax.set_facecolor("#101216")
        self.ax.text(.5, .5, message, transform=self.ax.transAxes, ha="center", va="center",
                     color="#d4d4d4", wrap=True)
        self.ax.set_axis_off()
        self.summary.clear()
        if self.table is not None:
            self.hint.clear()
            for button in (self.keep, self.exclude, self.undo, self.reset, self.apply):
                button.setEnabled(False)
        self.canvas.draw_idle()

    def set_processed_track(self, x, y):
        self._draw(x, y, None, None, "cm")
        self.ax.yaxis.set_inverted(True)  # Preserve the camera view in the saved trajectory.
        self.summary.setText("Saved trajectory · Enable overwrite to edit the original tracking.")

    def show_source(self, point, threshold, max_gap, fallback_fps):
        self._start_background()
        view = (point, threshold, max_gap, fallback_fps)
        if view == self._view:
            return
        if self._point != point:
            with QSignalBlocker(self.apply):
                self.apply.setChecked(False)
        self._point = point
        self._view = view
        self.set_scale.setEnabled(bool(point) or self.background is not None)
        if self._draft is None:
            self._render()

    def _regions(self, point):
        vertices, boxes = [], []
        for action in self._actions.get(point, []):
            (vertices if len(action) == 2 else boxes).append(action)
        return np.asarray(vertices, dtype=float).reshape(-1, 2), boxes

    def _selection(self, point, threshold):
        idx = resolve_dlc_primary_index(self.table, primary_point=point)
        x, y = self.table.x[:, idx], self.table.y[:, idx]
        valid = np.isfinite(x) & np.isfinite(y) & ~low_confidence(self.table.likelihood[:, idx], threshold)
        polygon, boxes = self._regions(point)
        incomplete = bool(len(polygon)) and (len(polygon) < 3 or np.linalg.matrix_rank(polygon - polygon[0]) < 2)
        rejected = np.zeros(len(x), dtype=bool)
        if len(polygon) and not incomplete:
            points = np.column_stack((x[valid], y[valid]))
            inside = _points_in_closed_polygon(points, polygon)
            rejected[valid] = ~(inside | _points_near_closed_polyline(points, polygon, 1e-9))
        for left, bottom, right, top in boxes:
            rejected |= valid & (x >= left) & (x <= right) & (y >= bottom) & (y <= top)
        return x, y, valid, rejected, incomplete

    def excluded_frames(self, point, threshold):
        if not self._actions.get(point):
            return np.empty(0, dtype=np.int64)
        _, _, _, rejected, incomplete = self._selection(point, threshold)
        if incomplete:
            raise ValueError("Finish the keep area with at least three non-collinear corners, or reset it.")
        return self.table.frame_index[rejected].astype(np.int64)

    def _render(self):
        point, threshold, max_gap, fallback_fps = self._view
        if not point:
            self.show_message("Choose a tracking point.")
            return
        scale = self.pixels_per_cm
        x, y, valid, rejected, incomplete = self._selection(point, threshold)
        preview = self.apply.isChecked()
        coordinates = np.column_stack((x, y))
        coordinates[~valid] = np.nan
        if preview:
            coordinates[rejected] = np.nan
            if max_gap > 0:
                frames = self.table.frame_index
                runs = np.r_[True, np.diff(frames) != 1].cumsum()
                coordinates = interpolate_short_gaps_by_epoch(
                    coordinates, frames / (self.fps or fallback_fps), max_gap, runs
                )
        polygon, boxes = self._regions(point)
        self._draw(*coordinates.T, None if preview else rejected, scale, "cm" if scale else "px")
        if not preview:
            if len(polygon):
                self.ax.fill(*polygon.T, facecolor="#80deea18", edgecolor="#80deea", linewidth=1.3)
                self.ax.plot(*polygon.T, "o", color="#80deea", markersize=4)
            for left, bottom, right, top in boxes:
                self.ax.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                            edgecolor="#ff8068", facecolor="#ef4b2d22"))
        self.canvas.draw_idle()
        area = f"{len(polygon)} corners · {len(boxes)} boxes" if not incomplete else "Incomplete keep area"
        self.summary.setText(
            f"{point} · {len(x):,} rows · {area} · {int(rejected.sum()):,} excluded · "
            f"{int((~valid).sum()):,} missing or low confidence"
        )
        self.keep.setEnabled(not preview)
        self.exclude.setEnabled(not preview)
        self.undo.setEnabled(not preview and bool(self._actions.get(point)))
        self.reset.setEnabled(bool(self._actions.get(point)))
        self.apply.setEnabled(not incomplete)
        self.apply.setText("Edit areas" if preview else "Apply")
        self._update_hint()

    def _draw(self, x, y, rejected, scale, units):
        self._cancel_drag()
        self.ax.clear()
        self.ax.set_axis_on()
        self.ax.set_facecolor("#101216")
        self._image = None
        if self.background is not None:
            measuring = self._draft is not None
            self._image = self.ax.imshow(
                self.background, origin="upper", cmap="gray", vmin=0, vmax=255,
                alpha=1.0 if measuring else .78, zorder=0,
                visible=measuring or self.show_background.isChecked(),
            )
        self.figure.subplots_adjust(left=.12, right=.97, bottom=.13, top=.96)
        finite = np.isfinite(x) & np.isfinite(y)
        keep = finite if rejected is None else finite & ~rejected
        self.ax.plot(x[keep], y[keep], ".", color="#80deea", ms=2, alpha=.65)
        if rejected is not None and rejected.any():
            self.ax.plot(x[rejected], y[rejected], ".", color="#ff765c", ms=3, alpha=.85)
        if scale:
            for axis in (self.ax.xaxis, self.ax.yaxis):
                axis.set_major_formatter(lambda value, pos: f"{value / scale:g}")
        self.ax.set_xlabel(f"x ({units})", color="#d4d4d4")
        self.ax.set_ylabel(f"y ({units})", color="#d4d4d4")
        self.ax.tick_params(colors="#a3a3a3")
        self.ax.set_aspect("equal", adjustable="box")
        if self.frame_shape is not None:
            # Keep the whole camera image selectable even if the animal occupied
            # only part of it. Include out-of-frame estimates for manual removal.
            height, width = self.frame_shape
            left, bottom, right, top = self.ax.dataLim.extents
            self.ax.set_xlim(min(0, left) - .02 * width, max(width, right) + .02 * width)
            self.ax.set_ylim(max(height, top) + .02 * height, min(0, bottom) - .02 * height)
        else:
            self.ax.margins(.1)
        if self._draft is None:
            self.ax.grid(True, alpha=.2, color="#737373")
        self.canvas.draw_idle()

    def _update_hint(self):
        if self.apply.isChecked():
            self.hint.setText("Preview on video time. Run selected steps to save with the selected timing.")
        elif self.keep.isChecked():
            self.hint.setText("Click at least three corners in order. Red points outside the polygon will be excluded.")
        else:
            self.hint.setText("Drag a rectangle over outliers. Repeat to exclude more areas.")

    def _undo(self):
        self._actions[self._point].pop()
        self._render()

    def _reset(self):
        self._actions.pop(self._point, None)
        with QSignalBlocker(self.apply):
            self.apply.setChecked(False)
        self._render()

    def _press(self, event):
        if event.button != 1 or event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        start = (float(event.xdata), float(event.ydata))
        if self._draft is not None:
            if len(self._draft) == 2:
                self._draft.clear()
            if not self._draft or start != self._draft[0]:
                self._draft.append(start)
                self._draw_measurement()
            return
        if not self._point or self.apply.isChecked():
            return
        self._cancel_drag()
        if self.keep.isChecked():
            self._actions.setdefault(self._point, []).append(start)
            self._render()
            return
        self._drag_start = start
        self._selection_patch = Rectangle(start, 0, 0, edgecolor="#ff8068", facecolor="#ef4b2d22")
        self.ax.add_patch(self._selection_patch)

    def _motion(self, event):
        if self._drag_start is None or event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        x, y = self._drag_start
        self._selection_patch.set_bounds(x, y, event.xdata - x, event.ydata - y)
        self.canvas.draw_idle()

    def _cancel_drag(self):
        if self._selection_patch is not None:
            self._selection_patch.remove()
            self._selection_patch = None
        self._drag_start = None

    def _release(self, event):
        if self._drag_start is None:
            return
        x, y = self._drag_start
        self._cancel_drag()
        if event.inaxes is self.ax and event.xdata is not None and event.ydata is not None:
            left, right = sorted((x, float(event.xdata)))
            bottom, top = sorted((y, float(event.ydata)))
            if right > left and top > bottom:
                self._actions.setdefault(self._point, []).append((left, bottom, right, top))
                self._render()
                return
        self.canvas.draw_idle()


class SubsessionOrderTable(QTableWidget):
    selectionChangedByUser = Signal()

    def __init__(
        self,
        basepath: Path,
        paths: list[Path],
        parent: QWidget | None = None,
        *,
        excluded: list[str] | list[Path] | None = None,
        resolved: bool = False,
    ) -> None:
        super().__init__(parent)
        self._basepath = basepath if resolved else basepath.expanduser().resolve()
        self._paths = list(paths) if resolved else [path.expanduser().resolve() for path in paths]
        self._excluded = ({Path(path) for path in (excluded or ())} if resolved else
                          {_resolve_subsession_entry(str(path), self._basepath) for path in (excluded or ())})
        self.setColumnCount(4)
        self.setHorizontalHeaderLabels(["Use", "Order", "Subsession", "Discovered path"])
        self.setWordWrap(False)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.setColumnWidth(0, 60)
        self.setColumnWidth(1, 65)
        self.setColumnWidth(2, 300)
        self.itemChanged.connect(self._handle_item_changed)
        self.refresh()

    def paths(self) -> list[Path]:
        return list(self._paths)

    def relative_paths(self) -> list[str]:
        values: list[str] = []
        for path in self._paths:
            try:
                values.append(path.relative_to(self._basepath).as_posix())
            except ValueError:
                values.append(str(path))
        return values

    def _display_name(self, path: Path) -> str:
        try:
            relative = path.relative_to(self._basepath)
        except ValueError:
            return path.parent.name if path.suffix == ".dat" else path.name
        if not relative.parts:
            return path.name
        return relative.parts[0]

    def exclusions(self) -> list[str]:
        return [label for path, label in zip(self._paths, self.relative_paths(), strict=True)
                if path in self._excluded]

    def selected_count(self) -> int:
        return len(self._paths) - len(self._excluded)

    def refresh(self, select_row: int | None = None) -> None:
        with QSignalBlocker(self):
            self.setRowCount(len(self._paths))
            for row, (path, label) in enumerate(zip(self._paths, self.relative_paths(), strict=True)):
                use = QTableWidgetItem()
                use.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
                use.setCheckState(Qt.CheckState.Unchecked if path in self._excluded else Qt.CheckState.Checked)
                order = QTableWidgetItem(str(row + 1))
                order.setToolTip("Edit the rank to move this subsession.")
                self.setItem(row, 0, use)
                self.setItem(row, 1, order)
                for column, value in ((2, self._display_name(path)), (3, label)):
                    item = QTableWidgetItem(value)
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    item.setToolTip(str(path))
                    self.setItem(row, column, item)
        if select_row is not None and 0 <= select_row < self.rowCount():
            self.setCurrentCell(select_row, 1)

    def _handle_item_changed(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if item.column() == 0:
            if item.checkState() == Qt.CheckState.Checked:
                self._excluded.discard(self._paths[row])
            else:
                self._excluded.add(self._paths[row])
            self.selectionChangedByUser.emit()
        elif item.column() == 1:
            try:
                target = int(item.text()) - 1
            except ValueError:
                target = -1
            if 0 <= target < len(self._paths):
                self._paths.insert(target, self._paths.pop(row))
                self.refresh(target)
            else:
                with QSignalBlocker(self):
                    item.setText(str(row + 1))


class MultiDaySummary(QLineEdit):
    activated = Signal()

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.activated.emit()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.activated.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class MultiDaySessionOrderTable(QTableWidget):
    def __init__(
        self,
        paths: list[str],
        selected_subepoch_paths: list[str] | None = None,
        parent: QWidget | None = None,
        *,
        subepoch_order: list[str] | None = None,
        previous_sessions: set[str] | None = None,
    ) -> None:
        super().__init__(parent)
        self._paths = list(paths)
        self._selected_subepoch_paths = {
            self._path_key(path) for path in (selected_subepoch_paths or []) if str(path).strip()
        }
        self._has_explicit_subepoch_selection = bool(self._selected_subepoch_paths)
        self._rows = self._discover_rows()
        if self._has_explicit_subepoch_selection and previous_sessions is not None:
            self._selected_subepoch_paths.update(
                row["subepoch_key"] for row in self._rows
                if self._path_key(row["session_path"]) not in previous_sessions and row["subepoch_key"]
            )
        self._restore_subepoch_order(subepoch_order or selected_subepoch_paths or [])
        self.setColumnCount(6)
        self.setHorizontalHeaderLabels(["Use session", "Day order", "Basepath", "Epoch order", "Epoch", "Use epoch"])
        self.setWordWrap(False)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.setColumnWidth(0, 108)
        self.setColumnWidth(1, 90)
        self.setColumnWidth(2, 248)
        self.setColumnWidth(3, 100)
        self.setColumnWidth(5, 94)
        self.itemChanged.connect(self._handle_item_changed)
        self.refresh()

    @staticmethod
    def _path_key(path: str | Path) -> str:
        return str(Path(path).expanduser().resolve())

    def paths(self) -> list[str]:
        return list(self._paths)

    def _restore_subepoch_order(self, order: list[str]) -> None:
        rank = {self._path_key(path): index for index, path in enumerate(order)}
        for session in self._paths:
            positions = [index for index, row in enumerate(self._rows)
                         if row["session_path"] == session and row["subepoch_key"] in rank]
            ordered = sorted((self._rows[index] for index in positions), key=lambda row: rank[row["subepoch_key"]])
            for index, row in zip(positions, ordered, strict=True):
                self._rows[index] = row

    def candidate_subepoch_paths(self) -> list[str]:
        return [row["subepoch_key"] for row in self._rows if row["subepoch_key"]]

    def selected_subepoch_paths(self) -> list[str]:
        keys = self.candidate_subepoch_paths()
        if not self._has_explicit_subepoch_selection:
            return keys
        return [key for key in keys if key in self._selected_subepoch_paths]

    def _discover_rows(self) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for path_text in self._paths:
            session_path = Path(path_text).expanduser()
            base_row = {
                "session": session_path.name,
                "session_path": path_text,
            }
            try:
                subepochs = discover_multi_day_subepochs([session_path], require_subepochs=False)
            except Exception as exc:
                rows.append(
                    {
                        **base_row,
                        "subepoch": f"Discovery error: {exc}",
                        "path": "",
                        "subepoch_key": "",
                    }
                )
                continue
            if not subepochs:
                rows.append(
                    {
                        **base_row,
                        "subepoch": "No subepochs found",
                        "path": "",
                        "subepoch_key": "",
                    }
                )
                continue
            for subepoch in subepochs:
                source_path = self._path_key(subepoch.source_subepoch_path)
                rows.append(
                    {
                        **base_row,
                        "subepoch": Path(source_path).name,
                        "original_epoch": str(subepoch.subepoch_index),
                        "path": source_path,
                        "subepoch_key": source_path,
                    }
                )
        return rows

    def selected_sessions(self) -> list[str]:
        selected = set(self.selected_subepoch_paths())
        return list(dict.fromkeys(row["session_path"] for row in self._rows if row["subepoch_key"] in selected))

    def refresh(self, select_row: int | None = None) -> None:
        order = {path: index for index, path in enumerate(self._paths)}
        self._rows.sort(key=lambda row: order[row["session_path"]])
        with QSignalBlocker(self):
            self.setRowCount(len(self._rows))
            selected = set(self.selected_subepoch_paths())
            epoch_counts: dict[str, int] = {}
            previous_session = None
            for row, entry in enumerate(self._rows):
                session = entry["session_path"]
                session_header = session != previous_session
                previous_session = session
                key = entry["subepoch_key"]
                if key:
                    epoch_counts[session] = epoch_counts.get(session, 0) + 1
                items = (
                    QTableWidgetItem(), QTableWidgetItem(str(order[session] + 1) if session_header else ""),
                    QTableWidgetItem(entry["session"] if session_header else ""),
                    QTableWidgetItem(str(epoch_counts[session]) if key else ""),
                    QTableWidgetItem(entry["subepoch"]), QTableWidgetItem(),
                )
                for column, item in enumerate(items):
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    self.setItem(row, column, item)
                if session_header:
                    items[1].setFlags(items[1].flags() | Qt.ItemFlag.ItemIsEditable)
                    items[1].setToolTip("Edit this rank to move the whole day.")
                if key:
                    items[3].setFlags(items[3].flags() | Qt.ItemFlag.ItemIsEditable)
                    items[3].setToolTip("Edit this rank to move the epoch within this day.")
                    items[5].setFlags(items[5].flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    items[5].setCheckState(Qt.CheckState.Checked if key in selected else Qt.CheckState.Unchecked)
                    items[4].setToolTip(f"Original epoch {entry['original_epoch']}\n{entry['path']}")
                if session_header:
                    items[2].setToolTip(session)
            self._update_session_checks()
        if select_row is not None and 0 <= select_row < self.rowCount():
            self.selectRow(select_row)

    def _update_session_checks(self) -> None:
        selected = set(self.selected_subepoch_paths())
        with QSignalBlocker(self):
            for session in self._paths:
                rows = [i for i, entry in enumerate(self._rows) if entry["session_path"] == session]
                keys = {self._rows[row]["subepoch_key"] for row in rows} - {""}
                if not keys:
                    continue
                item = self.item(rows[0], 0)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setToolTip("Include or exclude all epochs in this session.")
                count = len(keys & selected)
                state = (Qt.CheckState.Checked if count == len(keys) else
                         Qt.CheckState.PartiallyChecked if count else Qt.CheckState.Unchecked)
                item.setCheckState(state)

    def move_current_session(self, offset: int) -> None:
        row = self.currentRow()
        if 0 <= row < len(self._rows):
            session = self._rows[row]["session_path"]
            self._move_session(session, self._paths.index(session) + offset)

    def _move_session(self, session: str, target: int) -> None:
        source = self._paths.index(session)
        target = max(0, min(target, len(self._paths) - 1))
        if source != target:
            self._paths.insert(target, self._paths.pop(source))
        self.refresh()
        row = next(i for i, entry in enumerate(self._rows) if entry["session_path"] == session)
        self.setCurrentCell(row, 2)
        self.scrollToItem(self.item(row, 2))

    def _handle_item_changed(self, item: QTableWidgetItem) -> None:
        row, column = item.row(), item.column()
        if not 0 <= row < len(self._rows):
            return
        entry = self._rows[row]
        if column == 1 and item.flags() & Qt.ItemFlag.ItemIsEditable:
            try:
                target = int(item.text().strip()) - 1
            except ValueError:
                self.refresh(row)
                return
            self._move_session(entry["session_path"], target)
        elif column == 3:
            positions = [index for index, epoch in enumerate(self._rows)
                         if epoch["session_path"] == entry["session_path"] and epoch["subepoch_key"]]
            try:
                rank = int(item.text()) - 1
            except ValueError:
                rank = -1
            if row in positions and 0 <= rank < len(positions):
                self._rows.insert(positions[rank], self._rows.pop(row))
                self.refresh()
                self.setCurrentCell(positions[rank], 3)
            else:
                self.refresh(row)
        elif column in (0, 5):
            if column == 5:
                keys = {entry["subepoch_key"]}
            else:
                keys = {epoch["subepoch_key"] for epoch in self._rows
                        if epoch["session_path"] == entry["session_path"]}
            keys.discard("")
            if not keys:
                return
            selected = set(self.selected_subepoch_paths())
            if item.checkState() == Qt.CheckState.Checked:
                selected.update(keys)
            else:
                selected.difference_update(keys)
            self._selected_subepoch_paths = selected
            self._has_explicit_subepoch_selection = True
            if column == 0:
                with QSignalBlocker(self):
                    for index, epoch in enumerate(self._rows):
                        if epoch["subepoch_key"] in keys:
                            self.item(index, 5).setCheckState(item.checkState())
            self._update_session_checks()


def _cell_explorer_folder_status(path: Path) -> str:
    from ..astersort import exports

    try:
        if exports(path):
            return "AsterSort"
        params = phy_params_path(path)
        if not params.is_file():
            return "missing params.py"
        if exports(params.parent):
            return "Select the AsterSort export directly"
    except FileNotFoundError as exc:
        return str(exc)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        return f"Invalid AsterSort selection: {exc}"
    return "ok"


class CellExploreFolderTable(QTableWidget):
    def __init__(
        self,
        rows: list[dict[str, str]],
        selected_paths: list[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._rows = list(rows)
        self._selected = {str(Path(path).expanduser().resolve()) for path in selected_paths}
        self._populating = False
        self._prune_selected_conflicts()
        self.setColumnCount(4)
        self.setHorizontalHeaderLabels(["Use", "Folder", "Status", "Path"])
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(False)
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.setColumnWidth(0, 58)
        self.setColumnWidth(1, 270)
        self.setColumnWidth(2, 170)
        self.itemChanged.connect(self._handle_item_changed)
        self.refresh()

    def refresh(self) -> None:
        self._populating = True
        try:
            self.setRowCount(len(self._rows))
            for row, entry in enumerate(self._rows):
                path_text = entry["path"]
                key = str(Path(path_text).expanduser().resolve())
                use_item = QTableWidgetItem("")
                use_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                use_item.setCheckState(
                    Qt.CheckState.Checked if key in self._selected else Qt.CheckState.Unchecked
                )
                folder_item = QTableWidgetItem(Path(path_text).name)
                status_item = QTableWidgetItem(entry.get("status", ""))
                status_item.setToolTip(status_item.text())
                path_item = QTableWidgetItem(path_text)
                path_item.setToolTip(path_text)
                for item in (folder_item, status_item, path_item):
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.setItem(row, 0, use_item)
                self.setItem(row, 1, folder_item)
                self.setItem(row, 2, status_item)
                self.setItem(row, 3, path_item)
        finally:
            self._populating = False

    def add_folder(self, path: Path, *, checked: bool = True, source: str = "manual") -> None:
        resolved = str(path.expanduser().resolve())
        if resolved not in {str(Path(row["path"]).expanduser().resolve()) for row in self._rows}:
            status = _cell_explorer_folder_status(path)
            self._rows.append(
                {
                    "path": resolved,
                    "source": source,
                    "status": f"{source}; {status}",
                    "group": self._default_group_key(Path(resolved)),
                }
            )
        if checked:
            self._select_exclusive(resolved, self._default_group_key(Path(resolved)))
        self.refresh()

    @staticmethod
    def _default_group_key(path: Path) -> str:
        resolved = path.expanduser().resolve()
        if resolved.name == "sorter_output":
            resolved = resolved.parent
        name = resolved.name
        if name.endswith("_spi"):
            return str(resolved.with_name(name[: -len("_spi")]))
        return str(resolved)

    def _select_exclusive(self, key: str, group: str) -> None:
        for entry in self._rows:
            other_group = entry.get("group") or self._default_group_key(Path(entry["path"]))
            if other_group == group:
                self._selected.discard(str(Path(entry["path"]).expanduser().resolve()))
        self._selected.add(key)

    def _prune_selected_conflicts(self) -> None:
        selected_by_group: set[str] = set()
        pruned: set[str] = set()
        for entry in self._rows:
            key = str(Path(entry["path"]).expanduser().resolve())
            if key not in self._selected:
                continue
            group = entry.get("group") or self._default_group_key(Path(entry["path"]))
            if group in selected_by_group:
                continue
            selected_by_group.add(group)
            pruned.add(key)
        self._selected = pruned

    def _handle_item_changed(self, item: QTableWidgetItem) -> None:
        if self._populating or item.column() != 0:
            return
        row = item.row()
        if row < 0 or row >= len(self._rows):
            return
        path_item = self.item(row, 3)
        if path_item is None:
            return
        key = str(Path(path_item.text()).expanduser().resolve())
        if item.checkState() == Qt.CheckState.Checked:
            group = self._rows[row].get("group") or self._default_group_key(Path(key))
            self._select_exclusive(key, group)
            for other_row, entry in enumerate(self._rows):
                if other_row == row:
                    continue
                other_group = entry.get("group") or self._default_group_key(Path(entry["path"]))
                if other_group != group:
                    continue
                other_key = str(Path(entry["path"]).expanduser().resolve())
                self._selected.discard(other_key)
                other_item = self.item(other_row, 0)
                if other_item is not None:
                    self._populating = True
                    try:
                        other_item.setCheckState(Qt.CheckState.Unchecked)
                    finally:
                        self._populating = False
        else:
            self._selected.discard(key)

    def selected_paths(self) -> list[str]:
        selected: list[str] = []
        for row in range(self.rowCount()):
            use_item = self.item(row, 0)
            path_item = self.item(row, 3)
            if use_item is None or path_item is None:
                continue
            if use_item.checkState() == Qt.CheckState.Checked:
                selected.append(path_item.text())
        return selected


class _RecordingSelectionChanged(ValueError):
    """The accepted input must be confirmed again before it can be used."""


class MainWindow(QMainWindow):
    def __init__(self, *, startup_config: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"PreprocessPipeline GUI v{__version__}")
        self.resize(1500, 900)
        self._process: QProcess | None = None
        self._process_config_path: Path | None = None
        self._process_selection = None
        self._process_result: dict[str, Any] | None = None
        self._process_error: dict[str, Any] | None = None
        self._process_tail = ""
        self._process_stop_escalated = False
        self._legacy_process_session_claim: tuple[Path, str] | None = None
        # The QProcess can report that its direct child exited while a legacy
        # noise-label worker it spawned is still alive.  Keep the process-group
        # leader separately because QProcess.processId() becomes zero on exit.
        self._legacy_process_group_pid: int | None = None
        self._move_storage_override: Path | None = None
        self._move_source_snapshot: tuple[Path, str] | None = None
        self._move_original_settings: PipelineGuiSettings | None = None
        self._lfp_viewer: LfpViewer | None = None
        self._primary_recording_viewer: LfpViewer | None = None
        self._analysis_recording_viewer: LfpViewer | None = None
        self._analysis_preview_key: tuple | None = None
        self._primary_analysis_match_key: tuple | None = None
        self._declined_analysis_key: tuple | None = None
        self._show_analysis_lfp = False
        self._recording_preview_key: tuple | None = None
        self._declined_preview_key: tuple | None = None
        self._accepted_basepath = ""
        self._saved_probe_assignments: list[dict] = []
        self._resume_paths: tuple[str, str, Path, Path | None] | None = None
        self._explicit_config_output = False
        self._active_run_dir: Path | None = None
        self._active_run_session_dir: Path | None = None
        self._pending_lfp_analysis = None
        self._local_job_active = False
        self._signal_progress = ""
        self._monitor_context = None
        self._slurm_capabilities: SlurmCapabilities | None = None
        self._persistent_log_cursors: dict[Path, LogCursor] = {}
        self._persistent_log_announced: set[Path] = set()
        self._preprocess_stdout: Path | None = None
        self._preprocess_step_tail = b""
        self._preprocess_steps: dict[int, tuple[int, str]] = {}
        self._artifact_progress_tail = b""
        self._artifact_progress: ArtifactProgress | None = None
        self._preprocess_log_pending = False
        self._artifact_log_pending = False
        self._artifact_scan_finished = False
        self._run_monitor_read = None
        self._last_run_progress_state = None
        self._last_persistent_status_signature = ""
        self._persistent_monitor_ticks = 0
        self._phy_process: QProcess | None = None
        self._phy_session_claim: tuple[Path, str] | None = None
        self._phy_working_dir: Path | None = None
        self._phy_last_counts: dict[str, int] | None = None
        self._aster_handoff = None
        self._aster_labels = ["good"]
        self._cell_explorer_process: QProcess | None = None
        self._cell_explorer_session_claims: list[tuple[Path, str]] = []
        self._cell_explorer_session_locks = None
        self._phy_status_timer = QTimer(self)
        self._phy_status_timer.setInterval(30000)
        self._phy_status_timer.timeout.connect(self._append_phy_curation_status)
        self._log_buffer = ""
        self._settings_preview_text = ""
        self._log_flush_timer = QTimer(self)
        self._log_flush_timer.setSingleShot(True)
        self._log_flush_timer.setInterval(80)
        self._log_flush_timer.timeout.connect(self._flush_log_buffer)
        self._force_stop_requested = False
        self.noise_threshold_fields: dict[str, QLineEdit] = {}
        self._refresh_suspended = False
        self._last_chanmap_preview_key: tuple[Any, ...] | None = None
        self._last_xml_warning_key: tuple[Any, ...] | None = None
        self._np_controls_key: tuple[Any, ...] | None = None
        self._np_recording_summary = ""
        self._chanmap_preview_error: str | None = None
        self._last_recording_error: str | None = None
        self._xml_skipped_channels: set[int] = set()
        self._manual_reject_channels: set[int] = set()
        self._manual_bad_basepath = ""
        self._manual_bad_ids: tuple[int, ...] | None = None
        self._manual_bad_signal_columns: tuple[int, ...] | None = None
        self._map_bad_channels: set[int] = set()
        self._xml_controls_key: tuple[Any, ...] | None = None
        self._subsession_order: list[str] = []
        self._subsession_exclusions: list[str] = []
        self._subsession_order_is_default = False
        self._multi_day_session_paths: list[str] = []
        self._multi_day_selected_subepoch_paths: list[str] = []
        self._multi_day_subepoch_order: list[str] = []
        self._multi_day_name_is_auto = True
        self._cell_explorer_sorting_folders: list[str] = []
        self._channel_regions: dict[int, str] = {}
        self._region_chanmap = None
        self._channel_regions_context: tuple[str, str, str] | None = None
        self._behavior_dlc_files: list[Any] = []
        self._tracking_stamp = None
        self._environment_backend_default_pending = False
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(150)
        self._closing = False
        self._preview_np_recordings = None
        self._refresh_timer.timeout.connect(lambda: self._refresh_preview(background=True))
        self._preview_read_timer = QTimer(self)
        self._preview_read_timer.setInterval(40)
        self._preview_read_timer.timeout.connect(self._finish_preview_read)
        self._preview_read = None
        self._auto_basepath_metadata = False
        self._selection_preview_state = "ready"
        self._confirmed_preview = None
        self._confirmed_input = None
        self._remember_basepath_confirmation = None
        self._browse_parent_read = None
        self._verified_source = None
        self._verified_input_stamps = ()
        self._recording_reconfirmation_required = False
        self._preview_np_markers: dict[Path, bool] = {}
        self._preview_session_paths: tuple[str, str, str] | None = None
        self._basepath_dialog_open = False
        self._refresh_after_basepath_dialog = False
        self._channel_files = QFileSystemWatcher(self)
        self._channel_files.fileChanged.connect(self._channel_file_changed)
        self._run_monitor_timer = QTimer(self)
        self._run_monitor_timer.setInterval(2000)
        self._run_monitor_timer.timeout.connect(self._refresh_persistent_run_monitor)
        self._run_monitor_read_timer = QTimer(self)
        self._run_monitor_read_timer.setInterval(50)
        self._run_monitor_read_timer.timeout.connect(self._finish_run_monitor_read)
        self._apply_dark_theme()
        self._build_ui()
        self._set_running(False)
        self._load_startup_settings(startup_config)
        self._run_monitor_timer.start()
        QTimer.singleShot(0, self._refresh_slurm_capabilities)

    def _load_startup_settings(self, startup_config: Path | None) -> None:
        explicit = startup_config or (
            DEFAULT_CONFIG_PATH if os.environ.get("PREPROCESS_GUI_DEFAULT_CONFIG") else None
        )
        last = _last_settings_path()
        work = None
        if explicit is None:
            try:
                work = _local_work_folder(_local_work_history_path().read_text(encoding="utf-8"))
            except FileNotFoundError:
                pass
            except (OSError, ValueError) as exc:
                self._append_warning_log(f"Could not restore Local work: {exc}\n")
        if explicit is None and last.is_file():
            try:
                settings = _last_session_independent_settings(PipelineGuiSettings.load(last))
                if work is not None:
                    settings.local_root = str(work)
                self._apply_config_settings(settings, last)
                return
            except (OSError, AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError) as exc:
                self._append_warning_log(f"Could not restore last settings: {exc}\n")
        config = explicit or DEFAULT_CONFIG_PATH
        try:
            settings = PipelineGuiSettings.load(config) if explicit else _load_default_settings()
            if explicit is None:
                settings.preprocess.save_concatenated_dat = True
                settings.preprocess.save_raw = False
            if explicit is None and work is not None and not settings.local_root:
                settings.local_root = str(work)
            output = self._prepare_config_settings(settings)
            self._apply_config_settings(settings, config, output=output)
        except Exception as exc:
            self._append_warning_log(f"Could not load startup settings: {exc}\n")
            self._apply_settings(PipelineGuiSettings())

    def _save_last_settings(self) -> None:
        try:
            settings = _last_session_independent_settings(self._collect_settings(resolve_recording=False))
            atomic_write_text(_last_settings_path(), settings.to_json())
        except (OSError, TypeError, ValueError) as exc:
            self._append_warning_log(f"Could not save last settings: {exc}\n")

    def _apply_dark_theme(self) -> None:
        font = self.font()
        font.setFamilies(["Segoe UI", "Helvetica Neue", "Noto Sans", "Sans Serif"])
        font.setPointSize(9)
        self.setFont(font)
        palette = self.palette()
        for role, color in {
            QPalette.ColorRole.Window: "#1e1e1e",
            QPalette.ColorRole.WindowText: "#eeeeee",
            QPalette.ColorRole.Base: "#101216",
            QPalette.ColorRole.AlternateBase: "#262626",
            QPalette.ColorRole.Text: "#eeeeee",
            QPalette.ColorRole.Button: "#333333",
            QPalette.ColorRole.ButtonText: "#eeeeee",
            QPalette.ColorRole.Highlight: "#3875bd",
            QPalette.ColorRole.HighlightedText: "#ffffff",
            QPalette.ColorRole.PlaceholderText: "#9b9b9b",
        }.items():
            palette.setColor(role, QColor(color))
        self.setPalette(palette)
        assets = Path(__file__).resolve().parent / "assets"
        stylesheet = """
            QMainWindow, QWidget#rootWidget, QWidget#settingsPage, QWidget#signalWorkspace {
                background: #1e1e1e;
            }
            QFrame#inspectorPanel, QFrame#miniPanel, QGroupBox {
                background: #242424;
                border: 0;
                border-radius: 8px;
            }
            QFrame#signalSurface, QScrollArea#probeScroll {
                background: #101216;
                border: 0;
                border-radius: 8px;
            }
            QScrollArea#executionProgressScroll,
            QWidget#executionProgressViewport,
            QWidget#executionProgressPanel {
                background: #1e1e1e;
                color: #eeeeee;
            }
            QLabel {
                color: #eeeeee;
                background: transparent;
            }
            QLabel#sectionTitle, QLabel#miniHead {
                font-weight: 650;
                font-size: 13px;
                color: #ffffff;
            }
            QLabel#miniHead {
                padding: 8px 10px;
                background: #343942;
            }
            QLabel#emptyTitle {
                font-weight: 650;
                font-size: 19px;
            }
            QLabel#hintLabel {
                color: #adadad;
                font-size: 11px;
            }
            QGroupBox {
                margin-top: 13px;
                padding: 6px;
                border: 1px solid #515761;
                color: #eeeeee;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 9px;
                background: #343942;
                color: #ffffff;
                padding: 0 6px;
                border-radius: 3px;
            }
            QToolButton#sectionDisclosure {
                background: #343942;
                border-color: #515761;
                color: #ffffff;
            }
            QToolButton#sectionDisclosure:hover {
                background: #424a56;
            }
            QToolButton#sectionDisclosure:checked {
                background: #345879;
            }
            QLineEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {
                background: #262626;
                color: #eeeeee;
                border: 1px solid #333333;
                border-radius: 6px;
                padding: 4px 6px;
                selection-background-color: #345879;
            }
            QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
            QPushButton:focus, QToolButton:focus {
                border-color: #5f9de0;
            }
            QPlainTextEdit {
                font-family: "Consolas", "Menlo", "DejaVu Sans Mono", monospace;
            }
            QPlainTextEdit#pipelineLog {
                background: #101216;
                border: 0;
                padding: 7px 8px;
            }
            QComboBox::drop-down {
                border: 0;
                width: 20px;
            }
            QComboBox::down-arrow {
                image: url(__CHEVRON__);
                width: 10px;
                height: 10px;
            }
            QComboBox QAbstractItemView, QMenu {
                background: #292929;
                color: #eeeeee;
                border: 1px solid #404040;
                selection-background-color: #345879;
                padding: 4px;
            }
            QMenuBar {
                background: #1e1e1e;
                color: #eeeeee;
            }
            QMenuBar::item:selected {
                background: #345879;
            }
            QMenu::item {
                padding: 5px 12px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background: #345879;
            }
            QPushButton, QToolButton {
                background: #333333;
                color: #eeeeee;
                border: 1px solid transparent;
                border-radius: 6px;
                padding: 4px 7px;
                min-height: 17px;
            }
            QPushButton:hover, QToolButton:hover {
                background: #424242;
            }
            QPushButton:pressed, QToolButton:pressed {
                background: #4a4a4a;
            }
            QPushButton:checked, QToolButton:checked {
                background: #345879;
                color: #ffffff;
            }
            QPushButton#primaryButton {
                background: #3977bd;
                color: #ffffff;
            }
            QPushButton#primaryButton:hover {
                background: #4388d0;
            }
            QPushButton#dangerButton {
                color: #ff9a9d;
            }
            QPushButton:disabled, QPushButton#primaryButton:disabled, QPushButton#dangerButton:disabled,
            QToolButton:disabled {
                color: #959595;
                background: #2b2b2b;
            }
            QToolButton[hasPopup="true"] {
                padding-right: 19px;
            }
            QToolButton::menu-indicator {
                image: url(__CHEVRON__);
                subcontrol-origin: padding;
                subcontrol-position: center right;
                right: 4px;
                width: 10px;
                height: 10px;
            }
            QCheckBox {
                spacing: 6px;
                min-height: 19px;
                color: #eeeeee;
            }
            QCheckBox:disabled {
                color: #a6a6a6;
            }
            QCheckBox::indicator {
                width: 13px;
                height: 13px;
                border: 1px solid #7f7f7f;
                border-radius: 3px;
                background: #262626;
            }
            QCheckBox::indicator:hover, QCheckBox::indicator:focus {
                border-color: #7eb3f1;
            }
            QCheckBox::indicator:checked {
                border-color: #3977bd;
                background: #3977bd;
                image: url(__CHECK__);
            }
            QCheckBox::indicator:disabled {
                border-color: #5d5d5d;
                background: #303030;
            }
            QTabWidget::pane {
                border: 0;
                background: #1e1e1e;
            }
            QTabBar::tab {
                background: #242424;
                color: #b4b4b4;
                border: 0;
                border-radius: 6px;
                padding: 5px 8px;
                margin: 2px 2px 4px 0;
            }
            QTabBar::tab:hover {
                background: #373737;
            }
            QTabBar::tab:selected {
                background: #333d4a;
                color: #f4f4f4;
            }
            QTabBar#ephysWorkspaces::tab {
                background: transparent;
                color: #b6bec9;
                margin: 0 4px 3px 0;
                padding: 6px 8px;
                border-radius: 0;
                border-bottom: 2px solid transparent;
            }
            QTabBar#ephysWorkspaces::tab:hover {
                color: #ffffff;
                background: #292e34;
            }
            QTabBar#ephysWorkspaces::tab:selected {
                color: #edf6ff;
                font-weight: 600;
                border-bottom: 2px solid #65adff;
            }
            QFrame#sortingOptions {
                background: #17191c;
                border: 1px solid #454a51;
                border-radius: 7px;
            }
            QTabBar#sortingSections::tab {
                background: transparent;
                color: #b7bec7;
                border: 0;
                border-radius: 4px;
                padding: 4px 6px;
                margin: 0;
            }
            QTabBar#sortingSections::tab:hover { background: #292d32; color: white; }
            QTabBar#sortingSections::tab:selected { background: #414750; color: #ffffff; }
            QScrollArea, QSplitter {
                border: 0;
                background: transparent;
            }
            QSplitter::handle {
                background: #292929;
                width: 6px;
                height: 6px;
            }
            QSplitter::handle:hover {
                background: #494949;
            }
            QScrollBar {
                background: #1e1e1e;
                border: 0;
            }
            QScrollBar:vertical {
                width: 8px;
                margin: 2px 0;
            }
            QScrollBar:horizontal {
                height: 8px;
                margin: 0 2px;
            }
            QScrollBar::handle {
                background: #555555;
                border-radius: 4px;
                min-height: 24px;
                min-width: 24px;
            }
            QScrollBar::handle:hover {
                background: #717171;
            }
            QScrollBar::add-line, QScrollBar::sub-line {
                width: 0;
                height: 0;
            }
            QScrollBar::add-page, QScrollBar::sub-page {
                background: transparent;
            }
            QTableView, QTreeView {
                background: #242424;
                color: #eeeeee;
                alternate-background-color: #222222;
                selection-background-color: #345879;
                gridline-color: #373737;
                border: 0;
            }
            QHeaderView::section, QTableCornerButton::section {
                background: #333333;
                color: #eeeeee;
                border: 0;
                border-bottom: 1px solid #424242;
                padding: 4px 6px;
            }
            QDialog {
                background: #242424;
            }
            QDialogButtonBox QPushButton {
                min-width: 72px;
            }
        """
        self.setStyleSheet(
            stylesheet.replace("__CHECK__", (assets / "check-light.svg").as_posix())
            .replace("__CHEVRON__", (assets / "chevron-down.svg").as_posix())
        )

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("rootWidget")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(4, 10, 4, 10)
        layout.setSpacing(0)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        settings = QFrame()
        settings.setObjectName("inspectorPanel")
        sidebar = QVBoxLayout(settings)
        sidebar.setContentsMargins(9, 7, 9, 7)
        sidebar.setSpacing(6)
        settings_title = QLabel("Settings")
        settings_title.setObjectName("sectionTitle")
        sidebar.addWidget(settings_title)
        sidebar.addWidget(self._build_top_bar())
        pages = self._build_settings_tabs()
        self.analysis_xml_toggle = self._add_disclosure(sidebar, "XML and channel map", self.xml_controls)
        self.analysis_xml_toggle.hide()
        self.xml_controls.show()
        sidebar.addWidget(pages, 1)
        self.main_splitter.addWidget(settings)
        self.main_splitter.addWidget(self._build_center_panel())
        self.main_splitter.addWidget(self._build_right_panel())
        self.run_panel = self._build_run_scope()
        sidebar.addWidget(self.run_panel)
        sidebar.addWidget(self._build_storage_bar())
        QApplication.instance().focusChanged.connect(self._sync_viewer_shortcuts)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        # Leave space for every Run option, all tab labels and a vertical scrollbar.
        # Keep both spike pages at the same width when switching between them.
        settings.ensurePolished()
        form_width = self.postprocess_page.minimumSizeHint().width()
        bar_width = self.lfp_state_page.verticalScrollBar().sizeHint().width()
        left_width = max(
            self.ephys_pages.tabBar().sizeHint().width(), self.run_panel.minimumSizeHint().width(),
            self.ephys_tabs.sizeHint().width() + 24, form_width + bar_width + 16,
        ) + sidebar.contentsMargins().left() + sidebar.contentsMargins().right()
        settings.setMinimumWidth(left_width)
        self.main_splitter.setSizes([left_width, 737, 288])
        # When the three panes cannot fit side by side, keep their controls reachable.
        layout.addWidget(self._scroll_area(self.main_splitter), 1)
        self.tabs.currentChanged.connect(self._sync_workspace_panels)
        self._sync_workspace_panels()
        self.setCentralWidget(root)

    def _fit_to_available_screen(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        margin = 16
        target_width = min(self.width(), max(1, available.width() - margin))
        target_height = min(self.height(), max(1, available.height() - margin))
        self.resize(target_width, target_height)
        frame = self.frameGeometry()
        frame.moveCenter(available.center())
        self.move(frame.topLeft())

    def _build_top_bar(self) -> QWidget:
        panel = QWidget()
        layout = QFormLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.setSpacing(4)

        self.basepath = QLineEdit()
        self.basepath.setPlaceholderText("Original recording folder")
        self.basepath.setToolTip("Select the original session on storage. Local results are matched by session name.")
        browse_basepath = QPushButton("Browse…")
        browse_basepath.clicked.connect(self._browse_basepath)
        self.multi_day_sessions = MultiDaySummary()
        self.multi_day_sessions.setReadOnly(True)
        self.multi_day_sessions.setPlaceholderText("Single session")
        self.multi_day_sessions.setToolTip("Open to edit multi-day order and sorting selection.")
        self.multi_day_sessions.setCursor(Qt.CursorShape.PointingHandCursor)
        self.multi_day_sessions.activated.connect(self._view_multi_day_sessions)
        self.multi_day_button = QPushButton("Browse…")
        self.multi_day_button.clicked.connect(self._browse_multi_days)
        self.multi_day_name = QLineEdit()
        self.multi_day_name.setPlaceholderText("multi-day name")

        self.local_root = QLineEdit()
        self.local_root.setPlaceholderText("Parent of local sessions")
        self.local_root.setToolTip("Choose the local parent folder. The session name is appended automatically.")
        browse_local = QPushButton("Browse…")
        browse_local.clicked.connect(self._browse_local_root)

        layout.addRow("Basepath", self._field_with_button(self.basepath, browse_basepath))
        self.basepath_selection = QLabel()
        self.basepath_selection.setWordWrap(True)
        self.basepath_selection.hide()
        layout.addRow(self.basepath_selection)
        layout.addRow("Multi-day", self._field_with_button(self.multi_day_sessions, self.multi_day_button))
        layout.addRow("Local work", self._field_with_button(self.local_root, browse_local))
        self.multi_day_details = QWidget()
        multi_day = QFormLayout(self.multi_day_details)
        multi_day.setContentsMargins(0, 0, 0, 0)
        multi_day.setSpacing(4)
        multi_day.addRow("Output name", self.multi_day_name)
        self.multi_day_details.hide()
        layout.addRow(self.multi_day_details)
        self.browse_local_session_resume = QPushButton("Resume local session…")
        self.browse_local_session_resume.setToolTip(
            f"Restore a spike sorting run or its settings. For Tracking and {IMU_LABEL}, select the original Basepath and Local work."
        )
        self.browse_local_session_resume.clicked.connect(self._browse_local_session_to_resume)
        layout.addRow(self.browse_local_session_resume)

        recording_menu = self.menuBar().addMenu("Recording")
        recording_menu.addAction("Reload signal preview").triggered.connect(self._reload_recording_preview)
        recording_menu.addAction("Check basepath order").triggered.connect(self._view_basepath_order)

        anatomy_menu = self.menuBar().addMenu("Brain regions")
        self.anatomy_load_action = anatomy_menu.addAction("Load channel regions CSV…")
        self.anatomy_load_action.triggered.connect(self._load_anatomical_map)
        self.anatomy_edit_action = anatomy_menu.addAction("Edit channel regions…")
        self.anatomy_edit_action.triggered.connect(self._edit_anatomical_map)

        settings_menu = self.menuBar().addMenu("Settings")
        settings_menu.addAction("Load settings…").triggered.connect(self._load_config)
        settings_menu.addAction("Save config…").triggered.connect(self._save_config)

        self.basepath.editingFinished.connect(self._reload_basepath_metadata)
        self.local_root.textChanged.connect(self._schedule_refresh)
        self.local_root.textEdited.connect(self._clear_move_storage_override)
        self.local_root.editingFinished.connect(self._remember_local_work)
        self.multi_day_name.textChanged.connect(self._schedule_refresh)
        self.local_root.textChanged.connect(self._reset_behavior_discovery_state)
        self.multi_day_name.textEdited.connect(self._mark_multi_day_name_edited)
        return panel

    def _build_settings_tabs(self) -> QWidget:
        self.tabs = QTabWidget()
        self.ephys_page = self._build_ephys_tab()
        self.lfp_analysis_page = self._build_lfp_analysis_page()
        self.behavior_page = self._scroll_area(self._build_behavior_tab())
        self.ephys_pages = QTabWidget()
        self.ephys_pages.tabBar().setObjectName("ephysWorkspaces")
        self.ephys_pages.addTab(self.ephys_page, "Sorting")
        self.lfp_state_page = self._scroll_area(self.lfp_state_options)
        self.ephys_pages.addTab(self.lfp_state_page, "LFP && State")
        self.ephys_pages.setTabToolTip(1, "LFP and State scoring")
        self.ephys_pages.addTab(self.lfp_analysis_page, "LFP Analysis")
        self.ephys_pages.currentChanged.connect(lambda _index: self._schedule_refresh())
        self.ephys_pages.currentChanged.connect(self._sync_workspace_panels)
        self.tabs.addTab(self.ephys_pages, "Ephys")
        self.tabs.addTab(self.behavior_page, "Behavior")
        self.tabs.currentChanged.connect(lambda _index: self._schedule_refresh())
        return self.tabs

    def _behavior_active(self) -> bool:
        return self.tabs.currentWidget() is self.behavior_page

    def _lfp_analysis_active(self) -> bool:
        return not self._behavior_active() and self.ephys_pages.currentWidget() is self.lfp_analysis_page

    def _postprocess_active(self) -> bool:
        return (not self._behavior_active() and self.ephys_pages.currentWidget() is self.ephys_page
                and self.ephys_tabs.currentIndex() == 1)

    def _build_execution_backend(self) -> QWidget:
        backend_box = QGroupBox("Execution backend")
        backend_form = self._form_layout(backend_box)
        self.execution_backend = NoWheelComboBox()
        self.execution_backend.addItem("Auto", RequestedBackend.AUTO.value)
        self.execution_backend.addItem("Local", RequestedBackend.LOCAL.value)
        self.execution_backend.addItem("Slurm", RequestedBackend.SLURM.value)
        self.execution_backend.setToolTip(
            "Slurm submits jobs to the server scheduler. Auto uses Slurm when "
            "available and otherwise runs locally."
        )
        self.execution_resolved = QLabel("Not resolved")
        self.execution_resolved.setWordWrap(True)
        self.execution_resolved.setMinimumHeight(38)
        backend_form.addRow("Run on", self.execution_backend)
        backend_form.addRow("Availability", self.execution_resolved)

        return backend_box

    @staticmethod
    def _progress_bar(name: str) -> QProgressBar:
        progress = QProgressBar()
        progress.setAccessibleName(name)
        progress.setAlignment(Qt.AlignmentFlag.AlignCenter)
        progress.setFixedHeight(17)
        progress.setMinimumWidth(45)
        progress.setSizePolicy(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed)
        progress.setStyleSheet(
            "QProgressBar { border: 0; border-radius: 3px; color: #eef0f2; background: #30343a; }"
            "QProgressBar::chunk { background: #305f98; border-radius: 3px; }"
        )
        progress.setFormat("—")
        progress.setValue(0)
        return progress

    def _build_execution_progress(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("executionProgressPanel")
        monitor_layout = QVBoxLayout(panel)
        monitor_layout.setContentsMargins(5, 4, 5, 4)
        monitor_layout.setSpacing(3)
        self.execution_run_status = QLabel("No active Run")
        self.execution_run_status.setWordWrap(True)
        self.execution_run_status.setTextFormat(Qt.TextFormat.PlainText)
        self.execution_run_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        monitor_layout.addWidget(self.execution_run_status)

        stage_grid = QGridLayout()
        stage_grid.setHorizontalSpacing(5)
        stage_grid.setVerticalSpacing(3)
        for column, title in enumerate(("Stage", "State", "Stage %")):
            stage_grid.addWidget(self._hint_label(title), 0, column)
        self.execution_stage_status_labels: dict[str, QLabel] = {}
        self.execution_stage_job_labels: dict[str, QLabel] = {}
        self.execution_stage_progress_bars: dict[str, QProgressBar] = {}
        self.execution_stage_time_labels: dict[str, QLabel] = {}
        self.execution_details_menu = QMenu(panel)
        self.execution_details_menu.aboutToShow.connect(self._populate_execution_details)
        jobs_action = QWidgetAction(self.execution_details_menu)
        job_panel = QWidget()
        job_grid = QGridLayout(job_panel)
        job_grid.setContentsMargins(8, 4, 8, 4)
        job_grid.addWidget(self._hint_label("Job"), 0, 1)
        job_grid.addWidget(self._hint_label("Elapsed"), 0, 2)

        for row, stage in enumerate(StageName, start=1):
            key = stage.value
            title = QLabel(key.capitalize())
            status = QLabel("—")
            status.setWordWrap(True)
            status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            status.setMinimumWidth(status.fontMetrics().horizontalAdvance("Completed") + 2)
            elapsed = QLabel("—")
            elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            elapsed.setMinimumWidth(elapsed.fontMetrics().horizontalAdvance("00:00:00") + 3)
            progress = self._progress_bar(f"{key.capitalize()} progress")
            self.execution_stage_status_labels[key] = status
            self.execution_stage_progress_bars[key] = progress
            self.execution_stage_time_labels[key] = elapsed
            for column, widget in enumerate((title, status, progress)):
                stage_grid.addWidget(widget, row, column)
            job = QLabel("—")
            job.setTextFormat(Qt.TextFormat.PlainText)
            job.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            job_grid.addWidget(QLabel(key.capitalize()), row, 0)
            job_grid.addWidget(job, row, 1)
            job_grid.addWidget(elapsed, row, 2)
            self.execution_stage_job_labels[key] = job
        jobs_action.setDefaultWidget(job_panel)
        self.execution_details_menu.addAction(jobs_action)
        stage_grid.setColumnStretch(1, 1)
        monitor_layout.addLayout(stage_grid)

        self.execution_step_label = QLabel("No preprocessing steps observed")
        self.execution_step_label.setTextFormat(Qt.TextFormat.PlainText)
        self.execution_step_label.setWordWrap(True)
        self.execution_step_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        monitor_layout.addWidget(self.execution_step_label)
        self.execution_phase_label = self._hint_label("")
        self.execution_phase_label.setTextFormat(Qt.TextFormat.PlainText)
        self.execution_phase_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.execution_phase_label.setToolTip("Progress within the current step. ETA comes from the last log update.")
        self.execution_phase_label.hide()
        monitor_layout.addWidget(self.execution_phase_label)

        footer = QHBoxLayout()
        self.execution_total_time = QLabel("Elapsed —")
        self.execution_total_time.setWordWrap(True)
        self.execution_total_time.setToolTip("Wall-clock time from the first selected attempt start.")
        footer.addWidget(self.execution_total_time, 1)
        self.execution_details_button = QToolButton()
        self.execution_details_button.setText("Step details")
        self.execution_details_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.execution_details_button.setMenu(self.execution_details_menu)
        footer.addWidget(self.execution_details_button)
        monitor_layout.addLayout(footer)
        monitor_layout.addStretch(1)
        return panel

    def _populate_execution_details(self) -> None:
        # Keep the existing job labels and refresh the history only when it is opened.
        for action in self.execution_details_menu.actions()[1:]:
            self.execution_details_menu.removeAction(action)
            action.deleteLater()
        self.execution_details_menu.addSeparator()
        heading = self.execution_details_menu.addAction("Preprocessing steps observed")
        heading.setEnabled(False)
        for index, (total, label) in self._preprocess_steps.items():
            action = self.execution_details_menu.addAction(f"{index}/{total}  {label.replace('&', '&&')}")
            action.setEnabled(False)

    @staticmethod
    def _add_disclosure(layout: QVBoxLayout, title: str, content: QWidget) -> QToolButton:
        button = QToolButton()
        button.setObjectName("sectionDisclosure")
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        button.setText(title)
        button.setCheckable(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setArrowType(Qt.ArrowType.RightArrow)
        button.toggled.connect(content.setVisible)
        button.toggled.connect(
            lambda expanded: button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        )
        content.hide()
        layout.addWidget(button)
        layout.addWidget(content)
        return button

    def _build_stage_resource_group(self, stage: StageName, *, gpu_count: int) -> QGroupBox:
        box = QGroupBox(stage.value.capitalize())
        grid = QGridLayout(box)
        grid.setContentsMargins(6, 8, 6, 6)
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(6)
        cpus = self._spin(1, 4096, default_worker_count())
        memory_gib = self._spin(1, 65536, 512 if stage == StageName.SORTING else 256)
        cpus.setToolTip(
            "Exact CPU cores requested from Slurm for this Stage. "
            "This also limits the Stage worker count."
        )
        memory_gib.setToolTip(
            "Host memory requested from Slurm in GiB. This is not GPU memory."
        )
        gpu = QLabel("1 (auto)" if gpu_count else "0")
        gpu.setToolTip(
            "Sorting requests one GPU. Slurm selects the device ID from the GPUs "
            "available when the job starts."
            if gpu_count
            else "This Stage does not request a GPU."
        )
        stage_label = stage.value.capitalize()
        cpu_label = QLabel("CPU cores")
        cpu_label.setBuddy(cpus)
        cpus.setAccessibleName(f"{stage_label} CPU cores")
        memory_label = QLabel("Memory (GiB)")
        memory_label.setBuddy(memory_gib)
        memory_gib.setAccessibleName(f"{stage_label} host memory in GiB")
        gpu.setAccessibleName(f"{stage_label} GPU request")
        widgets: dict[str, QWidget] = {
            "cpus": cpus,
            "memory_gib": memory_gib,
            "gpu_count": gpu,
        }
        self._resource_widgets[stage.value] = widgets
        grid.addWidget(cpu_label, 0, 0)
        grid.addWidget(cpus, 0, 1)
        grid.addWidget(memory_label, 1, 0)
        grid.addWidget(memory_gib, 1, 1)
        grid.addWidget(QLabel("GPUs"), 2, 0)
        grid.addWidget(gpu, 2, 1)
        grid.setColumnStretch(1, 1)
        for widget in widgets.values():
            self._connect_refresh(widget)
        return box

    def _build_ephys_tab(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("settingsPage")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.ephys_tabs = QTabBar()
        self.ephys_tabs.setObjectName("sortingSections")
        self.ephys_tabs.setAccessibleName("Sorting settings")
        self.ephys_tabs.setExpanding(True)
        self.ephys_tabs.setDrawBase(False)
        self.ephys_tabs.addTab("Preprocess")
        self.ephys_tabs.addTab("Postprocess")
        self.ephys_tabs.addTab("Curation")
        self._resource_widgets: dict[str, dict[str, QWidget]] = {}
        self.preprocess_page = self._build_preprocess_tab()
        self.postprocess_page = self._build_postprocess_tab()

        resources = QGroupBox("Slurm resources")
        resources_layout = QVBoxLayout(resources)
        stage_boxes = {}
        for stage in (StageName.PREPROCESS, StageName.SORTING, StageName.POSTPROCESS):
            box = self._build_stage_resource_group(stage, gpu_count=int(stage == StageName.SORTING))
            stage_boxes[stage] = box
            resources_layout.addWidget(box)

        manual_box = QGroupBox("Manual Curation")
        manual_layout = QFormLayout(manual_box)
        self.run_phy = QPushButton("Open Phy")
        self.run_phy.clicked.connect(self._open_phy)
        manual_layout.addRow("Phy", self.run_phy)
        self.launch_cell_explorer = QPushButton("Run CellExplorer")
        self.launch_cell_explorer.clicked.connect(self._select_cell_explorer_folders)
        manual_layout.addRow("CellExplorer", self.launch_cell_explorer)

        layout.addWidget(self.preprocess_page)
        layout.addWidget(self.postprocess_page)
        backend = self._build_execution_backend()
        layout.addWidget(backend)
        layout.addWidget(manual_box)
        layout.addWidget(resources)
        layout.addStretch(1)
        settings_scroll = self._scroll_area(panel)

        def update_active_page(index: int) -> None:
            postprocess = index == 1
            self.preprocess_page.setVisible(index == 0)
            manual_box.setVisible(index == 2)
            backend.setVisible(index != 2)
            resources.setVisible(index != 2)
            self.postprocess_page.setVisible(postprocess)
            for stage, box in stage_boxes.items():
                box.setVisible((stage == StageName.POSTPROCESS) == postprocess)
            settings_scroll.verticalScrollBar().setValue(0)
            self._schedule_refresh()

        self.ephys_tabs.currentChanged.connect(update_active_page)

        workspace = QWidget()
        workspace.setObjectName("settingsPage")
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(6)
        switch = QFrame()
        switch.setObjectName("sortingOptions")
        segments = QHBoxLayout(switch)
        segments.setContentsMargins(3, 3, 3, 3)
        segments.addWidget(self.ephys_tabs)
        row = QHBoxLayout()
        row.setContentsMargins(8, 3, 8, 0)
        row.addWidget(switch)
        workspace_layout.addLayout(row)
        workspace_layout.addWidget(settings_scroll, 1)
        update_active_page(0)
        return workspace

    def _build_lfp_analysis_page(self) -> QWidget:
        from .lfp_analysis import LfpAnalysisControls
        from .lfp_viewer import ChannelTagsPanel

        page = QWidget()
        frame = QVBoxLayout(page)
        frame.setContentsMargins(0, 0, 0, 3)
        frame.setSpacing(3)
        settings = QWidget()
        settings.setObjectName("settingsPage")
        box = QVBoxLayout(settings)
        box.setContentsMargins(5, 7, 5, 7)
        options = QGroupBox("LFP event detection")
        detection_layout = QVBoxLayout(options)
        self.lfp_analysis = LfpAnalysisControls(self)
        self.lfp_detection_targets = self.lfp_analysis.targets
        detection_layout.addWidget(self.lfp_analysis)
        self.lfp_tag_stack = QStackedWidget()
        self._no_lfp_tags = ChannelTagsPanel()
        self.lfp_tag_stack.addWidget(self._no_lfp_tags)
        box.addWidget(self.lfp_tag_stack)
        box.addWidget(options)
        box.addStretch(1)
        frame.addWidget(self._scroll_area(settings), 1)
        frame.addWidget(self.lfp_analysis.run_panel)
        return page

    def _scroll_area(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(widget)
        return area

    def _form_layout(self, parent: QWidget) -> QFormLayout:
        layout = QFormLayout(parent)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.setHorizontalSpacing(9)
        layout.setVerticalSpacing(6)
        return layout

    def _hint_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("hintLabel")
        label.setWordWrap(True)
        return label

    def _build_preprocess_tab(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("settingsPage")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 9, 4, 9)
        layout.setSpacing(8)

        self.xml_controls = QGroupBox("XML and channel map")
        session = self.xml_controls
        session_form = self._form_layout(session)
        self.recording_info = self._hint_label("Choose Basepath to load recording metadata. WILD-NP does not need a manual XML.")
        session_form.addRow(self.recording_info)
        self.xml_path = QLineEdit()
        self.xml_path.setReadOnly(True)
        self.xml_path.setPlaceholderText("Auto: basepath/basename.xml, or Load XML")
        self.xml_path.textChanged.connect(lambda _text: setattr(self, "_last_xml_warning_key", None))
        self.xml_path.textChanged.connect(self._schedule_refresh)
        load_xml = QPushButton("Load XML")
        load_xml.clicked.connect(self._load_xml)
        self.reject_channels = QLineEdit()
        self.reject_channels.setPlaceholderText("0, 3, 17")
        self.reject_channels.setToolTip(
            "Zero-based channel IDs. XML exclusions and disconnected map channels also apply. "
            "Manual changes do not rewrite the XML or the selected map."
        )
        self.reject_channels.textChanged.connect(self._mark_reject_channels_dirty)
        self.reject_channels.editingFinished.connect(self._finish_bad_channel_edit)
        self.chanmap_path = QLineEdit()
        self.chanmap_path.setReadOnly(True)
        self.chanmap_path.setPlaceholderText("Basepath/chanMap.mat")
        self.chanmap_path.setToolTip(
            "The map supplies the recorded probe coordinates. XML supplies channel exclusions."
        )
        load_chanmap = QPushButton("Load chanMap.mat")
        load_chanmap.clicked.connect(self._browse_chanmap)
        session_form.addRow(self._field_with_button(self.xml_path, load_xml))
        session_form.addRow("bad channels", self.reject_channels)
        session_form.addRow(self._field_with_button(self.chanmap_path, load_chanmap))

        inputs = QGroupBox("Amplifier files")
        input_form = self._form_layout(inputs)
        self.digital_inputs = QCheckBox("Digital")
        self.digital_inputs.setToolTip(
            "Save digital input events with Session & Events. WILD-X saves GPIO onsets directly to "
            "digitalIn.events.mat in Local work and skips digitalin.dat. Camera sync reads GPIO automatically."
        )
        self.analog_inputs = QCheckBox("Analog")
        self.analog_inputs.setToolTip("Save analog input data and events. For WILD-X IMU use Behavior.")
        self.save_raw = QCheckBox("Save concatenated raw DAT")
        self.save_raw.setToolTip(
            "Save <basename>_raw.dat by joining recordings in order before filtering or referencing."
        )
        self.save_concatenated_dat = QCheckBox("Save processed concatenated DAT")
        self.save_concatenated_dat.setToolTip(
            "Join recordings in order and save <basename>.dat with the selected spike processing options. "
            "Filtering is optional."
        )
        input_form.addRow(self.save_concatenated_dat)
        input_form.addRow(self.save_raw)

        signal = QGroupBox("Signal processing")
        sig = self._form_layout(signal)
        self.do_preprocess = QCheckBox("Filter and reference spike signals")
        self.do_preprocess.setToolTip(
            "Apply the spike-band filter and reference before writing the spike DAT. "
            "Digital events and LFP generation are independent. Artifact removal requires this option."
        )
        self.preprocess_worker_count = self._worker_spin()
        self.bandpass_min = self._double_spin(0.1, 100000.0, 500.0)
        self.bandpass_max = self._double_spin(0.1, 100000.0, 8000.0)
        self.reference = NoWheelComboBox()
        self.reference.addItems(["none", "local", "global"])
        self.local_radius = QLineEdit("20, 200")
        sig.addRow(self.do_preprocess)
        sig.addRow("workers for preprocess", self.preprocess_worker_count)
        sig.addRow("bandpass min Hz", self.bandpass_min)
        sig.addRow("bandpass max Hz", self.bandpass_max)
        sig.addRow("common median reference", self.reference)
        sig.addRow("CMR radius min/max (um)", self.local_radius)
        self.preprocess_worker_count.setVisible(False)
        if sig.labelForField(self.preprocess_worker_count) is not None:
            sig.labelForField(self.preprocess_worker_count).setVisible(False)

        state = QGroupBox("LFP and state scoring")
        st = self._form_layout(state)
        self.make_lfp = QCheckBox("Make LFP")
        self.lfp_fs = self._double_spin(1.0, 100000.0, 1250.0)
        self.state_score = QCheckBox("Run state scoring")
        self.sw_channels = QLineEdit()
        self.sw_channels.setPlaceholderText("auto")
        self.theta_channels = QLineEdit()
        self.theta_channels.setPlaceholderText("auto")
        self.state_ignore_manual = QCheckBox("Ignore manual scoring")
        self.state_save_lfp_mat = QCheckBox("Save LFP MAT")
        self.state_sticky_trigger = QCheckBox("Sticky trigger")
        self.state_window_sec = self._double_spin(0.1, 3600.0, 2.0)
        self.state_smoothfact = self._double_spin(0.1, 1000.0, 15.0)
        self.emg_th_alpha = self._double_spin(0.0, 100.0, 1.0)
        self.useEMG_NREM = QCheckBox("Use EMG for NREM")
        self.state_min_state_length = self._double_spin(0.0, 10000.0, 6.0)
        self.state_microarousal_sec = self._double_spin(0.0, 10000.0, 100.0)
        self.state_block_wake_to_rem = QCheckBox("Block Wake to REM")
        self.state_ignore_manual.setVisible(False)
        self.state_save_lfp_mat.setVisible(False)
        self.state_sticky_trigger.setVisible(False)
        st.addRow(self.make_lfp)
        st.addRow("LFP fs", self.lfp_fs)
        st.addRow(self.state_score)
        st.addRow("slow-wave channels", self.sw_channels)
        st.addRow("theta channels", self.theta_channels)
        st.addRow("state window sec", self.state_window_sec)
        st.addRow("state smooth factor", self.state_smoothfact)
        st.addRow("min state length sec", self.state_min_state_length)
        st.addRow("microarousal sec", self.state_microarousal_sec)
        st.addRow("EMG threshold alpha", self.emg_th_alpha)
        st.addRow(self.useEMG_NREM)
        st.addRow(self.state_block_wake_to_rem)

        ttl = QGroupBox("TTL artifact removal")
        ttl_form = self._form_layout(ttl)
        self.remove_ttl_artifacts = QCheckBox("Remove TTL artifacts")
        self.ttl_group = NoWheelComboBox()
        self.ttl_group.addItems(["all", "probe", "shank"])
        self.ttl_channel = self._spin(0, 15, 0)
        self.ttl_include_offset = QCheckBox("Include TTL offset")
        self.ttl_before = self._double_spin(0.0, 1000.0, 0.5)
        self.ttl_after = self._double_spin(0.0, 1000.0, 2.0)
        self.ttl_mode = NoWheelComboBox()
        self.ttl_mode.addItems(["linear", "cubic", "0"])
        ttl_form.addRow(self.remove_ttl_artifacts)
        ttl_form.addRow("TTL group mode", self.ttl_group)
        ttl_form.addRow("TTL channel", self.ttl_channel)
        ttl_form.addRow(self.ttl_include_offset)
        ttl_form.addRow("TTL ms before", self.ttl_before)
        ttl_form.addRow("TTL ms after", self.ttl_after)
        ttl_form.addRow("TTL interpolation mode", self.ttl_mode)

        highamp = QGroupBox("High-amplitude artifact removal")
        high_form = self._form_layout(highamp)
        self.remove_highamp_artifacts = QCheckBox("Remove high-amplitude artifacts")
        self.highamp_group = NoWheelComboBox()
        self.highamp_group.addItems(["all", "probe", "shank"])
        self.highamp_sigma = self._double_spin(0.1, 1000.0, 5.0)
        self.highamp_dead_time = self._double_spin(0.0, 1000.0, 1.0)
        self.highamp_before = self._double_spin(0.0, 1000.0, 2.0)
        self.highamp_after = self._double_spin(0.0, 1000.0, 2.0)
        self.highamp_mode = NoWheelComboBox()
        self.highamp_mode.addItems(["linear", "cubic", "0"])
        self.highamp_merge_intervals = QCheckBox("Merge overlapping windows")
        high_form.addRow(self.remove_highamp_artifacts)
        high_form.addRow("High amp group mode", self.highamp_group)
        high_form.addRow("High amp sigma", self.highamp_sigma)
        high_form.addRow("High amp dead time ms", self.highamp_dead_time)
        high_form.addRow("High amp ms before", self.highamp_before)
        high_form.addRow("High amp ms after", self.highamp_after)
        high_form.addRow("High amp interpolation mode", self.highamp_mode)
        high_form.addRow(self.highamp_merge_intervals)
        high_form.addRow(
            self._hint_label(
                "After detection, combine overlapping removal windows into full intervals "
                "and interpolate across each interval. Dead time still controls trigger spacing."
            )
        )

        sorter = QGroupBox("Sorter")
        sf = self._form_layout(sorter)
        self.sorter = NoWheelComboBox()
        self.sorter.addItems(["Kilosort", "Kilosort2_5", "kilosort4", "disabled"])
        self.sorter.currentTextChanged.connect(self._sorter_changed)
        self.sorter_partition_mode = NoWheelComboBox()
        self.sorter_partition_mode.addItem("All channels", "all")
        self.sorter_partition_mode.addItem("Each probe", "probe")
        self.sorter_partition_mode.addItem("Each shank", "shank")
        self.sorter_path = QLineEdit()
        self.sorter_config_path = QLineEdit()
        self.matlab_path = QLineEdit()
        self.matlab_path.setPlaceholderText("auto-detect from PATH")
        self.open_sorter_config = QPushButton("Open config")
        self.open_sorter_config.clicked.connect(self._open_sorter_config)
        sorter_config_row = QWidget()
        sorter_config_layout = QHBoxLayout(sorter_config_row)
        sorter_config_layout.setContentsMargins(0, 0, 0, 0)
        sorter_config_layout.setSpacing(6)
        sorter_config_layout.addWidget(self.sorter_config_path, 1)
        sorter_config_layout.addWidget(self.open_sorter_config)
        self.sorter_worker_count = self._worker_spin()
        sf.addRow("Sorter", self.sorter)
        sf.addRow("Run sorter on", self.sorter_partition_mode)
        sf.addRow("Sorter path", self.sorter_path)
        sf.addRow("Sorter config", sorter_config_row)
        sf.addRow("MATLAB path", self.matlab_path)
        sf.addRow("Workers for sorter", self.sorter_worker_count)
        self.sorter_worker_count.setVisible(False)
        if sf.labelForField(self.sorter_worker_count) is not None:
            sf.labelForField(self.sorter_worker_count).setVisible(False)
        self.matlab_path.setVisible(False)
        if sf.labelForField(self.matlab_path) is not None:
            sf.labelForField(self.matlab_path).setVisible(False)

        for widget in [
            self.reject_channels,
            self.chanmap_path,
            self.analog_inputs,
            self.digital_inputs,
            self.save_raw,
            self.save_concatenated_dat,
            self.do_preprocess,
            self.bandpass_min,
            self.bandpass_max,
            self.reference,
            self.local_radius,
            self.make_lfp,
            self.lfp_fs,
            self.state_score,
            self.sw_channels,
            self.theta_channels,
            self.state_ignore_manual,
            self.state_save_lfp_mat,
            self.state_sticky_trigger,
            self.state_window_sec,
            self.state_smoothfact,
            self.emg_th_alpha,
            self.useEMG_NREM,
            self.state_min_state_length,
            self.state_microarousal_sec,
            self.state_block_wake_to_rem,
            self.remove_ttl_artifacts,
            self.ttl_group,
            self.ttl_channel,
            self.ttl_include_offset,
            self.ttl_before,
            self.ttl_after,
            self.ttl_mode,
            self.remove_highamp_artifacts,
            self.highamp_group,
            self.highamp_sigma,
            self.highamp_dead_time,
            self.highamp_before,
            self.highamp_after,
            self.highamp_mode,
            self.highamp_merge_intervals,
            self.sorter,
            self.sorter_path,
            self.sorter_config_path,
            self.matlab_path,
            self.preprocess_worker_count,
            self.sorter_worker_count,
        ]:
            self._connect_refresh(widget)

        layout.addWidget(inputs)
        layout.addWidget(signal)
        self.lfp_state_options = state
        layout.addWidget(ttl)
        layout.addWidget(highamp)
        layout.addWidget(sorter)
        return panel

    def _build_behavior_tab(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("settingsPage")
        layout = QVBoxLayout(panel)
        layout.setSpacing(8)

        self.behavior_enabled = QCheckBox("enable behavior export")
        self.behavior_enabled.setChecked(True)
        self.behavior_enabled.setVisible(False)
        self.behavior_overwrite = QCheckBox("Overwrite existing results")
        self.behavior_tracking = QCheckBox("Tracking")
        self.behavior_tracking.setToolTip("Process existing DLC or KinoMorph keypoints and save animal.behavior.mat.")
        self.behavior_tracking.setChecked(True)
        self._behavior_wildx = False
        self.behavior_imu = QCheckBox(IMU_LABEL)
        self.behavior_imu.setToolTip("Align WILD-X motion sensors to the neural recording and save the IMU time series.")
        self.behavior_fusion = QCheckBox("Estimate orientation (9 axes)")
        self.behavior_fusion.setToolTip(
            "Sensor fusion estimates sensor orientation from acceleration, angular velocity and magnetic field. "
            "Orientation W, X, Y and Z form one quaternion."
        )
        self.behavior_fusion.hide()
        self.behavior_imu.toggled.connect(self.behavior_fusion.setVisible)
        self.behavior_clean_jumps = QCheckBox("clean tracker jumps")
        self.behavior_clean_jumps.setChecked(True)
        self.behavior_clean_jumps.setVisible(False)

        tracking_fields = QWidget()
        tracking_form = self._form_layout(tracking_fields)
        tracking_form.setContentsMargins(20, 0, 0, 6)
        self.behavior_primary_coords = self._spin(1, 128, 2)
        self.behavior_primary_coords.setVisible(False)
        self.behavior_primary_point = NoWheelComboBox()
        self.behavior_primary_point.addItem("Waiting for tracking data", "")
        self.behavior_likelihood = self._double_spin(0.0, 1.0, 0.0)
        self.behavior_ttl_tolerance = self._double_spin(0.0, 1.0, 0.01)
        self.behavior_ttl_tolerance.setToolTip(
            "Fractional tolerance for wired camera cadence. WILDX 40 Hz uses recorded GPIO ticks."
        )
        self.behavior_fallback_fps = self._double_spin(0.001, 1000.0, 40.0)
        self._infer_neural_time = True
        self.behavior_sync_neural = QCheckBox("Sync camera to neural time")
        self.behavior_sync_neural.setChecked(True)
        self.behavior_sync_neural.setToolTip(
            "Use recorded camera triggers for frame timestamps. Turn off to use video frame numbers divided by FPS."
        )
        self.behavior_sync_neural.toggled.connect(self._on_neural_time_toggled)
        self.behavior_camera_sync = NoWheelComboBox()
        self.camera_setup = NoWheelComboBox()
        self.camera_setup.addItem("Field / unknown", False)
        self.camera_setup.addItem("Lab · 1 trigger/frame", True)
        self.camera_setup.setToolTip(
            "Lab assumes the first valid pulse belongs to frame 0 and a single surplus pulse is at the end. "
            "Use Field / unknown when this has not been established."
        )
        self._tracking_key = None
        self._tracking_read = None
        self._tracking_timer = QTimer(self)
        self._tracking_timer.setInterval(60)
        self._tracking_timer.timeout.connect(self._finish_tracking_read)
        self.tracking_source = QLabel("Select a basepath to load DLC or KinoMorph results.")
        self.tracking_source.setWordWrap(True)
        self.tracking_source.setTextFormat(Qt.TextFormat.PlainText)
        self.tracking_source.setObjectName("hintLabel")
        tracking_form.addRow(self.tracking_source)
        tracking_form.addRow("Tracking point", self.behavior_primary_point)
        self.tracking_scale = QLabel("Not calibrated")
        self.tracking_scale.setToolTip("Use Set scale in Tracking to measure a known distance.")
        tracking_form.addRow("Spatial scale", self.tracking_scale)
        self.behavior_likelihood.setToolTip("Ignore keypoints with a confidence below this value.")
        tracking_form.addRow("Min likelihood", self.behavior_likelihood)
        self.behavior_gap_sec = self._double_spin(0.0, 3600.0, 0.0)
        self.behavior_gap_sec.setSuffix(" s")
        self.behavior_gap_sec.setSpecialValueText("Off")
        self.behavior_gap_sec.setToolTip("Interpolate missing positions only for gaps up to this duration.")
        tracking_form.addRow("Fill gaps up to", self.behavior_gap_sec)
        self._tracking_form = tracking_form
        tracking_form.addRow("Missing video FPS", self.behavior_fallback_fps)
        self.behavior_fallback_fps.setToolTip("Used only for videos without readable frame rate metadata.")
        tracking_form.setRowVisible(self.behavior_fallback_fps, False)
        tracking_form.addRow(self.behavior_sync_neural)
        tracking_form.addRow("Camera setup", self.camera_setup)
        tracking_form.addRow("Camera signal", self.behavior_camera_sync)
        tracking_form.setRowVisible(self.behavior_camera_sync, False)
        tracking_form.addRow("Trigger tolerance", self.behavior_ttl_tolerance)
        self._tracking_edit_fields = (self.behavior_primary_point, self.tracking_scale, self.behavior_likelihood,
                                      self.behavior_gap_sec, self.behavior_sync_neural)
        self.behavior_tracking.toggled.connect(self._show_camera_details)

        self._known_distance_cm = BehaviorGuiSettings().calibration_distance_cm
        self._pixel_distance = 0.0

        run = QGroupBox("Processing")
        run_form = self._form_layout(run)
        run_behavior = QPushButton("Run selected steps")
        run_behavior.setToolTip("Create missing recording boundaries and export selected results. "
                                "Shared recordings are read-only. Their results go to Local output.")
        run_form.addRow(self.behavior_tracking)
        run_form.addRow(tracking_fields)
        self.behavior_tracking.toggled.connect(tracking_fields.setVisible)
        run_form.addRow(self.behavior_imu)
        orientation = QHBoxLayout()
        orientation.addSpacing(20)
        orientation.addWidget(self.behavior_fusion)
        run_form.addRow(orientation)
        run_behavior.setObjectName("primaryButton")
        run_behavior.clicked.connect(self._run_behavior_export)
        self.run_behavior = run_behavior
        run_form.addRow(self.behavior_overwrite)
        run_form.addRow(run_behavior)

        for widget in [
            self.behavior_enabled, self.behavior_tracking, self.behavior_imu,
            self.behavior_fusion, self.camera_setup,
            self.behavior_overwrite,
            self.behavior_clean_jumps,
            self.behavior_primary_point,
            self.behavior_primary_coords,
            self.behavior_likelihood,
            self.behavior_ttl_tolerance,
            self.behavior_fallback_fps,
            self.behavior_camera_sync,
            self.behavior_gap_sec,
        ]:
            self._connect_refresh(widget)

        layout.addWidget(run)
        layout.addStretch(1)
        return panel

    def _build_postprocess_tab(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("settingsPage")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 9, 4, 9)

        target = QGroupBox("Postprocess target")
        target_form = self._form_layout(target)
        self.sorting_phy_folder = QLineEdit()
        self.sorting_search_root = QLineEdit()
        self.sorting_search_root.setVisible(False)
        browse_phy = QPushButton("Browse sorting folder")
        browse_phy.clicked.connect(self._browse_sorting_folder)
        target_form.addRow(
            self._hint_label(
                "When Sorting is off, choose a Phy result or leave blank to search Local work, then Basepath. "
                "When Sorting is on, use the result of this Run."
            )
        )
        target_form.addRow(self._field_with_button(self.sorting_phy_folder, browse_phy))

        recording = QGroupBox("Recording data")
        recording_form = self._form_layout(recording)
        self.post_dat_path = QLineEdit()
        self.post_dat_path.setPlaceholderText("Auto: binary referenced by the selected sorting")
        browse_dat = QPushButton("Browse recording")
        browse_dat.clicked.connect(self._browse_postprocess_dat)
        recording_form.addRow(self._field_with_button(self.post_dat_path, browse_dat))
        self.post_apply_preprocess = QCheckBox("apply preprocess filter")
        recording_form.addRow(self.post_apply_preprocess)
        recording_form.addRow(
            self._hint_label(
                "Select a corresponding raw or concatenated recording when needed. Enable the filter for raw data; "
                "leave it off for an already preprocessed recording. The recording must use the same spike timeline."
            )
        )

        curation = QGroupBox("Curation and metrics")
        form = self._form_layout(curation)
        self.exclude_groups = QLineEdit("noise")
        self.duplicate_censored = self._double_spin(0.0, 1000.0, 0.5)
        self.merge_censor = self._double_spin(0.0, 1000.0, 0.5)
        self.duplicate_censored.setToolTip(
            "Before unit merging: remove spikes close together within each unit. "
            "Zero keeps distinct-sample spikes but removes exact same-sample duplicates."
        )
        self.merge_censor.setToolTip(
            "Only when units are merged: remove spikes close together in the combined spike train. "
            "Zero removes no spikes at this stage."
        )
        self.duplicate_threshold = self._double_spin(0.0, 1.0, 0.5)
        self.merge_min_spikes = self._spin(0, 1000000, 100)
        self.merge_corr = self._double_spin(0.0, 10.0, 0.25)
        self.merge_template = self._double_spin(0.0, 10.0, 0.25)
        self.split_contamination = self._double_spin(0.0, 1.0, 0.05)
        self.split_threshold_mode = NoWheelComboBox()
        self.split_threshold_mode.addItems(["adaptive_chi2", "chi2", "quantile"])
        self.split_wf_threshold = self._double_spin(0.0, 10.0, 0.2)
        self.split_wf_n_chans = self._spin(1, 4096, 10)
        self.split_amp_mad_scale = self._double_spin(0.1, 1000.0, 10.0)
        self.skip_pc_metrics = QCheckBox("Skip PC metrics")
        self.noise_label_only = QCheckBox("Noise label only")
        self.noise_label_only.setVisible(False)
        self.post_worker_count = self._worker_spin()

        form.addRow("Exclude groups", self.exclude_groups)
        form.addRow("Within-unit censor (ms)", self.duplicate_censored)
        form.addRow("Merged-unit censor (ms)", self.merge_censor)
        form.addRow(
            self._hint_label(
                "These run in order. To keep spikes at distinct sample times despite short ISIs, "
                "set both values to 0; the merge setting cannot restore spikes removed earlier."
            )
        )
        form.addRow("Duplicate threshold", self.duplicate_threshold)
        form.addRow("Merge min spikes", self.merge_min_spikes)
        form.addRow("Merge corr diff", self.merge_corr)
        form.addRow("Merge template diff", self.merge_template)
        form.addRow("Split contamination", self.split_contamination)
        form.addRow("Split threshold mode", self.split_threshold_mode)
        form.addRow("Split waveform threshold", self.split_wf_threshold)
        form.addRow("Split waveform n chans", self.split_wf_n_chans)
        form.addRow("Split amp MAD scale", self.split_amp_mad_scale)
        form.addRow("Workers", self.post_worker_count)
        self.post_worker_count.setVisible(False)
        if form.labelForField(self.post_worker_count) is not None:
            form.labelForField(self.post_worker_count).setVisible(False)
        form.addRow(self.skip_pc_metrics)

        noise = QGroupBox("Noise labeling thresholds")
        noise_form = self._form_layout(noise)
        for key, label in NOISE_THRESHOLD_FIELDS:
            field = QLineEdit()
            field.setPlaceholderText("blank disables")
            self.noise_threshold_fields[key] = field
            noise_form.addRow(label, field)
        run_noise_label = QPushButton("Run noise labeling only")
        run_noise_label.clicked.connect(lambda: self._start_run("noise_label"))
        noise_form.addRow(run_noise_label)
        self.run_noise_label = run_noise_label

        for widget in [
            self.sorting_phy_folder,
            self.sorting_search_root,
            self.post_dat_path,
            self.post_apply_preprocess,
            self.exclude_groups,
            self.duplicate_censored,
            self.merge_censor,
            self.duplicate_threshold,
            self.merge_min_spikes,
            self.merge_corr,
            self.merge_template,
            self.split_contamination,
            self.split_threshold_mode,
            self.split_wf_threshold,
            self.split_wf_n_chans,
            self.split_amp_mad_scale,
            self.skip_pc_metrics,
            self.noise_label_only,
            self.post_worker_count,
        ]:
            self._connect_refresh(widget)
        for widget in self.noise_threshold_fields.values():
            self._connect_refresh(widget)

        layout.addWidget(target)
        layout.addWidget(recording)
        layout.addWidget(curation)
        layout.addWidget(noise)
        return panel

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.monitor_stack = QStackedWidget()
        self.monitor_stack.setMinimumHeight(270)
        layout.addWidget(self.monitor_stack, 1)

        self._signal_page = QWidget()
        signal_layout = QVBoxLayout(self._signal_page)
        signal_layout.setContentsMargins(0, 0, 0, 0)
        signal_layout.setSpacing(8)
        toolbar = QHBoxLayout()
        title = QLabel("Signal Viewer")
        title.setObjectName("sectionTitle")
        toolbar.addWidget(title)
        self.lfp_recording_label = QLabel()
        self.lfp_recording_label.setObjectName("hintLabel")
        self.lfp_recording_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(self.lfp_recording_label, 1)
        signal_layout.addLayout(toolbar)
        self.signal_stack = QStackedWidget()
        signal_layout.addWidget(self.signal_stack, 1)

        self._empty_signal = QFrame()
        self._empty_signal.setObjectName("signalSurface")
        empty_layout = QVBoxLayout(self._empty_signal)
        empty_layout.setContentsMargins(26, 26, 26, 26)
        empty_layout.setSpacing(9)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_title = QLabel("No Recording Selected")
        empty_title.setObjectName("emptyTitle")
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(empty_title)
        self.signal_empty_text = QLabel("Select Basepath in Settings to preview a DAT recording.")
        empty_text = self.signal_empty_text
        empty_text.setWordWrap(True)
        empty_text.setMaximumWidth(330)
        empty_text.setObjectName("hintLabel")
        empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(empty_text, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.signal_stack.addWidget(self._empty_signal)
        self.monitor_stack.addWidget(self._signal_page)

        self.center_scroll_area = HorizontalOnlyScrollArea()
        self.center_scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.center_scroll_area.setWidget(self._build_behavior_monitor())
        self.center_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.monitor_stack.addWidget(self.center_scroll_area)
        return panel

    def _build_chanmap_panel(self) -> QWidget:
        chanmap_panel = QFrame()
        chanmap_panel.setObjectName("miniPanel")
        chanmap_layout = QVBoxLayout(chanmap_panel)
        chanmap_layout.setContentsMargins(0, 0, 0, 0)
        chanmap_layout.setSpacing(0)
        chanmap_head = QLabel("Probe Preview")
        chanmap_head.setObjectName("miniHead")
        self.chanmap_canvas = ChanMapCanvas()
        chanmap_layout.addWidget(chanmap_head)
        chanmap_layout.addWidget(self.chanmap_canvas, 1)
        return chanmap_panel

    def _build_behavior_monitor(self) -> QWidget:
        behavior_panel = QFrame()
        behavior_panel.setObjectName("miniPanel")
        behavior_layout = QVBoxLayout(behavior_panel)
        behavior_layout.setContentsMargins(0, 0, 0, 0)
        behavior_layout.setSpacing(0)
        behavior_head = QLabel("Behavior")
        behavior_head.setObjectName("miniHead")
        self.behavior_mode_tabs = QTabWidget()

        self.behavior_outlier_tabs = QTabWidget()
        self.behavior_outlier_tabs.currentChanged.connect(self._update_tracking_scale)
        self.behavior_outlier_tabs.currentChanged.connect(self._show_tracking_source)
        self._clear_behavior_outlier_tabs()
        self.behavior_primary_point.currentIndexChanged.connect(self._update_tracking_scale)
        for field in (self.behavior_likelihood, self.behavior_gap_sec, self.behavior_fallback_fps):
            field.valueChanged.connect(self._update_tracking_scale)

        self.behavior_mode_tabs.addTab(self.behavior_outlier_tabs, "Tracking")
        self.behavior_views = BehaviorViews(self.behavior_mode_tabs)
        self.basepath.textChanged.connect(lambda: self.behavior_views.reset())
        self.behavior_mode_tabs.currentChanged.connect(self._on_behavior_mode_tab_changed)
        self.behavior_mode_tabs.currentChanged.connect(self._update_tracking_scale)
        behavior_layout.addWidget(behavior_head)
        behavior_layout.addWidget(self.behavior_mode_tabs, 1)
        return behavior_panel

    def _build_right_panel(self) -> QWidget:
        inspector = QSplitter(Qt.Orientation.Vertical)
        inspector.setChildrenCollapsible(False)
        self.probe_stack = QStackedWidget()
        self._pipeline_probe = self._build_chanmap_panel()
        self.probe_stack.addWidget(self._pipeline_probe)
        self._probe_column = QWidget()
        probe_layout = QVBoxLayout(self._probe_column)
        probe_layout.setContentsMargins(0, 0, 0, 0)
        probe_layout.setSpacing(0)
        probe_layout.addWidget(self.probe_stack, 1)
        inspector.addWidget(self._probe_column)
        self.run_detail_tabs = QTabWidget()
        self.execution_progress_page = QScrollArea()
        self.execution_progress_page.setObjectName("executionProgressScroll")
        self.execution_progress_page.viewport().setObjectName("executionProgressViewport")
        self.execution_progress_page.setFrameShape(QFrame.Shape.NoFrame)
        self.execution_progress_page.setWidgetResizable(True)
        self.execution_progress_page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.progress_stack = QStackedWidget()
        self.progress_stack.setObjectName("executionProgressPanel")
        self.progress_stack.addWidget(self._build_execution_progress())
        behavior = QWidget()
        layout = QVBoxLayout(behavior)
        layout.setContentsMargins(6, 7, 6, 7)
        title = QLabel("Behavior")
        title.setObjectName("miniHead")
        layout.addWidget(title)
        self.behavior_states = {}
        for step in ("Timeline", "Tracking", "IMU"):
            label = QLabel()
            label.setAccessibleName(IMU_LABEL if step == "IMU" else step)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.behavior_states[step] = label
            layout.addWidget(label)
        self.behavior_summary = self._hint_label("")
        self.behavior_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.behavior_summary.setWordWrap(True)
        layout.addWidget(self.behavior_summary)
        self.timing_warning = QLabel()
        self.timing_warning.setTextFormat(Qt.TextFormat.PlainText)
        self.timing_warning.setStyleSheet("color: #ffc46b;")
        self.timing_warning.setWordWrap(True)
        self.timing_warning.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.timing_warning.hide()
        layout.addWidget(self.timing_warning)
        layout.addStretch(1)
        self.progress_stack.addWidget(behavior)
        self.local_progress = TaskProgress(self._execution_elapsed, self._progress_bar("Current local step"))
        self.progress_stack.addWidget(self.local_progress)
        self.execution_progress_page.setWidget(self.progress_stack)
        self._reset_behavior_progress()
        self.run_detail_tabs.addTab(self.execution_progress_page, "Progress")

        self.execution_log_page = QWidget()
        log_layout = QVBoxLayout(self.execution_log_page)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.setSpacing(0)
        header = QHBoxLayout()
        header.setContentsMargins(7, 2, 7, 2)
        header.addStretch(1)
        self.clear_log = QPushButton("Clear log")
        header.addWidget(self.clear_log)
        self.log = QPlainTextEdit()
        self.log.setObjectName("pipelineLog")
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(80)
        self.log.document().setMaximumBlockCount(5000)
        self.clear_log.clicked.connect(self.log.clear)
        log_layout.addLayout(header)
        log_layout.addWidget(self.log, 1)
        self.run_detail_tabs.addTab(self.execution_log_page, "Log")

        self.force_stop = QPushButton("Force stop")
        self.force_stop.setObjectName("dangerButton")
        self.force_stop.clicked.connect(self._force_stop_process)
        self.run_detail_tabs.setCornerWidget(self.force_stop)
        inspector.addWidget(self.run_detail_tabs)
        inspector.setStretchFactor(0, 1)
        inspector.setStretchFactor(1, 0)
        inspector.setSizes([480, 245])
        return inspector

    def _build_storage_bar(self) -> QWidget:
        options = QWidget()
        layout = QVBoxLayout(options)
        layout.setContentsMargins(10, 8, 10, 8)
        self.move_dat_to_basepath = QCheckBox("Copy basename.dat")
        self.move_overwrite = QCheckBox("Overwrite copied files")
        self.move_overwrite.setToolTip("Replace only verified analysis files listed as Replace in the preview.")
        self.manual_storage_selection = QCheckBox("Choose other results manually")
        self.manual_storage_selection.setToolTip("Show recognized results from other runs. Select each file explicitly.")
        self.move_clean_local = QCheckBox("Delete local after verified copy")
        self.move_clean_local.setChecked(False)
        self.move_storage_dir = QLineEdit()
        self.move_storage_dir.setReadOnly(True)
        self.move_storage_dir.setPlaceholderText("Default: Basepath")
        self.browse_move_storage = QPushButton("Browse save dir")
        self.move_outputs = QPushButton("Review files…")
        self.browse_move_storage.clicked.connect(self._browse_move_storage_dir)
        self.basepath.textChanged.connect(self._update_move_storage_destination)
        self.multi_day_name.textChanged.connect(self._update_move_storage_destination)
        layout.addWidget(QLabel("Storage destination"))
        layout.addWidget(self._field_with_button(self.move_storage_dir, self.browse_move_storage))
        layout.addWidget(self.manual_storage_selection)
        layout.addWidget(self.move_dat_to_basepath)
        layout.addWidget(self.move_overwrite)
        layout.addWidget(self.move_clean_local)
        layout.addWidget(self.move_outputs)
        storage = QToolButton()
        storage.setText("Copy to storage")
        storage.setProperty("hasPopup", True)
        storage.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        storage_menu = QMenu(storage)
        option_action = QWidgetAction(storage_menu)
        option_action.setDefaultWidget(options)
        storage_menu.addAction(option_action)
        storage.setMenu(storage_menu)
        self.move_outputs.clicked.connect(storage_menu.close)
        self.move_outputs.clicked.connect(self._move_outputs_to_storage)
        panel = QWidget()
        footer = QHBoxLayout(panel)
        footer.setContentsMargins(0, 3, 0, 0)
        footer.addWidget(storage)
        self.storage_progress = self._progress_bar("Copy to storage progress")
        self.storage_progress.setFixedHeight(21)
        self.storage_progress.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        footer.addWidget(self.storage_progress, 1)
        for field in (self.basepath, self.local_root, self.multi_day_name, self.move_storage_dir):
            field.textChanged.connect(self._reset_storage_progress)
        self._reset_storage_progress()
        self._update_move_storage_destination()
        return panel

    def _build_run_scope(self) -> QGroupBox:
        panel = QGroupBox("Run")
        grid = QGridLayout(panel)
        grid.setContentsMargins(8, 12, 8, 7)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(7)
        self.run_session = QCheckBox("Session && Events")
        self.run_session.setToolTip(
            "Save session metadata and the selected inputs in Local work. "
            "Other steps automatically prepare the files they need."
        )
        self.run_pre = QCheckBox("Preprocess")
        self.run_pre.setToolTip("Prepare spike signals and session metadata.")
        self.run_sorter = QCheckBox("Sorting")
        self.run_sorter.setToolTip("When Preprocess is off, read an existing spike DAT and its metadata.")
        self.run_post = QCheckBox("Postprocess")
        self.run_post.setToolTip("When Sorting is off, use an existing Phy result.")
        self.overwrite_local = QCheckBox("Overwrite local results")
        self.overwrite_local.setToolTip("Recompute the selected steps after confirmation. Storage is read-only.")
        self.run_lfp = QCheckBox("LFP and State scoring")
        self.run_analysis = QCheckBox("LFP Analysis")
        self.run_analysis.setToolTip("Use a saved LFP when available, or prepare one before detection.")
        self.run_all = QPushButton("Process selected")
        self.run_all.setObjectName("primaryButton")
        self.run_all.clicked.connect(self._process_selected)
        grid.addWidget(self.run_session, 0, 0, 1, 4)
        for option in (self.digital_inputs, self.analog_inputs):
            self.run_session.toggled.connect(option.setEnabled)
            option.setEnabled(False)

        heading = QLabel("Spike sorting")
        heading.setObjectName("sectionTitle")
        grid.addWidget(heading, 2, 0, 1, 4)
        for row, choices in (
            (1, (self.digital_inputs, self.analog_inputs)),
            (3, (self.run_pre, self.run_sorter, self.run_post)),
        ):
            branch = QFrame()
            branch.setFixedSize(11, 11)
            branch.setStyleSheet("border: none; border-left: 1px solid #626a73; "
                                 "border-bottom: 1px solid #626a73; border-bottom-left-radius: 3px;")
            grid.addWidget(branch, row, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            for column, choice in enumerate(choices, 1):
                grid.addWidget(choice, row, column)
        grid.setColumnMinimumWidth(0, 18)
        grid.addWidget(self.run_lfp, 4, 0, 1, 4)
        grid.addWidget(self.run_analysis, 5, 0, 1, 4)
        divider = QFrame()
        divider.setFixedHeight(1)
        divider.setStyleSheet("background-color: #464b52;")
        grid.addWidget(divider, 6, 0, 1, 4)
        grid.addWidget(self.overwrite_local, 7, 0, 1, 4)
        grid.addWidget(self.run_all, 8, 0, 1, 4)
        return panel

    def _double_spin(self, minimum: float, maximum: float, value: float) -> QDoubleSpinBox:
        box = NoWheelDoubleSpinBox()
        box.setRange(minimum, maximum)
        box.setDecimals(3)
        box.setValue(value)
        return box

    def _spin(self, minimum: int, maximum: int, value: int) -> QSpinBox:
        box = NoWheelSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(value)
        return box

    def _worker_spin(self) -> QSpinBox:
        worker_count = default_worker_count()
        return self._spin(1, worker_count, worker_count)

    def _field_with_button(self, field: QLineEdit, button: QPushButton) -> QWidget:
        panel = QWidget()
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return panel

    def _mark_reject_channels_dirty(self, *_args: Any) -> None:
        if self._refresh_suspended:
            return
        try:
            entered = set(parse_int_list(self.reject_channels.text()))
            settings = self._collect_settings()
        except ValueError:
            return
        viewer = self._viewer_for_settings(settings)
        if viewer is not None and (viewer.recording.pipeline_channel_ids is None
                                   or not self._viewer_metadata_matches(settings, viewer)):
            return
        automatic = self._xml_skipped_channels | self._map_bad_channels
        self._manual_reject_channels = (entered - automatic) | (entered & set(settings.preprocess.reject_channels))
        self._manual_bad_basepath = settings.basepath
        self._manual_bad_ids = viewer.recording.pipeline_channel_ids if viewer is not None else None
        self._manual_bad_signal_columns = viewer.recording.chunks[0].columns if viewer is not None else None
        if viewer is not None and viewer.recording.pipeline_channel_ids is not None:
            viewer.set_manual_bad(viewer.recording.viewer_bad_from_pipeline(sorted(self._manual_reject_channels)))

    def _sync_np_controls(self, settings: PipelineGuiSettings, basepath: Path) -> None:
        key = (basepath.resolve(), tuple(settings.subsession_order), tuple(settings.subsession_exclusions))
        if key != self._np_controls_key:
            viewer = self._primary_recording_viewer
            recordings = self._preview_np_recordings
            if recordings is None and viewer is not None and self._preview_session_paths is not None:
                recordings = getattr(viewer.recording, "np_recordings", None)
            if recordings is None:
                recordings = session_recordings(discover_subsessions(
                    basepath, sort_files=True, alt_sort=None, ignore_folders=[],
                    subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
                    subsession_order_is_default=settings.subsession_order_is_default))
            if not recordings:
                raise ValueError(f"No data-bearing NP segments found under {basepath}")
            first = recordings[0]
            data = channel_map_data(first, probe_assignments=settings.preprocess.probe_assignments)
            ports = sorted(probe["physical_port"] for probe in first.probes)
            self._refresh_suspended = True
            try:
                self._map_bad_channels.clear()
                self._xml_skipped_channels = set(self._bad_channels_from_chanmap_data(data))
                self._update_bad_channel_field()
                for control in (self.analog_inputs, self.digital_inputs, self.state_score,
                                self.remove_ttl_artifacts, self.remove_highamp_artifacts):
                    control.setChecked(False)
                self.sorter.setCurrentText("kilosort4")
                self.sorter_partition_mode.setCurrentIndex(self.sorter_partition_mode.findData("probe"))
            finally:
                self._refresh_suspended = False
            self._np_controls_key = key
            self._np_recording_summary = (
                f"WILD-NP | {NP1_GEOMETRY_NAME} | {len(ports)} probes | "
                f"{first.num_channels} saved channels | {int(np.count_nonzero(data['connected']))} active | "
                f"{len(recordings)} segments\n"
                + "; ".join(f"group {index} = probe port {port}" for index, port in enumerate(ports))
                + "\nSites are read from the recording. XML and chanMap are generated when running. "
                "No manual XML is needed. Kilosort4 uses each probe separately; "
                "use Session & Events for GPIO. Artifact interpolation and state scoring are off."
            )
            self._append_log(self._np_recording_summary + "\n")
        self.xml_path.setPlaceholderText("WILD-NP: generated automatically from recording metadata")
        self.recording_info.setText(self._np_recording_summary)

    def _sync_xml_controls(self, *_args: Any) -> None:
        if self._refresh_suspended or self._behavior_active():
            return
        try:
            settings = self._collect_settings()
        except ValueError:
            return
        self._sync_anatomical_context(settings)
        basepath = settings.preprocess_source_path or settings.basepath_path
        wildx = basepath is not None and self._preview_has_np_marker(basepath)
        viewer = self._viewer_for_settings(settings)
        merged_ap = viewer is not None and bool(viewer.recording.np2_ports)
        if wildx and not merged_ap:
            try:
                self._sync_np_controls(settings, basepath)
            except Exception as exc:
                self._selection_preview_state = "failed"
                self._show_recording_error(str(exc))
            return
        if viewer is not None and (merged_ap or viewer.recording.nonidentity_channels or self._preview_session_paths is not None):
            recording = viewer.recording
            if recording.pipeline_channel_ids is not None and (
                self._preview_session_paths is not None or self._viewer_metadata_matches(settings, viewer)
            ):
                self._xml_skipped_channels = recording.pipeline_bad_from_viewer(
                    recording.xml_skipped | recording.xml_omitted
                )
                self._map_bad_channels = recording.pipeline_bad_from_viewer(recording.map_bad)
                self._update_bad_channel_field()
            if recording.channel_mapping_issue:
                self.recording_info.setText(recording.channel_mapping_issue)
            elif merged_ap:
                self._np_controls_key = None
                self.xml_path.setPlaceholderText("WILD-X AP · recorded channel layout")
                detail = f"WILD-X AP · {recording.count} channels · {recording.rate:g} Hz"
                if recording.np2_unconfirmed:
                    detail += "\nDevice confirmation missing for some probe settings."
                self.recording_info.setText(detail)
            else:
                self.recording_info.setText(
                    f"{recording.count} channels · {recording.rate:g} Hz · {len(recording.protected)} protected"
                )
            return
        self._np_controls_key = None
        self.xml_path.setPlaceholderText("Auto: basepath/basename.xml, or Load XML")
        xml = settings.resolved_xml_path()
        if xml is None or not xml.is_file():
            if self._xml_controls_key is not None or self._xml_skipped_channels:
                self._xml_controls_key = None
                self._last_chanmap_preview_key = None
                self._xml_skipped_channels.clear()
                self._update_bad_channel_field()
            return
        stat = xml.stat()
        key = (xml.resolve(), stat.st_mtime_ns, stat.st_size)
        if key == self._xml_controls_key:
            return
        try:
            skipped = settings.xml_excluded_channels()
        except Exception as exc:
            self._xml_controls_key = None
            self._xml_skipped_channels.clear()
            self._update_bad_channel_field()
            self._append_warning_log(f"Could not load XML channel groups: {xml}\n{exc}\n")
            return
        self._refresh_suspended = True
        try:
            self._xml_skipped_channels = set(skipped)
            self._update_bad_channel_field()
            self._xml_controls_key = key
            self._last_chanmap_preview_key = None
        finally:
            self._refresh_suspended = False

    def _finish_bad_channel_edit(self) -> None:
        try:
            parse_int_list(self.reject_channels.text())
        except ValueError:
            return  # Keep invalid input visible until corrected.
        self._update_bad_channel_field()

    def _update_bad_channel_field(self) -> None:
        try:
            manual = set(self._collect_settings().preprocess.reject_channels)
        except ValueError:
            manual = self._manual_reject_channels
        combined = manual | self._xml_skipped_channels | self._map_bad_channels
        with QSignalBlocker(self.reject_channels):
            self.reject_channels.setText(", ".join(map(str, sorted(combined))))

    def _watch_channel_files(self, *paths: Path | None) -> None:
        selected = {str(path.absolute()) for path in paths if path is not None and path.is_file()}
        watched = set(self._channel_files.files())
        if watched - selected:
            self._channel_files.removePaths(sorted(watched - selected))
        if selected - watched:
            self._channel_files.addPaths(sorted(selected - watched))

    def _channel_file_changed(self, _path: str) -> None:
        self._xml_controls_key = None
        self._last_chanmap_preview_key = None
        self._schedule_refresh()

    @staticmethod
    def _bad_channels_from_chanmap_data(data: dict[str, Any]) -> list[int]:
        connected = np.asarray(data.get("connected", []), dtype=float).reshape(-1)
        if connected.size == 0:
            return []
        if not np.all(np.isfinite(connected)):
            raise ValueError("chanMap connected mask must be finite.")
        device_ch = np.asarray(
            data["chanMap0ind"] if "chanMap0ind" in data else np.asarray(data["chanMap"]) - 1,
            dtype=float,
        ).reshape(-1)
        if len(connected) != len(device_ch):
            raise ValueError("chanMap connected mask and channel IDs must have equal lengths.")
        if not np.all(np.isfinite(device_ch) & (device_ch >= 0) & (device_ch == np.floor(device_ch))):
            raise ValueError("chanMap channel IDs must be nonnegative integers.")
        if len(np.unique(device_ch)) != len(device_ch):
            raise ValueError("chanMap contains duplicate channel IDs.")
        if "chanMap" in data and not np.array_equal(np.asarray(data["chanMap"]).reshape(-1) - 1, device_ch):
            raise ValueError("chanMap and chanMap0ind disagree.")
        return device_ch[connected <= 0].astype(int).tolist()

    def _connect_refresh(self, widget: QWidget) -> None:
        if isinstance(widget, QLineEdit):
            widget.textChanged.connect(self._schedule_refresh)
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(self._schedule_refresh)
        elif isinstance(widget, QComboBox):
            widget.currentTextChanged.connect(self._schedule_refresh)
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.valueChanged.connect(self._schedule_refresh)

    def _schedule_refresh(self) -> None:
        if self._refresh_suspended or self._closing:
            return
        self._refresh_timer.start(150)

    def _load_chanmap_preview(self, path: Path) -> None:
        if not path.exists():
            key = (path, -1, -1)
        else:
            stat = path.stat()
            key = ("file", path.resolve(), int(stat.st_mtime_ns), int(stat.st_size))
        if key == self._last_chanmap_preview_key:
            return
        self.chanmap_canvas.load_chanmap(path)
        self._last_chanmap_preview_key = key

    @staticmethod
    def _preprocess_chanmap_path(settings: PipelineGuiSettings) -> Path | None:
        path = settings.resolved_chanmap_path()
        return path if path is not None and (settings.chanmap_path.strip() or path.is_file()) else None

    def _apply_chanmap_file_to_controls(self, path: Path) -> bool:
        # Keep the selected path visible even when it conflicts with the current XML.
        # Loading a matching counterpart must repair the preview in either order.
        self._refresh_suspended = True
        try:
            self.chanmap_path.setText(str(path))
            self._map_bad_channels.clear()
            self._update_bad_channel_field()
            self._last_chanmap_preview_key = None
        except (OSError, ValueError, TypeError, KeyError, IndexError, NotImplementedError) as exc:
            self._watch_channel_files(self._collect_settings().resolved_xml_path(), path)
            self._show_recording_error(str(exc))
            return False
        finally:
            self._refresh_suspended = False
        self._refresh_preview()
        if self._last_recording_error:
            return False
        self._append_log(f"Loaded chanMap: {path}\n")
        return True

    def _auto_load_existing_chanmap(self) -> bool:
        selected = self._preprocess_chanmap_path(self._collect_settings())
        if selected is not None and selected.is_file():
            return self._apply_chanmap_file_to_controls(selected)
        return False

    def _warn_missing_xml_for_settings(self, settings: PipelineGuiSettings, *, context: str) -> None:
        explicit = self.xml_path.text().strip()
        if not explicit:
            return
        detail = str(Path(explicit).expanduser())
        message = f"Warning: selected XML not found: {detail}. Set XML first with Load XML.\n"
        key = (context, "explicit", detail)
        if key == self._last_xml_warning_key:
            return
        self._last_xml_warning_key = key
        self._append_warning_log(message)

    def _load_settings_chanmap_preview(self, settings: PipelineGuiSettings) -> bool:
        if self._behavior_active():
            return False
        self._chanmap_preview_error = None
        basepath = settings.preprocess_source_path or settings.basepath_path
        xml_path = settings.resolved_xml_path()
        try:
            explicit = self._preview_chanmap_path(settings)
            if (basepath is not None and not (self._postprocess_active())
                    and self._preview_has_np_marker(basepath)):
                self._watch_channel_files()
                data = self._current_chanmap_data(settings)
                if data is None:
                    return False
                self.chanmap_canvas.render_chanmap(data, source="WILDX NP applied settings")
                self._last_chanmap_preview_key = None
                return True
            self._watch_channel_files(xml_path, explicit)
            if explicit is None:
                if self._map_bad_channels:
                    self._map_bad_channels.clear()
                    self._update_bad_channel_field()
                self.recording_info.setText("Load chanMap.mat to display probe contacts.")
            if xml_path is not None and not xml_path.is_file():
                raise FileNotFoundError(f"Selected XML not found: {xml_path}")
            if explicit is None:
                self._last_chanmap_preview_key = None
                self._warn_missing_xml_for_settings(settings, context="chanmap-preview")
                return False
            assignments_json = json.dumps(settings.preprocess.probe_assignments, sort_keys=True)
            source = explicit
            stat = source.stat()
            xml_stat = xml_path.stat() if xml_path is not None and xml_path.exists() else None
            key = (
                "settings",
                source.resolve(),
                int(stat.st_mtime_ns),
                int(stat.st_size),
                tuple(settings.preprocess.reject_channels),
                assignments_json,
                str(xml_path),
                xml_stat.st_mtime_ns if xml_stat is not None else None,
                xml_stat.st_size if xml_stat is not None else None,
            )
            if key == self._last_chanmap_preview_key:
                return True
            data = self._current_chanmap_data(settings, update_controls=True)
            if data is None:
                return False
            self.chanmap_canvas.render_chanmap(data, source=explicit)
            self._last_chanmap_preview_key = key
            return True
        except Exception as exc:
            self._last_chanmap_preview_key = None
            self._map_bad_channels.clear()
            self._update_bad_channel_field()
            self._chanmap_preview_error = str(exc)
            return False

    def _preview_chanmap_path(self, settings: PipelineGuiSettings) -> Path | None:
        if settings.chanmap_path.strip():
            return Path(settings.chanmap_path).expanduser()
        if self._postprocess_active():
            return settings.postprocess_chanmap_path()
        return self._preprocess_chanmap_path(settings)

    def _current_chanmap_data(
        self, settings: PipelineGuiSettings | None = None, *, update_controls: bool = False,
    ) -> dict[str, Any] | None:
        settings = settings or self._collect_settings()
        explicit = self._preview_chanmap_path(settings)
        basepath = settings.preprocess_source_path or settings.basepath_path
        xml_path = settings.resolved_xml_path()
        viewer = self._viewer_for_settings(settings)
        if viewer is not None and (viewer.recording.nonidentity_channels or viewer.recording.np2_ports):
            recording = viewer.recording
            if recording.channel_mapping_issue:
                raise ValueError(recording.channel_mapping_issue)
            if not self._viewer_metadata_matches(settings, viewer):
                raise ValueError("Reload the recording to preview the current channel metadata.")
            if recording.normalized_chanmap is not None:
                data = dict(recording.normalized_chanmap)
                ids = np.asarray(data["chanMap0ind"] if "chanMap0ind" in data else data["chanMap"] - 1)
                excluded = recording.protected | set(recording.viewer_bad_from_pipeline(settings.preprocess.reject_channels))
                data["connected"] = (~np.isin(ids, sorted(excluded))).reshape(-1, 1)
                if update_controls and not recording.np2_ports:
                    self.recording_info.setText(f"{recording.count} channels · verified Open Ephys channel map")
                return data
            if recording.np2_ports:
                return None
        use_np = (not (self._postprocess_active())
                  and basepath is not None and self._preview_has_np_marker(basepath))
        if use_np:
            recordings = session_recordings(discover_subsessions(
                basepath, sort_files=True, alt_sort=None, ignore_folders=[],
                subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
                subsession_order_is_default=settings.subsession_order_is_default))
            data = channel_map_data(
                recordings[0], settings.preprocess.reject_channels,
                probe_assignments=settings.preprocess.probe_assignments) if recordings else None
        elif explicit is not None:
            data = loadmat(explicit)
            ids, map_bad, xml_bad = chanmap_exclusions(data, xml_path, basepath=basepath)
            rejected = set(settings.preprocess.reject_channels) | map_bad | xml_bad
            data["connected"] = (~np.isin(ids, list(rejected))).reshape(-1, 1)
            if update_controls:
                self._map_bad_channels = map_bad
                self._xml_skipped_channels = xml_bad
                if not self.reject_channels.hasFocus():
                    self._update_bad_channel_field()
                detail = f"XML {len(xml_bad)}" if xml_path else "XML not loaded"
                self.recording_info.setText(
                    f"{ids.size} channels  |  {detail}  ·  map {len(map_bad)}  ·  "
                    f"manual {len(settings.preprocess.reject_channels)}  |  {len(rejected)} excluded"
                )
        else:
            return None
        return data

    def _anatomical_map_input(self) -> tuple[list[AnatomicalChannelGroup], dict[str, Any] | None]:
        try:
            settings = self._collect_settings()
            viewer = self._lfp_viewer
            if viewer is not None:
                recording = viewer.recording
                source = settings.preprocess_source_path or settings.basepath_path
                if (self.basepath.isModified() or settings.basepath != self._accepted_basepath
                        or self._selection_preview_state != "ready"
                        or viewer.selection_unconfirmed or viewer.metadata_stale or viewer._source_invalid
                        or not recording.metadata_current()):
                    raise AnatomicalMapError("Reload the recording before editing anatomy for changed channel metadata.")
                if recording.anatomical_map_issue:
                    raise AnatomicalMapError(recording.anatomical_map_issue)
                if source is None or recording.anatomical_origin != source.resolve():
                    raise AnatomicalMapError("The displayed recording cannot be tied to the selected original Basepath.")
                self._sync_anatomical_context(settings)
                return recording.anatomical_groups(), recording.normalized_chanmap
            self._sync_anatomical_context(settings)
            data = self._current_chanmap_data(settings)
            if data is None:
                return [], None
            recording_format = str(np.asarray(data.get("recording_format", "")).reshape(-1)[0])
            if recording_format == "wildx_np":
                return channel_groups_from_chanmap_data(data), data
            xml_path = settings.resolved_xml_path()
            if xml_path is None or not xml_path.exists():
                raise AnatomicalMapError("Load the session XML before loading or editing an anatomical map.")
            groups = load_session_xml_metadata(xml_path).anatomical_groups_0based
            if not groups:
                raise AnatomicalMapError(f"No anatomical channel groups found in XML: {xml_path}")
            return channel_groups_from_chanmap_data(data, anatomical_groups_0based=groups), data
        except (OSError, ValueError, KeyError, SyntaxError) as exc:
            raise AnatomicalMapError(str(exc)) from exc

    def _sync_anatomical_context(self, settings: PipelineGuiSettings) -> None:
        xml_path = settings.resolved_xml_path()
        basepath = settings.preprocess_source_path or settings.basepath_path
        if basepath is not None and self._preview_has_np_marker(basepath):
            source_context = f"wildx_np:{basepath.resolve()}"
        else:
            source_context = str(xml_path.resolve()) if xml_path is not None else ""
        context = (
            str(settings.local_output_dir or settings.basepath_path or ""),
            str(basepath.resolve()) if basepath is not None else "",
            source_context,
        )
        if self._channel_regions_context is not None and context != self._channel_regions_context:
            self._channel_regions = {}
            self._region_chanmap = None
        self._channel_regions_context = context

    def _default_anatomical_map_path(self) -> Path:
        settings = self._collect_settings()
        if settings.local_output_dir is not None:
            return settings.local_output_dir / ANATOMICAL_MAP_FILENAME
        basepath = settings.basepath_path
        if basepath is not None:
            return basepath / ANATOMICAL_MAP_FILENAME
        return REPO_ROOT / ANATOMICAL_MAP_FILENAME

    def _persist_anatomical_map_to_default(self) -> Path | None:
        from ..channel_layout import channel_map_geometry

        groups, data = self._anatomical_map_input()
        if not groups or not self._channel_regions:
            return None
        if self._region_chanmap is None or channel_map_geometry(data) != channel_map_geometry(self._region_chanmap):
            raise AnatomicalMapError("Reload anatomical labels for the current probe geometry before saving.")
        settings = self._collect_settings()
        source = settings.preprocess_source_path or settings.basepath_path
        return self._save_recording_anatomy(self._default_anatomical_map_path(), source, data, groups, self._channel_regions)

    def _save_recording_anatomy(self, path, source, data, groups, regions) -> Path:
        from ..channel_layout import channel_map_geometry_sha256

        settings = self._collect_settings()
        if source is None or source != (settings.preprocess_source_path or settings.basepath_path):
            raise AnatomicalMapError("The selected recording changed. Restore it before saving these edits.")
        _, current = self._anatomical_map_input()
        layout = channel_map_geometry_sha256(data)
        if current is None or channel_map_geometry_sha256(current) != layout:
            raise AnatomicalMapError("The physical channel map changed. Restore it before saving these edits.")
        return save_bound_anatomical_csv(path, source, layout, groups, regions)

    def _aster_sort_anatomy(self, settings: PipelineGuiSettings) -> dict[int, str] | None:
        """Freeze GUI labels by one-based session channel without rewriting the source map."""
        from ..channel_layout import assert_channel_map_geometry, channel_map_geometry, channel_map_geometry_sha256

        self._sync_anatomical_context(settings)
        base = settings.local_output_dir
        current = self._current_chanmap_data(settings)
        if current is None:
            raise AnatomicalMapError("Load the processed chanMap before importing AsterSort.")
        saved = loadmat(base / "chanMap.mat")
        mapping = None
        try:
            assert_channel_map_geometry(saved, current, context="GUI and processed AsterSort session")
        except ValueError:
            from ..pipeline import remap_acquisition_chanmap
            from ..segments import read_segments

            channel_map_geometry(current)  # Validate both index vectors before remapping.
            info = read_segments(base)
            columns = [row["columns"] for row in info["segments"]]
            if any(row != columns[0] for row in columns):
                raise AnatomicalMapError("Inconsistent source columns. Load the processed chanMap.mat.")
            converted, mapping = remap_acquisition_chanmap(current, columns, info["channels"], "GUI chanMap")
            assert_channel_map_geometry(saved, converted, context="Load the processed chanMap.mat. GUI")
        if self._region_chanmap is not None or self._channel_regions:
            # A GUI map switch does not change the numbering used at label entry.
            if self._region_chanmap is None:
                raise AnatomicalMapError("Reload anatomical labels with the processed chanMap.mat.")
            if not self._channel_regions or channel_map_geometry(self._region_chanmap) == channel_map_geometry(saved):
                return dict(self._channel_regions)
            assert_channel_map_geometry(current, self._region_chanmap,
                                        context="Reload anatomical labels with the processed chanMap.mat")
            if mapping is not None:
                if any(c - 1 not in mapping for c in self._channel_regions):
                    raise AnatomicalMapError("Reload regions using the processed chanMap.mat.")
                return {mapping[c - 1] + 1: label for c, label in self._channel_regions.items()}
            return dict(self._channel_regions)
        csv_path = base / ANATOMICAL_MAP_FILENAME
        if not csv_path.exists():
            return None
        # Saved CSV rows refer to the processed session's group order.
        session = loadmat(base / f"{base.name}.session.mat", struct_as_record=False)["session"].item()
        cells = session.extracellular.item().electrodeGroups.item().channels
        groups = channel_groups_from_chanmap_data(saved, anatomical_groups_0based=[
            (group.ravel().astype(int) - 1).tolist() for group in cells.ravel()
        ])
        source = settings.preprocess_source_path or settings.basepath_path
        if source is None:
            raise AnatomicalMapError("Select the original recording before opening its anatomical CSV.")
        groups, _ = anatomical_csv_layout(csv_path, source, channel_map_geometry_sha256(saved), groups)
        return load_anatomical_map_csv(csv_path, groups)

    def _persist_cell_explorer_chan_coords(self) -> Path | None:
        settings = self._collect_settings()
        output_dir = settings.local_output_dir
        if output_dir is None or not settings.basename:
            return None
        data = self._current_chanmap_data()
        if data is None:
            return None
        return save_cell_explorer_chan_coords(
            chanmap_data=data,
            output_dir=output_dir,
            basename=settings.basename,
        )

    def _load_anatomical_map(self) -> None:
        try:
            groups, data = self._anatomical_map_input()
        except AnatomicalMapError as exc:
            QMessageBox.critical(self, "Anatomical map", str(exc))
            return
        if not groups:
            QMessageBox.information(
                self,
                "Anatomical map",
                "Load chanMap.mat before loading an anatomical map.",
            )
            return
        default = self._default_anatomical_map_path()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load CellExplorer anatomical_map.csv or Atlaxis channel CSV",
            str(default),
            "CSV files (*.csv);;All files (*)",
        )
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
            if is_atlaxis_anatomical_csv(text):
                if data is None:
                    raise AnatomicalMapError("Load the recorded NP chanMap before importing an Atlaxis CSV.")
                recording_format = str(np.asarray(data.get("recording_format", "")).reshape(-1)[0])
                if recording_format != "wildx_np":
                    raise AnatomicalMapError("Atlaxis channel CSV import requires a recorded WILD-NP chanMap.")
                ports = sorted(set(int(port) for port in np.asarray(data["probe_ids"]).reshape(-1)))
                labels = [
                    f"Physical probe {port} (group {group.group_id})"
                    for group, port in zip(groups, ports)
                ]
                group = groups[0]
                if len(groups) > 1:
                    selected, accepted = QInputDialog.getItem(
                        self, "Import Atlaxis regions", "Destination recorded probe:", labels, 0, False
                    )
                    if not accepted:
                        return
                    group = groups[labels.index(selected)]
                imported = parse_atlaxis_anatomical_csv(text, group, data)
                selected_channels = {channel.channel for channel in group.channels}
                prior = self._channel_regions
                if self._lfp_viewer is not None:
                    prior = {ch + 1: label for ch, label in self._lfp_viewer.recording.regions.items()}
                regions = {
                    channel: label for channel, label in prior.items()
                    if channel not in selected_channels
                }
                regions.update(imported)
                log_message = f"Imported Atlaxis regions into anatomical group {group.group_id}: {path}\n"
            else:
                from ..channel_layout import channel_map_geometry_sha256

                settings = self._collect_settings()
                source = settings.preprocess_source_path or settings.basepath_path
                if source is None:
                    raise AnatomicalMapError("Select the original recording before importing a positional CSV.")
                csv_groups, receipt = anatomical_csv_layout(Path(path), source, channel_map_geometry_sha256(data), groups)
                session_regions = self._lfp_viewer.recording.session_regions if self._lfp_viewer is not None else {}
                regions = ({} if receipt is not None else {ch + 1: label for ch, label in session_regions.items()})
                regions.update(parse_anatomical_map_csv(text, csv_groups))
                log_message = f"Loaded anatomical map: {path}\n"
        except (OSError, UnicodeError, ValueError, KeyError, TypeError, SyntaxError, RuntimeError, MatReadError) as exc:
            QMessageBox.critical(self, "Anatomical map", str(exc))
            return
        self._channel_regions = regions
        self._region_chanmap = data
        self._refresh_signal_regions()
        self._append_log(log_message)

    def _edit_anatomical_map(self) -> None:
        try:
            groups, data = self._anatomical_map_input()
        except AnatomicalMapError as exc:
            QMessageBox.critical(self, "Anatomical map", str(exc))
            return
        if not groups:
            QMessageBox.information(
                self,
                "Anatomical map",
                "Load chanMap.mat before editing an anatomical map.",
            )
            return
        default = self._default_anatomical_map_path()
        settings = self._collect_settings()
        original = settings.preprocess_source_path or settings.basepath_path
        regions = self._channel_regions
        viewer = self._lfp_viewer
        if viewer is not None:
            recording = viewer.recording
            regions = {channel + 1: label for channel, label in recording.regions.items()}
        elif not regions and default.exists():
            try:
                from ..channel_layout import channel_map_geometry_sha256

                if original is None:
                    raise AnatomicalMapError("Select the original recording before opening the saved CSV.")
                csv_groups, _ = anatomical_csv_layout(default, original, channel_map_geometry_sha256(data), groups)
                regions = load_anatomical_map_csv(default, csv_groups)
            except (OSError, UnicodeError, ValueError, KeyError, TypeError, SyntaxError, RuntimeError, MatReadError) as exc:
                QMessageBox.critical(self, "Anatomical map", str(exc))
                return
        def save(path, values):
            return self._save_recording_anatomy(path, original, data, groups, values)

        dialog = BrainRegionEditorDialog(groups, regions, default, self, save_regions=save)
        if viewer is not None:
            source = recording.anatomical_map_path or recording.session_path
            if recording.anatomical_overrides is not None:
                source = "Current anatomical assignments"
            detail = f"Displayed labels: {source}\n" if source is not None else ""
            if recording.anatomical_csv_issue:
                detail += f"{recording.anatomical_csv_issue}\n"
            dialog.status.setText(f"{detail}Default save: {default}")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._channel_regions = dialog.channel_regions
        self._region_chanmap = data
        self._refresh_signal_regions()
        self._append_log(f"Saved anatomical map for CellExplorer: {default}\n")

    def _refresh_signal_regions(self) -> None:
        from ..channel_layout import channel_map_geometry_sha256

        if self.basepath.text().strip() != self._accepted_basepath:
            return
        layout = channel_map_geometry_sha256(self._region_chanmap) if self._region_chanmap is not None else None
        source = self._channel_regions_context[1] if self._channel_regions_context else ""
        for viewer in self._opened_recording_viewers():
            recording = viewer.recording
            verified = (layout is not None and layout == recording.map_layout and not recording.anatomical_map_issue
                        and Path(source) == recording.anatomical_origin
                        and not (viewer.selection_unconfirmed or viewer.metadata_stale or viewer._source_invalid))
            regions = {channel - 1: label for channel, label in self._channel_regions.items()} if verified else None
            if regions != recording.anatomical_overrides:
                recording.set_anatomical_overrides(regions)
                viewer.refresh_state()

    def _create_file_dialog(
        self, title: str, start: str, file_filter: str = "", *, directory_is_known: bool = False,
    ) -> QFileDialog:
        dialog = QFileDialog(self)
        # Configure options before setting the initial path. Custom folder
        # icons can make Qt's file listing wait on network/removable drives.
        dialog.setOptions(
            QFileDialog.Option.DontUseNativeDialog
            | QFileDialog.Option.DontUseCustomDirectoryIcons
        )
        dialog.setWindowTitle(title)
        if file_filter:
            dialog.setNameFilter(file_filter)
        initial_path = Path(start).expanduser() if start else Path.cwd()
        if directory_is_known or initial_path.is_dir():
            dialog.setDirectory(str(initial_path))
        else:
            dialog.setDirectory(str(initial_path.parent))
            dialog.selectFile(initial_path.name)
        return dialog

    def _select_directory(self, title: str, start: str, *, directory_is_known: bool = False) -> str:
        dialog = self._create_file_dialog(title, start, directory_is_known=directory_is_known)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        return dialog.selectedFiles()[0] if dialog.exec() else ""

    def _select_directories(self, title: str, start: str) -> list[str]:
        dialog = self._create_file_dialog(title, start)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        for view in dialog.findChildren(QAbstractItemView):
            view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        return dialog.selectedFiles() if dialog.exec() else []

    def _select_open_file(self, title: str, start: str, file_filter: str) -> str:
        dialog = self._create_file_dialog(title, start, file_filter)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptOpen)
        return dialog.selectedFiles()[0] if dialog.exec() else ""

    def _select_save_file(self, title: str, start: str, file_filter: str) -> str:
        dialog = self._create_file_dialog(title, start, file_filter)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        return dialog.selectedFiles()[0] if dialog.exec() else ""

    @staticmethod
    def _recording_root(settings: PipelineGuiSettings) -> Path | None:
        if settings.custom_subsession_selection:
            return settings.preprocess_source_path
        return Path(settings.existing_session_dir) if settings.existing_session_dir else settings.basepath_path

    def _viewer_for_settings(self, settings: PipelineGuiSettings, *, for_analysis: bool = False) -> LfpViewer | None:
        root = self._recording_root(settings)
        if root is None:
            return None
        if for_analysis and self._show_analysis_lfp and self._lfp_analysis_active():
            return self._analysis_recording_viewer
        viewer = self._primary_recording_viewer
        return viewer if viewer is not None and root.resolve() in (
            viewer.recording.basepath, getattr(viewer.recording, "segmented_preview_output", None),
        ) else None

    def _viewer_metadata_matches(self, settings: PipelineGuiSettings, viewer: LfpViewer) -> bool:
        if viewer.metadata_stale or viewer.selection_unconfirmed or viewer._source_invalid:
            return False
        recording = viewer.recording
        try:
            current = recording.metadata_current()
        except OSError:
            return False
        if not current:
            return False
        if recording.map_path is None and recording.map_layout is not None:
            return True
        xml = (settings.resolved_xml_path() or recording.basepath / f"{recording.basename}.xml").resolve()
        chanmap = self._preprocess_chanmap_path(settings)
        return (xml == recording.xml_path.resolve()
                and (chanmap.resolve() if chanmap is not None else None) == recording.map_path)

    def _preview_has_np_marker(self, path: Path) -> bool:
        if path in self._preview_np_markers:
            return self._preview_np_markers[path]
        return has_wildx_np_marker(path)

    @staticmethod
    def _read_recording_preview(settings, previous_key, markers, confirmed_paths, confirmed_source_paths=None):
        from scipy.io.matlab import MatReadError

        from ..segments import read_segments
        from ..session_lineage import source_stamp
        from .lfp_recording import open_basepath_recording
        from .lfp_viewer import LfpViewer
        basepath = MainWindow._recording_root(settings)
        xml = settings.resolved_xml_path()
        chanmap = MainWindow._preprocess_chanmap_path(settings)
        def stamp(path: Path | None) -> tuple | None:
            if path is None:
                return None
            try:
                stat = path.stat()
            except OSError:
                return (str(path),)
            return str(path.resolve()), stat.st_size, stat.st_mtime_ns

        source = settings.preprocess_source_path
        local_output = settings.local_output_dir
        adjacent_labels = basepath / ANATOMICAL_MAP_FILENAME if basepath is not None else None
        local_labels = local_output / ANATOMICAL_MAP_FILENAME if local_output is not None else None
        local_label_stamp = stamp(local_labels) if local_labels != adjacent_labels else None
        local_anatomy = ()
        if local_label_stamp is not None and len(local_label_stamp) > 1 and local_output is not None:
            local_anatomy = tuple(stamp(local_output / name) for name in (
                "chanMap.mat", f"{local_output.name}.chanMap.mat", f"{local_output.name}.xml",
                f"{local_output.name}.session.mat", "anatomical_map.layout.json", *ANATOMICAL_SOURCE_FILES,
            ))
        # A resumed preview follows the files on disk, independently of the next Run's output options.
        output = Path(settings.existing_session_dir) if settings.existing_session_dir else None
        segmented_resume = (
            output is not None
            and not (output / f"{output.name}.dat").exists()
            and not (output / f"{output.name}.lfp").exists()
        )
        key = (
            str(basepath), stamp(xml), stamp(chanmap), tuple(settings.subsession_order), tuple(settings.subsession_exclusions),
            settings.subsession_order_is_default, stamp(source) if settings.subsession_order else None,
            settings.multi_day_enabled, json.dumps(settings.preprocess.probe_assignments, sort_keys=True),
            settings.existing_session_dir, segmented_resume, str(source) if segmented_resume else None,
            stamp(adjacent_labels), stamp(adjacent_labels.with_suffix(".layout.json")) if adjacent_labels else None,
            local_label_stamp, local_anatomy,
        )
        if basepath is None or settings.multi_day_enabled:
            return (*key, ()), None, ""
        try:
            if previous_key is not None and key == previous_key[:-1]:
                try:
                    MainWindow._check_acquisition_stamps(previous_key[-1])
                except _RecordingSelectionChanged:
                    pass
                else:
                    if previous_key[-1]:
                        return previous_key, None, ""
            segment_info = None
            receipt_stamps = ()
            if segmented_resume:
                if source is None or source.resolve() == output.resolve():
                    raise ValueError("The original Basepath is required for segmented Resume.")
                output = output.resolve()
                receipts = tuple(output / f"{output.name}{suffix}"
                                 for suffix in (".session.mat", ".MergePoints.events.mat", ".dat", ".lfp"))
                receipt_stamps = tuple((path, source_stamp(path)) for path in receipts)
                segment_info = read_segments(output, require_omitted=True)
                MainWindow._check_acquisition_stamps(receipt_stamps)
                basepath = source
                if confirmed_source_paths is not None:
                    confirmed_paths = confirmed_source_paths
                if xml is None:
                    candidate = source / f"{source.name}.xml"
                    if candidate.is_file():
                        xml = candidate
            if markers.get(basepath, False):
                # NP1 supplies its own hardware map. Merged AP previews use the selected session map.
                xml = None
            order = settings.subsession_order
            same_source = source is not None and source.resolve() == basepath.resolve()
            if settings.subsession_order_is_default and not settings.custom_subsession_selection and not same_source:
                if source is not None and source.is_dir():
                    discover_subsessions(
                        source, sort_files=True, alt_sort=None, ignore_folders=[], subsession_order=order,
                        subsession_order_is_default=True,
                    )
                order = []
            recording = open_basepath_recording(
                basepath, xml_path=xml, chanmap=chanmap, order=order, exclusions=settings.subsession_exclusions,
                order_is_default=settings.subsession_order_is_default, probe_assignments=settings.preprocess.probe_assignments,
                preview_paths=confirmed_paths, defer_events=True,
            )
            expected_origin = source or basepath
            if recording.basepath != expected_origin.resolve():
                recording.bind_anatomical_origin(expected_origin)
            if local_anatomy and local_output != recording.basepath:
                recording.load_anatomical_map(local_output, separate=True, source=source or basepath)
            recording.signal_source_stamp = tuple(LfpViewer._file_stamp(path) for path in recording.source_paths)
            if segment_info is not None:
                actual = [(chunk.path.resolve(), chunk.samples, chunk.width, chunk.columns)
                          for chunk in recording.chunks]
                expected = [(Path(row["path"]).resolve(), row["stop"] - row["start"], row["width"],
                             tuple(row["columns"])) for row in segment_info["segments"]]
                if (actual != expected or recording.rate != segment_info["rate"]
                        or any(stamp[3] != row["mtime_ns"]
                               for stamp, row in zip(recording.signal_source_stamp, segment_info["segments"], strict=True))):
                    raise ValueError("The selected acquisition order, frames or columns disagree with segmented Resume.")
                recording.segmented_preview_output = output
            stamps = receipt_stamps + recording.np2_metadata_stamps + tuple(
                (path, list(stamp)) for path, stamp in zip(
                    recording.source_paths, recording.signal_source_stamp, strict=True,
                )
            )
            return (*key, stamps), recording, ""
        except (OSError, KeyError, TypeError, ValueError, SyntaxError, NotImplementedError, MatReadError) as exc:
            return (*key, ()), None, str(exc)

    def _refresh_recording_preview(self, settings, key, recording, error) -> bool:
        from .lfp_viewer import LfpViewer

        if recording is None and not error and key == self._recording_preview_key and self._primary_recording_viewer is not None:
            viewer = self._primary_recording_viewer
            viewer.set_selection_unconfirmed(False)
            return not viewer.metadata_stale and not viewer._source_invalid
        if key == self._declined_preview_key:
            return False
        if not self._approve_recording_change():
            self._declined_preview_key = key
            for viewer in self._opened_recording_viewers():
                viewer.set_selection_unconfirmed(True)
            self._sync_workspace_panels()
            return False
        self._recording_preview_key = key
        if self._recording_root(settings) is None or settings.multi_day_enabled:
            self.signal_empty_text.setText(
                "Multi-day signal preview is unavailable. Select one Basepath to preview its recording."
                if settings.multi_day_enabled else
                "The original Basepath is required to verify the selected subsessions."
                if settings.subsession_order or settings.subsession_exclusions else
                "Select Basepath in Settings to preview a DAT recording."
            )
            self._sync_workspace_panels()
            return True
        if recording is None:
            self.signal_empty_text.setText(error)
            self._sync_workspace_panels()
            return True
        try:
            current_manual_bad = self._manual_bad_basepath == settings.basepath
            manual = sorted(self._manual_reject_channels) if current_manual_bad else []
            pipeline_ids = recording.pipeline_channel_ids
            if pipeline_ids is not None and current_manual_bad:
                old_ids = self._manual_bad_ids
                signal_columns = recording.chunks[0].columns
                if old_ids is not None and old_ids != pipeline_ids:
                    missing = set(manual) - set(old_ids)
                    if not missing and self._manual_bad_signal_columns == signal_columns:
                        self._manual_reject_channels = {
                            pipeline_id for old_id, pipeline_id in zip(old_ids, pipeline_ids, strict=True)
                            if old_id in manual
                        }
                        manual = sorted(self._manual_reject_channels)
                    elif manual:
                        recording.pipeline_channel_ids = None
                        recording.channel_mapping_issue = (
                            "Previous manual Bad IDs could not be verified in this layout. "
                            "Restore the previous map or load a config with matching Bad IDs."
                        )
                if recording.pipeline_channel_ids is not None:
                    self._manual_bad_ids = pipeline_ids
                    self._manual_bad_signal_columns = signal_columns
            manual = recording.viewer_bad_from_pipeline(manual)
            viewer = LfpViewer(recording, self.signal_stack, manual_bad=manual)
            prior = dict(self._verified_input_stamps)
            viewer.require_verified_paint = any(
                path in prior and prior[path] != list(stamp)
                for path, stamp in zip(recording.source_paths, recording.signal_source_stamp, strict=True)
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.signal_empty_text.setText(str(exc))
            self._sync_workspace_panels()
            return True
        self._primary_recording_viewer = viewer
        self._register_signal_viewer(viewer)
        self._sync_workspace_panels()
        return True

    def _register_signal_viewer(self, viewer: LfpViewer) -> None:
        self.signal_stack.addWidget(viewer)
        self.probe_stack.addWidget(viewer.probe_panel)
        self.lfp_tag_stack.addWidget(viewer.tags_panel)
        viewer.tagsChanged.connect(self._on_recording_tags_changed)
        viewer.can_request_manual_bad = viewer is self._primary_recording_viewer
        if viewer.can_request_manual_bad:
            viewer.manualBadRequested.connect(lambda channel, bad: self._set_viewer_bad_channel(viewer, channel, bad))

    def _set_viewer_bad_channel(self, viewer: LfpViewer, channel: int, bad: bool) -> None:
        if (viewer is not self._primary_recording_viewer or viewer is not self._lfp_viewer
                or not viewer.can_edit_manual_bad(channel)):
            return
        try:
            settings = self._collect_settings()
            if viewer is not self._viewer_for_settings(settings) or not self._viewer_metadata_matches(settings, viewer):
                viewer.feedback.setText("Reload the recording before changing Bad channels.")
                return
        except (OSError, ValueError) as exc:
            viewer.feedback.setText(f"Cannot change Bad channel: {exc}")
            return
        manual = set(settings.preprocess.reject_channels)
        pipeline_channels = viewer.recording.pipeline_bad_from_viewer({channel})
        self._manual_reject_channels = manual | pipeline_channels if bad else manual - pipeline_channels
        self._manual_bad_basepath = settings.basepath
        self._manual_bad_ids = viewer.recording.pipeline_channel_ids
        self._manual_bad_signal_columns = viewer.recording.chunks[0].columns
        viewer.set_manual_bad(viewer.recording.viewer_bad_from_pipeline(sorted(self._manual_reject_channels)))
        self._update_bad_channel_field()
        self._schedule_refresh()

    @staticmethod
    def _read_analysis_preview(settings, root, known_keys):
        from scipy.io.matlab import MatReadError

        from .lfp_analysis import LfpAnalysisControls
        from .lfp_detection import source_files
        from .lfp_recording import LfpRecording
        from .lfp_viewer import LfpViewer

        if settings.custom_subsession_selection:
            return None, None, ""
        try:
            path = LfpAnalysisControls.resolve_saved_lfp(settings, root)
            key = (path, {name: stamp for name, stamp in source_files(path).items()
                          if not name.endswith((".SleepState.states.mat", ".EMGFromLFP.LFP.mat"))})
        except (OSError, ValueError):
            return None, None, ""
        if key in known_keys:
            return key, None, ""
        try:
            recording = LfpRecording(path, defer_events=True)
            recording.bind_anatomical_origin(settings.preprocess_source_path or settings.basepath_path)
            if recording.general.get("name", recording.basename) != settings.basename:
                raise ValueError("The saved LFP session metadata belongs to a different recording.")
            recording.signal_source_stamp = tuple(LfpViewer._file_stamp(path) for path in recording.source_paths)
            return key, recording, ""
        except (OSError, KeyError, TypeError, ValueError, NotImplementedError, MatReadError) as exc:
            return key, None, str(exc)

    def _sync_analysis_preview(self, settings, prepared) -> None:
        from .lfp_viewer import LfpViewer

        self._show_analysis_lfp = False
        if prepared is None or not self._lfp_analysis_active():
            return
        key, recording, error = prepared
        primary = self._primary_recording_viewer
        if key is None or (settings.subsession_order and primary is None):
            return
        if key == self._analysis_preview_key:
            self._show_analysis_lfp = self._analysis_recording_viewer is not None
            return
        if error:
            self._declined_analysis_key = key
            self.lfp_analysis.show_status("Saved LFP preview unavailable.", error)
        if recording is None:
            return
        if primary is not None and primary.recording.source_kind == "LFP" and primary.recording.path == recording.path:
            return
        if primary is not None and primary.recording.session_path == recording.session_path:
            try:
                self.lfp_analysis._validate_timeline(primary, recording)
            except ValueError:
                pass
            else:
                self._primary_analysis_match_key = key
                return
        previous = self._analysis_recording_viewer
        if previous is not None:
            if not previous.approve_discard():
                self._declined_analysis_key = key
                self.lfp_analysis.show_status("Previous LFP assignments kept.",
                                              "Restore that local session to edit its channel tags.")
                return
            self.lfp_analysis.clear_event_binding()
            self._unregister_signal_viewer(previous)
        viewer = LfpViewer(recording, self.signal_stack)
        self._analysis_recording_viewer = viewer
        self._analysis_preview_key = key
        self._declined_analysis_key = None
        self._show_analysis_lfp = True
        self._register_signal_viewer(viewer)

    def _opened_recording_viewers(self) -> tuple[LfpViewer, ...]:
        return tuple(viewer for viewer in (self._primary_recording_viewer, self._analysis_recording_viewer)
                     if viewer is not None)

    def _approve_recording_change(self) -> bool:
        if not all(viewer.approve_discard() for viewer in self._opened_recording_viewers()):
            return False
        self._remove_lfp_viewer()
        self._recording_preview_key = None
        self._declined_preview_key = None
        return True

    def _reload_recording_preview(self) -> None:
        if self._approve_recording_change():
            self._confirmed_preview = None
            self._show_loading_recording()
            self._refresh_preview(background=True)

    def _on_recording_tags_changed(self) -> None:
        try:
            settings = self._collect_settings()
            viewer = self._viewer_for_settings(settings)
            if (viewer is not None and viewer.recording.pipeline_channel_ids is not None
                    and self._viewer_metadata_matches(settings, viewer)):
                if viewer.recording.session_path is None:
                    self._manual_reject_channels = set(settings.preprocess.reject_channels)
                    self._manual_bad_basepath = settings.basepath
                    self._manual_bad_ids = viewer.recording.pipeline_channel_ids
                    self._manual_bad_signal_columns = viewer.recording.chunks[0].columns
                self._update_bad_channel_field()
        except (OSError, ValueError):
            pass
        self.lfp_analysis.schedule_event_scan()

    def _sync_workspace_panels(self) -> None:
        behavior_active = self._behavior_active()
        analysis_page = self._lfp_analysis_active()
        self.analysis_xml_toggle.setVisible(analysis_page)
        self.xml_controls.setTitle("" if analysis_page else "XML and channel map")
        self.xml_controls.setVisible(not analysis_page or self.analysis_xml_toggle.isChecked())
        self._sync_progress_panel()
        self.run_panel.setVisible(not behavior_active)
        previous = self._lfp_viewer
        if not self._lfp_analysis_active():
            self._show_analysis_lfp = False
        analysis = self._show_analysis_lfp
        viewer = self._analysis_recording_viewer if analysis else self._primary_recording_viewer
        self._lfp_viewer = viewer
        if previous is not None and previous is not viewer:
            previous.update_shortcut_scope(None)
        self.monitor_stack.setCurrentWidget(self.center_scroll_area if behavior_active else self._signal_page)
        self.signal_stack.setCurrentWidget(viewer if viewer is not None else self._empty_signal)
        self.probe_stack.setCurrentWidget(
            viewer.probe_panel if viewer is not None and not behavior_active else self._pipeline_probe
        )
        self._probe_column.setVisible(not behavior_active)
        self.anatomy_load_action.setEnabled(not behavior_active)
        self.anatomy_edit_action.setEnabled(not behavior_active)
        self.lfp_tag_stack.setCurrentWidget(viewer.tags_panel if viewer is not None else self._no_lfp_tags)
        self.reject_channels.setEnabled(
            viewer is None or analysis
            or (not viewer.metadata_stale and not viewer.selection_unconfirmed and not viewer._source_invalid
                and viewer.recording.pipeline_channel_ids is not None)
        )
        self.lfp_recording_label.setText(
            f"{viewer.recording.basename} · {viewer.recording.source_kind}" if viewer is not None else ""
        )
        self.lfp_recording_label.setToolTip(str(viewer.recording.basepath) if viewer is not None else "")
        self._sync_viewer_shortcuts(None, QApplication.focusWidget())

    def _sync_viewer_shortcuts(self, _previous: QWidget | None, current: QWidget | None) -> None:
        if self._lfp_viewer is not None:
            self._lfp_viewer.update_shortcut_scope(current)

    def _unregister_signal_viewer(self, viewer: LfpViewer) -> None:
        self.signal_stack.removeWidget(viewer)
        self.probe_stack.removeWidget(viewer.probe_panel)
        self.lfp_tag_stack.removeWidget(viewer.tags_panel)
        viewer.release()

    def _remove_lfp_viewer(self) -> None:
        self.lfp_analysis.clear_event_binding()
        for viewer in self._opened_recording_viewers():
            self._unregister_signal_viewer(viewer)
        self._lfp_viewer = None
        self._primary_recording_viewer = None
        self._analysis_recording_viewer = None
        self._analysis_preview_key = None
        self._primary_analysis_match_key = None
        self._declined_analysis_key = None
        self._show_analysis_lfp = False

    def _browse_basepath(self) -> None:
        if self._basepath_dialog_open:
            return
        self._basepath_dialog_open = True
        try:
            self._choose_basepath()
        finally:
            self._finish_basepath_dialog()

    def _finish_basepath_dialog(self) -> None:
        self._basepath_dialog_open = False
        if self._refresh_after_basepath_dialog:
            self._refresh_after_basepath_dialog = False
            self._schedule_refresh()

    @staticmethod
    def _basepath_history_path() -> Path:
        return _last_settings_path().with_name("last-basepath-parent.txt")

    def _basepath_start_directory(self) -> Path:
        try:
            saved = self._basepath_history_path().read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            return Path.home()
        parent = Path(saved)
        if not parent.is_absolute() or "\x00" in saved:
            return Path.home()
        # Probe a mapped drive outside the GUI thread. One stalled probe is enough.
        if self._browse_parent_read is not None and not self._browse_parent_read.done():
            return Path.home()
        check = start_background_read(parent.is_dir)
        self._browse_parent_read = check
        loop = QEventLoop()
        poll = QTimer()
        poll.setInterval(15)
        poll.timeout.connect(lambda: loop.quit() if check.done() else None)
        deadline = QTimer()
        deadline.setSingleShot(True)
        deadline.timeout.connect(loop.quit)
        poll.start()
        deadline.start(300)
        if not check.done():
            loop.exec()
        poll.stop()
        deadline.stop()
        try:
            if check.done() and check.result():
                return parent
        except (OSError, ValueError):
            pass
        check.cancel()
        return Path.home()

    def _remember_confirmed_basepath(self, path: str) -> None:
        self._remember_basepath_confirmation = None
        try:
            atomic_write_text(self._basepath_history_path(), str(Path(path).expanduser().parent))
        except OSError as exc:
            self._append_warning_log(f"Could not save Browse location: {exc}\n")

    def _choose_basepath(self) -> None:
        title = ("Select a Basepath and return to a single session" if self._multi_day_session_paths
                 else "Select Basepath (original recording folder)")
        path = self._select_directory(title, str(self._basepath_start_directory()), directory_is_known=True)
        if not path:
            return
        previous = self._accepted_basepath
        multi_day = bool(self._multi_day_session_paths)
        resume = self._resume_paths
        behavior_only = self._behavior_active()

        def find_source():
            chosen = Path(path).expanduser().resolve()
            same = not multi_day and bool(previous) and chosen == Path(previous).expanduser().resolve()
            if same and resume and resume[:2] == (previous, local_root):
                return resume[3] or chosen, same, (str(resume[2]), str(resume[3] or ""))
            settings = PipelineGuiSettings(basepath=path, local_root=local_root)
            if not behavior_only:
                resolve_existing_session_settings(settings)
            return (settings.preprocess_source_path or chosen, same,
                    (settings.existing_session_dir, settings.source_basepath))

        local_root = self.local_root.text()
        confirmed = self._confirm_subsession_order(
            Path(path), self._subsession_order, self._subsession_exclusions, find_source=find_source,
        )
        if confirmed is not None:
            selection, source, paths, same_basepath, resolution, stamps = confirmed
            self._reload_basepath_metadata(path, selection=selection, same_basepath=same_basepath)
            self._set_confirmed_preview(path, selection, source, paths, resolution, stamps, remember_basepath=True)

    @staticmethod
    def _acquisition_stamps(paths):
        from ..io import _resolve_openephys_stream_info
        from ..session_lineage import source_stamp

        stamps = []
        for path in paths:
            files = (path,)
            if path.is_dir():
                files = (path / "structure.oebin", _resolve_openephys_stream_info(path).continuous_dat)
            for file in files:
                stamp = source_stamp(file)
                if stamp is None:
                    raise FileNotFoundError(f"Acquisition file disappeared: {file}")
                stamps.append((file, stamp))
        return tuple(stamps)

    @staticmethod
    def _check_acquisition_stamps(stamps) -> None:
        from ..session_lineage import source_stamp

        checked = {}
        for file, expected in stamps:
            if file not in checked:
                checked[file] = source_stamp(file)
            if checked[file] != expected:
                raise _RecordingSelectionChanged(f"A selected acquisition file changed: {file}")

    def _verify_run_source(self, settings) -> None:
        if self._source_binding(settings) != self._verified_source:
            raise ValueError("The selected recording, source reference or epoch order changed.")
        if self._explicit_config_output and self._resume_paths and settings.existing_session_dir:
            binding = self._source_binding(settings)
            verify_config_output(settings)
            if self._source_binding(settings) != binding:
                raise ValueError("The saved output now references a different original recording.")
        elif self._resume_paths and settings.existing_session_dir and settings.source_basepath:
            verify_recorded_source(Path(settings.existing_session_dir), settings.preprocess_source_path)
        self._check_acquisition_stamps(self._verified_input_stamps)
        viewer = self._primary_recording_viewer
        if viewer is not None and (viewer._source_invalid or viewer.selection_unconfirmed):
            raise ValueError("The displayed recording is no longer verified. Reopen its signal preview.")

    @staticmethod
    def _source_binding(settings):
        source = settings.preprocess_source_path
        return (settings.basepath, settings.existing_session_dir, source.resolve() if source is not None else None,
                tuple(settings.subsession_order), tuple(settings.subsession_exclusions),
                settings.subsession_order_is_default, tuple(settings.multi_day_session_paths),
                tuple(settings.multi_day_selected_subepoch_paths))

    def _invalidate_recording_selection(self, detail: str) -> None:
        self._selection_preview_state = "failed"
        self._recording_reconfirmation_required = True
        self._confirmed_preview = self._confirmed_input = self._verified_source = None
        self._active_run_dir = self._active_run_session_dir = None
        self._reset_persistent_progress_logs()
        self._clear_local_progress()
        self._update_execution_progress({})
        self.execution_run_status.setText("No verified Run selection")
        self.execution_run_status.setToolTip("")
        self.force_stop.setEnabled(False)
        self._refresh_timer.stop()
        self._refresh_after_basepath_dialog = False
        self._preview_read_timer.stop()
        if self._preview_read is not None:
            self._preview_read[1].cancel()
            self._preview_read = None
        viewers = self._opened_recording_viewers()
        if any(viewer.has_unsaved_assignments() for viewer in viewers):
            self.lfp_analysis.clear_event_binding()
            for viewer in viewers:
                viewer.set_selection_unconfirmed(True)
        else:
            self._remove_lfp_viewer()
            self.basepath_selection.hide()
        message = f"{detail} Reconfirm the recording with Browse or Check basepath order."
        self.signal_empty_text.setText(message)
        self._sync_workspace_panels()
        self._show_recording_error(message)

    def _set_confirmed_preview(
        self, path, selection, source, paths, resolution, stamps, *, remember_basepath: bool = False,
    ) -> None:
        order, excluded, natural = selection
        if (path, order, excluded, natural) != (
            self._accepted_basepath, self._subsession_order, self._subsession_exclusions, self._subsession_order_is_default,
        ):
            return  # A rejected discard leaves both the viewer and its input unchanged.
        confirmation = (path, tuple(order), tuple(excluded), natural, source, paths, resolution, stamps)
        if remember_basepath and (paths or resolution[0]):
            self._remember_basepath_confirmation = confirmation
        if (self._refresh_timer.isActive() or confirmation != self._confirmed_input
                or self._selection_preview_state == "failed"):
            self._recording_reconfirmation_required = False
            self._declined_preview_key = None
            self._confirmed_preview = self._confirmed_input = confirmation
            self._sync_basepath_selection()
            self._show_loading_recording()
            self._refresh_timer.stop()
            QTimer.singleShot(0, lambda: self._refresh_preview(background=True))
        elif (remember_basepath and self._remember_basepath_confirmation == confirmation
              and self._selection_preview_state in ("ready", "postprocess-only")):
            self._remember_confirmed_basepath(path)

    def _reload_basepath_metadata(
        self, chosen_path: str | None = None, *, selection: tuple[list[str], list[str], bool] | None = None,
        same_basepath: bool | None = None,
    ) -> None:
        if self._refresh_suspended or (self._basepath_dialog_open and chosen_path is None):
            return
        selected = (self.basepath.text() if chosen_path is None else chosen_path).strip()
        self.basepath.setModified(False)
        leaving_multi_day = bool(self._multi_day_session_paths) and (
            chosen_path is not None or selected != self._accepted_basepath
        )
        if selected == self._accepted_basepath and not leaving_multi_day:
            if self._selection_preview_state == "loading" and self._preview_read is None:
                self._schedule_refresh()
            if selection is not None:
                self._apply_subsession_selection(*selection)
            return
        if not self._approve_recording_change():
            if chosen_path is None:
                with QSignalBlocker(self.basepath):
                    self.basepath.setText(self._accepted_basepath)
                if self._selection_preview_state == "loading" and self._preview_read is None:
                    self._schedule_refresh()
            return
        if same_basepath is None and selected and self._accepted_basepath:
            try:
                same_basepath = (
                    Path(selected).expanduser().resolve()
                    == Path(self._accepted_basepath).expanduser().resolve()
                )
            except OSError:
                pass
        if leaving_multi_day or not same_basepath:
            self._recording_reconfirmation_required = False
            self._confirmed_input = None
            self._resume_paths = None
            self._reset_recording_bound_controls(reset_sorter=bool(self._accepted_basepath or leaving_multi_day))
        if leaving_multi_day:
            self._set_multi_day_session_paths([], selected_subepoch_paths=[])
        self._accepted_basepath = selected
        if chosen_path is not None:
            with QSignalBlocker(self.basepath):
                self.basepath.setText(selected)
        self._reset_behavior_discovery_state()
        if not same_basepath:
            self._manual_bad_basepath = selected
            self._manual_bad_ids = None
            self._manual_bad_signal_columns = None
            self._manual_reject_channels.clear()
            self._set_subsession_order([])
        if selection is not None:
            self._set_subsession_order(*selection)
        self._clear_move_storage_override()
        self._np_controls_key = None
        self._saved_probe_assignments = []
        self._xml_controls_key = None
        self._xml_skipped_channels.clear()
        self._map_bad_channels.clear()
        with QSignalBlocker(self.reject_channels):
            self.reject_channels.setText(", ".join(map(str, sorted(self._manual_reject_channels))))
        self.chanmap_path.clear()
        self.xml_path.clear()
        self._last_chanmap_preview_key = None
        self._auto_basepath_metadata = True
        self._show_loading_recording()
        self._schedule_refresh()

    def _reset_recording_bound_controls(self, *, reset_sorter: bool = True) -> None:
        self._set_cell_explorer_sorting_folders([])
        self.sorting_phy_folder.clear()
        self.sorting_search_root.clear()
        self.post_dat_path.clear()
        self.sw_channels.clear()
        self.theta_channels.clear()
        self.remove_ttl_artifacts.setChecked(False)
        self.ttl_channel.setValue(0)
        self.overwrite_local.setChecked(False)
        self.behavior_overwrite.setChecked(False)
        if reset_sorter:
            path, config = self._current_sorter_defaults()
            if not _is_common_sorter_path(self.sorter_path.text().strip()):
                self.sorter_path.setText(path)
            if not _is_common_sorter_path(self.sorter_config_path.text().strip()):
                self.sorter_config_path.setText(config)

    def _show_loading_recording(self) -> None:
        self._selection_preview_state = "loading"
        self._verified_source = None
        self._active_run_dir = self._active_run_session_dir = None
        self._reset_persistent_progress_logs()
        self._clear_local_progress()
        self._update_execution_progress({})
        self.execution_run_status.setText("Checking Run for selected recording…")
        self.execution_run_status.setToolTip("")
        self.force_stop.setEnabled(False)
        self.chanmap_canvas.show_empty("Loading recording metadata…")
        self.recording_info.setText("Loading recording metadata…")
        self.signal_empty_text.setText("Loading recording preview…")
        self._sync_workspace_panels()

    def _auto_load_existing_xml(self) -> None:
        basepath_text = self.basepath.text().strip()
        if not basepath_text:
            self.xml_path.clear()
            return
        basepath = Path(basepath_text).expanduser()
        candidate = basepath / f"{basepath.name}.xml"
        self.xml_path.setText(str(candidate) if candidate.exists() else "")

    def _basepath_parent(self) -> str:
        basepath = self.basepath.text().strip()
        return str(Path(basepath).expanduser().parent if basepath else Path.cwd())

    def _load_xml(self) -> None:
        path = self._select_open_file(
            "Select XML metadata",
            self._basepath_parent(),
            "XML files (*.xml);;All files (*)",
        )
        if path and self._approve_recording_change():
            xml_path = Path(path).expanduser()
            self._xml_controls_key = None
            self.xml_path.setText(str(xml_path))
            self._refresh_preview()
            if not self._last_recording_error:
                self._append_log(f"Loaded XML: {xml_path}\n")

    def _set_multi_day_session_paths(
        self,
        paths: list[str],
        *,
        selected_subepoch_paths: list[str] | None = None,
        active_sessions: list[str] | None = None,
        loaded_name: str | None = None,
        subepoch_order: list[str] | None = None,
    ) -> None:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in paths:
            text = str(item).strip()
            if not text:
                continue
            key = str(Path(text).expanduser())
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(key)
        previous = list(self._multi_day_session_paths)
        previous_first = self._accepted_basepath or (previous[0] if previous else "")
        if cleaned and (self._subsession_order or self._subsession_exclusions):
            first_path = Path((active_sessions or cleaned)[0]).expanduser()
            prior_path = Path(previous_first).expanduser() if previous_first else None
            try:
                first_unchanged = prior_path is not None and first_path.resolve() == prior_path.resolve()
            except OSError:
                first_unchanged = first_path == prior_path
            if not first_unchanged:
                self._set_subsession_order([])
        self._multi_day_session_paths = cleaned
        self._sync_basepath_selection()
        self.multi_day_details.setVisible(bool(cleaned))
        if cleaned != previous and hasattr(self, "move_storage_dir"):
            self._clear_move_storage_override()
        if selected_subepoch_paths is not None:
            selected: list[str] = []
            selected_seen: set[str] = set()
            for item in selected_subepoch_paths:
                text = str(item).strip()
                if not text:
                    continue
                key = str(Path(text).expanduser().resolve())
                if key in selected_seen:
                    continue
                selected_seen.add(key)
                selected.append(key)
            self._multi_day_selected_subepoch_paths = selected
        elif cleaned != previous:
            self._multi_day_selected_subepoch_paths = []
        if not cleaned:
            self._multi_day_selected_subepoch_paths = []
            self._multi_day_subepoch_order = []
        elif subepoch_order is not None:
            self._multi_day_subepoch_order = list(subepoch_order)
        elif cleaned != previous:
            self._multi_day_subepoch_order = []
        selected = self._multi_day_selected_subepoch_paths
        if active_sessions is None:
            active_sessions = list(cleaned)
            if selected:
                selected_paths = [Path(path) for path in selected]
                candidates = [(path, Path(path).resolve()) for path in cleaned]
                active_sessions = [path for path, root in candidates
                                   if any(epoch.is_relative_to(root) for epoch in selected_paths)]
        if cleaned:
            epoch_label = f"{len(selected)} {'epoch' if len(selected) == 1 else 'epochs'}" if selected else "all epochs"
            self.multi_day_sessions.setText(f"{len(active_sessions)} of {len(cleaned)} sessions · {epoch_label}")
        else:
            self.multi_day_sessions.clear()

        generated_name = default_multi_day_name([Path(path) for path in active_sessions]) if active_sessions else ""
        if loaded_name is not None:
            previous_default = default_multi_day_name([Path(path) for path in cleaned]) if cleaned else ""
            self._multi_day_name_is_auto = not loaded_name or loaded_name in (generated_name, previous_default)
            if not self._multi_day_name_is_auto:
                self.multi_day_name.setText(loaded_name)
        if self._multi_day_name_is_auto:
            self.multi_day_name.setText(generated_name)
        if hasattr(self, "move_storage_dir"):
            self._update_move_storage_destination()

    def _mark_multi_day_name_edited(self, name: str) -> None:
        self._multi_day_name_is_auto = not name.strip()
        self._clear_move_storage_override()

    def _set_subsession_order(
        self, paths: list[str], exclusions: list[str] | None = None, order_is_default: bool = False,
    ) -> None:
        excluded = list(exclusions or ())
        if (paths != self._subsession_order or excluded != self._subsession_exclusions) and hasattr(self, "move_storage_dir"):
            self._clear_move_storage_override()
        self._subsession_order = list(paths)
        self._subsession_exclusions = excluded
        self._subsession_order_is_default = bool(paths and not excluded and order_is_default)
        self._sync_basepath_selection()

    def _sync_basepath_selection(self) -> None:
        excluded = set(self._subsession_exclusions)
        selected = [path for path in self._subsession_order if path not in excluded]
        names = [
            Path(path).parts[0] if not Path(path).is_absolute() and len(Path(path).parts) > 1
            else Path(path).name
            for path in selected[:3]
        ]
        if len(selected) > len(names):
            names.append("…")
        self.basepath_selection.setText(
            f"{len(selected)} of {len(self._subsession_order)} epochs selected · {', '.join(names)}"
        )
        self.basepath_selection.setToolTip("\n".join(selected))
        self.basepath_selection.setVisible(bool(self._subsession_order) and not self._multi_day_session_paths)

    def _apply_subsession_selection(self, order: list[str], exclusions: list[str], order_is_default: bool) -> None:
        if (order, exclusions, order_is_default) == (
            self._subsession_order, self._subsession_exclusions, self._subsession_order_is_default
        ):
            return
        if self._approve_recording_change():
            self._set_subsession_order(order, exclusions, order_is_default)
            self._reset_behavior_discovery_state()
            self._show_loading_recording()
            self._schedule_refresh()
            note = (f"{len(order) - len(exclusions)} recordings selected" if order
                    else "using the default subsession order")
            self._append_log(f"Updated subsession selection: {note}.\n")

    def _view_basepath_order(self) -> None:
        if self._multi_day_session_paths:
            self._view_multi_day_sessions()
            return
        try:
            settings = self._collect_settings(resolve_recording=False)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Subsession order", str(exc))
            return
        basepath = settings.basepath_path
        if basepath is None:
            QMessageBox.information(self, "Subsession order", "Select a Basepath first.")
            return
        self._basepath_dialog_open = True
        behavior_only = self._behavior_active()
        try:
            def find_source():
                current = deepcopy(settings)
                if not current.existing_session_dir and not behavior_only:
                    resolve_existing_session_settings(current)
                return (current.preprocess_source_path or basepath, True,
                        (current.existing_session_dir, current.source_basepath))

            confirmed = self._confirm_subsession_order(
                basepath, self._subsession_order, self._subsession_exclusions, find_source=find_source,
            )
            if confirmed is not None:
                selection, source, paths, _, resolution, stamps = confirmed
                self._apply_subsession_selection(*selection)
                self._set_confirmed_preview(self._accepted_basepath, selection, source, paths, resolution, stamps)
        finally:
            self._finish_basepath_dialog()

    def _read_in_order_dialog(self, title, read):
        future = start_background_read(read)
        dialog = QProgressDialog(title, "Cancel", 0, 0, self)
        dialog.setWindowTitle(title)
        dialog.setMinimumDuration(0)
        dialog.canceled.connect(dialog.reject)
        timer = QTimer(dialog)

        def finish() -> None:
            if future.done():
                dialog.accept()

        timer.timeout.connect(finish)
        timer.start(10)
        accepted = dialog.exec()
        timer.stop()
        dialog.deleteLater()
        if not accepted:
            future.cancel()
            return None
        try:
            return future.result()
        except Exception as exc:
            QMessageBox.warning(self, title, str(exc))
            return None

    def _confirm_subsession_order(
        self, basepath: Path, saved_order: list[str], exclusions: list[str], *, find_source=None,
    ):
        from .lfp_recording import verify_preview_order

        behavior_only = self._behavior_active()

        def discover():
            source, same, resolution = find_source() if find_source is not None else (basepath, True, ("", ""))
            root = source.resolve()
            accepted_order = saved_order if same else []
            accepted_exclusions = exclusions if same else []
            try:
                natural = [path.resolve() for path in discover_subsessions(
                    root, sort_files=True, alt_sort=None, ignore_folders=[], timeline_only=True,
                )]
            except (OSError, ValueError):
                if not behavior_only:
                    raise
                natural = []
            if len(set(natural)) != len(natural):
                raise ValueError("Discovered recordings contain duplicate source paths.")
            stamps = {path: self._acquisition_stamps([path]) for path in natural}
            if not (accepted_order or accepted_exclusions):
                return root, natural, natural, [], "", same, resolution, stamps
            try:
                paths = _apply_explicit_subsession_order(natural, basepath=root, subsession_order=accepted_order)
                excluded = [_resolve_subsession_entry(value, root) for value in accepted_exclusions]
                if (len(set(excluded)) != len(excluded) or not set(excluded).issubset(paths)
                        or len(excluded) == len(paths)):
                    raise ValueError("Saved exclusions do not identify a valid subset of the discovered recordings.")
                if not behavior_only:
                    verify_preview_order([path for path in paths if path not in excluded])
                return root, natural, paths, excluded, "", same, resolution, stamps
            except (OSError, ValueError) as exc:
                if not natural:
                    raise
                return root, natural, natural, [], f"Saved selection could not be applied. Review the discovered files.\n{exc}", same, resolution, stamps

        discovery = self._read_in_order_dialog("Finding subsessions", discover)
        if discovery is None:
            return None
        basepath, discovered, paths, excluded_paths, saved_issue, same, resolution, stamps = discovery

        dialog = QDialog(self)
        dialog.setWindowTitle("Subsession concat order")
        dialog.resize(1050, 500)
        dialog.setStyleSheet(
            """
            QDialog {
                background: #252525;
                color: #e5e5e5;
            }
            QTableWidget {
                background: #1f1f1f;
                alternate-background-color: #272727;
                color: #e5e5e5;
                gridline-color: #565656;
                selection-background-color: #2d6f9f;
                selection-color: #ffffff;
            }
            QHeaderView::section {
                background: #303030;
                color: #f0f0f0;
                border: 1px solid #555555;
                padding: 5px;
            }
            """
        )
        layout = QVBoxLayout(dialog)
        layout.addWidget(self._hint_label(str(basepath)))
        explanation = (
            "Clear Use to exclude a recording. Edit Order to move it."
            if paths else "No acquisition files found. For local results, select the original recording as Basepath "
            "and the parent of the result folder as Local work. Video-only sessions can continue."
        )
        layout.addWidget(self._hint_label(saved_issue or explanation))
        table = SubsessionOrderTable(basepath, paths, dialog, excluded=excluded_paths, resolved=True)
        table.setAlternatingRowColors(True)
        layout.addWidget(table, 1)
        summary = QLabel()
        layout.addWidget(summary)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        apply_button = buttons.addButton("Update order", QDialogButtonBox.ButtonRole.AcceptRole)

        def update_count() -> None:
            count = table.selected_count()
            summary.setText(f"{count} / {len(paths)} selected" if paths else "No subsessions to order")
            apply_button.setEnabled(bool(count) or not paths)

        validated = None

        def apply_order() -> None:
            nonlocal validated
            order = table.relative_paths()
            excluded = table.exclusions()
            current_paths = table.paths()
            selected_paths = [path for path, label in zip(current_paths, order, strict=True) if label not in excluded]
            selected_stamps = tuple(stamp for path in selected_paths for stamp in stamps[path])

            def verify():
                try:
                    if find_source is not None and resolution[0]:
                        current_source, _, current_resolution = find_source()
                        if current_source.resolve() != basepath or current_resolution != resolution:
                            return "The original recording referenced by the selected output changed."
                    self._check_acquisition_stamps(selected_stamps)
                except (OSError, ValueError, RuntimeError) as exc:
                    return str(exc)
                if not behavior_only and any(path.name == "neuropixels_ap.dat" for path in selected_paths):
                    verify_preview_order(selected_paths)
                return ""

            issue = self._read_in_order_dialog("Verifying selected recordings", verify)
            if issue is None:
                return
            if issue:
                self._invalidate_recording_selection(issue)
                QMessageBox.warning(dialog, "Recording selection changed", self.signal_empty_text.text())
                dialog.reject()
                return
            natural_order = current_paths == discovered
            validated = ((order, excluded, bool(order and natural_order and not excluded)),
                         basepath, selected_paths, same, resolution, selected_stamps)
            dialog.accept()

        table.selectionChangedByUser.connect(update_count)
        update_count()
        apply_button.clicked.connect(apply_order)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()
        return validated

    def _set_cell_explorer_sorting_folders(self, paths: list[str]) -> None:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in paths:
            text = str(item).strip()
            if not text:
                continue
            key = str(Path(text).expanduser().resolve())
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(key)
        self._cell_explorer_sorting_folders = cleaned

    def _cell_explorer_candidate_rows(self, settings: PipelineGuiSettings) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        seen: set[str] = set()

        def _add(path: Path, source: str, status_note: str = "", group: str | None = None) -> None:
            resolved = path.expanduser().resolve()
            key = str(resolved)
            if key in seen:
                return
            seen.add(key)
            kind = _cell_explorer_folder_status(resolved)
            status = f"{source} · {status_note if status_note and kind == 'ok' else kind}"
            rows.append(
                {
                    "path": key,
                    "source": source,
                    "status": status,
                    "group": group or CellExploreFolderTable._default_group_key(resolved),
                }
            )

        from ..astersort import discover_runs

        if not settings.multi_day_enabled:
            storage = settings.preprocess_source_path or settings.basepath_path
            for location, run in discover_runs(settings.local_output_dir, storage):
                _add(run, location)
        for path_text in self._cell_explorer_sorting_folders:
            _add(Path(path_text), "registered")

        roots = [
            _path
            for _path in (
                settings.local_output_dir,
                Path(settings.postprocess.sorting_search_root).expanduser()
                if settings.postprocess.sorting_search_root.strip()
                else None,
            )
            if _path is not None and _path.exists()
        ]
        for root in roots:
            manifest_path = root / "sorter_partition_manifest.json"
            if not manifest_path.exists():
                continue
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                self._append_warning_log(f"[WARN] Failed to read sorter partition manifest {manifest_path}: {exc}\n")
                continue
            for partition in payload.get("partitions", []):
                folder_text = str(partition.get("output_folder") or "").strip()
                if not folder_text:
                    continue
                raw_folder = Path(folder_text).expanduser()
                raw_group = CellExploreFolderTable._default_group_key(raw_folder)
                spi_folder = postprocess_output_folder_for_sorting(raw_folder)
                if raw_folder.exists():
                    raw_status = "_spi available" if spi_folder.exists() else "raw folder"
                    _add(raw_folder, "manifest", raw_status, raw_group)
                if spi_folder.exists():
                    _add(spi_folder, "manifest", "postprocess _spi", raw_group)
        return rows

    def _select_cell_explorer_folders(self) -> None:
        try:
            settings = self._collect_settings()
            rows = self._cell_explorer_candidate_rows(settings)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot select CellExplorer results", str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("CellExplorer sorting results")
        available = self.screen().availableGeometry()
        dialog.resize(min(1100, available.width() - 32), min(520, available.height() - 48))
        dialog.setStyleSheet(
            """
            QDialog {
                background: #252525;
                color: #e5e5e5;
            }
            QTableWidget {
                background: #1f1f1f;
                color: #eeeeee;
                gridline-color: #555555;
                selection-background-color: #327aa8;
            }
            QHeaderView::section {
                background: #333333;
                color: #eeeeee;
                border: 1px solid #555555;
                padding: 4px;
            }
            """
        )
        layout = QVBoxLayout(dialog)
        selection_hint = (
            "Check the sorting results to process."
            if rows else "No sorting results were found automatically. Use Add folder to select results."
        )
        layout.addWidget(self._hint_label(
            f"{selection_hint} Local results take priority over the same run on Storage. "
            "Choose a run for all probes or use Add folder for one probe. CellExplorer saves in Local work."
        ))
        selected = self._cell_explorer_sorting_folders
        if not selected and len(rows) == 1 and rows[0]["status"] in ("Local · AsterSort", "Storage · AsterSort"):
            selected = [rows[0]["path"]]
        table = CellExploreFolderTable(rows, selected, dialog)
        layout.addWidget(table, 1)
        buttons = QHBoxLayout()
        add_button = QPushButton("Add folder")
        buttons.addWidget(QLabel("AsterSort labels"))
        choices = {}
        for name in ("Good", "MUA", "Unclassified"):
            box = QCheckBox(name)
            box.setChecked(name.lower() in self._aster_labels)
            choices[name.lower()] = box
            buttons.addWidget(box)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        actions = QHBoxLayout()
        actions.addWidget(add_button)
        actions.addStretch(1)
        cancel_button = QPushButton("Cancel")
        run_button = QPushButton("Run")
        run_button.setDefault(True)
        actions.addWidget(cancel_button)
        actions.addWidget(run_button)
        layout.addLayout(actions)

        def _add_folder() -> None:
            path = self._select_directory(
                "Add CellExplorer sorting folder",
                self.local_root.text() or str(Path.cwd()),
            )
            if path:
                table.add_folder(Path(path), checked=True)

        def update_run_button() -> None:
            run_button.setEnabled(bool(table.selected_paths()))

        table.itemChanged.connect(update_run_button)
        update_run_button()
        add_button.clicked.connect(_add_folder)
        run_button.clicked.connect(dialog.accept)
        cancel_button.clicked.connect(dialog.reject)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        selected = table.selected_paths()
        if selected:
            self._aster_labels = [name for name, box in choices.items() if box.isChecked()]
            self._set_cell_explorer_sorting_folders(selected)
            self._launch_cell_explorer()

    def _view_multi_day_sessions(self) -> None:
        if self._multi_day_session_paths:
            self._edit_multi_day_sessions(self._multi_day_session_paths)
        else:
            self._browse_multi_days()

    def _edit_multi_day_sessions(self, paths: list[str]) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Multi-day session order and sorting selection")
        dialog.resize(990, 540)
        dialog.setStyleSheet(
            """
            QDialog {
                background: #252525;
                color: #e5e5e5;
            }
            QTableWidget {
                background: #1f1f1f;
                alternate-background-color: #272727;
                color: #e5e5e5;
                gridline-color: #565656;
                selection-background-color: #2d6f9f;
                selection-color: #ffffff;
            }
            QTableWidget::item {
                padding: 4px;
            }
            QHeaderView::section {
                background: #303030;
                color: #f0f0f0;
                border: 1px solid #555555;
                padding: 5px;
            }
            QPushButton {
                background: #3a3a3a;
                color: #f0f0f0;
                border: 1px solid #5f5f5f;
                border-radius: 5px;
                padding: 7px 14px;
            }
            QPushButton:hover {
                background: #464646;
                border-color: #777777;
            }
            """
        )
        layout = QVBoxLayout(dialog)
        layout.addWidget(self._hint_label(
            "Use session selects a full Basepath. Use epoch refines the selection. "
            "Day order moves a whole Basepath. Epoch order moves one epoch within that day."
        ))
        prior_paths = set(map(MultiDaySessionOrderTable._path_key, self._multi_day_session_paths))
        table = MultiDaySessionOrderTable(
            paths, self._multi_day_selected_subepoch_paths, dialog,
            subepoch_order=self._multi_day_subepoch_order, previous_sessions=prior_paths,
        )
        table.setAlternatingRowColors(True)
        if table.rowCount():
            table.setCurrentCell(0, 2)
        layout.addWidget(table)
        summary = QLabel()
        layout.addWidget(summary)

        actions = QHBoxLayout()
        up = QPushButton("Move session up")
        down = QPushButton("Move session down")
        up.clicked.connect(lambda: table.move_current_session(-1))
        down.clicked.connect(lambda: table.move_current_session(1))
        actions.addWidget(up)
        actions.addWidget(down)
        actions.addStretch(1)
        if self._multi_day_session_paths:
            single = QPushButton("Use single session")
            single.setToolTip("Keep the current Basepath and clear the multi-day selection.")
            single.clicked.connect(lambda: dialog.accept() if self._use_single_session() else None)
            actions.addWidget(single)
        layout.addLayout(actions)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        update_button = buttons.addButton("Apply", QDialogButtonBox.ButtonRole.AcceptRole)

        def update_count() -> None:
            epochs = table.selected_subepoch_paths()
            summary.setText(
                f"{len(table.selected_sessions())} / {len(table.paths())} sessions selected · "
                f"{len(epochs)} / {len(table.candidate_subepoch_paths())} epochs selected"
            )
            update_button.setEnabled(bool(epochs))

        table.itemChanged.connect(update_count)
        update_count()

        def apply_order() -> None:
            ordered_paths = table.paths()
            if len(ordered_paths) < 2:
                QMessageBox.warning(dialog, "Multi-day sessions", "Select at least two session folders.")
                return
            candidate_order = table.candidate_subepoch_paths()
            if len(candidate_order) != len(set(candidate_order)):
                QMessageBox.warning(dialog, "Subsessions", "Multiple recordings resolve to the same source epoch.")
                return
            selected_subepochs = table.selected_subepoch_paths()
            active_sessions = table.selected_sessions()
            if not selected_subepochs or not active_sessions:
                QMessageBox.warning(dialog, "Sorting selection", "Select at least one epoch for sorting.")
                return
            first_active = active_sessions[0]
            basepath_changed = (not self.basepath.text().strip() or
                                MultiDaySessionOrderTable._path_key(self.basepath.text())
                                != MultiDaySessionOrderTable._path_key(first_active))
            if (ordered_paths == self._multi_day_session_paths
                    and selected_subepochs == self._multi_day_selected_subepoch_paths
                    and candidate_order == self._multi_day_subepoch_order
                    and not basepath_changed and self.multi_day_name.text().strip()):
                dialog.accept()
                return
            if not self._approve_recording_change():
                return
            entering_multi_day = not self._multi_day_session_paths
            self._resume_paths = None
            self._clear_move_storage_override()
            if entering_multi_day or basepath_changed or set(ordered_paths) != set(self._multi_day_session_paths):
                self._reset_recording_bound_controls()
            self._set_multi_day_session_paths(ordered_paths, selected_subepoch_paths=selected_subepochs,
                                              active_sessions=active_sessions, subepoch_order=candidate_order)
            self.basepath.setText(first_active)
            self._accepted_basepath = self.basepath.text().strip()
            if basepath_changed:
                self._reset_behavior_discovery_state()
            if entering_multi_day or basepath_changed:
                self._xml_controls_key = None
                self.chanmap_path.clear()
                self._auto_load_existing_xml()
                self._auto_load_existing_chanmap()
            self._schedule_refresh()
            self._append_log(f"Selected {len(selected_subepochs)} multi-day epochs for sorting.\n")
            dialog.accept()

        update_button.clicked.connect(apply_order)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _use_single_session(self) -> bool:
        if not self._multi_day_session_paths or not self._approve_recording_change():
            return False
        self._resume_paths = None
        self._set_multi_day_session_paths([], selected_subepoch_paths=[])
        self._reset_recording_bound_controls()
        self.chanmap_path.clear()
        self._xml_controls_key = None
        self._auto_load_existing_xml()
        self._auto_load_existing_chanmap()
        self._schedule_refresh()
        return True

    def _browse_multi_days(self) -> None:
        paths = self._select_directories(
            "Select Basepaths for multi-day sorting (Shift selects a range)",
            self._basepath_parent(),
        )
        if not paths:
            return
        cleaned = list(dict.fromkeys(map(MultiDaySessionOrderTable._path_key, paths)))
        if len(cleaned) < 2:
            QMessageBox.warning(self, "Multi-day sessions", "Select at least two different session folders.")
            return
        self._edit_multi_day_sessions(cleaned)

    def _browse_local_session_to_resume(self) -> None:
        start = self.local_root.text().strip() or str(Path.cwd())
        path = self._select_directory(
            "Select local session output to resume",
            start,
        )
        if not path:
            return
        session_dir = Path(path).expanduser().resolve()
        recovered = self._read_in_order_dialog("Reading local session", lambda: load_local_session_resume(session_dir))
        if recovered is None:
            return

        if not self._approve_recording_change():
            return
        self._apply_settings(recovered.settings, preserve_missing_paths=True, resume_output=session_dir)
        self._clear_move_storage_override()
        if recovered.run_dir is not None:
            self._set_active_run(recovered.run_dir, session_dir=session_dir)
            self._request_run_reconcile()
            detail = f" and reconnected to Run {recovered.run_dir.name}"
        else:
            self._active_run_dir = None
            self._active_run_session_dir = None
            self._reset_persistent_progress_logs()
            self.execution_run_status.setText("No active Run")
            self.execution_run_status.setToolTip("")
            self._update_execution_progress({})
            self.force_stop.setEnabled(False)
            self._refresh_persistent_run_monitor()
            if recovered.metadata_source == "preprocess_run.yaml":
                detail = " from its completed Run record"
            else:
                detail = f" from {recovered.metadata_source} (legacy session; no persistent Run)"
        self._append_log(
            f"Loaded local session {session_dir}{detail}. No job was started or retried.\n"
        )
        if recovered.run_dir is not None:
            self.run_detail_tabs.setCurrentWidget(self.execution_progress_page)
        if recovered.metadata_source not in {"persistent_run", "preprocess_run.yaml"}:
            missing_postprocess = (
                " Legacy preprocessSession JSON does not record postprocessing settings."
                if recovered.metadata_source != "config/pipeline_gui.json" else ""
            )
            self._append_warning_log(
                "Legacy settings loaded with overwrite disabled. Review the settings before "
                "starting a new Run; existing outputs still require compatibility validation."
                f"{missing_postprocess}\n"
            )
        self._schedule_refresh()

    def _remember_local_work(self) -> None:
        text = self.local_root.text().strip()
        if self._refresh_suspended or not text:
            return
        try:
            atomic_write_text(_local_work_history_path(), str(_local_work_folder(text)))
        except (OSError, ValueError) as exc:
            self._append_warning_log(f"Local work was not remembered: {exc}\n")

    def _browse_local_root(self) -> None:
        path = self._select_directory("Select Local work (parent of session folders)", self.local_root.text() or str(Path.cwd()))
        if path:
            folder = Path(path)
            try:
                require_local(folder)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Local work", str(exc))
                return
            if folder.name == Path(self.basepath.text()).name and folder != Path(self.basepath.text()):
                if has_behavior_products(folder):
                    folder = folder.parent
                    self._append_log(f"Using the selected session's parent as Local work: {folder}\n")
            self.local_root.setText(str(folder))
            self._remember_local_work()
            self._clear_move_storage_override()
            if not self._behavior_active():
                self._auto_load_existing_chanmap()
            self._schedule_refresh()

    def _apply_environment_backend_default(
        self, capabilities: SlurmCapabilities
    ) -> None:
        if not self._environment_backend_default_pending:
            return
        self._environment_backend_default_pending = False
        requested = (
            RequestedBackend.SLURM
            if _has_slurm_server_commands(
                capabilities, require_sacct=True
            )
            else RequestedBackend.AUTO
        )
        index = self.execution_backend.findData(requested.value)
        self.execution_backend.setCurrentIndex(index if index >= 0 else 0)

    def _refresh_slurm_capabilities(self) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self._slurm_capabilities = detect_slurm_capabilities(timeout=3.0)
        finally:
            QApplication.restoreOverrideCursor()
        capabilities = self._slurm_capabilities
        assert capabilities is not None
        self._apply_environment_backend_default(capabilities)
        requested = RequestedBackend(
            str(self.execution_backend.currentData() or RequestedBackend.AUTO.value)
        )
        require_sacct = True
        if requested == RequestedBackend.LOCAL:
            detail = "Jobs will run on this computer."
        elif capabilities.usable(require_sacct=require_sacct):
            detail = "Slurm is available."
        elif requested == RequestedBackend.AUTO:
            detail = "Slurm is unavailable; Auto will run locally."
        else:
            detail = "Slurm is unavailable; submission will stop with an error."
        errors = "; ".join(capabilities.errors)
        self.execution_resolved.setText(detail)
        self.execution_resolved.setToolTip(errors)

    def _browse_persistent_run(self) -> None:
        start = self.local_root.text().strip() or str(Path.cwd())
        path = self._select_directory("Reopen persistent Run directory", start)
        if not path:
            return
        run_dir = Path(path).expanduser().resolve()
        if not (run_dir / "run.json").exists():
            QMessageBox.critical(self, "Invalid Run", f"run.json was not found in {run_dir}")
            return
        self._set_active_run(run_dir)
        self._request_run_reconcile()

    @staticmethod
    def _session_dir_for_run(run_dir: Path) -> Path | None:
        try:
            run = read_json(Path(run_dir) / "run.json")
            claim_text = str(run.get("session_claim_path") or "").strip()
            if claim_text:
                return Path(claim_text).expanduser().resolve().parent
            session_text = str(run.get("session_output_dir") or "").strip()
            return Path(session_text).expanduser().resolve() if session_text else None
        except Exception:
            return None

    def _run_selection_key(self):
        return (self.basepath.text().strip(), self.local_root.text().strip(),
                self.multi_day_name.text().strip(), tuple(self._multi_day_session_paths), self._resume_paths)

    def _persistent_cancel_target(self) -> tuple[Path, Path] | None:
        if (self.basepath.isModified() or self._basepath_dialog_open or self._recording_reconfirmation_required
                or self._selection_preview_state == "loading"):
            return None
        run_dir, run_session = self._active_run_dir, self._active_run_session_dir
        if run_dir is None or run_session is None:
            return None
        # Resolve again at the mutation boundary, regardless of the monitor's
        # cached selection. A missing session identity never authorizes a stop.
        if self._current_persistent_session_dir() != run_session or self._session_dir_for_run(run_dir) != run_session:
            return None
        return run_dir, run_session

    def _current_persistent_session_dir(self) -> Path | None:
        try:
            settings = self._collect_settings()
            return (
                Path(settings.local_output_dir).resolve()
                if settings.local_output_dir is not None
                else None
            )
        except Exception:
            return None

    def _check_run_action(
        self, output: Path | None, *, expected: tuple | None = None, stopping: bool = False,
    ) -> tuple | None:
        """Require the output owner to match the displayed and approved Run facts."""
        run_dir = None
        state = {}
        try:
            if output is not None:
                output = output.resolve()
                try:
                    claim = read_json(output / ".pipeline-active-run.json")
                except FileNotFoundError:
                    claim = {}
                if claim and claim.get("kind", "run") == "run":
                    run_dir = Path(claim["run_dir"]).expanduser().resolve()
                elif self._active_run_session_dir == output:
                    run_dir = self._active_run_dir
                if run_dir is not None:
                    if self._session_dir_for_run(run_dir) != output:
                        raise ValueError("The Run does not identify the selected output.")
                    state = read_progress_state(run_dir)
        except Exception as exc:
            QMessageBox.warning(self, "Run state unavailable", str(exc))
            self._refresh_persistent_run_monitor()
            return None

        identity = run_action_identity(state, stopping=stopping)
        current = output, run_dir, identity
        displayed = self._last_run_progress_state
        key = run_dir, self._run_selection_key()
        changed = (
            (expected is not None and current != expected)
            or (run_dir is not None and (
                self._active_run_dir != run_dir or self._active_run_session_dir != output
                or displayed is None or displayed[0] != key
                or run_action_identity(displayed[1], stopping=stopping) != identity
            ))
        )
        retrying = retry_attempt_pending(state)
        if changed or retrying:
            # Keep any in-flight read from restoring the view we just rejected.
            if run_dir is not None and output == self._current_persistent_session_dir():
                if run_dir != self._active_run_dir:
                    self._set_active_run(run_dir, session_dir=output)
                else:
                    self._cancel_run_monitor_read()
                    self._update_execution_progress({})
                    self.execution_run_status.setText(f"Checking Run · {run_dir.name}")
                    self.force_stop.setEnabled(False)
                    self.move_outputs.setEnabled(False)
                    self.browse_move_storage.setEnabled(False)
                    self._update_pipeline_run_buttons(persistent_active=True)
                    self._refresh_persistent_run_monitor()
            QMessageBox.warning(
                self, "Retry in progress" if retrying else "Run changed",
                "Wait for the Run display to update, then review the current target and try again.",
            )
            return None

        active = self._persistent_state_has_active_work(state)
        if not stopping and active:
            QMessageBox.warning(self, "Run active", "Wait for the Local/Slurm Run to finish.")
            return None
        return current if not stopping or active else None

    def _set_active_run(
        self, run_dir: Path, *, session_dir: Path | None = None
    ) -> None:
        self._active_run_dir = Path(run_dir).resolve()
        self._active_run_session_dir = (
            Path(session_dir).resolve()
            if session_dir is not None
            else self._session_dir_for_run(self._active_run_dir)
        )
        self._persistent_monitor_ticks = 0
        self._reset_persistent_progress_logs()
        self._clear_local_progress()
        self._update_execution_progress({})
        self.execution_run_status.setText(f"Checking Run · {self._active_run_dir.name}")
        self.execution_run_status.setToolTip(str(self._active_run_dir))
        self.force_stop.setEnabled(False)
        self._update_pipeline_run_buttons(persistent_active=True)
        self.move_outputs.setEnabled(False)
        self.browse_move_storage.setEnabled(False)
        self._run_monitor_timer.start()
        self._refresh_persistent_run_monitor()

    def _launch_persistent_controller(
        self, arguments: list[str], *, report_errors: bool = True
    ) -> bool:
        if self._active_run_dir is None:
            if report_errors:
                QMessageBox.information(self, "Persistent Run", "No persistent Run is selected.")
            return False
        command_args = [
            "-m",
            "src.execution.controller",
            "--run-dir",
            str(self._active_run_dir),
            *arguments,
        ]
        result = QProcess.startDetached(sys.executable, command_args, str(REPO_ROOT))
        started = bool(result[0]) if isinstance(result, tuple) else bool(result)
        if not started and report_errors:
            QMessageBox.critical(
                self,
                "Persistent Run",
                "Failed to start the detached Run controller.",
            )
        return started

    def _request_run_reconcile(self) -> None:
        if self._launch_persistent_controller(["--reconcile"]):
            QTimer.singleShot(750, self._refresh_persistent_run_monitor)

    def _request_run_resume(self) -> None:
        if self._launch_persistent_controller([]):
            self._append_log(f"Resume/submit requested for Run: {self._active_run_dir}\n")
            QTimer.singleShot(750, self._refresh_persistent_run_monitor)

    def _request_persistent_run_cancel(self) -> None:
        target = self._persistent_cancel_target()
        if target is None:
            return
        run_dir, session = target
        approved = self._check_run_action(session, stopping=True)
        if approved is None:
            return
        state = self._last_run_progress_state[1]
        jobs, waiting = force_stop_scope(state)
        if waiting or not jobs:
            waiting_text = ", ".join(f"{stage} Attempt {number}" for stage, number in waiting)
            detail = f"Waiting for a Job ID: {waiting_text}." if waiting_text else "No active Job is displayed."
            QMessageBox.information(self, "Force stop", f"{detail} Wait for the Run display to update.")
            return
        job_details = ", ".join(f"{stage} Attempt {number}: Job {job_id}" for stage, number, job_id in jobs)
        answer = QMessageBox.question(
            self,
            "Force stop",
            f"Stop {run_dir.name} for {session}? Cancel all active Local/Slurm jobs? "
            f"Active jobs: {job_details}. "
            "Logs will be kept. Incomplete preprocessing binary files will be "
            "removed after worker termination is confirmed.",
        )
        if answer != QMessageBox.StandardButton.Yes or self._persistent_cancel_target() != target:
            return
        if self._check_run_action(session, expected=approved, stopping=True) is None:
            return
        if self._launch_persistent_controller(["--cancel"]):
            self.force_stop.setEnabled(False)
            self._update_pipeline_run_buttons(persistent_active=True)
            self._append_log(f"Force stop requested for Run: {self._active_run_dir}\n")
            QTimer.singleShot(750, self._refresh_persistent_run_monitor)

    def _resource_settings_from_widgets(self, stage: StageName) -> StageResourceGuiSettings:
        widgets = self._resource_widgets[stage.value]
        return StageResourceGuiSettings(
            cpus=int(widgets["cpus"].value()),  # type: ignore[attr-defined]
            memory_mb=int(widgets["memory_gib"].value()) * 1024,  # type: ignore[attr-defined]
            walltime_minutes=None,
            gpu_count=1 if stage == StageName.SORTING else 0,
        )

    def _request_persistent_stage_cancel(self) -> None:
        target = self._persistent_cancel_target()
        if target is None:
            return
        try:
            state = RunStore(self._active_run_dir).derive_state()
        except Exception as exc:
            QMessageBox.critical(self, "Cancel Stage failed", str(exc))
            return
        candidates = [
            stage
            for stage in StageName
            if state["stages"][stage.value]["enabled"]
            and state["stages"][stage.value]["status"]
            not in {
                StageStatus.COMPLETED.value,
                StageStatus.FAILED.value,
                StageStatus.CANCELLED.value,
                StageStatus.SUPERSEDED.value,
            }
        ]
        if not candidates:
            QMessageBox.information(self, "Cancel Stage", "No active Stage can be cancelled.")
            return
        selected, accepted = QInputDialog.getItem(
            self,
            "Cancel Stage and downstream",
            "Stage",
            [stage.value for stage in candidates],
            0,
            False,
        )
        if not accepted:
            return
        answer = QMessageBox.question(
            self,
            "Cancel Stage",
            f"Cancel {selected} and all downstream Attempts? Logs and outputs will be kept.",
        )
        if answer != QMessageBox.StandardButton.Yes or self._persistent_cancel_target() != target:
            return
        if self._launch_persistent_controller(["--cancel-stage", str(selected)]):
            self._append_log(f"Cancellation requested from Stage {selected}.\n")
            QTimer.singleShot(750, self._refresh_persistent_run_monitor)

    def _request_persistent_stage_retry(self) -> None:
        if self._active_run_dir is None:
            return
        try:
            state_path = self._active_run_dir / "state.json"
            state = read_json(state_path) if state_path.exists() else RunStore(self._active_run_dir).derive_state()
        except Exception as exc:
            QMessageBox.critical(self, "Retry failed", str(exc))
            return
        retryable = {
            StageStatus.FAILED.value,
            StageStatus.CANCELLED.value,
            StageStatus.BLOCKED.value,
        }
        candidates = [
            stage
            for stage in StageName
            if state["stages"][stage.value]["enabled"]
            and state["stages"][stage.value]["status"] in retryable
        ]
        if not candidates:
            QMessageBox.information(
                self,
                "Retry",
                "No failed, cancelled, or blocked Stage is retryable. Lost/unknown Slurm "
                "Attempts require scheduler investigation to avoid duplicate execution.",
            )
            return
        labels = [stage.value for stage in candidates]
        selected, accepted = QInputDialog.getItem(
            self,
            "Retry Stage",
            "Stage",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        stage = StageName(selected)
        resource = self._resource_settings_from_widgets(stage).to_resource_spec()
        arguments = [
            "--retry",
            stage.value,
            "--cpus",
            str(resource.cpus),
            "--memory-mb",
            str(resource.memory_mb),
        ]
        if resource.walltime_minutes is None:
            arguments.append("--unlimited-walltime")
        else:
            arguments.extend(["--walltime-minutes", str(resource.walltime_minutes)])
        if self._launch_persistent_controller(arguments):
            walltime_text = (
                "partition default"
                if resource.walltime_minutes is None
                else f"{resource.walltime_minutes} min"
            )
            self._append_log(
                f"Retry requested for {stage.value} with CPU={resource.cpus}, "
                f"RAM={resource.memory_mb} MiB, walltime={walltime_text}.\n"
            )
            QTimer.singleShot(750, self._refresh_persistent_run_monitor)

    def _discover_active_persistent_run(self) -> Path | None:
        try:
            context = self._monitor_context
            session_dir = (context[1] if context is not None and context[0] == self._run_selection_key()
                           else self._current_persistent_session_dir())
            if session_dir is None:
                return None
            claim_path = Path(session_dir) / ".pipeline-active-run.json"
            if not claim_path.exists():
                return None
            claim = read_json(claim_path)
            if claim.get("kind", "run") != "run":
                return None
            run_dir = Path(str(claim.get("run_dir") or "")).expanduser().resolve()
            return run_dir if (run_dir / "run.json").exists() else None
        except Exception:
            return None

    @staticmethod
    def _human_stage_status(stage_view: dict[str, Any]) -> str:
        if not stage_view.get("enabled", False):
            return "Not requested"
        attempt = selected_attempt_view(stage_view) or {}
        status = MainWindow._display_stage_status(stage_view, attempt)
        if attempt.get("cancel_requested") and status in {
            StageStatus.PENDING.value,
            StageStatus.SUBMITTED.value,
            StageStatus.RUNNING.value,
        }:
            return "Stopping"
        observation = ((attempt.get("latest_observation") or {}).get("status") or {})
        reason = str(observation.get("reason") or "")
        if status == StageStatus.SUBMITTED.value and "dependency" in reason.lower():
            return "Waiting for previous Stage"
        labels = {
            StageStatus.PENDING.value: "Not started",
            StageStatus.SUBMITTED.value: "Queued",
            StageStatus.RUNNING.value: "Running",
            StageStatus.COMPLETED.value: "Completed",
            StageStatus.FAILED.value: "Failed",
            StageStatus.CANCELLED.value: "Cancelled",
            StageStatus.BLOCKED.value: "Blocked",
            StageStatus.LOST.value: "Status unknown",
            StageStatus.SUPERSEDED.value: "Preparing retry",
        }
        return labels.get(status, status.capitalize() or "Unknown")

    @staticmethod
    def _display_stage_status(stage_view: dict, attempt: dict) -> str:
        status = str(stage_view.get("status") or "unknown").lower()
        if status == StageStatus.SUBMITTED.value and attempt.get("started_at"):
            # An older queued backend observation must not hide worker start.
            return StageStatus.RUNNING.value
        return status

    def _cancel_run_monitor_read(self) -> None:
        self._run_monitor_read_timer.stop()
        if self._run_monitor_read is not None:
            self._run_monitor_read[1].cancel()
            self._run_monitor_read = None
        self._last_run_progress_state = None

    def _reset_persistent_progress_logs(self) -> None:
        self._cancel_run_monitor_read()
        self._persistent_log_cursors.clear()
        self._persistent_log_announced.clear()
        self._last_persistent_status_signature = ""
        self._preprocess_stdout = None
        self._reset_preprocess_log_progress()

    def _reset_preprocess_log_progress(self) -> None:
        self._preprocess_step_tail = b""
        self._preprocess_steps.clear()
        self._signal_progress = ""
        self._artifact_progress_tail = b""
        self._artifact_progress = None
        self._preprocess_log_pending = False
        self._artifact_log_pending = False
        self._artifact_scan_finished = False

    def _read_preprocess_steps(self, payload: bytes) -> None:
        lines = (self._preprocess_step_tail + payload).split(b"\n")
        tail = lines.pop()
        self._preprocess_step_tail = tail if len(tail) <= 4096 else b" "
        for line in lines:
            if line.startswith(b"[Signal] "):
                self._signal_progress = line[9:].decode(errors="replace").strip()
                continue
            if re.fullmatch(rb"Done\. Total artifacts detected: \d+\r?", line) and self._preprocess_steps:
                latest = self._preprocess_steps[next(reversed(self._preprocess_steps))][1]
                if latest.startswith("Run high-amplitude artifact removal"):
                    self._artifact_scan_finished = True
                continue
            match = re.fullmatch(rb"\[Step ([0-9]{1,9})/([0-9]{1,9})\][ \t]+(.+?)\r?", line)
            if match is None:
                continue
            index, total = int(match[1]), int(match[2])
            label = match[3].decode(errors="replace").strip()
            if not label or not 1 <= index <= total:
                continue
            if self._preprocess_steps:
                last_index = next(reversed(self._preprocess_steps))
                if index <= last_index or total != self._preprocess_steps[last_index][0]:
                    continue
            self._signal_progress = ""
            self._preprocess_steps[index] = (total, label)

    def _apply_persistent_progress_logs(self, state: dict, chunks: dict[Path, LogChunk]) -> None:
        step_stdout = None
        view = (state.get("stages") or {}).get(StageName.PREPROCESS.value) or {}
        attempt = selected_attempt_view(view) or {}
        number = int(attempt.get("attempt") or 0)
        if view.get("enabled") and number > 0 and not (attempt.get("result") or {}).get("adopted"):
            step_stdout = (self._active_run_dir / "stages" / StageName.PREPROCESS.value
                           / f"attempt-{number:03d}" / "stdout.log")
        if step_stdout != self._preprocess_stdout:
            self._preprocess_stdout = step_stdout
            self._reset_preprocess_log_progress()

        for path, chunk in chunks.items():
            self._persistent_log_cursors[path] = chunk.cursor
            if path == step_stdout:
                if chunk.reset:
                    self._reset_preprocess_log_progress()
                if chunk.skipped_prefix:
                    self._preprocess_step_tail = b" "
                self._preprocess_log_pending = not chunk.caught_up
                if chunk.payload:
                    self._read_preprocess_steps(chunk.payload)
            elif step_stdout is not None and path == step_stdout.with_name("stderr.log"):
                if chunk.reset:
                    self._artifact_progress = None
                if chunk.skipped_prefix or chunk.reset:
                    self._artifact_progress_tail = b" " if chunk.skipped_prefix else b""
                self._artifact_log_pending = not chunk.caught_up
                self._artifact_progress_tail, updates = artifact_progress_frames(
                    self._artifact_progress_tail + chunk.payload
                )
                for update in updates:
                    previous = self._artifact_progress
                    if previous is not None and (
                        (previous.phase == "Scanning chunks" and update.phase != previous.phase)
                        or (update.phase == previous.phase and update.current < previous.current)
                    ):
                        continue
                    self._artifact_progress = update
            if not chunk.payload:
                continue
            if path not in self._persistent_log_announced:
                self._persistent_log_announced.add(path)
                try:
                    label = str(path.relative_to(self._active_run_dir))
                except ValueError:
                    label = path.name
                self._queue_log(f"\n--- {label} ---\n")
            if chunk.skipped_prefix:
                self._queue_log(f"\n[Showing the log tail; {chunk.skipped_prefix:,} earlier bytes in {path.name}.]\n")
            text = chunk.payload.decode(errors="replace").replace("\b", "").replace("\r\n", "\n").replace("\r", "\n")
            # Keep the document's block bound effective even for logs without line breaks.
            if self.log.document().lastBlock().length() + len(self._log_buffer.rsplit("\n", 1)[-1]) > 4096:
                self._queue_log("\n")
            self._queue_log(re.sub(r"([^\n]{4096})(?=[^\n])", r"\1\n", text))

    @staticmethod
    def _execution_timestamp(value: Any) -> datetime | None:
        if not isinstance(value, str):
            return None
        try:
            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return timestamp if timestamp.tzinfo is not None else None

    @staticmethod
    def _execution_elapsed(start: datetime | None, end: datetime | None) -> str:
        if start is None or end is None or end < start:
            return "—"
        minutes, seconds = divmod(int((end - start).total_seconds()), 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _update_execution_progress(self, state: dict[str, Any]) -> list[str]:
        now = datetime.now(timezone.utc)
        starts: list[datetime] = []
        ends: list[datetime] = []
        missing_finish = False
        active_timing = False
        stages = state.get("stages") or {}
        status_parts = []
        last_step = next(reversed(self._preprocess_steps), None)
        step_text = "No preprocessing steps observed"
        phase_text = ""

        for stage in StageName:
            key = stage.value
            stage_view = stages.get(key) or {}
            enabled = bool(stage_view.get("enabled"))
            attempt = (selected_attempt_view(stage_view) or {}) if enabled else {}
            status = self._display_stage_status(stage_view, attempt) if enabled else None
            running = status == StageStatus.RUNNING.value
            adopted = status == StageStatus.COMPLETED.value and bool((attempt.get("result") or {}).get("adopted"))
            human_status = self._human_stage_status(stage_view) if state else "—"
            if adopted:
                human_status = "Reused"
            status_label = self.execution_stage_status_labels[key]
            status_label.setText(human_status)
            status_parts.append(f"{key}={human_status}")
            job_ids = ", ".join(str(job["job_id"]) for job in attempt.get("jobs", []) if job.get("job_id"))
            self.execution_stage_job_labels[key].setText(job_ids or "—")

            start = self._execution_timestamp(attempt.get("started_at")) if not adopted else None
            end = self._execution_timestamp(attempt.get("finished_at"))
            if running and end is None:
                end = now
                active_timing |= start is not None
            elapsed = self._execution_elapsed(start, end)
            self.execution_stage_time_labels[key].setText(elapsed)
            status_label.setToolTip(f"{human_status} · Elapsed {elapsed}")
            if start is not None:
                starts.append(start)
                if end is None or end < start:
                    missing_finish = True
                else:
                    ends.append(end)

            bar = self.execution_stage_progress_bars[key]
            bar.setToolTip("")
            count, value, label = 100, 0, "—"
            if status == StageStatus.COMPLETED.value:
                value, label = 100, "%p%"
            if stage is StageName.PREPROCESS and status == StageStatus.SUPERSEDED.value:
                step_text = "Waiting for replacement Attempt"
            elif stage is StageName.PREPROCESS and enabled:
                if self._preprocess_log_pending:
                    step_text = "Reading preprocessing log…"
                elif last_step is not None:
                    total, name = self._preprocess_steps[last_step]
                    heading = "Step" if running else "Last step"
                    step_text = f"{heading} {last_step}/{total} · {name}"
                    if running and self._signal_progress and name.startswith(("Write LFP", "Run state scoring")):
                        phase_text = self._signal_progress
                    if (self._artifact_progress is not None and not self._artifact_log_pending
                            and name.startswith("Run high-amplitude artifact removal")):
                        progress = self._artifact_progress
                        phase_text = (
                            f"{progress.phase}: {progress.current:,}/{progress.total:,} "
                            f"({100 * progress.current / progress.total:.1f}%)"
                            f" · {progress.elapsed} elapsed"
                        )
                        if self._artifact_scan_finished:
                            phase_text = f"Scan finished · Last update: {phase_text}"
                        elif running and not attempt.get("finished_at") and not attempt.get("cancel_requested") and progress.eta:
                            phase_text += f" · ETA {progress.eta}"
                    if status != StageStatus.COMPLETED.value:
                        count, value, label = total, last_step - 1, "%p%"
                        bar.setToolTip(f"{value}/{count} preprocessing steps completed. Artifact ETA is shown separately.")
                elif running:
                    step_text = "No recent preprocessing step in the log"
            if running and label == "—":
                count = 0
            bar.setRange(0, count)
            bar.setFormat(label)
            bar.setValue(value)

        self.execution_step_label.setText(step_text)
        self.execution_phase_label.setText(phase_text)
        self.execution_phase_label.setVisible(bool(phase_text))
        live_run = state.get("status") in {"pending", "submitted", "running"} and (active_timing or not missing_finish)
        total_elapsed = self._execution_elapsed(
            min(starts) if starts and (live_run or not missing_finish) else None,
            now if live_run else max(ends) if ends else None,
        )
        self.execution_total_time.setText(f"Elapsed {'—' if retry_attempt_pending(state) else total_elapsed}")
        return status_parts

    @staticmethod
    def _persistent_state_has_active_work(state: dict[str, Any]) -> bool:
        active = {
            StageStatus.PENDING.value,
            StageStatus.SUBMITTED.value,
            StageStatus.RUNNING.value,
        }
        for view in (state.get("stages") or {}).values():
            if bool(view.get("enabled")) and str(view.get("status")) in active:
                return True
            for attempt in view.get("attempts") or []:
                if not attempt.get("jobs"):
                    continue
                # These statuses require an immutable worker terminal fact or a
                # conclusive backend/cancellation fact. A stale non-terminal
                # observation must not keep the GUI locked after the worker has
                # already written failure.json. Superseded Attempts intentionally
                # do not get this shortcut because an older job may still be alive.
                if str(attempt.get("status") or "") in {
                    StageStatus.COMPLETED.value,
                    StageStatus.FAILED.value,
                    StageStatus.CANCELLED.value,
                }:
                    continue
                status = ((attempt.get("latest_observation") or {}).get("status") or {})
                terminal = bool(status.get("terminal", False))
                conclusive = terminal and (
                    status.get("successful") is not None
                    or str(status.get("state") or "").lower()
                    in {"cancelled", "canceled"}
                )
                if not conclusive:
                    return True
        return False

    def _update_pipeline_run_buttons(self, *, persistent_active: bool) -> None:
        legacy_running = (
            self._process is not None
            and self._process.state() != QProcess.ProcessState.NotRunning
        )
        enabled = (
            not persistent_active
            and not legacy_running
            and not self._phy_is_running()
            and not self._cell_explorer_is_running()
        )
        self.run_panel.setEnabled(enabled and self.lfp_analysis.process is None)

    def _refresh_persistent_run_monitor(self) -> None:
        if (self._local_job_active or self._closing or self._basepath_dialog_open or self.basepath.isModified()
                or self._recording_reconfirmation_required or self._selection_preview_state == "loading"):
            self.force_stop.setEnabled(False)
            return
        if self._pending_lfp_analysis:
            run_dir, request = self._pending_lfp_analysis
            if run_dir != self._active_run_dir or self._run_selection_key() != request[0]:
                self._pending_lfp_analysis = None
                self.lfp_analysis.show_status("LFP Analysis cancelled because the session changed.")
                self._append_warning_log("Session changed. Queued LFP Analysis cancelled.\n")
        context = self._monitor_context
        current_session = (context[1] if context is not None and context[0] == self._run_selection_key()
                           else self._current_persistent_session_dir())
        if (
            self._active_run_dir is not None
            and current_session is not None
            and self._active_run_session_dir is not None
            and current_session != self._active_run_session_dir
        ):
            discovered = self._discover_active_persistent_run()
            if discovered is not None:
                self._set_active_run(discovered, session_dir=current_session)
                self._append_log(
                    f"\n=== Reconnected to active Run: {discovered.name} ===\n"
                )
                return
            self._active_run_dir = None
            self._active_run_session_dir = None
            self._reset_persistent_progress_logs()
            self.execution_run_status.setText("No active Run for this session")
            self.execution_run_status.setToolTip("")
            self._update_execution_progress({})
            self.force_stop.setEnabled(False)
            legacy_running = (
                self._process is not None
                and self._process.state() != QProcess.ProcessState.NotRunning
            )
            self.move_outputs.setEnabled(not legacy_running)
            self.browse_move_storage.setEnabled(not legacy_running)
            self._update_pipeline_run_buttons(persistent_active=False)
            return
        if self._active_run_dir is None:
            discovered = self._discover_active_persistent_run()
            if discovered is None:
                self.execution_run_status.setText("No active Run")
                legacy_running = (
                    self._process is not None
                    and self._process.state() != QProcess.ProcessState.NotRunning
                )
                self.move_outputs.setEnabled(not legacy_running)
                self.browse_move_storage.setEnabled(not legacy_running)
                self._update_pipeline_run_buttons(persistent_active=False)
                return
            self._set_active_run(discovered, session_dir=current_session)
            self._append_log(f"\n=== Reconnected to active Run: {discovered.name} ===\n")
            return
        key = self._active_run_dir, self._run_selection_key()
        if self._last_run_progress_state is not None and self._last_run_progress_state[0] == key:
            self._update_execution_progress(self._last_run_progress_state[1])
        if self._run_monitor_read is not None:
            if self._run_monitor_read[0] == key:
                return
            self._cancel_run_monitor_read()
        run_dir = self._active_run_dir
        cursors = self._persistent_log_cursors.copy()
        self._run_monitor_read = key, start_background_read(lambda: read_run_progress(run_dir, cursors))
        self._run_monitor_read_timer.start()

    def _finish_run_monitor_read(self) -> None:
        if self._run_monitor_read is None:
            return
        key, future = self._run_monitor_read
        if not future.done():
            return
        self._run_monitor_read = None
        self._run_monitor_read_timer.stop()
        if (self._closing or self._basepath_dialog_open or self.basepath.isModified()
                or self._recording_reconfirmation_required or self._selection_preview_state == "loading"
                or key != (self._active_run_dir, self._run_selection_key())):
            return
        try:
            state, chunks = future.result()
        except Exception as exc:
            self._last_run_progress_state = None
            self.execution_run_status.setText(f"Run state error: {exc}")
            self._update_execution_progress({})
            self.force_stop.setEnabled(False)
            self.move_outputs.setEnabled(False)
            self.browse_move_storage.setEnabled(False)
            self._update_pipeline_run_buttons(persistent_active=True)
            return
        self._last_run_progress_state = key, state
        self._apply_persistent_progress_logs(state, chunks)
        self._display_run_progress(state)

    def _display_run_progress(self, state: dict) -> None:
        run_status = str(state.get("status") or "unknown")
        backend = str(state.get("resolved_backend") or "unknown")
        run_id = str(state.get("run_id") or self._active_run_dir.name)
        preparing_retry = retry_attempt_pending(state)
        status_parts = self._update_execution_progress(state)
        run_status_label = {
            "pending": "Not started",
            "submitted": "Queued",
            "running": "Running",
            "completed": "Completed",
            "failed": "Failed",
            "cancelled": "Cancelled",
            "lost": "Status unknown",
        }.get(run_status, run_status.capitalize())
        if preparing_retry:
            run_status_label = "Preparing retry"
        elif run_status in {"pending", "submitted", "running"}:
            if any(part.endswith("=Stopping") for part in status_parts):
                run_status_label = "Stopping"
            elif any(part.endswith("=Running") for part in status_parts):
                run_status_label = "Running"
        self.execution_run_status.setText(
            f"{run_status_label} on {backend.capitalize()} · {run_id}"
        )
        self.execution_run_status.setToolTip(str(self._active_run_dir))
        self._persistent_monitor_ticks += 1
        needs_backend_reconcile = any(
            attempt.get("jobs")
            and not (
                bool(
                    ((attempt.get("latest_observation") or {}).get("status") or {}).get(
                        "terminal", False
                    )
                )
                and (
                    ((attempt.get("latest_observation") or {}).get("status") or {}).get(
                        "successful"
                    )
                    is not None
                    or str(
                        ((attempt.get("latest_observation") or {}).get("status") or {}).get(
                            "state", ""
                        )
                    ).lower()
                    in {"cancelled", "canceled"}
                )
            )
            for stage_view in state.get("stages", {}).values()
            for attempt in stage_view.get("attempts", [])
        )
        if (
            backend == BackendName.SLURM.value
            and needs_backend_reconcile
            and self._persistent_monitor_ticks % 8 == 0
        ):
            self._launch_persistent_controller(["--reconcile"], report_errors=False)

        signature = f"{run_status_label}|{'|'.join(status_parts)}"
        if signature != self._last_persistent_status_signature:
            self._last_persistent_status_signature = signature
            self._append_log(
                f"[Run progress] {run_status_label}: " + ", ".join(status_parts) + "\n"
            )
        legacy_running = (
            self._process is not None
            and self._process.state() != QProcess.ProcessState.NotRunning
        )
        persistent_active = self._persistent_state_has_active_work(state)
        locked = preparing_retry or persistent_active
        self.force_stop.setEnabled(legacy_running or (persistent_active and not preparing_retry))
        self._update_pipeline_run_buttons(persistent_active=locked)
        self.move_outputs.setEnabled(not legacy_running and not locked)
        self.browse_move_storage.setEnabled(not legacy_running and not locked)
        if self._pending_lfp_analysis and not locked and run_status in {"completed", "failed", "cancelled", "lost"}:
            run_dir, request = self._pending_lfp_analysis
            self._pending_lfp_analysis = None
            self.lfp_analysis.show_status("")
            if run_dir == self._active_run_dir and run_status == "completed":
                QTimer.singleShot(0, lambda: self._finish_selected_analysis(run_dir, request))
            else:
                self._append_warning_log("LFP Analysis skipped because the selected Run did not complete.\n")

    def _browse_chanmap(self) -> None:
        path = self._select_open_file(
            "Select chanMap.mat",
            self._basepath_parent(),
            "MAT files (*.mat);;All files (*)",
        )
        if path and self._approve_recording_change():
            self._apply_chanmap_file_to_controls(Path(path))

    def _browse_postprocess_dat(self) -> None:
        path = self._select_open_file(
            "Select recording binary",
            self.post_dat_path.text() or self.basepath.text() or str(Path.cwd()),
            "Recording files (*.dat *.bin);;All files (*)",
        )
        if path:
            self.post_dat_path.setText(path)

    def _browse_sorting_folder(self) -> None:
        path = self._select_directory(
            "Select sorting folder",
            self.sorting_phy_folder.text() or self.local_root.text() or str(Path.cwd()),
        )
        if path:
            self.sorting_phy_folder.setText(path)

    def _open_phy(self) -> None:
        path = self._select_directory(
            "Open Phy sorting result",
            self.sorting_phy_folder.text() or self.local_root.text() or str(Path.cwd()),
        )
        if path:
            self._run_phy(Path(path).expanduser())

    def _browse_sorting_search_root(self) -> None:
        path = self._select_directory(
            "Select sorting search root",
            self.sorting_search_root.text() or self.local_root.text() or str(Path.cwd()),
        )
        if path:
            self.sorting_search_root.setText(path)

    def _behavior_paths(self) -> tuple[PipelineGuiSettings, Path, str, Path]:
        settings = self._collect_settings(resolve_recording=False)
        basepath = settings.basepath_path
        if basepath is None:
            raise ValueError("basepath is required.")
        basename = settings.basename
        if not basename:
            raise ValueError("basename cannot be resolved.")
        local_output = settings.local_output_dir
        if local_output is None:
            raise ValueError("local output directory cannot be resolved.")
        require_local(local_output)
        return settings, basepath, basename, local_output

    @staticmethod
    def _behavior_timeline(settings, basepath, basename, output):
        return prepare_behavior_timeline(
            basepath, output, basename, order=settings.subsession_order,
            exclusions=settings.subsession_exclusions, natural=settings.subsession_order_is_default,
        )

    def _sync_progress_panel(self):
        behavior = self._behavior_active()
        local = self.local_progress.selection == self._run_selection_key()
        if local and not behavior:
            self.progress_stack.setCurrentWidget(self.local_progress)
        else:
            self.progress_stack.setCurrentIndex(1 if behavior else 0)
        self.force_stop.setVisible(not behavior and not local)

    def _clear_local_progress(self):
        if self.local_progress.current is None:
            self.local_progress.selection = None
            self._sync_progress_panel()

    def _begin_local_progress(self, stages):
        report = self.local_progress.begin(self._run_selection_key(), stages)
        self._sync_progress_panel()
        self.run_detail_tabs.setCurrentWidget(self.execution_progress_page)
        return report

    def _run_local_job(self, title, operation, *, stages=()):
        """Keep viewer input live while the worker owns the current session."""
        from concurrent.futures import ThreadPoolExecutor

        if self._local_job_active or self.lfp_analysis.process is not None:
            raise RuntimeError("Local processing is already running.")
        behavior = self._behavior_active()
        controls = [self.main_splitter.widget(0), self.menuBar()]
        if behavior:
            controls.append(self.center_scroll_area)
        enabled = [widget for widget in controls if widget.isEnabled()]
        started = datetime.now(timezone.utc)
        loop = QEventLoop()
        timer = QTimer()
        self._local_job_active = True
        try:
            for widget in enabled:
                widget.setEnabled(False)
            if behavior:
                self.run_detail_tabs.setCurrentWidget(self.execution_progress_page)
            else:
                report = self._begin_local_progress(stages or ("Local work",))
                self.local_progress.update_stage(stages[0] if stages else "Local work", title)
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(operation, report) if stages else executor.submit(operation)

                def check_finished():
                    if behavior:
                        elapsed = self._execution_elapsed(started, datetime.now(timezone.utc))
                        self.behavior_summary.setText(f"{title} · {elapsed}")
                    if future.done():
                        loop.quit()

                timer.timeout.connect(check_finished)
                timer.start(100)
                if not future.done():
                    loop.exec()
                result = future.result()
        except Exception as exc:
            if not behavior:
                self.local_progress.finish("Failed", str(exc))
            raise
        else:
            if not behavior:
                if "LFP Analysis" in stages:
                    self.local_progress.drain()
                    self.local_progress.update_stage("LFP Analysis", "Checking detection inputs…")
                else:
                    self.local_progress.finish("Completed")
            return result
        finally:
            timer.stop()
            self._local_job_active = False
            for widget in enabled:
                widget.setEnabled(True)
            if not behavior and not stages:
                self._clear_local_progress()

    @staticmethod
    def _behavior_sync_label(selection: str) -> str:
        if selection == "auto":
            return "Auto detect"
        source, channel = selection.split(":")
        return f"Analog (ADC{channel})" if source == "adc" else f"Digital (TTL{int(channel) - 1})"

    def _camera_selection(self) -> str:
        if not self.behavior_sync_neural.isChecked():
            return "video"
        return str(self.behavior_camera_sync.currentData() or "auto")

    def _show_camera_details(self):
        visible = (self.behavior_tracking.isChecked() and self.behavior_sync_neural.isChecked()
                   and not self.behavior_sync_neural.isHidden())
        self._tracking_form.setRowVisible(self.camera_setup, visible)
        self._tracking_form.setRowVisible(self.behavior_ttl_tolerance, visible and not self._behavior_wildx)
        self._tracking_form.setRowVisible(self.behavior_camera_sync, visible and self.behavior_camera_sync.count() > 1)

    def _set_neural_time(self, enabled: bool) -> None:
        with QSignalBlocker(self.behavior_sync_neural):
            self.behavior_sync_neural.setChecked(enabled)
        self._show_camera_details()

    def _reset_camera_input(self, selection="auto"):
        selection = selection or "auto"
        if selection.startswith("ttl:"):
            selection = "digital:" + selection.split(":")[1]
        with QSignalBlocker(self.behavior_camera_sync):
            self.behavior_camera_sync.clear()
            self.behavior_camera_sync.addItem("Auto detect", "auto")
            if selection not in ("video", "auto"):
                self.behavior_camera_sync.addItem(self._behavior_sync_label(selection), selection)
                self.behavior_camera_sync.setCurrentIndex(1)
        self._set_neural_time(selection != "video")

    def _on_neural_time_toggled(self, enabled):
        self._infer_neural_time = False
        self._reset_camera_input("auto" if enabled else "video")
        if self._behavior_dlc_files and self._tracking_key is not None:
            key = self._tracking_selection()
            if key[:-2] == self._tracking_key[:-2] and key[-1] == self._tracking_key[-1]:
                self._tracking_key = key
        self._schedule_refresh()

    def _reset_behavior_progress(self):
        for label in self.behavior_states.values():
            label.setText(f"{label.accessibleName()} · —")
            label.setToolTip("")
        self.behavior_summary.setToolTip("")
        self.behavior_summary.setText("Select steps in Behavior, then run them.")

    def _behavior_stage(self, step, state, detail=""):
        label = self.behavior_states[step]
        label.setText(f"{label.accessibleName()} · {state}")
        label.setToolTip(detail)
        if detail:
            self._append_log(f"{label.accessibleName()} · {state} · {detail}\n")
        self.progress_stack.repaint()

    def _choose_camera_timing(self, item, matches, settings):
        name = item.folder_name
        preferred = settings.camera_sync_selection
        if preferred != "auto":
            matches = [m for m in matches if m.key == preferred]
        if not matches:
            raise ValueError(f"{name}: no matching camera signal. Check frame IDs, FPS and trigger gaps.")
        choices = {}
        for match in matches:
            if match.leading_extra:
                trims = ["first"]
            elif match.trigger_count == match.frame_count:
                trims = ["none"]
            else:
                trims = ["last", "first"]
            for trim in trims:
                if item.frame_range:
                    if trim == "first" and item.frame_range[0] != 0:
                        continue
                    if trim == "last" and item.frame_range[1] != item.camera_frames:
                        continue
                action = {"none": "Use first pulse for the first frame", "first": "Exclude first pulse",
                          "last": "Exclude last pulse"}[trim]
                choices[f"{match.label} · {action}"] = match, trim
        if not choices:
            raise ValueError(f"{name}: cannot discard a pulse inside a shared video.")
        match = matches[0]
        if (settings.lab_camera and len(matches) == 1 and preferred == "auto"
                and any(trim == match.lab_trim for _, trim in choices.values())):
            trim = match.lab_trim
            authority = "lab"
        else:
            counts = []
            for m in matches:
                raw = m.gpio["ticks"] if m.gpio is not None else m.timestamps * 1000
                counts.append(f"{m.label} · {m.frame_count:,} frames · {m.trigger_count:,} triggers\n"
                              f"First / last interval: {m.first_interval_ms:g} / {raw[-1] - raw[-2]:g} ms")
            dlg = QInputDialog(self)
            dlg.setWindowTitle("Confirm camera timing")
            dlg.setLabelText(name + "\n" + "\n".join(counts) +
                             "\nUse only a known correspondence. If a frame may be missing inside the video, skip Tracking.")
            dlg.setComboBoxItems(list(choices))
            dlg.setComboBoxEditable(False)
            dlg.setOkButtonText("Continue")
            dlg.setCancelButtonText("Skip Tracking")
            if not dlg.exec():
                raise ValueError("Camera timing not confirmed. Tracking was skipped.")
            match, trim = choices[dlg.textValue()]
            authority = "manual"
        self._append_log(f"{name} · {match.label} · {match.frame_count:,} frames · "
                         f"{match.trigger_count:,} triggers · {authority} · excluded pulse: {trim}\n")
        return CameraDecision(match.key, match.timing_stamp(), trim, authority)

    def _run_tracking(self, base, output, name, b):
        ratios = dict(self._require_behavior_calibration())
        point = self._require_behavior_primary_point()
        excluded = self._excluded_tracking_frames(point, b.likelihood)
        stamp = self._tracking_stamp
        decisions = None
        if b.camera_sync_selection != "video":
            def read_signals():
                # A new MergePoints file may qualify capture labels with segment names.
                sources = discover_dlc_files(base, output_dir=output, basename=name)
                current = tracking_source_stamp(sources)
                if len(current) != len(stamp) or any(
                    prev[1:] != curr[1:] or (prev[0] != curr[0] and not curr[0].startswith(prev[0] + "/segment_"))
                    for prev, curr in zip(stamp, current, strict=True)
                ):
                    raise ValueError("Camera recordings changed. Check files, frame ranges and order.")
                found = discover_camera_sync_candidates(
                    base, output_dir=output, basename=name, dlc_files=sources,
                    fallback_video_fps=b.fallback_video_fps, pulses_delta_range=b.pulses_delta_range,
                )
                return sources, current, found

            self._behavior_stage("Tracking", "Checking camera")
            sources, current, found = self._run_local_job("Checking camera triggers…", read_signals)
            names = {raw.folder_name: source.folder_name
                     for raw, source in zip(self._behavior_dlc_files, sources, strict=True)}
            ratios = {names[k]: v for k, v in ratios.items()}
            excluded = {names[k]: v for k, v in excluded.items()}
            decisions = {item.folder_name: self._choose_camera_timing(item, found[item.folder_name][1], b)
                         for item in sources}
            del found
            stamp = current
        self._behavior_stage("Tracking", "Processing")
        result = self._run_local_job("Processing tracking…", lambda: process_dlc_behavior(
            basepath=base, output_dir=output, basename=name, export_dir=output,
            primary_coords=b.primary_coords, primary_point=point, likelihood=b.likelihood,
            pulses_delta_range=b.pulses_delta_range, calibration_distance_cm=b.calibration_distance_cm,
            pixel_to_cm_ratios_by_folder=ratios, interpolate_gap_sec=b.interpolate_gap_sec,
            excluded_frame_ids=excluded, fallback_video_fps=b.fallback_video_fps,
            camera_decisions=decisions, expected_tracking=stamp,
            camera_sync_selection=b.camera_sync_selection, overwrite=b.overwrite,
        ))
        self._append_log(f"Tracking · {sum(map(len, excluded.values()))} excluded source frames\n")
        return result

    def _tracking_selection(self):
        return (self.basepath.text().strip(), self.local_root.text().strip(),
                tuple(self._subsession_order), tuple(self._subsession_exclusions),
                self.multi_day_name.text().strip(), self._camera_selection() == "video",
                self.behavior_overwrite.isChecked())

    def _auto_load_tracking(self, settings):
        if not settings.behavior.tracking or not settings.basepath.strip() or self.basepath.isModified():
            return
        key = self._tracking_selection()
        if key == self._tracking_key:
            return
        if self._tracking_key is not None:
            # Enabling overwrite for a loaded source must not reset edits.
            if self._behavior_dlc_files and key[:-1] == self._tracking_key[:-1] and self.behavior_overwrite.isChecked():
                self._tracking_key = key
                return
            self._reset_behavior_discovery_state(tracking_only=True)
        self._tracking_key = key
        self.tracking_source.setText("Reading saved tracking…")
        infer = self._infer_neural_time
        self._tracking_read = start_background_read(lambda: MainWindow._read_tracking_inputs(settings, infer))
        self._tracking_timer.start()

    @staticmethod
    def _read_tracking_inputs(settings, infer=True):
        base, name, output = settings.basepath_path, settings.basename, settings.local_output_dir
        if not base or not name or not output:
            raise ValueError("Select a recording and local working directory.")
        require_local(output)
        if not settings.behavior.overwrite:
            saved = _find_existing_mat(base, name, output, ".animal.behavior.mat")
            if saved is not None:
                result = load_saved_behavior(saved)
                sync = result.behavior.get("processinginfo", {}).get("synchronization", {})
                neural = (sync.get("clock") != "video" if infer
                          else settings.behavior.camera_sync_selection != "video")
                return result, [], [], [], False, None, neural, output
        # Inspect the confirmed order without creating a timeline, running a
        # clock fit or starting an external analysis when the tab is opened.
        selected = [p for p in settings.subsession_order if p not in settings.subsession_exclusions]
        neural = (default_neural_timing(base, output, name, selected) if infer
                  else settings.behavior.camera_sync_selection != "video")
        files = discover_dlc_files(
            base, output_dir=output, basename=name, preview_order=selected,
            video_only=not neural,
        )
        stamp = tracking_source_stamp(files)
        tables, frames = [], []
        for item in files:
            tables.append(load_tracking_rows(item))
            try:
                start = item.frame_range[0] if item.frame_range else 0
                frame, fps = load_video_preview(item.video_path, frame_index=start) if item.video_path else (None, None)
            except Exception as exc:
                frame, fps = str(exc), None
            frames.append((frame, fps))
        wildx = any(Path(p).name == "neuropixels_ap.dat" for p in selected) or any(
            (item.folder_path / "neuropixels_ap.dat").is_file() for item in files)
        return None, files, tables, frames, wildx, stamp, neural, output

    def _finish_tracking_read(self):
        pending = self._tracking_read
        if pending is None or not pending.done():
            return
        self._tracking_timer.stop()
        self._tracking_read = None
        if (self._closing or self._tracking_key != self._tracking_selection()
                or not self.behavior_tracking.isChecked() or self.basepath.isModified()):
            self._tracking_key = None
            return
        try:
            saved, files, tables, frames, wildx, stamp, neural, output = pending.result()
            self._behavior_wildx = wildx
            self._set_neural_time(neural)
            self._tracking_key = self._tracking_selection()
            if saved is not None:
                self._display_saved_behavior(saved, output)
                return
            if not files:
                self.tracking_source.setText("No DLC or KinoMorph tracking found.")
                return
            self._tracking_form.setRowVisible(self.behavior_fallback_fps, any(not fps for _, fps in frames))
            self._tracking_stamp = stamp
            self._populate_behavior_primary_points([dlc_point_names(t) for t in tables])
            self._behavior_dlc_files = list(files)
            self._clear_behavior_outlier_tabs(placeholder=False)
            for item, table, (frame, fps) in zip(files, tables, frames, strict=True):
                if isinstance(frame, str):
                    self._append_warning_log(f"Video background unavailable for {item.folder_name}: {frame}\n")
                    frame = None
                canvas = BehaviorTrackCanvas(table, fps, frame=frame, video=item.video_path,
                                             distance_cm=self._known_distance_cm)
                canvas.scaleChanged.connect(self._on_scale_changed)
                index = self.behavior_outlier_tabs.addTab(canvas, item.folder_name)
                source = "KinoMorph" if item.path.name.lower() == "keypoints.csv" else "DLC"
                # The discovery step keeps the original folder even for a local keypoint file.
                origin = "Storage" if item.path.parent == item.folder_path else "Local"
                label = item.path.name
                if len(label) > 30:
                    label = label[:12] + "…" + label[-16:]
                video = f"{frame.shape[1]} × {frame.shape[0]} px" if frame is not None else "No preview"
                rate = f"{fps:g} fps" if fps else "FPS unavailable"
                movie = f"Storage · {item.video_path}" if item.video_path else "Unavailable"
                details = f"{origin} · {source} · {item.path}\nVideo · {movie}\n{video} · {rate}"
                self.behavior_outlier_tabs.tabBar().setTabData(index, f"{origin} · {source} · {label}")
                self.behavior_outlier_tabs.setTabToolTip(index, details)
                self._append_log(details + "\n")
            self._show_tracking_source(self.behavior_outlier_tabs.currentIndex())
            self._update_tracking_scale()
        except Exception as exc:
            self._behavior_dlc_files = []
            self.tracking_source.setToolTip("")
            self.tracking_source.setText(f"Cannot load tracking · {exc}")
            self._append_warning_log(f"Tracking discovery failed: {exc}\n")

    def _show_tracking_source(self, index):
        tabs = self.behavior_outlier_tabs
        label = tabs.tabBar().tabData(index) if index >= 0 else None
        if label:
            self.tracking_source.setText(label)
            self.tracking_source.setToolTip(tabs.tabToolTip(index))

    def _display_saved_behavior(self, result, output):
        path = result.output_path
        origin = result_location(path, output)
        self.tracking_source.setText(f"{origin} · Saved trajectory")
        self.tracking_source.setToolTip(str(path))
        self._behavior_dlc_files = []
        self._tracking_stamp = None
        self._show_saved_tracks(result)
        sync = result.behavior.get("processinginfo", {}).get("synchronization", {})
        for field in self._tracking_edit_fields:
            self._tracking_form.setRowVisible(field, False)
        self._tracking_form.setRowVisible(self.behavior_fallback_fps, False)
        self._show_camera_details()
        basis = sync.get("clock", "unverified clock")
        self._append_log(f"Saved trajectory · {path} ({basis}). Enable overwrite to load source tracking.\n")
        warnings = []
        if sync.get("schema") != 1 or result.behavior.get("processinginfo", {}).get("producer") != "PreprocessPipeline":
            warnings.append("Saved clock is unverified. Check the original tracking.")
        elif basis == "neural_session_seconds":
            records = np.atleast_1d(sync.get("recordings", [])).flat
            unmapped = extrapolated = repeats = first = last = 0
            for record in records:
                unmapped += np.count_nonzero(~np.asarray(record["timeMapped"], dtype=bool))
                extrapolated += np.count_nonzero(record.get("timeExtrapolated", False))
                repeats += np.size(record.get("rejectedTriggerIndex", []))
                first += int(record.get("leadingExtra", False))
                last += int(record.get("terminalExtra", False))
            for number, description in (
                (unmapped, "unmapped frames excluded"), (extrapolated, "extrapolated frames included"),
                (repeats, "repeat triggers ignored"), (first, "initial trigger excluded" if first == 1 else "initial triggers excluded"),
                (last, "terminal trigger excluded" if last == 1 else "terminal triggers excluded"),
            ):
                if number:
                    warnings.append(f"{number:,} {description}")
        elif basis == "video":
            warnings.append("Video time only. No neural alignment.")
        else:
            warnings.append("Neural alignment is unverified.")
        self.timing_warning.setText("Camera timing warning\n" + "\n".join(warnings) if warnings else "")
        self.timing_warning.setVisible(bool(warnings))
        if warnings:
            self._append_warning_log(self.timing_warning.text() + "\n")
        self._behavior_stage("Tracking", "Saved with warnings" if warnings else "Saved", str(path))
        self.behavior_summary.setText(f"Showing saved tracking from {origin}.")
        self.behavior_summary.setToolTip(str(path))

    def _reset_behavior_discovery_state(self, *_args: Any, tracking_only=False) -> None:
        if self._refresh_suspended or not hasattr(self, "behavior_outlier_tabs"):
            return
        self._tracking_timer.stop()
        if self._tracking_read is not None:
            self._tracking_read.cancel()
            self._tracking_read = None
        self._tracking_key = None
        self._tracking_stamp = None
        self.tracking_source.setText("Select a basepath to load DLC or KinoMorph results.")
        self.tracking_source.setToolTip("")
        self.timing_warning.hide()
        self.timing_warning.clear()
        for field in self._tracking_edit_fields:
            self._tracking_form.setRowVisible(field, True)
        self._tracking_form.setRowVisible(self.behavior_fallback_fps, False)
        self.tracking_scale.setText("Not calibrated")
        if not tracking_only:
            self.behavior_views.reset()
            self.camera_setup.setCurrentIndex(0)
            self._reset_behavior_progress()
        self._behavior_wildx = False
        if not tracking_only:
            self._infer_neural_time = True
        self._reset_camera_input(self._camera_selection() if tracking_only else "auto")
        self._behavior_dlc_files = []
        self._clear_behavior_outlier_tabs()
        if not tracking_only:
            self.behavior_mode_tabs.setCurrentWidget(self.behavior_outlier_tabs)
        self._pixel_distance = 0.0
        with QSignalBlocker(self.behavior_primary_point):
            previous = self.behavior_primary_point.currentData() if tracking_only else None
            self.behavior_primary_point.clear()
            self.behavior_primary_point.addItem("Waiting for tracking data", "")
            if previous:
                self.behavior_primary_point.addItem(previous, previous)
                self.behavior_primary_point.setCurrentIndex(1)

    def _clear_behavior_outlier_tabs(self, *, placeholder=True):
        tabs = self.behavior_outlier_tabs
        with QSignalBlocker(tabs):
            while tabs.count():
                widget = tabs.widget(0)
                tabs.removeTab(0)
                widget.deleteLater()
            if placeholder:
                canvas = BehaviorTrackCanvas()
                canvas.show_message("Select a recording with DLC or KinoMorph tracking.")
                tabs.addTab(canvas, "Track")

    def _show_saved_tracks(self, result):
        self._clear_behavior_outlier_tabs(placeholder=False)
        positions = result.behavior["position"]
        x = np.asarray(positions["x"], dtype=np.float64).reshape(-1)
        y = np.asarray(positions["y"], dtype=np.float64).reshape(-1)
        if result.sub_session_mask is None:
            canvas = BehaviorTrackCanvas()
            canvas.set_processed_track(x, y)
            self.behavior_outlier_tabs.addTab(canvas, "Track")
            return
        for index, item in enumerate(result.dlc_files, start=1):
            rows = result.sub_session_mask == index
            if rows.any():
                canvas = BehaviorTrackCanvas()
                canvas.set_processed_track(x[rows], y[rows])
                self.behavior_outlier_tabs.addTab(canvas, item.folder_name)

    def _populate_behavior_primary_points(self, point_sets: list[list[str]]) -> None:
        previous = str(self.behavior_primary_point.currentData() or "")
        common = set.intersection(*(set(names) for names in point_sets))
        all_points = [name for name in point_sets[0] if name in common]
        if not all_points:
            raise ValueError("No shared tracking point across the selected recordings.")
        with QSignalBlocker(self.behavior_primary_point):
            self.behavior_primary_point.clear()
            self.behavior_primary_point.addItem("Select tracking point", "")
            for name in all_points:
                self.behavior_primary_point.addItem(name, name)
            selected = previous if previous in common else "Head"
            if selected not in common:
                matches = [name for name in all_points if name.casefold() == "head"]
                selected = matches[0] if len(matches) == 1 else ""
            self.behavior_primary_point.setCurrentIndex(self.behavior_primary_point.findData(selected))

    def _ensure_behavior_dlc_files_loaded(self):
        if self._tracking_read is not None or self._tracking_key != self._tracking_selection():
            raise ValueError("Waiting for tracking data. Check the selected recording.")
        if not self._behavior_dlc_files:
            raise ValueError(self.tracking_source.text())
        return self._behavior_dlc_files

    def _update_tracking_scale(self):
        if self.behavior_mode_tabs.currentWidget() is not self.behavior_outlier_tabs:
            return
        canvas = self.behavior_outlier_tabs.currentWidget()
        if not isinstance(canvas, BehaviorTrackCanvas) or canvas.table is None:
            return
        ratio = canvas.pixels_per_cm
        self.tracking_scale.setText(f"{ratio:.5g} px/cm" if ratio else "Not calibrated")
        canvas.show_source(self.behavior_primary_point.currentData(), self.behavior_likelihood.value(),
                           self.behavior_gap_sec.value(), self.behavior_fallback_fps.value())

    def _on_scale_changed(self):
        canvas = self.behavior_outlier_tabs.currentWidget()
        self._known_distance_cm = canvas.distance_cm
        self._pixel_distance = canvas.pixel_distance
        self._update_tracking_scale()
        self._schedule_refresh()

    def _require_behavior_calibration(self) -> dict[str, float]:
        files = self._ensure_behavior_dlc_files_loaded()
        ratios = {}
        for i, item in enumerate(files):
            canvas = self.behavior_outlier_tabs.widget(i)
            if not isinstance(canvas, BehaviorTrackCanvas) or canvas.table is None:
                raise ValueError("Reload source tracking before setting the scale.")
            if canvas._draft is not None or canvas.pixels_per_cm is None:
                self.behavior_mode_tabs.setCurrentWidget(self.behavior_outlier_tabs)
                self.behavior_outlier_tabs.setCurrentIndex(i)
                if canvas._draft is not None:
                    raise ValueError(f"Apply or cancel the scale measurement for {item.folder_name}.")
                raise ValueError(f"Use Set scale in Tracking to measure a known distance for {item.folder_name}.")
            ratios[item.folder_name] = canvas.pixels_per_cm
        return ratios

    def _require_behavior_primary_point(self) -> str:
        point = str(self.behavior_primary_point.currentData() or "").strip()
        if not point:
            raise ValueError("Select a tracking point before running behavior processing.")
        return point

    def _on_behavior_mode_tab_changed(self, index: int) -> None:
        if self.behavior_mode_tabs.widget(index) in (self.behavior_views.imu, self.behavior_views.sync):
            if not self.basepath.text().strip():
                self.behavior_views.reset()
                return
            try:
                _, base, name, output = self._behavior_paths()
                self.behavior_views.open(base, output, name)
            except (OSError, ValueError) as exc:
                self.behavior_views.reset(str(exc))

    def _excluded_tracking_frames(self, point, threshold):
        files = self._ensure_behavior_dlc_files_loaded()
        tabs = self.behavior_outlier_tabs
        if tabs.count() != len(files):
            raise ValueError("Tracking selection changed. Reload the original tracking.")
        excluded = {}
        for index, item in enumerate(files):
            canvas = tabs.widget(index)
            if canvas.table is None or tabs.tabText(index) != item.folder_name:
                raise ValueError("Tracking editor does not match the selected recording.")
            try:
                ids = canvas.excluded_frames(point, threshold)
            except ValueError as exc:
                self.behavior_mode_tabs.setCurrentWidget(self.behavior_outlier_tabs)
                tabs.setCurrentIndex(index)
                raise ValueError(f"{item.folder_name}: {exc}") from exc
            if ids.size:
                excluded[item.folder_name] = ids
        return excluded

    def _run_behavior_export(self) -> None:
        try:
            settings, basepath, basename, local_output = self._behavior_paths()
            b = settings.behavior
            if not (b.tracking or b.imu):
                raise ValueError(f"Select Tracking or {IMU_LABEL}.")
            if local_output.resolve() == basepath.resolve():
                raise ValueError("Select the original recording as Basepath and a separate Local work folder.")
        except Exception as exc:
            QMessageBox.warning(self, "Behavior", str(exc))
            return

        if b.overwrite and not self._confirm_local_overwrite(
            local_output, [label for enabled, label in ((b.tracking, "Tracking"), (b.imu, IMU_LABEL)) if enabled],
        ):
            return
        try:
            changes = OutputChanges.capture(local_output, basename, "Behavior", basepath)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Local behavior results", str(exc))
            return
        self.run_detail_tabs.setCurrentWidget(self.execution_progress_page)
        self.run_behavior.setEnabled(False)
        self._reset_behavior_progress()
        self.behavior_summary.setText("Processing selected steps…")
        self._append_log(f"Behavior destination: {local_output}\n")
        result = None
        imu_path = None
        errors = []
        try:
            saved = (_find_existing_mat(basepath, basename, local_output, ".animal.behavior.mat")
                     if b.tracking and not b.overwrite else None)
            tracking = b.tracking and (saved is None or bool(self._behavior_dlc_files))
            needs_clock = tracking and b.camera_sync_selection != "video"
            clock_ok = True
            if b.tracking and not tracking:
                self._behavior_stage("Tracking", "Existing file retained", str(saved))
            elif tracking:
                self._behavior_stage("Tracking", "Waiting")
            if b.imu:
                self._behavior_stage("IMU", "Waiting")
            if needs_clock or b.imu:
                self._behavior_stage("Timeline", "Checking")
                try:
                    timeline = self._run_local_job("Preparing recording boundaries…", lambda:
                        self._behavior_timeline(settings, basepath, basename, local_output))
                    self._behavior_stage("Timeline", "Ready" if timeline else "Single recording", str(timeline or ""))
                except Exception as exc:
                    clock_ok = False
                    self._behavior_stage("Timeline", "Failed", str(exc))
                    errors.append(f"Timeline: {exc}")
            if tracking and needs_clock and not clock_ok:
                self._behavior_stage("Tracking", "No timeline")
            elif tracking:
                try:
                    result = self._run_tracking(basepath, local_output, basename, b)
                    self._behavior_stage("Tracking", "Saved")
                    for note in (*result.warnings, *result.behavior.get("notes", ())):
                        self._append_log(f"Tracking · {note}\n")
                except Exception as exc:
                    self._behavior_stage("Tracking", "Needs review", str(exc))
                    errors.append(f"Tracking: {exc}")

            if b.imu and not clock_ok:
                self._behavior_stage("IMU", "No timeline")
            elif b.imu:
                self._behavior_stage("IMU", "Processing")
                try:
                    imu_path, notes = self._run_local_job(f"Processing {IMU_LABEL}…", lambda: export_imu(
                        basepath, local_output, basename, export_dir=local_output,
                        overwrite=b.overwrite, fusion=b.fusion,
                    ))
                    self._behavior_stage("IMU", "Complete", str(imu_path))
                    for note in notes:
                        self._append_log(f"{IMU_LABEL} · {note}\n")
                except Exception as exc:
                    self._behavior_stage("IMU", "Failed", str(exc))
                    errors.append(f"{IMU_LABEL}: {exc}")

            saved_local = {
                path.name for path in (result.output_path if result is not None else None, imu_path)
                if path is not None and path.parent.resolve() == local_output.resolve()
            }
            changes.save(completed=saved_local)
            if result is not None:
                # Publish the processed track in place of the editable video preview.
                with QSignalBlocker(self.behavior_overwrite):
                    self.behavior_overwrite.setChecked(False)
                self._tracking_key = self._tracking_selection()
                self._display_saved_behavior(result, local_output)
                self.behavior_mode_tabs.setCurrentWidget(self.behavior_outlier_tabs)
            if result is not None or imu_path is not None:
                self.behavior_views.reset()
                if imu_path is not None and result is None:
                    self.behavior_mode_tabs.setCurrentWidget(self.behavior_views.imu)
                if self.behavior_views.request is None:
                    self.behavior_views.open(basepath, local_output, basename)
        except Exception as exc:
            errors.append(f"Could not refresh saved results: {exc}")
        finally:
            self.run_behavior.setEnabled(True)
        if errors:
            self.behavior_summary.setText("\n".join(errors))
            self._append_warning_log("\n".join(errors) + "\n")
        else:
            self.behavior_summary.setToolTip(str(local_output))
            self.behavior_summary.setText(f"Finished · {basename}")

    def _load_config(self) -> None:
        path = self._select_open_file(
            "Load settings",
            str(CONFIG_DIR),
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return
        try:
            config_path = Path(path)
            settings = PipelineGuiSettings.load(config_path)
            output = self._prepare_config_settings(settings)
            if not self._approve_recording_change():
                return
            self._apply_config_settings(settings, config_path, output=output)
            self._append_log(f"Loaded config: {path}\n")
        except Exception as exc:
            QMessageBox.critical(self, "Load config failed", str(exc))

    def _save_config(self) -> None:
        path = self._select_save_file(
            "Save GUI config",
            str(Path.cwd() / "preprocess_gui_config.json"),
            "JSON files (*.json);;All files (*)",
        )
        if not path:
            return
        try:
            self._collect_settings().save(Path(path))
            self._append_log(f"Saved config: {path}\n")
        except Exception as exc:
            QMessageBox.critical(self, "Save config failed", str(exc))

    def _load_default_config(self) -> None:
        try:
            current = self._collect_settings()
            loaded = _load_default_settings()
            loaded.basepath = current.basepath
            loaded.local_root = current.local_root
            loaded.xml_path = current.xml_path
            loaded.multi_day_enabled = current.multi_day_enabled
            loaded.multi_day_session_paths = list(current.multi_day_session_paths)
            loaded.multi_day_selected_subepoch_paths = list(current.multi_day_selected_subepoch_paths)
            loaded.multi_day_subepoch_order = list(current.multi_day_subepoch_order)
            loaded.multi_day_name = current.multi_day_name
            loaded.subsession_order = list(current.subsession_order)
            loaded.subsession_exclusions = list(current.subsession_exclusions)
            loaded.subsession_order_is_default = current.subsession_order_is_default
            loaded.chanmap_path = current.chanmap_path
            loaded.postprocess.sorting_phy_folder = current.postprocess.sorting_phy_folder
            loaded.postprocess.sorting_search_root = current.postprocess.sorting_search_root
            loaded.postprocess.astersort_labels = list(current.postprocess.astersort_labels)
            loaded.postprocess.cell_explorer_sorting_folders = list(
                current.postprocess.cell_explorer_sorting_folders
            )
            if not self._approve_recording_change():
                return
            self._apply_config_settings(loaded, DEFAULT_CONFIG_PATH)
            self._append_log(f"Loaded default config: {DEFAULT_CONFIG_PATH}\n")
        except Exception as exc:
            QMessageBox.critical(self, "Load default config failed", str(exc))

    def _save_default_config(self) -> None:
        try:
            saved = _save_default_settings(self._collect_settings())
            self._append_log(f"Saved default config: {saved}\n")
        except Exception as exc:
            QMessageBox.critical(self, "Save default config failed", str(exc))

    def _sorter_changed(self, sorter: str) -> None:
        path, config = SORTER_DEFAULTS.get(sorter, ("", ""))
        self.sorter_path.setText(path)
        self.sorter_config_path.setText(config)
        self._update_sorter_enabled()
        self._schedule_refresh()

    @staticmethod
    def _resolve_repo_path(text: str) -> Path:
        path = Path(text).expanduser()
        if not path.is_absolute():
            return resolve_project_path(path, root=REPO_ROOT)
        return path.resolve()

    def _current_sorter_config_path(self) -> Path | None:
        text = self.sorter_config_path.text().strip()
        if not text:
            _path, config = SORTER_DEFAULTS.get(self.sorter.currentText(), ("", ""))
            text = config
        return self._resolve_repo_path(text) if text else None

    def _current_sorter_defaults(self) -> tuple[str, str]:
        return SORTER_DEFAULTS.get(self.sorter.currentText(), ("", ""))

    def _open_sorter_config(self) -> None:
        try:
            settings = self._collect_settings()
            path = prepare_session_sorter_config(
                settings, missing_source_default=self._current_sorter_defaults()[1]
            )
            if path is not None:
                self.sorter_config_path.setText(str(path))
        except Exception as exc:
            QMessageBox.warning(self, "Open config", str(exc))
            return
        if path is None:
            QMessageBox.information(self, "Open config", "No sorter config is selected.")
            return
        if not path.exists():
            QMessageBox.warning(self, "Open config", f"Sorter config not found:\n{path}")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.information(self, "Open config", f"Open this file manually:\n{path}")

    def _update_sorter_enabled(self) -> None:
        enabled = self.sorter.currentText() != "disabled"
        for widget in [
            self.sorter_partition_mode,
            self.sorter_path,
            self.sorter_config_path,
            self.open_sorter_config,
            self.matlab_path,
        ]:
            widget.setEnabled(enabled)

    def _collect_settings(self, *, resolve_recording: bool = True) -> PipelineGuiSettings:
        self._normalize_worker_fields()
        # Validate even while the user is editing an incomplete comma-separated list.
        parse_int_list(self.reject_channels.text())
        noise_thresholds: dict[str, float] = {}
        for key, field in self.noise_threshold_fields.items():
            text = field.text().strip()
            if text:
                noise_thresholds[key] = float(text)
        preprocess = PreprocessGuiSettings(
            sorter_path=self.sorter_path.text().strip() or self._current_sorter_defaults()[0],
            sorter_config_path=self.sorter_config_path.text().strip() or self._current_sorter_defaults()[1],
            analog_inputs=self.analog_inputs.isChecked(),
            digital_inputs=self.digital_inputs.isChecked(),
            save_raw=self.save_raw.isChecked(),
            save_concatenated_dat=self.save_concatenated_dat.isChecked(),
            do_preprocess=self.do_preprocess.isChecked(),
            bandpass_min_hz=self.bandpass_min.value(),
            bandpass_max_hz=self.bandpass_max.value(),
            reference=self.reference.currentText(),
            local_radius_um=parse_float_pair(self.local_radius.text(), default=(20.0, 200.0)),
            make_lfp=self.make_lfp.isChecked(),
            lfp_fs=self.lfp_fs.value(),
            state_score=self.state_score.isChecked(),
            sw_channels=parse_int_list(self.sw_channels.text()),
            theta_channels=parse_int_list(self.theta_channels.text()),
            state_ignore_manual=self.state_ignore_manual.isChecked(),
            state_save_lfp_mat=self.state_save_lfp_mat.isChecked(),
            state_sticky_trigger=self.state_sticky_trigger.isChecked(),
            state_winparms=(self.state_window_sec.value(), self.state_smoothfact.value()),
            emg_th_alpha=self.emg_th_alpha.value(),
            useEMG_NREM=self.useEMG_NREM.isChecked(),
            state_min_state_length=self.state_min_state_length.value(),
            state_microarousal_sec=self.state_microarousal_sec.value(),
            state_block_wake_to_rem=self.state_block_wake_to_rem.isChecked(),
            remove_ttl_artifacts=self.remove_ttl_artifacts.isChecked(),
            artifact_ttl_group_mode=self.ttl_group.currentText(),
            artifact_ttl_channel=self.ttl_channel.value(),
            artifact_ttl_include_offset=self.ttl_include_offset.isChecked(),
            artifact_ttl_ms_before=self.ttl_before.value(),
            artifact_ttl_ms_after=self.ttl_after.value(),
            artifact_ttl_mode=self.ttl_mode.currentText(),
            remove_highamp_artifacts=self.remove_highamp_artifacts.isChecked(),
            artifact_highamp_group_mode=self.highamp_group.currentText(),
            highamp_threshold_sigma=self.highamp_sigma.value(),
            highamp_dead_time_ms=self.highamp_dead_time.value(),
            highamp_ms_before=self.highamp_before.value(),
            highamp_ms_after=self.highamp_after.value(),
            highamp_mode=self.highamp_mode.currentText(),
            highamp_merge_intervals=self.highamp_merge_intervals.isChecked(),
            reject_channels=sorted(self._manual_reject_channels) if self.basepath.text().strip() == self._manual_bad_basepath else [],
            probe_assignments=list(self._saved_probe_assignments),
            run_sorter=self.run_sorter.isChecked(),
            sorter=self.sorter.currentText(),
            sorter_partition_mode=str(self.sorter_partition_mode.currentData() or "all"),
            matlab_path="",
            preprocess_worker_count=normalize_worker_count(self.preprocess_worker_count.value()),
            sorter_worker_count=normalize_worker_count(self.sorter_worker_count.value()),
            overwrite=self.overwrite_local.isChecked(),
        )
        camera = self._camera_selection()
        behavior = BehaviorGuiSettings(
            enabled=self.behavior_enabled.isChecked(),
            tracking=self.behavior_tracking.isChecked(),
            imu=self.behavior_imu.isChecked(),
            fusion=self.behavior_imu.isChecked() and self.behavior_fusion.isChecked(),
            lab_camera=bool(self.camera_setup.currentData()),
            primary_coords=self.behavior_primary_coords.value(),
            primary_point=str(self.behavior_primary_point.currentData() or ""),
            likelihood=self.behavior_likelihood.value(),
            pulses_delta_range=self.behavior_ttl_tolerance.value(),
            calibration_distance_cm=self._known_distance_cm,
            calibration_pixel_distance=self._pixel_distance,
            interpolate_gap_sec=self.behavior_gap_sec.value(),
            fallback_video_fps=self.behavior_fallback_fps.value(),
            camera_sync_selection=camera,
            camera_adc_channel=int(camera.split(":")[1]) if camera.startswith("adc:") else 0,
            clean_tracker_jumps=self.behavior_clean_jumps.isChecked(),
            overwrite=self.behavior_overwrite.isChecked(),
        )
        postprocess = PostprocessGuiSettings(
            sorting_phy_folder=self.sorting_phy_folder.text().strip(),
            sorting_search_root=self.sorting_search_root.text().strip(),
            dat_path=self.post_dat_path.text().strip(),
            cell_explorer_sorting_folders=list(self._cell_explorer_sorting_folders),
            astersort_labels=list(self._aster_labels),
            apply_preprocess=self.post_apply_preprocess.isChecked(),
            exclude_cluster_groups=[g.strip() for g in self.exclude_groups.text().split(",") if g.strip()],
            duplicate_censored_period_ms=self.duplicate_censored.value(),
            merge_censor_ms=self.merge_censor.value(),
            duplicate_threshold=self.duplicate_threshold.value(),
            merge_min_spikes=self.merge_min_spikes.value(),
            merge_corr_diff_thresh=self.merge_corr.value(),
            merge_template_diff_thresh=self.merge_template.value(),
            split_contamination=self.split_contamination.value(),
            split_threshold_mode=self.split_threshold_mode.currentText(),
            split_wf_threshold=self.split_wf_threshold.value(),
            split_wf_n_chans=self.split_wf_n_chans.value(),
            split_amp_mad_scale=self.split_amp_mad_scale.value(),
            skip_pc_metrics=self.skip_pc_metrics.isChecked(),
            noise_label_only=self.noise_label_only.isChecked(),
            noise_thresholds=noise_thresholds,
            overwrite=self.overwrite_local.isChecked(),
            worker_count=normalize_worker_count(self.post_worker_count.value()),
        )
        basepath_text = self.basepath.text().strip()
        basename = (
            self.multi_day_name.text().strip()
            if self._multi_day_session_paths and self.multi_day_name.text().strip()
            else (Path(basepath_text).name if basepath_text else "")
        )
        local_root_text = self.local_root.text().strip() or str(REPO_ROOT / "preprocess_tmp")
        execution = ExecutionGuiSettings(
            requested_backend=str(
                self.execution_backend.currentData() or RequestedBackend.AUTO.value
            ),
            workspace=str(Path(local_root_text).expanduser().resolve()) if resolve_recording else local_root_text,
            matlab_path="",
            shared_workspace_acknowledged=False,
            require_sacct=True,
            preprocess=self._resource_settings_from_widgets(StageName.PREPROCESS),
            sorting=self._resource_settings_from_widgets(StageName.SORTING),
            postprocess=self._resource_settings_from_widgets(StageName.POSTPROCESS),
        )
        settings = PipelineGuiSettings(
            lfp_detection_targets=[role for role, field in self.lfp_detection_targets.items() if field.isChecked()],
            basepath=self.basepath.text().strip(),
            local_root=self.local_root.text().strip(),
            xml_path=self.xml_path.text().strip(),
            chanmap_path=self.chanmap_path.text().strip(),
            multi_day_enabled=bool(self._multi_day_session_paths),
            multi_day_session_paths=list(self._multi_day_session_paths),
            multi_day_selected_subepoch_paths=list(self._multi_day_selected_subepoch_paths),
            multi_day_subepoch_order=list(self._multi_day_subepoch_order),
            multi_day_name=self.multi_day_name.text().strip(),
            subsession_order=[] if self._multi_day_session_paths else list(self._subsession_order),
            subsession_exclusions=[] if self._multi_day_session_paths else list(self._subsession_exclusions),
            subsession_order_is_default=not self._multi_day_session_paths and self._subsession_order_is_default,
            preprocess=preprocess,
            behavior=behavior,
            postprocess=postprocess,
            execution=execution,
        )
        if self._resume_paths and self._resume_paths[:2] == (self.basepath.text(), self.local_root.text()):
            _, _, output, original = self._resume_paths
            settings.existing_session_dir = str(output)
            settings.source_basepath = str(original or "")
        elif resolve_recording and not self._behavior_active():
            if self._preview_session_paths is not None and self._preview_session_paths[0] == settings.basepath:
                _, settings.existing_session_dir, settings.source_basepath = self._preview_session_paths
            else:
                resolve_existing_session_settings(settings)
        if not resolve_recording or self._behavior_active():
            return settings
        preview_ready = self._preview_session_paths is not None
        viewer = self._primary_recording_viewer if preview_ready else self._viewer_for_settings(settings)
        if (viewer is not None and viewer.recording.pipeline_channel_ids is not None
                and (not preview_ready or self._recording_root(settings) in (
                    viewer.recording.basepath, getattr(viewer.recording, "segmented_preview_output", None),
                ))
                and (preview_ready or self._viewer_metadata_matches(settings, viewer))):
            inactive = set(settings.preprocess.reject_channels) - set(viewer.recording.pipeline_channel_ids)
            settings.preprocess.reject_channels = sorted(inactive | viewer.recording.pipeline_bad_from_viewer(viewer.pipeline_manual_bad))
        return settings

    @staticmethod
    def _prepare_config_settings(settings: PipelineGuiSettings) -> Path | None:
        settings.validate()
        # Resolve paths that the widget setters need before discarding the old preview.
        for paths in (settings.multi_day_selected_subepoch_paths, settings.postprocess.cell_explorer_sorting_folders):
            paths[:] = [str(Path(path.strip()).expanduser().resolve()) for path in paths if path.strip()]
        if settings.xml_path and not Path(settings.xml_path.strip()).expanduser().exists():
            settings.xml_path = ""
        output = verify_config_output(settings)
        if output is not None:
            settings.local_root = str(output.parent)
            if (not settings.multi_day_enabled and settings.source_basepath
                    and settings.basepath_path.resolve() == output):
                settings.basepath = settings.source_basepath
        return output

    def _apply_config_settings(
        self, settings: PipelineGuiSettings, config_path: Path, *, output: Path | None = None,
    ) -> None:
        self._environment_backend_default_pending = not _default_config_has_backend_choice(
            config_path
        )
        self._apply_settings(settings, resume_output=output, explicit_output=output is not None)
        if self._slurm_capabilities is not None:
            self._apply_environment_backend_default(self._slurm_capabilities)

    def _apply_settings(
        self,
        settings: PipelineGuiSettings,
        *,
        preserve_missing_paths: bool = False,
        resume_output: Path | None = None,
        explicit_output: bool = False,
    ) -> None:
        self._reset_behavior_discovery_state()
        self._move_storage_override = None
        self._move_source_snapshot = None
        self._move_original_settings = None
        self._resume_paths = None
        self._explicit_config_output = explicit_output
        self._np_controls_key = None
        self._auto_basepath_metadata = False
        self._selection_preview_state = "loading"
        self._confirmed_preview = None
        self._confirmed_input = None
        self._recording_reconfirmation_required = False
        self._refresh_suspended = True
        try:
            self.basepath.setText(settings.basepath)
            self._accepted_basepath = self.basepath.text().strip()
            for role, checkbox in self.lfp_detection_targets.items():
                checkbox.setChecked(role in settings.lfp_detection_targets)
            self.local_root.setText(settings.local_root or str(settings.local_root_path))
            xml_text = settings.xml_path.strip()
            if (
                xml_text
                and not preserve_missing_paths
                and not Path(xml_text).expanduser().exists()
            ):
                xml_text = ""
            self.xml_path.setText(xml_text)
            self._set_multi_day_session_paths(
                list(settings.multi_day_session_paths),
                selected_subepoch_paths=list(settings.multi_day_selected_subepoch_paths),
                loaded_name=settings.multi_day_name, subepoch_order=settings.multi_day_subepoch_order,
            )
            self._set_subsession_order(
                settings.subsession_order if not settings.multi_day_enabled else [],
                settings.subsession_exclusions if not settings.multi_day_enabled else [],
                not settings.multi_day_enabled and settings.subsession_order_is_default,
            )
            self.chanmap_path.setText(settings.chanmap_path)
            p = settings.preprocess
            self.analog_inputs.setChecked(p.analog_inputs)
            self.digital_inputs.setChecked(p.digital_inputs)
            self.save_raw.setChecked(p.save_raw)
            self.save_concatenated_dat.setChecked(p.save_concatenated_dat)
            self.do_preprocess.setChecked(p.do_preprocess)
            self.bandpass_min.setValue(p.bandpass_min_hz)
            self.bandpass_max.setValue(p.bandpass_max_hz)
            self.reference.setCurrentText(p.reference)
            self.local_radius.setText(f"{p.local_radius_um[0]}, {p.local_radius_um[1]}")
            self.make_lfp.setChecked(p.make_lfp)
            self.lfp_fs.setValue(p.lfp_fs)
            self.state_score.setChecked(p.state_score)
            self.sw_channels.setText(", ".join(str(v) for v in p.sw_channels))
            self.theta_channels.setText(", ".join(str(v) for v in p.theta_channels))
            self.state_ignore_manual.setChecked(p.state_ignore_manual)
            self.state_save_lfp_mat.setChecked(p.state_save_lfp_mat)
            self.state_sticky_trigger.setChecked(p.state_sticky_trigger)
            self.state_window_sec.setValue(p.state_winparms[0])
            self.state_smoothfact.setValue(p.state_winparms[1])
            self.emg_th_alpha.setValue(p.emg_th_alpha)
            self.useEMG_NREM.setChecked(p.useEMG_NREM)
            self.state_min_state_length.setValue(p.state_min_state_length)
            self.state_microarousal_sec.setValue(p.state_microarousal_sec)
            self.state_block_wake_to_rem.setChecked(p.state_block_wake_to_rem)
            self.remove_ttl_artifacts.setChecked(p.remove_ttl_artifacts and p.artifact_ttl_group_mode != "none")
            self.ttl_group.setCurrentText("all" if p.artifact_ttl_group_mode == "none" else p.artifact_ttl_group_mode)
            self.ttl_channel.setValue(p.artifact_ttl_channel)
            self.ttl_include_offset.setChecked(p.artifact_ttl_include_offset)
            self.ttl_before.setValue(p.artifact_ttl_ms_before)
            self.ttl_after.setValue(p.artifact_ttl_ms_after)
            self.ttl_mode.setCurrentText(p.artifact_ttl_mode)
            self.remove_highamp_artifacts.setChecked(
                p.remove_highamp_artifacts and p.artifact_highamp_group_mode != "none"
            )
            self.highamp_group.setCurrentText(
                "shank" if p.artifact_highamp_group_mode == "none" else p.artifact_highamp_group_mode
            )
            self.highamp_sigma.setValue(p.highamp_threshold_sigma)
            self.highamp_dead_time.setValue(p.highamp_dead_time_ms)
            self.highamp_before.setValue(p.highamp_ms_before)
            self.highamp_after.setValue(p.highamp_ms_after)
            self.highamp_mode.setCurrentText(p.highamp_mode)
            self.highamp_merge_intervals.setChecked(p.highamp_merge_intervals)
            self.reject_channels.setText(", ".join(str(v) for v in p.reject_channels))
            self._manual_reject_channels = set(p.reject_channels)
            self._manual_bad_basepath = self.basepath.text().strip()
            self._manual_bad_ids = None
            self._manual_bad_signal_columns = None
            self._xml_skipped_channels = set()
            self._xml_controls_key = None
            self._map_bad_channels.clear()
            self._last_chanmap_preview_key = None
            self._saved_probe_assignments = list(p.probe_assignments)
            self.sorter.setCurrentText(p.sorter or "disabled")
            # Loading a settings file must never queue an expensive operation.
            for step in (self.run_session, self.run_pre, self.run_sorter, self.run_post, self.run_lfp, self.run_analysis):
                step.setChecked(False)
            partition_index = self.sorter_partition_mode.findData(getattr(p, "sorter_partition_mode", "all"))
            self.sorter_partition_mode.setCurrentIndex(partition_index if partition_index >= 0 else 0)
            default_sorter_path, default_sorter_config = self._current_sorter_defaults()
            self.sorter_path.setText(p.sorter_path or default_sorter_path)
            self.sorter_config_path.setText(p.sorter_config_path or default_sorter_config)
            self.matlab_path.setText("")
            self.preprocess_worker_count.setValue(normalize_worker_count(p.preprocess_worker_count))
            self.sorter_worker_count.setValue(normalize_worker_count(p.sorter_worker_count))
            self.overwrite_local.setChecked(False)
            self._update_sorter_enabled()
            b = settings.behavior
            self.behavior_enabled.setChecked(b.enabled)
            self.behavior_tracking.setChecked(b.tracking)
            self.behavior_imu.setChecked(b.imu)
            self.behavior_fusion.setChecked(b.fusion)
            self.behavior_overwrite.setChecked(b.overwrite)
            self.behavior_clean_jumps.setChecked(b.clean_tracker_jumps)
            if b.primary_point:
                idx = self.behavior_primary_point.findData(b.primary_point)
                if idx < 0:
                    self.behavior_primary_point.addItem(b.primary_point, b.primary_point)
                    idx = self.behavior_primary_point.findData(b.primary_point)
                self.behavior_primary_point.setCurrentIndex(idx)
            else:
                self.behavior_primary_point.setCurrentIndex(0)
            self.behavior_primary_coords.setValue(b.primary_coords)
            self.behavior_likelihood.setValue(b.likelihood)
            self.behavior_ttl_tolerance.setValue(b.pulses_delta_range)
            self.behavior_fallback_fps.setValue(b.fallback_video_fps)
            self._infer_neural_time = b.camera_sync_selection == "auto"
            self.camera_setup.setCurrentIndex(1 if b.lab_camera is True and settings.basepath else 0)
            self._reset_camera_input(b.camera_sync_selection)
            self._known_distance_cm = b.calibration_distance_cm
            self._pixel_distance = b.calibration_pixel_distance
            self.behavior_gap_sec.setValue(b.interpolate_gap_sec)
            pp = settings.postprocess
            self.sorting_phy_folder.setText(pp.sorting_phy_folder)
            self.sorting_search_root.setText(pp.sorting_search_root)
            self.post_dat_path.setText(pp.dat_path)
            self._aster_labels = list(pp.astersort_labels)
            self._set_cell_explorer_sorting_folders(list(pp.cell_explorer_sorting_folders))
            self.post_apply_preprocess.setChecked(pp.apply_preprocess)
            self.exclude_groups.setText(", ".join(pp.exclude_cluster_groups))
            self.duplicate_censored.setValue(pp.duplicate_censored_period_ms)
            self.merge_censor.setValue(pp.merge_censor_ms)
            self.duplicate_threshold.setValue(pp.duplicate_threshold)
            self.merge_min_spikes.setValue(pp.merge_min_spikes)
            self.merge_corr.setValue(pp.merge_corr_diff_thresh)
            self.merge_template.setValue(pp.merge_template_diff_thresh)
            self.split_contamination.setValue(pp.split_contamination)
            self.split_threshold_mode.setCurrentText(pp.split_threshold_mode)
            self.split_wf_threshold.setValue(pp.split_wf_threshold)
            self.split_wf_n_chans.setValue(pp.split_wf_n_chans)
            self.split_amp_mad_scale.setValue(pp.split_amp_mad_scale)
            self.skip_pc_metrics.setChecked(pp.skip_pc_metrics)
            self.noise_label_only.setChecked(pp.noise_label_only)
            for key, field in self.noise_threshold_fields.items():
                value = pp.noise_thresholds.get(key)
                field.setText("" if value is None else str(value))
            self.post_worker_count.setValue(normalize_worker_count(pp.worker_count))
            execution = settings.execution
            backend_index = self.execution_backend.findData(execution.requested_backend)
            self.execution_backend.setCurrentIndex(backend_index if backend_index >= 0 else 0)
            self._apply_stage_resource_settings(StageName.PREPROCESS, execution.preprocess)
            self._apply_stage_resource_settings(StageName.SORTING, execution.sorting)
            self._apply_stage_resource_settings(StageName.POSTPROCESS, execution.postprocess)
        finally:
            self._normalize_worker_fields()
            self._refresh_suspended = False
        if resume_output is not None:
            source = settings.preprocess_source_path
            if source is None and not explicit_output:
                source = settings.basepath_path
            self._resume_paths = (self.basepath.text(), self.local_root.text(), resume_output, source)
        if self._accepted_basepath:
            self._show_loading_recording()
            self._refresh_preview(background=True)
        else:
            self._refresh_timer.stop()
            self._preview_read_timer.stop()
            if self._preview_read is not None:
                self._preview_read[1].cancel()
                self._preview_read = None
            self._monitor_context = None
            self._active_run_dir = self._active_run_session_dir = None
            self._verified_source = None
            self._verified_input_stamps = ()
            self._reset_persistent_progress_logs()
            self._clear_local_progress()
            self.execution_run_status.setText("No active Run")
            self.execution_run_status.setToolTip("")
            self._update_execution_progress({})
            self.force_stop.setEnabled(False)
            self._selection_preview_state = "ready"
            self.signal_empty_text.setText("Select Basepath in Settings to preview a DAT recording.")
            self._sync_workspace_panels()

    def _apply_stage_resource_settings(
        self, stage: StageName, resource: StageResourceGuiSettings
    ) -> None:
        widgets = self._resource_widgets[stage.value]
        widgets["cpus"].setValue(max(1, int(resource.cpus)))  # type: ignore[attr-defined]
        widgets["memory_gib"].setValue(max(1, int(resource.memory_mb) // 1024))  # type: ignore[attr-defined]

    def _normalize_worker_fields(self) -> None:
        for field in (self.preprocess_worker_count, self.sorter_worker_count, self.post_worker_count):
            field.setMaximum(default_worker_count())
            normalized = normalize_worker_count(field.value())
            if field.value() != normalized:
                field.setValue(normalized)

    @staticmethod
    def _prepare_preview(settings, workflow, previous_key, auto_metadata, confirmed, analysis_keys):
        settings = deepcopy(settings)
        markers = {}
        loaded_xml = loaded_map = ""
        prepared = None
        np_recordings = None
        postprocess_only = False
        if workflow != "behavior":
            matches_confirmation = confirmed is not None and confirmed[:4] == (
                settings.basepath, tuple(settings.subsession_order), tuple(settings.subsession_exclusions),
                settings.subsession_order_is_default,
            )
            if matches_confirmation:
                if confirmed[6][0] and not settings.existing_session_dir:
                    try:
                        resolve_existing_session_settings(settings)
                    except (OSError, ValueError, RuntimeError) as exc:
                        raise _RecordingSelectionChanged(str(exc)) from exc
                    if (settings.existing_session_dir, settings.source_basepath) != confirmed[6]:
                        raise _RecordingSelectionChanged("The original recording referenced by the selected output changed.")
                settings.existing_session_dir, settings.source_basepath = confirmed[6]
                MainWindow._check_acquisition_stamps(confirmed[7])
            elif not settings.existing_session_dir:
                resolve_existing_session_settings(settings)
            root = MainWindow._recording_root(settings)
            source = settings.preprocess_source_path or settings.basepath_path
            confirmed_paths = None
            confirmed_source_paths = None
            if matches_confirmation and confirmed[5] and source is not None and source.resolve() == confirmed[4]:
                confirmed_source_paths = confirmed[5]
                markers[source] = any(path.name == "neuropixels_ap.dat" for path in confirmed_source_paths)
            if matches_confirmation and root is not None and confirmed[5] and root.resolve() == confirmed[4]:
                confirmed_paths = confirmed[5]
                markers[root] = any(path.name == "neuropixels_ap.dat" for path in confirmed_paths)
                if source == root or (source is not None and source.resolve() == confirmed[4]):
                    markers[source] = markers[root]
            for path in {root, source} - {None} - markers.keys():
                markers[path] = has_wildx_np_marker(path)
            if auto_metadata and not markers.get(source, False):
                basepath = settings.basepath_path
                if not settings.xml_path and basepath is not None:
                    candidate = basepath / f"{basepath.name}.xml"
                    if candidate.is_file():
                        settings.xml_path = loaded_xml = str(candidate)
                if not settings.chanmap_path:
                    candidate = MainWindow._preprocess_chanmap_path(settings)
                    if candidate is not None:
                        settings.chanmap_path = loaded_map = str(candidate)
            prepared = MainWindow._read_recording_preview(
                settings, previous_key, markers, confirmed_paths, confirmed_source_paths,
            )
            if matches_confirmation:
                MainWindow._check_acquisition_stamps(confirmed[7])
            if markers.get(source, False) and prepared[2] and not settings.existing_session_dir:
                raise ValueError(prepared[2])
            if (markers.get(source, False) and not settings.multi_day_enabled
                    and prepared[1] is not None and not prepared[1].np2_ports):
                np_recordings = getattr(prepared[1], "np_recordings", None)
                if np_recordings is None:
                    np_recordings = session_recordings(discover_subsessions(
                        source, sort_files=True, alt_sort=None, ignore_folders=[],
                        subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
                        subsession_order_is_default=settings.subsession_order_is_default))
            if prepared[2] and settings.existing_session_dir and not settings.custom_subsession_selection:
                postprocess_only = all(check.status != "error" for check in run_preflight(settings, "postprocess"))
        session_paths = settings.basepath, settings.existing_session_dir, settings.source_basepath
        analysis = None
        if workflow == "lfp":
            known = analysis_keys if prepared[0] == previous_key else ()
            analysis = MainWindow._read_analysis_preview(settings, root, known)
        stamps = confirmed[7] if workflow != "behavior" and matches_confirmation else ()
        if prepared is not None:
            stamps += prepared[0][-1]
        return (prepared, analysis, markers, session_paths, loaded_xml, loaded_map,
                settings.local_output_dir, np_recordings, postprocess_only, MainWindow._source_binding(settings), stamps)

    def _preview_request(self):
        workflow = ("behavior" if self._behavior_active() else
                    "lfp" if self._lfp_analysis_active() else
                    "postprocess" if self._postprocess_active() else "preprocess")
        viewer = self._primary_recording_viewer
        previous_key = self._recording_preview_key if viewer is not None and not viewer._source_invalid else None
        return (self._collect_settings(resolve_recording=False), workflow, previous_key,
                self._auto_basepath_metadata, self._confirmed_preview or self._confirmed_input,
                (self._analysis_preview_key, self._primary_analysis_match_key, self._declined_analysis_key))

    def _refresh_preview(self, *, background: bool = False) -> None:
        if self._local_job_active or self._closing or self._recording_reconfirmation_required:
            return
        if self._basepath_dialog_open:
            self._refresh_after_basepath_dialog = True
            return
        if self._refresh_suspended or self.basepath.isModified():
            return
        try:
            request = self._preview_request()
            if background:
                if self._preview_read is None or self._preview_read[0] != request:
                    if self._preview_read is not None:
                        self._preview_read[1].cancel()
                    self._preview_read = request, start_background_read(lambda: MainWindow._prepare_preview(*request))
                    self._preview_read_timer.start()
                return
            if self._preview_read is not None:
                self._preview_read[1].cancel()
            self._preview_read = None
            self._preview_read_timer.stop()
            self._apply_preview(self._prepare_preview(*request))
        except _RecordingSelectionChanged as exc:
            self._invalidate_recording_selection(str(exc))
        except Exception as exc:
            self._selection_preview_state = "failed"
            self._show_recording_error(str(exc))

    def _finish_preview_read(self) -> None:
        request, future = self._preview_read
        if not future.done() or self._basepath_dialog_open:
            return
        self._preview_read = None
        self._preview_read_timer.stop()
        try:
            if self.basepath.isModified():
                return
            if request == self._preview_request():
                self._apply_preview(future.result())
            else:
                self._schedule_refresh()
        except _RecordingSelectionChanged as exc:
            self._invalidate_recording_selection(str(exc))
        except Exception as exc:
            self._selection_preview_state = "failed"
            self.signal_empty_text.setText(str(exc))
            self._show_recording_error(str(exc))

    def _apply_preview(self, result) -> None:
        (prepared, analysis, markers, session_paths, loaded_xml, loaded_map,
         session_dir, np_recordings, postprocess_only, binding, stamps) = result
        self._preview_np_recordings = np_recordings
        self._monitor_context = self._run_selection_key(), session_dir
        self._preview_np_markers = markers
        self._preview_session_paths = session_paths
        try:
            behavior_active = self._behavior_active()
            self._auto_basepath_metadata = False
            self._confirmed_preview = None
            if loaded_xml:
                with QSignalBlocker(self.xml_path):
                    self.xml_path.setText(loaded_xml)
            if loaded_map:
                with QSignalBlocker(self.chanmap_path):
                    self.chanmap_path.setText(loaded_map)
            settings = self._collect_settings()
            if not behavior_active:
                if not self._refresh_recording_preview(settings, *prepared):
                    self._selection_preview_state = "failed"
                    self.lfp_analysis.sync_destination(settings)
                    return
                viewer = self._primary_recording_viewer
                if settings.multi_day_enabled or (viewer is not None and not viewer.recording.channel_mapping_issue):
                    self._selection_preview_state = "ready"
                elif postprocess_only:
                    self._selection_preview_state = "postprocess-only"
                else:
                    self._selection_preview_state = "failed"
                self._verified_input_stamps = stamps
                self._verified_source = binding
                self._sync_xml_controls()
                settings = self._collect_settings()
                self._sync_analysis_preview(settings, analysis)
                self._refresh_signal_regions()
                self._sync_workspace_panels()
                if (self._remember_basepath_confirmation is not None
                        and self._remember_basepath_confirmation == self._confirmed_input):
                    if self._selection_preview_state in ("ready", "postprocess-only"):
                        self._remember_confirmed_basepath(settings.basepath)
                    else:
                        self._remember_basepath_confirmation = None
            if behavior_active:
                self._auto_load_tracking(settings)
                if (self._remember_basepath_confirmation is not None
                        and self._remember_basepath_confirmation == self._confirmed_input):
                    self._remember_confirmed_basepath(settings.basepath)
                return
            self.lfp_analysis.sync_destination(settings)
            viewer = self._primary_recording_viewer
            if viewer is not None and not self._postprocess_active() and viewer.recording.normalized_chanmap is not None:
                # The visible viewer owns the verified probe layout. The unused
                # pipeline canvas need not open the same map again.
                self._watch_channel_files(viewer.recording.xml_path, viewer.recording.map_path)
                self._last_recording_error = None
                return
            if not self._load_settings_chanmap_preview(settings):
                if self._chanmap_preview_error:
                    self._show_recording_error(self._chanmap_preview_error)
                else:
                    self._last_recording_error = None
                    self.chanmap_canvas.show_empty()
            else:
                self._last_recording_error = None
        except Exception as exc:
            self._selection_preview_state = "failed"
            self._settings_preview_text = f"Config error:\n{exc}"
            self._show_recording_error(str(exc))
        finally:
            self._preview_np_markers = {}
            self._preview_np_recordings = None
            self._preview_session_paths = None

    def _show_recording_error(self, message: str) -> None:
        self._last_chanmap_preview_key = None
        self._chanmap_preview_error = message
        self.chanmap_canvas.show_empty(f"Cannot preview this selection\n{message}")
        self.recording_info.setText(f"Recording metadata: {message}")
        if message != self._last_recording_error:
            self._append_warning_log(f"Recording metadata: {message}\n")
            self._last_recording_error = message

    def _format_checks(self, checks: list[CheckResult]) -> list[str]:
        prefix = {"ok": "[OK]", "warn": "[WARN]", "error": "[ERROR]"}
        return [f"{prefix.get(c.status, '[?]')} {c.label}: {c.detail}" for c in checks]

    def _default_move_storage_dir_from_widgets(self) -> Path | None:
        basepath_text = self.basepath.text().strip()
        if not basepath_text:
            return None
        basepath = Path(basepath_text).expanduser()
        name = self.multi_day_name.text().strip()
        if self._multi_day_session_paths and name:
            try:
                return _default_output_storage_dir(PipelineGuiSettings(
                    basepath=basepath_text, local_root=self.local_root.text(), multi_day_name=name,
                    multi_day_enabled=True, multi_day_session_paths=list(self._multi_day_session_paths),
                ))
            except (OSError, ValueError):
                return None
        # This is a display hint. Move outputs resolves and checks the actual destination.
        return basepath.absolute()

    def _update_move_storage_destination(self) -> None:
        if not hasattr(self, "move_storage_dir"):
            return
        destination = self._move_storage_override or self._default_move_storage_dir_from_widgets()
        self.move_storage_dir.setText(str(destination) if destination is not None else "")

    def _clear_move_storage_override(self, *_args: Any) -> None:
        self._move_storage_override = None
        self._move_source_snapshot = None
        self._move_original_settings = None
        self._update_move_storage_destination()

    def _browse_move_storage_dir(self) -> None:
        try:
            settings = self._move_original_settings or self._collect_settings()
            if settings.local_output_dir is None or not settings.basename:
                raise ValueError("Select Basepath before choosing a storage destination.")
            start = self.move_storage_dir.text().strip() or settings.basepath or str(Path.cwd())
            path = self._select_directory("Select output storage directory", start)
            if not path:
                return
            reject_links(Path(path))
            destination = Path(path).expanduser().resolve()
            self._move_original_settings = settings
            self._move_source_snapshot = (settings.local_output_dir.resolve(), settings.basename)
            self._move_storage_override = destination
            self.move_storage_dir.setText(str(destination))
            self._schedule_refresh()
        except Exception as exc:
            QMessageBox.critical(self, "Select storage failed", str(exc))

    def _viewer_blocks_output_changes(self, *targets: Path) -> bool:
        for viewer in self._opened_recording_viewers():
            if not viewer.has_unsaved_assignments():
                continue
            recording = viewer.recording
            watched_paths = (*recording.source_paths, recording.session_path, recording.xml_path, recording.map_path)
            for target in targets:
                for watched in watched_paths:
                    if watched is None:
                        continue
                    try:
                        require_separate_paths(target, watched)
                    except ValueError:
                        QMessageBox.warning(
                            self, "Unsaved channel assignments",
                            "This operation would replace or remove files used by the Signal Viewer. "
                            "Save the assignments or reload the recording to discard them before continuing.",
                        )
                        return True
        return False

    def _reset_storage_progress(self) -> None:
        self.storage_progress.setValue(0)
        self.storage_progress.setFormat("Copy progress")
        self.storage_progress.setToolTip("Progress of the copy to storage")

    def _show_storage_progress(self, stage: str, copied: int, total: int) -> None:
        # The last write may still be followed by verification and cleanup.
        percent = min(99, copied * 100 // total) if total else 0
        self.storage_progress.setValue(percent)
        self.storage_progress.setFormat(f"{stage} · %p%" if total and copied < total else stage)
        self.storage_progress.setToolTip(f"{stage} · {copied:,} / {total:,} bytes copied" if total else stage)

    def _review_storage_copy(self, rows, recent, source, destination, clean):
        dialog = QDialog(self)
        dialog.setWindowTitle("Copy to storage")
        dialog.resize(820, 430)
        layout = QVBoxLayout(dialog)
        title = QLabel("Latest analysis results" if recent else "Choose local results to copy")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        for label, path in (("Local", source), ("Storage", destination)):
            line = QLabel(f"{label} · {path}")
            line.setTextFormat(Qt.TextFormat.PlainText)
            line.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            line.setWordWrap(True)
            layout.addWidget(line)
        layout.addWidget(self._hint_label(
            "Only checked files will be copied. Existing recordings and unselected files stay in place."
            if recent else
            "Automatic selection is off. Choose only the results you want to publish."
        ))
        table = QTableWidget(len(rows), 4)
        table.setHorizontalHeaderLabels(["Copy", "Action", "Local result", "Size / reason"])
        table.verticalHeader().hide()
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        table.setColumnWidth(3, 230)
        for index, row in enumerate(rows):
            check = QTableWidgetItem()
            if row.eligible:
                check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                check.setCheckState(Qt.CheckState.Checked if recent else Qt.CheckState.Unchecked)
            else:
                check.setFlags(Qt.ItemFlag.NoItemFlags)
            table.setItem(index, 0, check)
            values = (row.action, str(row.source.relative_to(source)), row.note or f"{row.size:,} bytes")
            for col, value in enumerate(values, 1):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                if col == 1 and row.action in {"Replace", "Protected"}:
                    cell.setForeground(QColor("#ffc46b"))
                table.setItem(index, col, cell)
        layout.addWidget(table, 1)
        summary = self._hint_label("")
        layout.addWidget(summary)
        if clean:
            layout.addWidget(self._hint_label(
                "Local cleanup was requested. A partial selection cannot delete the session."
            ))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        copy = buttons.addButton("Copy selected", QDialogButtonBox.ButtonRole.AcceptRole)
        copy.setAutoDefault(False)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        def selection():
            return tuple(row for i, row in enumerate(rows)
                         if row.eligible and table.item(i, 0).checkState() == Qt.CheckState.Checked)

        def update():
            chosen = selection()
            replacements = sum(row.action == "Replace" for row in chosen)
            summary.setText(
                f"{len(chosen)} selected · {sum(r.size for r in chosen):,} bytes · "
                f"{replacements} existing storage result(s) will be replaced."
            )
            copy.setEnabled(bool(chosen))

        table.itemChanged.connect(update)
        update()
        chosen = selection() if dialog.exec() == QDialog.DialogCode.Accepted else ()
        dialog.deleteLater()
        return chosen

    def _move_outputs_to_storage(self) -> None:
        if self.lfp_analysis.process is not None or not self.run_behavior.isEnabled():
            QMessageBox.warning(self, "Analysis active", "Wait for analysis to finish before copying outputs.")
            return
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, "Run active", "Cannot move outputs while a pipeline job is running.")
            return
        self._reset_storage_progress()
        try:
            settings = self._move_original_settings or self._collect_settings()
            destination = self._move_storage_override or _default_output_storage_dir(settings)
            source_dir = self._move_source_snapshot[0] if self._move_source_snapshot else None
            source_basename = self._move_source_snapshot[1] if self._move_source_snapshot else None
            preview_root = source_dir or settings.local_output_dir
            approved_run = self._check_run_action(preview_root)
            if approved_run is None:
                return
            preview_basename = source_basename or settings.basename
            if (preview_root is not None and self.move_clean_local.isChecked()
                    and self._viewer_blocks_output_changes(Path(preview_root))):
                return
            if preview_root is None or destination is None:
                raise ValueError("Select the original recording and Local work before copying results.")
            preview_root = Path(preview_root).resolve()
            reject_links(Path(destination))
            destination = Path(destination).resolve()
            original = _default_output_storage_dir(settings) if settings.multi_day_enabled else settings.preprocess_source_path
            overwrite = self.move_overwrite.isChecked()
            include_dat = self.move_dat_to_basepath.isChecked()
            manual = self.manual_storage_selection.isChecked()
            clean = self.move_clean_local.isChecked()
            reviewed = self._read_in_order_dialog("Checking local results and storage…", lambda:
                review_copy(preview_root, destination, preview_basename, original,
                            overwrite=overwrite, include_dat=include_dat, manual=manual))
            if reviewed is None:
                return
            rows, recent = reviewed
            if not rows:
                QMessageBox.information(self, "Copy to storage",
                    "No results changed in the latest analysis. Choose other results manually to review older files.")
                return
            selected = self._review_storage_copy(rows, recent, preview_root, destination, clean)
            if not selected or self._viewer_blocks_output_changes(*(row.target for row in selected)):
                return
            replacements = [str(row.source.relative_to(preview_root)) for row in selected if row.action == "Replace"]
            if replacements:
                answer = QMessageBox.warning(
                    self, "Replace storage results?",
                    f"Replace these analysis files in {destination}?\n\n" + "\n".join(replacements)
                    + "\n\nOriginal recordings will be preserved.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            if self._check_run_action(preview_root, expected=approved_run) is None:
                return

            self._show_storage_progress("Preparing", 0, 0)
            self.storage_progress.repaint()

            def log_progress(message: str) -> None:
                self._append_log(message + "\n")
                # Repaint the bar and log without accepting another user action.
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

            result = _move_local_output_to_storage(
                settings,
                move_dat=include_dat, overwrite=overwrite, clean_after_move=clean,
                confirmed=selected,
                destination_dir=self._move_storage_override,
                source_dir=source_dir,
                source_basename=source_basename,
                progress_callback=log_progress,
                transfer_progress=self._show_storage_progress,
            )
            self.storage_progress.setValue(100)
            self.storage_progress.setFormat("Complete · 100%" if result["moved"] else "Nothing to copy")
            self.storage_progress.setToolTip(f"Storage destination: {result['storage_dir']}")
            lines = [
                "Copy to storage finished",
                f"Storage destination: {result['storage_dir']}",
                f"Local output: {result['local_output_dir']}",
                "",
                f"Copied ({len(result['moved'])}):",
            ]
            lines.extend(
                [f"- {item['name']}" for item in result["moved"]]
                if result["moved"]
                else ["- none"]
            )
            lines.append("")
            lines.append(f"Skipped ({len(result['skipped'])}):")
            lines.extend(
                [f"- {item['name']}: {item['reason']}" for item in result["skipped"]]
                if result["skipped"]
                else ["- none"]
            )
            lines.append("")
            lines.append(f"Cleaned local output: {'yes' if result['cleaned'] else 'no'}")
            lines.append("")
            lines.append("Copy outputs to storage complete!")
            text = "\n".join(lines)
            self._settings_preview_text = text
            self._append_log(text + "\n")
        except Exception as exc:
            self.storage_progress.setValue(0)
            self.storage_progress.setFormat("Copy failed")
            self.storage_progress.setToolTip(str(exc))
            self._append_log(f"Copy to storage failed: {exc}\n")
            QMessageBox.critical(self, "Copy outputs failed", str(exc))

    def _move_outputs_to_basepath(self) -> None:
        """Compatibility alias for older direct callers."""
        self._move_outputs_to_storage()

    def _resolve_phy_params_path(self, sorting_folder: Path, *, prefer_postprocessed: bool = False) -> Path:
        sorting_folder = sorting_folder.expanduser().resolve()
        if not prefer_postprocessed:
            params = phy_params_path(sorting_folder).resolve()
            if (params.parent in (sorting_folder, sorting_folder / "sorter_output")
                    and params.name == "params.py" and params.is_file()):
                return params
            raise FileNotFoundError(
                f"No params.py in the selected Phy result: {sorting_folder}\n"
                "Select the exact result folder or its sorter_output folder."
            )

        run_root = sorting_folder.parent if sorting_folder.name == "sorter_output" else sorting_folder
        candidate_folders = [sorting_folder]
        if not sorting_folder.name.endswith("_spi"):
            candidate_folders = [
                postprocess_output_folder_for_sorting(sorting_folder), sorting_folder, run_root,
                run_root / "sorter_output",
            ]
        candidates = [folder / "params.py" for folder in candidate_folders]
        for params_path in candidates:
            if params_path.exists() and params_path.is_file():
                return params_path
        raise FileNotFoundError(
            "Could not find params.py for Phy. Checked:\n"
            + "\n".join(str(path) for path in candidates)
        )

    def _resolve_phy_program(self) -> str:
        executable_dir = Path(sys.executable).resolve().parent
        candidate_names = ["phy.exe", "phy"] if os.name == "nt" else ["phy"]
        for name in candidate_names:
            candidate = executable_dir / name
            if candidate.exists() and candidate.is_file():
                return str(candidate)
        phy_program = shutil.which("phy")
        if phy_program is not None:
            return phy_program
        raise FileNotFoundError(
            "Could not find 'phy'. Start this GUI from the phy2 environment or install Phy there."
        )

    def _phy_is_running(self) -> bool:
        return self._phy_process is not None and self._phy_process.state() != QProcess.ProcessState.NotRunning

    def _cell_explorer_is_running(self) -> bool:
        return (
            self._cell_explorer_process is not None
            and self._cell_explorer_process.state() != QProcess.ProcessState.NotRunning
        )

    def _persistent_session_is_active(self, settings: PipelineGuiSettings) -> bool:
        try:
            session_dir = settings.local_output_dir
            if session_dir is None:
                return False
            workspace_text = settings.execution.workspace.strip()
            workspace = (
                Path(workspace_text).expanduser().resolve()
                if workspace_text
                else settings.local_root_path
            )
            pipeline_root = workspace if workspace.name == ".pipeline" else workspace / ".pipeline"
            from src.execution.session import active_session_claim

            return (
                active_session_claim(
                    pipeline_root=pipeline_root,
                    session_dir=Path(session_dir).resolve(),
                )
                is not None
            )
        except (OSError, ValueError, json.JSONDecodeError):
            # An unreadable persistent claim is unsafe to ignore.
            return True

    def _resolve_matlab_program(self, settings: PipelineGuiSettings) -> str:
        from src.preprocess.sorter_runner import _resolve_matlab_cmd

        matlab_text = (settings.execution.matlab_path or settings.preprocess.matlab_path).strip()
        matlab_cmd = _resolve_matlab_cmd(Path(matlab_text).expanduser() if matlab_text else None)
        if matlab_cmd is None:
            raise FileNotFoundError(
                "Could not find MATLAB. Set Preprocess > MATLAB path or add matlab to PATH."
            )
        return matlab_cmd

    def _resolve_cell_explorer_sorting_dirs(self) -> list[Path]:
        if not self._cell_explorer_sorting_folders:
            raise ValueError(
                "No CellExplorer results selected. Open Run CellExplorer and select one or more results."
            )
        from ..astersort import exports

        selected = [exports(Path(p).expanduser()) for p in self._cell_explorer_sorting_folders]
        if any(selected):
            if not all(selected):
                raise ValueError("Select either AsterSort or Phy folders in one session.")
            return list(dict.fromkeys(path for paths in selected for path in paths))
        folders: list[Path] = []
        seen: set[Path] = set()
        groups: set[str] = set()
        for folder_text in self._cell_explorer_sorting_folders:
            folder = Path(folder_text).expanduser()
            params = phy_params_path(folder)
            if not params.is_file():
                raise FileNotFoundError(
                    f"No params.py in the registered result {folder} or its sorter_output. "
                    "Select the exact original or _spi result in Run CellExplorer."
                )
            resolved = params.parent.resolve()
            if exports(resolved):
                raise ValueError(f"Select the AsterSort export directly: {resolved}")
            if resolved in seen:
                continue
            group = CellExploreFolderTable._default_group_key(resolved)
            if group in groups:
                raise ValueError(
                    f"Both the original and _spi result are registered for {group}. "
                    "Select only one in Run CellExplorer."
                )
            folders.append(resolved)
            seen.add(resolved)
            groups.add(group)
        return folders

    @staticmethod
    def _aster_sort_source_paths(settings: PipelineGuiSettings, source_basepath: Path) -> list[Path]:
        from src.preprocess.io import _resolve_openephys_stream_info

        if settings.multi_day_enabled:
            sessions = list(map(Path, settings.multi_day_session_paths))
            selected = [Path(path).resolve() for path in settings.multi_day_selected_subepoch_paths]
            active = active_multi_day_sessions(sessions, selected)
            rows = discover_multi_day_subepochs(active, require_subepochs=True)
            by_epoch = {Path(row.source_subepoch_path).resolve(): row for row in rows}
            if (len(by_epoch) != len(rows) or len(selected) != len(set(selected))
                    or set(selected) - by_epoch.keys()):
                raise ValueError("Cannot verify the selected Multi-day source epochs for AsterSort.")
            if selected:
                rows = sorted((by_epoch[path] for path in selected), key=lambda row: row.session_index)
            discovered = [Path(row.discovered_path) for row in rows]
        else:
            discovered = discover_subsessions(
                source_basepath, sort_files=True, alt_sort=None, ignore_folders=[],
                subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
                subsession_order_is_default=settings.subsession_order_is_default, timeline_only=True,
            )
        if not discovered:
            raise ValueError("No original recordings match the current selection for AsterSort.")
        return [
            (_resolve_openephys_stream_info(path).continuous_dat if path.is_dir() else path).resolve()
            for path in discovered
        ]

    def _confirm_cell_explorer_session(
        self, sorting_dirs: list[Path], basepath: Path, source_basepath: Path,
    ) -> bool:
        roots = {basepath.resolve(), source_basepath.resolve()}
        names = {root.name.casefold() for root in roots}
        unverified: dict[Path, str] = {}
        for folder in sorting_dirs:
            try:
                dat = resolve_phy_dat_path(folder)
            except (OSError, SyntaxError, ValueError) as exc:
                dat = None
                unverified[folder] = f"DAT could not be resolved: {exc}"
            reference = f"DAT: {dat}" if dat is not None else "No usable DAT reference in params.py"
            parents = dat.parents if dat is not None else (folder, *folder.parents)
            for parent in parents:
                if parent in roots:
                    break
                name = parent.name
                if not name:
                    continue
                has_session = (parent / f"{name}.session.mat").is_file()
                has_recording = (parent / f"{name}.dat").is_file() and any(
                    (parent / marker).is_file()
                    for marker in (f"{name}.xml", "preprocess_run.yaml", "sorter_partition_manifest.json")
                )
                if not (has_session or has_recording):
                    continue
                if name.casefold() in names:
                    # A separately located session with the same name could be a copy.
                    unverified.setdefault(folder, reference)
                    break
                raise ValueError(
                    f"CellExplorer result {folder} refers to another session ({parent}).\n"
                    f"{reference}\n"
                    f"Current session: {basepath}\n"
                    "Use Select results to remove it before running CellExplorer."
                )
            else:
                unverified.setdefault(folder, reference)

        if not unverified:
            return True
        confirmation = QMessageBox(self)
        confirmation.setIcon(QMessageBox.Icon.Warning)
        confirmation.setWindowTitle("Confirm CellExplorer session")
        confirmation.setTextFormat(Qt.TextFormat.PlainText)
        confirmation.setText("Confirm that the listed sorting results belong to the current session.")
        result_names = "\n".join(
            str(folder.parent.name if folder.name == "sorter_output" else folder.name)
            for folder in unverified
        )
        confirmation.setInformativeText(
            f"Session: {basepath}\nWaveform source: {source_basepath}\n\n"
            f"Results requiring confirmation:\n{result_names}"
        )
        confirmation.setDetailedText("\n\n".join(f"{folder}\n  {reason}" for folder, reason in unverified.items()))
        confirmation.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        confirmation.setDefaultButton(QMessageBox.StandardButton.No)
        confirmation.button(QMessageBox.StandardButton.Yes).setText("Run these results")
        return confirmation.exec() == QMessageBox.StandardButton.Yes

    @staticmethod
    def _matlab_string(value: Path | str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    @classmethod
    def _matlab_cellstr(cls, values: list[Path]) -> str:
        return "{" + ", ".join(cls._matlab_string(value) for value in values) + "}"

    def _read_cell_explorer_stdout(self) -> None:
        process = self._cell_explorer_process
        if process is None:
            return
        text = bytes(process.readAllStandardOutput()).decode(errors="replace")
        self._queue_log(text)

    def _read_cell_explorer_stderr(self) -> None:
        process = self._cell_explorer_process
        if process is None:
            return
        text = bytes(process.readAllStandardError()).decode(errors="replace")
        self._queue_log(text)

    def _release_cell_explorer_session_claim(self) -> None:
        try:
            if self._aster_handoff is not None:
                self._aster_handoff.cleanup()
                self._aster_handoff = None
            claims = self._cell_explorer_session_claims
            self._cell_explorer_session_claims = []
            from src.execution.session import release_manual_session_claim

            for session_dir, token in claims:
                release_manual_session_claim(session_dir=session_dir, token=token)
        finally:
            if self._cell_explorer_session_locks is not None:
                self._cell_explorer_session_locks.release()
                self._cell_explorer_session_locks = None

    def _release_phy_session_claim(self) -> None:
        claim = self._phy_session_claim
        self._phy_session_claim = None
        if claim is None:
            return
        from src.execution.session import release_manual_session_claim

        release_manual_session_claim(session_dir=claim[0], token=claim[1])

    def _cell_explorer_finished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:
        self._flush_log_buffer()
        self._append_log(f"\n=== CellExplorer MATLAB process closed (exit code {exit_code}) ===\n")
        self._cell_explorer_process = None
        self._release_cell_explorer_session_claim()
        if self._process is None or self._process.state() == QProcess.ProcessState.NotRunning:
            self.launch_cell_explorer.setEnabled(True)
            if not self._phy_is_running():
                self.run_phy.setEnabled(True)

    def _cell_explorer_error_occurred(self, error: QProcess.ProcessError) -> None:
        if self._cell_explorer_process is None:
            return
        if error != QProcess.ProcessError.FailedToStart and self._cell_explorer_is_running():
            self._append_warning_log(f"CellExplorer MATLAB process error: {error.name}\n")
            return
        self._cell_explorer_process = None
        self._release_cell_explorer_session_claim()
        if self._process is None or self._process.state() == QProcess.ProcessState.NotRunning:
            self.launch_cell_explorer.setEnabled(True)
        QMessageBox.critical(
            self,
            "CellExplorer failed",
            f"MATLAB process failed to start: {error.name}",
        )

    def _terminate_cell_explorer_process(self) -> None:
        process = self._cell_explorer_process
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            self._cell_explorer_process = None
            self._release_cell_explorer_session_claim()
            return
        pid = int(process.processId())
        if os.name == "nt" and pid > 0:
            QProcess.startDetached("taskkill", ["/PID", str(pid), "/T", "/F"])
        elif pid > 0:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                process.terminate()
        else:
            process.terminate()
        if not process.waitForFinished(3000):
            process.kill()
            process.waitForFinished(2000)
        if process.state() != QProcess.ProcessState.NotRunning:
            self._append_warning_log("CellExplorer has not stopped. Its session remains locked.\n")
            return
        self._cell_explorer_process = None
        self._release_cell_explorer_session_claim()

    def _launch_cell_explorer(self) -> None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, "Run active", "Cannot run CellExplorer while a pipeline job is running.")
            return
        if self._phy_is_running():
            QMessageBox.warning(self, "Phy active", "Close Phy before launching CellExplorer.")
            return
        if self._cell_explorer_is_running():
            QMessageBox.warning(self, "CellExplorer active", "A CellExplorer MATLAB process is already running.")
            return
        try:
            settings = self._collect_settings()
            if self._persistent_session_is_active(settings):
                raise RuntimeError(
                    "A persistent Run still owns this session. Wait for it to finish or cancel it before CellExplorer."
                )
            basepath = settings.local_output_dir
            if basepath is None or not settings.basename:
                raise ValueError("Local output directory cannot be resolved.")
            require_local(basepath)
            reject_links(basepath)
            source_basepath = _resolve_cell_explorer_source_basepath(settings, basepath)
            if not VENDORED_CELLEXPLORER_ROOT.exists():
                raise FileNotFoundError(f"Vendored CellExplorer not found: {VENDORED_CELLEXPLORER_ROOT}")
            wrapper_path = MATLAB_SUPPORT_ROOT / "run_cell_explorer_processing.m"
            if not wrapper_path.exists():
                raise FileNotFoundError(f"CellExplorer MATLAB wrapper not found: {wrapper_path}")
            sorting_dirs = self._resolve_cell_explorer_sorting_dirs()
            native = (sorting_dirs[0] / "native_sorting.toml").is_file()
            scale = None
            if not native:
                if not basepath.exists():
                    raise FileNotFoundError(f"Local output directory does not exist: {basepath}")
                if not self._confirm_cell_explorer_session(sorting_dirs, basepath, source_basepath):
                    return
            expected_sources = self._aster_sort_source_paths(settings, source_basepath) if native else None
            if native and not (basepath / f"{basepath.name}.session.mat").exists():
                viewer = self._viewer_for_settings(settings)
                if (viewer is None or not viewer.recording.np2_ports or not viewer.recording.map_path
                        or viewer.recording.channel_mapping_issue or not self._viewer_metadata_matches(settings, viewer)):
                    raise ValueError("Open the matching WILD-X AP preview and chanMap or prepare a local session first.")
                self._verify_run_source(settings)
                if [c.path.resolve() for c in viewer.recording.chunks] != expected_sources:
                    raise ValueError("The selected recording order has changed. Reopen the signal preview.")
                scale = self._ap_voltage_scale(expected_sources, sorting_dirs, viewer.recording.np2_ports)
                if scale is None:
                    return
                require_separate_paths(basepath, source_basepath)
                basepath.mkdir(parents=True, exist_ok=True)
            matlab_program = self._resolve_matlab_program(settings)
            from src.execution.session import acquire_manual_session_claim

            from .session_locks import SessionLocks

            claim_dirs = {Path(basepath).resolve()}
            for sorting_dir in ([] if native else sorting_dirs):
                run_root = (
                    sorting_dir.parent if sorting_dir.name == "sorter_output" else sorting_dir
                )
                claim_dirs.add(run_root.parent.resolve())
            self._cell_explorer_session_locks = SessionLocks(*claim_dirs)
            for claim_dir in sorted(claim_dirs, key=str):
                claim_token = acquire_manual_session_claim(
                    session_dir=claim_dir, owner="CellExplorer"
                )
                self._cell_explorer_session_claims.append((claim_dir, claim_token))
            extra = ""
            if native:
                from ..astersort import prepare_import, prepare_local_session

                if scale is not None:
                    recording = viewer.recording
                    self._run_local_job("Checking AsterSort sources and preparing local session…", lambda:
                        prepare_local_session(basepath, source_basepath, expected_sources, sorting_dirs,
                                              recording.map_path, settings.preprocess.reject_channels, scale,
                                              unconfirmed=recording.np2_unconfirmed))
                    self._append_log(f"Prepared local session at {basepath} · {scale[0]} µV/count · "
                                     f"offset {scale[1]:g} µV · {scale[2]}\n")
                    if recording.np2_unconfirmed:
                        self._append_warning_log(
                            "A session-wide voltage scale was used. Some probe settings lack device confirmation.\n"
                        )
                self._aster_handoff = tempfile.TemporaryDirectory(prefix="astersort_")
                handoff = Path(self._aster_handoff.name) / "handoff.mat"
                self._append_log(f"Reading AsterSort labels {self._aster_labels} and segment waveforms...\n")
                regions = self._aster_sort_anatomy(settings)
                self._run_local_job("Reading AsterSort labels and original waveform windows…", lambda:
                    prepare_import(basepath, sorting_dirs, handoff, self._aster_labels,
                                   channel_regions=regions, source_paths=expected_sources, source_root=source_basepath))
                extra = f", 'asterSortInput', {self._matlab_string(handoff)}"
            if self._channel_regions and not native:
                saved = self._persist_anatomical_map_to_default()
                if saved is not None:
                    self._append_log(f"Saved anatomical map for CellExplorer: {saved}\n")
            chan_coords_path = None if native else self._persist_cell_explorer_chan_coords()
            if chan_coords_path is not None:
                self._append_log(f"Saved chanCoords for CellExplorer: {chan_coords_path}\n")

            addpath_arg = self._matlab_string(MATLAB_SUPPORT_ROOT)
            args = [
                self._matlab_string(basepath),
                self._matlab_string(source_basepath),
                self._matlab_cellstr(sorting_dirs),
                self._matlab_string(VENDORED_CELLEXPLORER_ROOT),
            ]
            matlab_command = (
                "try, "
                f"addpath({addpath_arg}); "
                f"run_cell_explorer_processing({', '.join(args)}, "
                f"'preferMergePointsDat', true, 'prePhy', false{extra}); "
                "exit(0); "
                "catch ME, disp(getReport(ME, 'extended', 'hyperlinks', 'off')); exit(1); end"
            )
            self._append_log("\n=== Running CellExplorer ===\n")
            self._append_log(f"MATLAB: {matlab_program}\n")
            self._append_log(f"Working directory: {basepath}\n")
            self._append_log(f"Waveform source basepath: {source_basepath}\n")
            self._append_log(f"CellExplorer root: {VENDORED_CELLEXPLORER_ROOT}\n")
            self._append_log(
                f"CellExplorer sorter mode: {'multi-sorter' if len(sorting_dirs) > 1 else 'single-sorter'}\n"
            )
            self._append_log(
                "Sorting folders:\n" + "".join(f"  - {path}\n" for path in sorting_dirs)
            )

            process = QProcess(self)
            process_environment = QProcessEnvironment.systemEnvironment()
            process_environment.insert("CUDA_VISIBLE_DEVICES", "")
            process.setProcessEnvironment(process_environment)
            process.setProgram(matlab_program)
            process.setArguments(["-nosplash", "-r", matlab_command])
            process.setWorkingDirectory(str(basepath))
            process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
            if os.name != "nt" and hasattr(process, "setChildProcessModifier"):
                process.setChildProcessModifier(os.setsid)
            process.readyReadStandardOutput.connect(self._read_cell_explorer_stdout)
            process.readyReadStandardError.connect(self._read_cell_explorer_stderr)
            process.finished.connect(self._cell_explorer_finished)
            process.errorOccurred.connect(self._cell_explorer_error_occurred)
            self._cell_explorer_process = process
            self.launch_cell_explorer.setEnabled(False)
            self.run_phy.setEnabled(False)
            process.start()
            if not process.waitForStarted(5000):
                self._cell_explorer_error_occurred(process.error())
            else:
                from src.execution.session import update_manual_session_claim_pid

                child_pid = int(process.processId())
                try:
                    for claim_dir, claim_token in self._cell_explorer_session_claims:
                        update_manual_session_claim_pid(
                            session_dir=claim_dir, token=claim_token, child_pid=child_pid
                        )
                except Exception:
                    self._terminate_cell_explorer_process()
                    raise
                self.run_detail_tabs.setCurrentWidget(self.execution_log_page)
        except Exception as exc:
            if not self._cell_explorer_is_running():
                self._release_cell_explorer_session_claim()
            QMessageBox.critical(self, "CellExplorer failed", str(exc))

    def _format_seconds(self, total_seconds: float) -> str:
        total_seconds = max(0.0, float(total_seconds))
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = total_seconds - hours * 3600 - minutes * 60
        if hours:
            return f"{hours} h {minutes:02d} min {seconds:06.3f} s"
        if minutes:
            return f"{minutes} min {seconds:06.3f} s"
        return f"{seconds:.3f} s"

    def _format_phy_duration(self, duration: Any) -> str:
        if duration is None:
            return "-"
        if isinstance(duration, (int, float, np.integer, np.floating)):
            return self._format_seconds(float(duration))
        text = str(duration).strip()
        match = re.fullmatch(r"(\d+):(\d{2}):(\d{2}):(\d{3})\s+hours", text)
        if match:
            hours, minutes, seconds, millis = (int(part) for part in match.groups())
            return f"{hours} h {minutes:02d} min {seconds:02d}.{millis:03d} s"
        return text

    def _read_phy_cluster_counts(self, phy_dir: Path) -> dict[str, int]:
        cluster_info_path = phy_dir / "cluster_info.tsv"
        if not cluster_info_path.exists():
            raise FileNotFoundError(f"cluster_info.tsv not found: {cluster_info_path}")

        counts = {
            "total": 0,
            "good": 0,
            "mua": 0,
            "noise": 0,
            "unclassified": 0,
            "other": 0,
        }
        unclassified_labels = {"", "nan", "none", "unsorted", "unclassified"}
        with cluster_info_path.open("r", encoding="utf-8", errors="replace", newline="") as file:
            reader = csv.DictReader(file, delimiter="\t")
            if reader.fieldnames is None or "group" not in reader.fieldnames:
                raise ValueError(f"cluster_info.tsv does not contain a group column: {cluster_info_path}")
            for row in reader:
                counts["total"] += 1
                group = str(row.get("group") or "").strip().lower()
                if group in unclassified_labels:
                    counts["unclassified"] += 1
                elif group in ("good", "mua", "noise"):
                    counts[group] += 1
                else:
                    counts["other"] += 1
        return counts

    def _format_phy_cluster_counts(self, counts: dict[str, int]) -> str:
        return (
            f"total={counts['total']}, good={counts['good']}, mua={counts['mua']}, "
            f"noise={counts['noise']}, unclassified={counts['unclassified']}, other={counts['other']}"
        )

    def _append_phy_curation_status(self, *, force: bool = False, final: bool = False) -> None:
        if self._phy_working_dir is None:
            return
        try:
            counts = self._read_phy_cluster_counts(self._phy_working_dir)
        except Exception as exc:
            if force or self._phy_last_counts is None:
                self._append_warning_log(f"[WARN] Could not read Phy curation status: {exc}\n")
            return

        if not force and counts == self._phy_last_counts:
            return
        self._phy_last_counts = dict(counts)
        prefix = "Final Phy curation status" if final else "Phy curation status"
        self._append_log(f"{prefix}: {self._format_phy_cluster_counts(counts)}\n")

    def _append_phy_log_summary(self, phy_log_path: Path) -> None:
        try:
            phy_log_path = phy_log_path.resolve()
            if not phy_log_path.exists():
                self._append_warning_log(f"[WARN] Phy log not found yet: {phy_log_path}\n")
                return
            os.environ.setdefault(
                "MPLCONFIGDIR",
                str((Path(tempfile.gettempdir()) / "matplotlib-preprocess-gui").resolve()),
            )
            os.environ.setdefault(
                "NUMBA_CACHE_DIR",
                str((Path(tempfile.gettempdir()) / "numba-preprocess-gui").resolve()),
            )
            from neuro_py.raw.spike_sorting import phy_log_to_epocharray

            epochs = phy_log_to_epocharray(str(phy_log_path))
            n_epochs = getattr(epochs, "n_epochs", None)
            duration = getattr(epochs, "duration", None)
            self._append_log(
                "Phy log summary:\n"
                f"Log file: {phy_log_path}\n"
                f"Curation epochs: {n_epochs if n_epochs is not None else '-'}\n"
                f"Estimated curation time: {self._format_phy_duration(duration)}\n"
            )
        except Exception as exc:
            self._append_warning_log(f"[WARN] Could not summarize Phy log: {exc}\n")

    def _phy_finished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:
        self._phy_status_timer.stop()
        self._append_log(f"\n=== Phy closed (exit code {exit_code}) ===\n")
        self._append_phy_curation_status(force=True, final=True)
        if self._phy_working_dir is not None:
            self._append_phy_log_summary(self._phy_working_dir / "phy.log")
        self._phy_process = None
        self._phy_working_dir = None
        self._phy_last_counts = None
        self._release_phy_session_claim()
        if self._process is None or self._process.state() == QProcess.ProcessState.NotRunning:
            self.run_phy.setEnabled(True)
            if not self._cell_explorer_is_running():
                self.launch_cell_explorer.setEnabled(True)

    def _phy_error_occurred(self, error: QProcess.ProcessError) -> None:
        self._phy_status_timer.stop()
        self._phy_process = None
        self._phy_working_dir = None
        self._phy_last_counts = None
        self._release_phy_session_claim()
        if self._process is None or self._process.state() == QProcess.ProcessState.NotRunning:
            self.run_phy.setEnabled(True)
            if not self._cell_explorer_is_running():
                self.launch_cell_explorer.setEnabled(True)
        QMessageBox.critical(self, "Open Phy failed", f"Phy process failed to start: {error.name}")

    def _run_phy(self, sorting_folder: Path) -> None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, "Run active", "Cannot launch Phy while a pipeline job is running.")
            return
        if self._phy_is_running():
            QMessageBox.warning(self, "Phy already active", "A Phy process is already running.")
            return
        try:
            settings = self._collect_settings()
            if self._persistent_session_is_active(settings):
                raise RuntimeError(
                    "A persistent Run still owns this session. Wait for it to finish or cancel it before Phy."
                )
            params_path = self._resolve_phy_params_path(sorting_folder, prefer_postprocessed=False)
            phy_program = self._resolve_phy_program()
            working_dir = params_path.parent
            run_root = sorting_folder.parent if sorting_folder.name == "sorter_output" else sorting_folder
            session_dir = run_root.parent.resolve()
            from src.execution.session import acquire_manual_session_claim

            claim_token = acquire_manual_session_claim(session_dir=session_dir, owner="Phy")
            self._phy_session_claim = (session_dir, claim_token)
            self._append_log(f"\n=== Launching Phy ===\n{phy_program} template-gui {params_path.name}\n")
            self._append_log(f"Working directory: {working_dir}\n")
            process = QProcess(self)
            process_environment = QProcessEnvironment.systemEnvironment()
            process_environment.insert("CUDA_VISIBLE_DEVICES", "")
            process.setProcessEnvironment(process_environment)
            process.setProgram(phy_program)
            process.setArguments(["template-gui", params_path.name])
            process.setWorkingDirectory(str(working_dir))
            process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
            process.finished.connect(self._phy_finished)
            process.errorOccurred.connect(self._phy_error_occurred)
            self._phy_process = process
            self._phy_working_dir = working_dir
            self._phy_last_counts = None
            self.run_phy.setEnabled(False)
            process.start()
            if not process.waitForStarted(3000):
                self._phy_error_occurred(process.error())
                return
            from src.execution.session import update_manual_session_claim_pid

            try:
                update_manual_session_claim_pid(
                    session_dir=session_dir,
                    token=claim_token,
                    child_pid=int(process.processId()),
                )
            except Exception:
                process.kill()
                process.waitForFinished(3000)
                raise
            QTimer.singleShot(3000, lambda: self._append_phy_curation_status(force=True))
            QTimer.singleShot(3000, lambda path=working_dir / "phy.log": self._append_phy_log_summary(path))
            self._phy_status_timer.start()
            self.run_detail_tabs.setCurrentWidget(self.execution_log_page)
        except Exception as exc:
            self._release_phy_session_claim()
            QMessageBox.critical(self, "Open Phy failed", str(exc))

    def _force_stop_process(self) -> None:
        if self._process is None or self._process.state() == QProcess.ProcessState.NotRunning:
            if self._basepath_dialog_open or self.basepath.isModified() or self._selection_preview_state == "loading":
                self.force_stop.setEnabled(False)
                return
            # Keep this click bound to what was displayed before any refresh.
            if self._persistent_cancel_target() is not None:
                self._request_persistent_run_cancel()
                return
            self._refresh_persistent_run_monitor()
            self._append_log("\n=== Force stop requested, but no pipeline job is running ===\n")
            return
        process = self._process
        if self._process_selection != self._run_selection_key() or self.basepath.isModified():
            self.force_stop.setEnabled(False)
            return
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setWindowTitle("Force stop")
        dialog.setText(f"Stop the active local run for {self.basepath.text()}?")
        stop_button = dialog.addButton("Stop", QMessageBox.ButtonRole.DestructiveRole)
        dialog.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(stop_button)
        dialog.exec()
        if (dialog.clickedButton() is not stop_button or self._process is not process
                or process.state() == QProcess.ProcessState.NotRunning
                or self._process_selection != self._run_selection_key() or self.basepath.isModified()):
            return
        self._force_stop_requested = True
        self._process_stop_escalated = False
        self._append_log("\n=== Force stop requested ===\n")
        self._set_running(False)
        self._kill_process_tree()
        QTimer.singleShot(2500, self._escalate_force_stop)

    def _legacy_mutating_session_dir(
        self, settings: PipelineGuiSettings, mode: RunMode
    ) -> Path | None:
        """Resolve the canonical output session touched by a legacy GUI process."""
        if mode != "noise_label":
            return None
        sorting_folder = settings.postprocess_sorting_folder()
        if sorting_folder is not None:
            run_root = sorting_folder.parent if sorting_folder.name == "sorter_output" else sorting_folder
            return run_root.parent.resolve()
        local_output_dir = settings.local_output_dir
        return local_output_dir.resolve() if local_output_dir is not None else None

    def _legacy_process_group_is_stopped(self) -> bool:
        pid = self._legacy_process_group_pid
        if pid is None or pid <= 0:
            return True
        if os.name == "nt":
            # Windows taskkill / QProcess do not expose an equivalent safe
            # process-group probe.  Do not infer worker termination from a
            # generic error; the finished callback is the conclusive signal.
            return self._process is None
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False

    def _release_legacy_process_session_claim(self) -> bool:
        claim = self._legacy_process_session_claim
        if claim is None:
            return True
        if not self._legacy_process_group_is_stopped():
            QTimer.singleShot(250, self._release_legacy_process_session_claim)
            return False
        self._legacy_process_session_claim = None
        self._legacy_process_group_pid = None
        from src.execution.session import release_manual_session_claim

        release_manual_session_claim(session_dir=claim[0], token=claim[1])
        return True

    def _ap_voltage_scale(self, expected_sources, sorting_dirs, ports):
        from ..astersort import voltage_scale

        scale = voltage_scale(expected_sources, sorting_dirs, ports)
        if scale is None:
            text, ok = QInputDialog.getText(
                self, "WILD-X voltage calibration",
                "No common voltage scale could be verified.\n"
                "Enter µV/count only if all selected AP streams share the same scale and zero offset.\n"
                "Cancel if unsure.",
            )
            if not ok:
                return
            gain = float(text.strip())
            if not np.isfinite(gain) or gain <= 0:
                raise ValueError("Enter a positive, finite voltage calibration in µV/count.")
            scale = gain, 0., "User supplied µV/count for signed AP counts"
        return scale

    def _analysis_selection(self, settings):
        return (self._run_selection_key(), self._source_binding(settings), settings.local_output_dir,
                self.lfp_analysis.selection(settings), self.overwrite_local.isChecked())

    def _finish_selected_analysis(self, run_dir, request) -> None:
        try:
            if self._closing or self.basepath.isModified() or (run_dir and run_dir != self._active_run_dir):
                raise ValueError("The selected Run changed.")
            settings = self._collect_settings()
            if self._analysis_selection(settings) != request:
                raise ValueError("The recording, channels or detector options changed. Review LFP Analysis.")
            if self._check_run_action(settings.local_output_dir) is None:
                if self.local_progress.current == "LFP Analysis":
                    self.local_progress.finish("Cancelled")
                return
            if self.local_progress.current != "LFP Analysis":
                self._begin_local_progress(["LFP Analysis"])
            self.tabs.setCurrentWidget(self.ephys_pages)
            self.ephys_pages.setCurrentWidget(self.lfp_analysis_page)
            self._sync_workspace_panels()
            self.lfp_analysis.start_detection(overwrite=request[-1])
        except Exception as exc:
            if self.local_progress.current == "LFP Analysis":
                self.local_progress.finish("Failed", str(exc))
            self._append_warning_log(f"LFP Analysis skipped: {exc}\n")
            QMessageBox.warning(self, "LFP Analysis", str(exc))

    def _confirm_local_overwrite(self, output, actions) -> bool:
        from ..behavior_output import require_local

        require_local(output)
        choices = "\n".join(f"  • {action}" for action in actions)
        return QMessageBox.warning(
            self, "Overwrite local results?",
            f"Recompute the selected steps and replace their local results?\n\n{choices}\n\n"
            f"Only Local work will be changed:\n{output}\n\n"
            "Files on Storage will not be overwritten.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Yes

    def _process_selected(self) -> None:
        if self._local_job_active or self._behavior_active():
            return
        try:
            if self.lfp_analysis.process is not None or self._pending_lfp_analysis is not None:
                raise ValueError("LFP Analysis is already running or waiting for a Run.")
            session = self.run_session.isChecked()
            from .config_model import spike_run_mode

            pre = self.run_pre.isChecked()
            sorting = self.run_sorter.isChecked()
            post = self.run_post.isChecked()
            mode = spike_run_mode(pre, sorting, post)
            lfp = self.run_lfp.isChecked()
            analysis = self.run_analysis.isChecked()
            if not (session or mode or lfp or analysis):
                raise ValueError("Select at least one step in Run.")
            settings = self._collect_settings()
            output = settings.local_output_dir
            if not output or self.basepath.isModified():
                raise ValueError("Select and verify a Basepath first.")
            if mode and not settings.multi_day_enabled:
                from ..behavior_output import require_local

                require_local(output)
            p = settings.preprocess
            if sorting and (not p.sorter or p.sorter == "disabled"):
                raise ValueError("Choose a sorter under Ephys > Sorting > Preprocess.")
            if pre and (sorting or post) and not p.save_concatenated_dat:
                raise ValueError("Enable Save processed concatenated DAT to prepare the selected spike input.")
            if lfp and not (p.make_lfp or p.state_score):
                raise ValueError("Select Make LFP or Run state scoring under LFP & State.")

            # Only the submitted snapshot changes. A later Run retains the user's options.
            overwrite = self.overwrite_local.isChecked()
            p.overwrite = overwrite and (pre or sorting or session or lfp)
            settings.postprocess.overwrite = overwrite and post
            p.run_sorter = sorting
            p.digital_inputs = session and p.digital_inputs
            p.analog_inputs = session and p.analog_inputs
            p.export_intermediate_dat = False
            p.make_lfp = lfp and p.make_lfp
            p.state_score = lfp and p.state_score
            request = None
            if analysis:
                request = self._analysis_selection(settings)
                saved = self.lfp_analysis.find_saved_lfp(settings, self._recording_root(settings))
                if saved is None:
                    p.make_lfp = True
            if p.state_score and not (output / f"{settings.basename}.lfp").is_file():
                p.make_lfp = True
            if p.make_lfp and not (lfp and self.make_lfp.isChecked()):
                self._append_log("Preparing LFP automatically for the selected steps.\n")
            if pre and p.remove_ttl_artifacts:
                self._append_log("Preparing digital events for TTL artifact removal.\n")
            if pre and not overwrite:
                from ..products import stored_preprocess

                previous = self._run_local_job(
                    "Verifying saved preprocessing…",
                    lambda: stored_preprocess(settings, pair_existing_sorting=post and not sorting),
                )
                if previous is not None:
                    self._append_log(f"Reused matching preprocessing from Storage · {previous.dat_path}\n")
                    pre = False
                    mode = spike_run_mode(False, sorting, post)
            if sorting and not pre:
                from ..products import sorting_input

                prior = sorting_input(settings)
                self._append_log(f"Sorting input · {prior.dat_path}\n")
            if post and not sorting:
                target = settings.postprocess_sorting_folder()
                if target is None and not settings.postprocess_is_skipped():
                    self.tabs.setCurrentWidget(self.ephys_pages)
                    self.ephys_pages.setCurrentWidget(self.ephys_page)
                    self.ephys_tabs.setCurrentIndex(1)
                    self.sorting_phy_folder.setFocus()
                    raise ValueError("No existing sorting result. Browse for a Phy folder or select Sorting.")
                if target is not None:
                    settings.postprocess.sorting_phy_folder = str(target)
                    self._append_log(f"Postprocess input · {target}\n")
            if overwrite:
                actions = [step.text().replace("&&", "&") for step in (
                    self.run_session, self.run_pre, self.run_sorter, self.run_post, self.run_lfp, self.run_analysis,
                ) if step.isChecked()]
                if not self._confirm_local_overwrite(output, actions):
                    return
            original = _default_output_storage_dir(settings) if settings.multi_day_enabled else settings.preprocess_source_path
            changes = OutputChanges.capture(output, settings.basename, "Ephys", original)
            prepared = set()
            if not pre and (session or p.make_lfp or p.state_score):
                if not self._prepare_selected_session(settings, prepared, queue_analysis=bool(request and not mode)):
                    return
            if mode:
                run_dir = self._start_run(mode, settings=settings)
                if run_dir:
                    changes.save(run_id=run_dir.name, completed=prepared)
                if run_dir and request:
                    self._pending_lfp_analysis = run_dir, request
                    self._append_log("LFP Analysis queued. Keep this GUI open on the same session.\n")
                    self.lfp_analysis.show_status("Waiting for Spike sorting. Keep this GUI open.")
            else:
                changes.save(completed=prepared)
                if request:
                    self._finish_selected_analysis(None, request)
        except Exception as exc:
            if self.local_progress.current and self.lfp_analysis.process is None:
                self.local_progress.finish("Failed", str(exc))
            self._append_warning_log(f"Process selected: {exc}\n")
            QMessageBox.warning(self, "Process selected", str(exc))

    def _prepare_selected_session(self, settings: PipelineGuiSettings, prepared: set[str], *, queue_analysis=False) -> bool:
        from src.execution.session import acquire_manual_session_claim, release_manual_session_claim
        from ..behavior_output import require_local
        from ..runtime_prep import prepare_session_products
        from ..wildx_np import ensure_separate_output
        from .session_locks import SessionLocks

        source, output = settings.preprocess_source_path, settings.local_output_dir
        if settings.multi_day_enabled or source is None or output is None or source.name != output.name:
            raise ValueError("For standalone preparation, select one original Basepath and its Local work folder.")
        if self._selection_preview_state != "ready":
            raise ValueError("Verify the recording preview before preparing session files.")
        require_local(output)
        ensure_separate_output(output, source)
        self._verify_run_source(settings)
        viewer = self._viewer_for_settings(settings)
        if viewer is not None:
            if viewer.require_verified_paint and not viewer.canvas.waveform_painted:
                raise ValueError("Wait for the verified waveform to appear.")
            if viewer.recording.nonidentity_channels and (
                set(settings.preprocess.reject_channels) - set(viewer.recording.pipeline_channel_ids or ())
            ):
                raise ValueError("Some Bad channels are outside the verified chanMap numbering.")
            if viewer.recording.channel_mapping_issue or not self._viewer_metadata_matches(settings, viewer):
                raise ValueError(viewer.recording.channel_mapping_issue or "Reload the selected recording metadata.")
        merged_ap = None
        if viewer is not None and viewer.recording.np2_ports:
            recording = viewer.recording
            if settings.preprocess.analog_inputs:
                raise ValueError("Clear Analog in Session & Events for WILD-X NP2. Use Behavior > IMU (WILD-X) for motion data.")
            paths = self._aster_sort_source_paths(settings, source)
            if not recording.map_path or [c.path.resolve() for c in recording.chunks] != paths:
                raise ValueError("Verify the selected WILD-X AP order and chanMap.")
            scale = None
            from ..products import existing_product

            session_source = None if settings.preprocess.make_lfp or settings.preprocess.state_score else source
            if existing_product(output, session_source, f"{output.name}.session.mat",
                                overwrite=settings.preprocess.overwrite and self.run_session.isChecked()) is None:
                scale = self._ap_voltage_scale(paths, [], recording.np2_ports)
                if scale is None:
                    return False
            merged_ap = (paths, recording.map_path, scale, recording.np2_unconfirmed)
        elif not has_wildx_np_marker(source):
            chanmap = self._preprocess_chanmap_path(settings)
            if chanmap is None or not chanmap.is_file():
                raise ValueError("Load the recorded chanMap.mat under XML and channel map.")
            settings.chanmap_path = str(chanmap)
        if self._check_run_action(output) is None:
            return False
        self._verify_run_source(settings)
        output.mkdir(parents=True, exist_ok=True)
        locks = SessionLocks(output)
        try:
            token = acquire_manual_session_claim(session_dir=output, owner="Session and LFP preparation")
            try:
                refresh_session = self.run_session.isChecked()
                stages = ["Session & Events"]
                if settings.preprocess.make_lfp or (merged_ap is not None and settings.preprocess.state_score):
                    stages.append("LFP generation")
                if settings.preprocess.state_score:
                    stages.append("State scoring")
                if queue_analysis:
                    stages.append("LFP Analysis")
                files = self._run_local_job(
                    "Checking session files…",
                    lambda report: prepare_session_products(settings, merged_ap=merged_ap,
                                                            refresh_session=refresh_session, progress=report),
                    stages=stages,
                )
            finally:
                release_manual_session_claim(session_dir=output, token=token)
        finally:
            locks.release()
        for path in files:
            location = "Local" if path.parent.resolve() == output.resolve() else "Storage"
            if path.resolve().is_relative_to(output.resolve()):
                prepared.add(path.resolve().relative_to(output.resolve()).as_posix())
            self._append_log(f"{location} · {path}\n")
        if settings.preprocess.digital_inputs and not any(
            path.name.lower().endswith("digitalin.events.mat") for path in files
        ):
            self._append_warning_log("No digital events found for the selected recordings.\n")
        if settings.preprocess.analog_inputs and not any(
            path.name.lower().endswith((".analoginput.behavior.mat", ".pulses.events.mat")) for path in files
        ):
            self._append_warning_log("No analog events found for the selected recordings.\n")
        self.lfp_analysis.schedule_event_scan()
        return True

    def _start_run(self, mode: RunMode, *, settings: PipelineGuiSettings | None = None) -> Path | None:
        if self._behavior_active():
            return
        preview_ready = self._selection_preview_state == "ready" or (
            self._selection_preview_state == "postprocess-only" and mode in {"postprocess", "noise_label"}
        )
        if self.basepath.isModified() or not preview_ready:
            QMessageBox.information(self, "Recording preview", "Verify the selected recording metadata before running.")
            return
        viewer = self._primary_recording_viewer
        if mode in ("all", "preprocess", "preprocess_postprocess", "sorting", "sorting_postprocess") and viewer is not None and viewer.recording.np2_ports:
            QMessageBox.information(
                self, "WILD-X AP preview",
                "For merged NP2 recordings, use Session & Events, LFP & State, LFP Analysis or Behavior. "
                "Spike preprocessing and sorting require NP1 acquisition metadata.",
            )
            return
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, "Run already active", "A pipeline job is already running.")
            return
        try:
            if settings is None:
                settings = self._collect_settings()
        except Exception as exc:
            QMessageBox.critical(self, "Invalid settings", str(exc))
            return
        approved_run = self._check_run_action(settings.local_output_dir)
        if approved_run is None:
            return
        try:
            self._verify_run_source(settings)
        except Exception as exc:
            self._invalidate_recording_selection(str(exc))
            QMessageBox.critical(self, "Recording selection changed", self.signal_empty_text.text())
            return
        confirmed_input = self._verified_source, self._verified_input_stamps

        viewer = self._viewer_for_settings(settings)
        if viewer is not None and viewer.require_verified_paint and not viewer.canvas.waveform_painted:
            QMessageBox.information(self, "Recording preview", "Wait for the verified waveform to appear before running.")
            return
        if viewer is not None:
            recording = viewer.recording
            issue = recording.channel_mapping_issue
            if not self._viewer_metadata_matches(settings, viewer):
                issue = "The recording metadata changed. Reload the Basepath preview before running."
            elif recording.nonidentity_channels and (
                set(settings.preprocess.reject_channels) - set(recording.pipeline_channel_ids or ())
            ):
                issue = "Some Bad channels are outside the verified chanMap numbering."
            if issue:
                QMessageBox.warning(self, "Channel metadata unresolved", issue)
                return

        if mode in {"all", "preprocess", "preprocess_postprocess"} and not settings.multi_day_enabled:
            source = settings.preprocess_source_path or settings.basepath_path
            if source is not None and not has_wildx_np_marker(source):
                loaded_map = self._preprocess_chanmap_path(settings)
                if loaded_map is None or not loaded_map.is_file():
                    QMessageBox.warning(self, "chanMap required", "Load the recorded chanMap.mat before preprocessing.")
                    return
                settings.chanmap_path = str(loaded_map)
        output_dir = settings.local_output_dir
        if mode in {"all", "preprocess", "preprocess_postprocess"} and settings.preprocess.overwrite and output_dir is not None:
            try:
                if self._viewer_blocks_output_changes(
                    output_dir / f"{settings.basename}.dat",
                    output_dir / f"{settings.basename}.lfp",
                    output_dir / f"{settings.basename}.session.mat",
                    output_dir / f"{settings.basename}.xml",
                    output_dir / "chanMap.mat",
                ):
                    return
            except OSError as exc:
                QMessageBox.warning(self, "Cannot verify output paths", str(exc))
                return

        checks = self._read_in_order_dialog("Checking Run inputs", lambda: run_preflight(settings, mode))
        if checks is None:
            return
        blocking = [c for c in checks if c.status == "error"]
        if blocking:
            selection_error = next((check for check in blocking if check.label == "Subsession selection"), None)
            if selection_error is not None:
                self._invalidate_recording_selection(selection_error.detail)
            QMessageBox.critical(self, "Preflight failed", "\n".join(self._format_checks(blocking)))
            return
        try:
            binary = postprocess_binary_identity(settings) if mode == "postprocess" else None
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            QMessageBox.critical(self, "Preflight failed", str(exc))
            return
        warnings = [c for c in checks if c.status == "warn" and c.label != "Overwrite"]
        if warnings:
            answer = QMessageBox.question(
                self,
                "Warnings",
                "\n".join(self._format_checks(warnings)) + "\n\nContinue?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        try:
            current = self._collect_settings()
            if confirmed_input != (self._verified_source, self._verified_input_stamps):
                raise ValueError("The verified recording changed during Run confirmation.")
            if current.local_output_dir != settings.local_output_dir:
                raise ValueError("The output directory changed during Run confirmation.")
            self._verify_run_source(current)
            if mode == "postprocess" and postprocess_binary_identity(current) != binary:
                raise ValueError("The selected Postprocess binary or its format changed during confirmation.")
        except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
            self._invalidate_recording_selection(str(exc))
            QMessageBox.critical(self, "Recording selection changed", self.signal_empty_text.text())
            return

        if self._check_run_action(settings.local_output_dir, expected=approved_run) is None:
            return
        self._force_stop_requested = False
        self._process_stop_escalated = False
        if mode != "noise_label":
            return self._start_persistent_run(settings, mode)
        session_dir = self._legacy_mutating_session_dir(settings, mode)
        if session_dir is not None:
            try:
                from src.execution.session import acquire_manual_session_claim

                claim_token = acquire_manual_session_claim(
                    session_dir=session_dir, owner="Legacy noise labeling"
                )
                self._legacy_process_session_claim = (session_dir, claim_token)
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "Session is active",
                    f"Cannot start noise labeling because this session is active: {exc}",
                )
                return
        self._set_running(True)
        self._append_log(f"\n=== Running {mode} ===\n")
        try:
            fd, config_name = tempfile.mkstemp(prefix="preprocess_gui_", suffix=".json")
            os.close(fd)
            config_path = Path(config_name)
            settings.save(config_path)
        except Exception as exc:
            self._set_running(False)
            self._release_legacy_process_session_claim()
            QMessageBox.critical(self, "Run failed", f"Could not prepare legacy run: {exc}")
            return
        process = QProcess(self)
        process.setProgram(sys.executable)
        process.setArguments([
            "-m",
            "src.preprocess.gui.run_pipeline",
            "--config",
            str(config_path),
            "--mode",
            mode,
        ])
        process.setWorkingDirectory(str(REPO_ROOT))
        process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        if os.name != "nt" and hasattr(process, "setChildProcessModifier"):
            process.setChildProcessModifier(os.setsid)
        process.readyReadStandardOutput.connect(self._read_process_stdout)
        process.readyReadStandardError.connect(self._read_process_stderr)
        process.finished.connect(self._process_finished)
        process.errorOccurred.connect(self._process_error_occurred)
        self._process = process
        self._process_config_path = config_path
        self._process_selection = self._run_selection_key()
        self._process_result = None
        self._process_error = None
        self._process_tail = ""
        process.start()
        if not process.waitForStarted(3000):
            self._process_error_occurred(process.error())
            return
        claim = self._legacy_process_session_claim
        if claim is not None:
            try:
                from src.execution.session import update_manual_session_claim_pid

                update_manual_session_claim_pid(
                    session_dir=claim[0], token=claim[1], child_pid=int(process.processId())
                )
                self._legacy_process_group_pid = int(process.processId())
            except Exception:
                process.kill()
                process.waitForFinished(3000)
                self._release_legacy_process_session_claim()
                if self._process is process:
                    self._process = None
                if self._process_config_path == config_path:
                    config_path.unlink(missing_ok=True)
                    self._process_config_path = None
                self._set_running(False)
                QMessageBox.critical(
                    self,
                    "Run failed",
                    "Noise labeling started, but its session claim could not be updated. "
                    "The process was stopped before continuing.",
                )
                return

    def _start_persistent_run(self, settings: PipelineGuiSettings, mode: RunMode) -> Path | None:
        try:
            requested = RequestedBackend(settings.execution.requested_backend.lower())
            capabilities = (
                None
                if requested == RequestedBackend.LOCAL
                else self._slurm_capabilities or detect_slurm_capabilities(timeout=3.0)
            )
            resolved, capabilities = resolve_backend(
                requested,
                require_sacct=settings.execution.require_sacct,
                capabilities=capabilities,
            )
            if requested != RequestedBackend.LOCAL:
                self._slurm_capabilities = capabilities
            execution = settings.execution.to_execution_config(resolved_backend=resolved)
            def submit():
                return create_run(settings=settings, execution=execution, mode=mode, capabilities=capabilities)

            if mode in ("postprocess", "preprocess_postprocess"):
                run_dir = self._run_local_job("Verifying existing sorting inputs…", submit)
            else:
                run_dir = submit()
        except Exception as exc:
            QMessageBox.critical(self, "Persistent Run submission failed", str(exc))
            return
        self._set_active_run(run_dir, session_dir=settings.local_output_dir)
        self.sorter_config_path.setText(settings.preprocess.sorter_config_path)
        self.execution_resolved.setText(f"Using {resolved.value.capitalize()} for this Run.")
        if not self._launch_persistent_controller([]):
            self._append_warning_log(
                f"[WARN] Run was created but its controller did not start: {run_dir}\n"
            )
            return
        self._append_log(
            f"\n=== Persistent {mode} Run submitted ===\n"
            f"Run directory: {run_dir}\n"
            f"Requested backend: {requested.value}\n"
            f"Resolved backend: {resolved.value}\n"
            "The spike stages continue if the GUI closes. Queued LFP Analysis requires this window.\n"
        )
        self.run_detail_tabs.setCurrentWidget(self.execution_progress_page)
        QTimer.singleShot(750, self._refresh_persistent_run_monitor)
        return self._active_run_dir

    def _read_process_stdout(self) -> None:
        process = self._process
        if process is None:
            return
        text = bytes(process.readAllStandardOutput()).decode(errors="replace")
        self._handle_process_output(text)

    def _read_process_stderr(self) -> None:
        process = self._process
        if process is None:
            return
        text = bytes(process.readAllStandardError()).decode(errors="replace")
        self._queue_log(text)

    def _handle_process_output(self, text: str) -> None:
        combined = self._process_tail + text
        lines = combined.splitlines(keepends=True)
        self._process_tail = ""
        for line in lines:
            if not line.endswith(("\n", "\r")):
                self._process_tail = line
                continue
            stripped = line.strip()
            if stripped.startswith(RESULT_PREFIX):
                try:
                    self._process_result = json.loads(stripped.removeprefix(RESULT_PREFIX))
                except json.JSONDecodeError:
                    self._queue_log(line)
            elif stripped.startswith(ERROR_PREFIX):
                try:
                    self._process_error = json.loads(stripped.removeprefix(ERROR_PREFIX))
                except json.JSONDecodeError:
                    self._queue_log(line)
            else:
                self._queue_log(line)

    def _process_finished(self, exit_code: int, _status: QProcess.ExitStatus) -> None:
        if self._process_tail:
            self._handle_process_output("\n")
        self._flush_log_buffer()
        stopped = self._force_stop_requested
        self._force_stop_requested = False
        self._process_stop_escalated = False
        self._set_running(False)
        if self._process_config_path is not None:
            self._process_config_path.unlink(missing_ok=True)
            self._process_config_path = None
        self._process = None
        self._release_legacy_process_session_claim()
        if stopped:
            self._append_log("=== Force stop complete ===\n")
            return
        if exit_code == 0:
            self._append_log("\n=== Run finished ===\n")
            if self._process_result:
                multi_day_result = self._process_result.get("multi_day_result") or {}
                server_basepath = multi_day_result.get("server_basepath")
                if server_basepath:
                    self.basepath.setText(server_basepath)
                    self._reset_behavior_discovery_state()
                    self.multi_day_name.setText(str(multi_day_result.get("name") or self.multi_day_name.text()))
                pre_result = self._process_result.get("preprocess_result") or {}
                sorter_output = pre_result.get("sorter_output_dir")
                sorter_outputs = pre_result.get("sorter_output_dirs") or []
                if sorter_output:
                    self.sorting_phy_folder.setText(sorter_output)
                elif len(sorter_outputs) > 1:
                    self.sorting_phy_folder.clear()
                    local_output_dir = pre_result.get("local_output_dir")
                    if local_output_dir:
                        self.sorting_search_root.setText(local_output_dir)
                    self._append_log(
                        "Multiple sorter folders were created; postprocess will use the sorting search root.\n"
                    )
                self._cleanup_postprocess_caches_from_result(self._process_result)
        else:
            self._append_log("\n=== Run failed ===\n")
            message = f"Pipeline process exited with code {exit_code}."
            if self._process_error:
                err_type = self._process_error.get("type", "Error")
                err_message = self._process_error.get("message", "")
                message = f"{err_type}: {err_message}" if err_message else str(err_type)
            QMessageBox.critical(self, "Run failed", message)
        self._refresh_preview()

    def _cleanup_postprocess_caches_from_result(self, result: dict[str, Any]) -> None:
        # The worker is the cache owner: a returned directory means the saved
        # postprocess configuration intentionally retained it.  Deleting it here
        # used to override delete_analyzer_cache=False after an otherwise
        # successful run.
        del result

    def _remove_tree_with_retry(self, path: Path, *, retries: int = 8, delay: float = 1.0) -> None:
        for attempt in range(retries):
            try:
                shutil.rmtree(path)
                return
            except PermissionError:
                if attempt >= retries - 1:
                    raise
                time.sleep(delay)

    def _descendant_pids(self, root_pid: int) -> list[int]:
        proc_root = Path("/proc")
        if os.name == "nt" or not proc_root.exists() or root_pid <= 0:
            return []
        children: dict[int, list[int]] = {}
        for stat_path in proc_root.glob("[0-9]*/stat"):
            try:
                text = stat_path.read_text(encoding="utf-8", errors="replace")
                rparen = text.rfind(")")
                if rparen < 0:
                    continue
                pid = int(stat_path.parent.name)
                fields = text[rparen + 2 :].split()
                if len(fields) < 2:
                    continue
                ppid = int(fields[1])
            except Exception:
                continue
            children.setdefault(ppid, []).append(pid)

        descendants: list[int] = []
        stack = list(children.get(root_pid, []))
        while stack:
            pid = stack.pop()
            descendants.append(pid)
            stack.extend(children.get(pid, []))
        return descendants

    def _send_signal_to_process_tree(self, sig: signal.Signals) -> None:
        process = self._process
        if process is None:
            return
        pid = int(process.processId())
        if os.name == "nt" and pid > 0:
            QProcess.startDetached("taskkill", ["/PID", str(pid), "/T", "/F"])
            return
        if pid > 0:
            descendants = self._descendant_pids(pid)
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                pass
            for child_pid in reversed(descendants):
                try:
                    os.kill(child_pid, sig)
                except ProcessLookupError:
                    pass
                except OSError:
                    pass
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except OSError:
                pass
        else:
            if sig == signal.SIGKILL:
                process.kill()
            else:
                process.terminate()

    def _kill_process_tree(self) -> None:
        self._send_signal_to_process_tree(signal.SIGTERM)

    def _escalate_force_stop(self) -> None:
        process = self._process
        if not self._force_stop_requested or process is None:
            return
        if process.state() == QProcess.ProcessState.NotRunning:
            return
        if self._process_stop_escalated:
            return
        self._process_stop_escalated = True
        self._append_log("=== Force stop escalation: killing remaining worker processes ===\n")
        self._send_signal_to_process_tree(signal.SIGKILL)
        process.kill()
        QTimer.singleShot(1500, self._detach_stuck_process_after_force_stop)

    def _detach_stuck_process_after_force_stop(self) -> None:
        process = self._process
        if not self._force_stop_requested or process is None:
            return
        if process.state() == QProcess.ProcessState.NotRunning:
            return
        self._append_warning_log(
            "[WARN] Pipeline process did not report exit after SIGKILL; detaching GUI state.\n"
        )
        self._set_running(False)

    def _process_error_occurred(self, error: QProcess.ProcessError) -> None:
        self._force_stop_requested = False
        self._process_stop_escalated = False
        self._set_running(False)
        if self._process_config_path is not None:
            self._process_config_path.unlink(missing_ok=True)
            self._process_config_path = None
        self._process = None
        # A generic QProcess error is not evidence that descendants are gone.
        # Retain the manual claim until the process group probe proves it.
        self._release_legacy_process_session_claim()
        QMessageBox.critical(self, "Run failed", f"Pipeline process failed to start: {error.name}")

    def _approve_viewer_close(self) -> bool:
        # Temporary analysis roles have no session file to save on exit.
        return all(viewer.approve_discard() for viewer in self._opened_recording_viewers()
                   if viewer.recording.session_path is not None)

    def closeEvent(self, event: Any) -> None:
        if self._local_job_active:
            event.ignore()
            self.run_detail_tabs.setCurrentWidget(self.execution_progress_page)
            self.statusBar().showMessage("Wait for local processing to finish before closing.", 5000)
            return
        if self.lfp_analysis.process is not None:
            QMessageBox.warning(self, "LFP detection active", "Cancel LFP detection or wait for it to finish before closing.")
            event.ignore()
            return
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            if self._force_stop_requested:
                if not self._approve_viewer_close():
                    event.ignore()
                    return
                self._send_signal_to_process_tree(signal.SIGKILL)
                self._process.kill()
                self._append_log("\n=== Closing GUI after force stop request ===\n")
                self._stop_preview_monitors()
                super().closeEvent(event)
                return
            QMessageBox.warning(
                self,
                "Run active",
                "A pipeline job is still running. Wait for it to finish or use Force stop to terminate the run.",
            )
            event.ignore()
            return
        if self._phy_is_running():
            QMessageBox.warning(
                self,
                "Phy active",
                "A Phy process is still running. Close Phy first so the GUI can write the final curation summary.",
            )
            event.ignore()
            return
        cell_explorer_running = self._cell_explorer_is_running()
        if cell_explorer_running:
            dialog = QMessageBox(self)
            dialog.setIcon(QMessageBox.Icon.Warning)
            dialog.setWindowTitle("CellExplorer active")
            dialog.setText("A CellExplorer MATLAB process is still running.")
            terminate_button = dialog.addButton("Terminate and close", QMessageBox.ButtonRole.DestructiveRole)
            dialog.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            dialog.setDefaultButton(terminate_button)
            dialog.exec()
            if dialog.clickedButton() is not terminate_button:
                event.ignore()
                return
        if not self._approve_viewer_close():
            event.ignore()
            return
        if cell_explorer_running:
            self._terminate_cell_explorer_process()
            if self._cell_explorer_is_running():
                event.ignore()
                return
            self._append_log("\n=== Terminated CellExplorer MATLAB process while closing GUI ===\n")
        self._save_last_settings()
        self._stop_preview_monitors()
        super().closeEvent(event)

    def _stop_preview_monitors(self) -> None:
        self._closing = True
        self._remove_lfp_viewer()
        self._refresh_timer.stop()
        self._run_monitor_timer.stop()
        self._cancel_run_monitor_read()
        self._phy_status_timer.stop()
        self._watch_channel_files()
        self._preview_read_timer.stop()
        if self._preview_read is not None:
            self._preview_read[1].cancel()
            self._preview_read = None

    def _set_running(self, running: bool) -> None:
        for button in [
            self.run_panel,
            self.run_phy,
            self.launch_cell_explorer,
            self.run_noise_label,
            self.run_behavior,
            self.browse_move_storage,
            self.move_outputs,
        ]:
            button.setEnabled(not running)
        if self._phy_is_running():
            self.run_phy.setEnabled(False)
        if self._cell_explorer_is_running():
            self.launch_cell_explorer.setEnabled(False)
            self.run_phy.setEnabled(False)
        self.force_stop.setEnabled(running)

    def _append_log(self, text: str, *, warning: bool = False) -> None:
        self.log.moveCursor(QTextCursor.MoveOperation.End)
        cursor = self.log.textCursor()
        fmt = QTextCharFormat()
        fmt.setForeground(QColor("#ff8a80" if warning else "#d4d4d4"))
        cursor.insertText(text, fmt)
        self.log.moveCursor(QTextCursor.MoveOperation.End)

    def _append_warning_log(self, text: str) -> None:
        self._append_log(text, warning=True)

    def _queue_log(self, text: str) -> None:
        if not text:
            return
        self._log_buffer += text
        if len(self._log_buffer) > 8192:
            self._flush_log_buffer()
        elif not self._log_flush_timer.isActive():
            self._log_flush_timer.start()

    def _flush_log_buffer(self) -> None:
        if not self._log_buffer:
            return
        text = self._log_buffer
        self._log_buffer = ""
        self._append_log(text)

def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    options, qt_arguments = parser.parse_known_args()
    app = QApplication.instance() or QApplication([sys.argv[0], *qt_arguments])
    window = MainWindow(startup_config=options.config)
    window._fit_to_available_screen()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
