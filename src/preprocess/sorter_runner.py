from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import signal
import subprocess
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, asdict
from functools import lru_cache
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import time
import warnings
from typing import Any
import ast

import numpy as np
import spikeinterface.extractors as se
import yaml
from scipy.io import loadmat, savemat
from spikeinterface.core.job_tools import job_keys as _SI_JOB_KEYS

from .io import atomic_write_json, load_xml_metadata
from .paths import find_project_root
from .recording import apply_preprocessing, attach_probe_from_chanmap, select_recording_channels
from .channel_layout import NoActiveChannels, load_channel_layout, validate_channel_ids
from ..phy_metadata import read_phy_params, write_phy_shank_metadata
from src.worker_defaults import default_worker_count


class _LazySorterModule:
    """Load SpikeInterface's complete sorter registry only when used."""

    _module = None

    def __getattr__(self, name: str):
        if self._module is None:
            self._module = importlib.import_module("spikeinterface.sorters")
        return getattr(self._module, name)


ss = _LazySorterModule()


def _default_parallel_n_jobs() -> int:
    return default_worker_count()


_SORTER_ALIASES = {
    "kilosort": "kilosort",
    "kilosort2.5": "kilosort2_5",
    "kilosort2_5": "kilosort2_5",
    "kilosort25": "kilosort2_5",
    "kilosort4": "kilosort4",
    "terasort": "terasort",
}

_INSTALLED_SORTERS = tuple(_SORTER_ALIASES.keys())
_MATLAB_SORTER_INPUTS = {"kilosort", "kilosort2.5", "kilosort2_5", "kilosort25"}

_KILOSORT1_WRAPPER_ALIASES = {
    "GPU": "useGPU",
    "fshigh": "freq_min",
    "fslow": "freq_max",
    "spkTh": "detect_threshold",
}
_KILOSORT25_WRAPPER_ALIASES = {
    "fshigh": "freq_min",
    "Th": "projection_threshold",
    "spkTh": "detect_threshold",
    "ThPre": "preclust_threshold",
}

_KILOSORT1_BOOL_PARAMS = {
    "car",
    "useGPU",
    "delete_recording_dat",
    "parfor",
    "shuffle_clusters",
    "progress_bar",
}

_KILOSORT1_FLOAT_VECTOR_PARAMS = {
    "loc_range",
    "long_range",
    "Th",
    "lam",
    "momentum",
}
_KILOSORT25_BOOL_PARAMS = {
    "car",
    "delete_recording_dat",
    "do_correction",
    "keep_good_only",
    "progress_bar",
    "save_rez_to_mat",
    "skip_kilosort_preprocessing",
}
_KILOSORT25_FLOAT_VECTOR_PARAMS = {
    "projection_threshold",
    "momentum",
}
_KILOSORT25_OPS_OVERRIDE_KEYS = {
    "GPU",
    "mergeShapeEnable",
    "mergeShapeMinCorr",
    "mergeShapeExcludeMs",
    "mergeShapeWindowMs",
    "mergeTemplateSimThr",
    "nSkipCov",
    "nskip",
    "reorder",
    "useRAM",
}

_KILOSORT1_ALLOWED_PARAM_KEYS: set[str] | None = None
_KILOSORT25_ALLOWED_PARAM_KEYS: set[str] | None = None
_KILOSORT4_ALLOWED_PARAM_KEYS: set[str] | None = None
_KILOSORT4_BOOL_PARAMS = {
    "do_CAR",
    "clear_cache",
    "delete_recording_dat",
    "progress_bar",
}
_JOB_KWARG_KEYS = set(_SI_JOB_KEYS)
SORTER_PARTITION_MANIFEST = "sorter_partition_manifest.json"


@dataclass(frozen=True)
class SorterPartition:
    name: str
    mode: str
    channels_0based: list[int]
    channels_1based: list[int]
    excluded_channels_0based: list[int]
    probe_id: int | None = None
    shank_id: int | None = None
    output_folder: str | None = None
    status: str = "pending"
    skip_reason: str | None = None


def _prepend_to_path(path_to_add: str) -> None:
    existing_path = os.environ.get("PATH", "")
    os.environ["PATH"] = path_to_add + os.pathsep + existing_path


def _prepend_to_windows_path(path_to_add: str) -> None:
    _prepend_to_path(path_to_add)
    existing_path_alt = os.environ.get("Path", "")
    os.environ["Path"] = path_to_add + os.pathsep + existing_path_alt


def _ensure_matlab_shell_env() -> None:
    if _is_windows():
        return
    current = os.environ.get("MATLAB_SHELL", "").strip()
    if current:
        return
    bash_path = shutil.which("bash") or "/bin/bash"
    os.environ["MATLAB_SHELL"] = bash_path


def _repo_root() -> Path:
    return find_project_root(Path(__file__))


def _is_windows() -> bool:
    return os.name == "nt"


@lru_cache(maxsize=1)
def _default_runtime_root(process_id: int, temp_dir: str) -> Path:
    # Atomically create a private directory instead of sharing one fixed /tmp
    # path between users. Include the PID in the cache key for forked workers.
    return Path(tempfile.mkdtemp(prefix=f"preprocess_pipeline_{process_id}_", dir=temp_dir))


def _runtime_root() -> Path:
    override = os.environ.get("PREPROCESS_RUNTIME_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return _default_runtime_root(os.getpid(), tempfile.gettempdir())


def _matlab_shim_dir() -> Path:
    return _runtime_root() / "matlab_shim"


def _path_identity(path: Path) -> str:
    resolved = Path(path).expanduser().resolve()
    return hashlib.sha256(os.fsencode(str(resolved))).hexdigest()[:12]


def _matlab_log_path(output_folder: Path | None = None) -> Path:
    if output_folder is None:
        return _matlab_shim_dir() / "matlab_run.log"
    output_folder = Path(output_folder)
    return _matlab_shim_dir() / (
        f"{output_folder.name}_{_path_identity(output_folder)}_matlab_run.log"
    )


def _sorter_matlab_log_path(output_folder: Path) -> Path:
    return Path(output_folder) / "matlab_run.log"


def _persist_matlab_log(runtime_log: Path, output_folder: Path) -> Path:
    final_log = _sorter_matlab_log_path(output_folder)
    final_log.parent.mkdir(parents=True, exist_ok=True)
    if runtime_log.exists():
        if runtime_log.resolve() != final_log.resolve():
            shutil.copy2(runtime_log, final_log)
    elif not final_log.exists():
        final_log.write_text(
            f"[preprocess] MATLAB log was not created at runtime path: {runtime_log}\n",
            encoding="utf-8",
        )
    return final_log


def _default_sorter_config_path(sorter: str) -> Path:
    s = sorter.lower()
    if s == "kilosort":
        return _repo_root() / "sorter" / "Kilosort1_config.yaml"
    if s in {"kilosort2.5", "kilosort2_5", "kilosort25"}:
        return _repo_root() / "sorter" / "Kilosort2.5_config.yaml"
    if s == "kilosort4":
        return _repo_root() / "sorter" / "Kilosort4_config.yaml"
    if s == "terasort":
        return _repo_root() / "sorter" / "TeraSort_config.yaml"
    raise ValueError(f"Unsupported sorter: {sorter}")


def _default_kilosort1_path() -> Path:
    return _repo_root() / "sorter" / "KiloSort1"


def _default_kilosort25_path() -> Path:
    return _repo_root() / "sorter" / "Kilosort2.5"


def _default_kilosort4_path() -> Path:
    return _repo_root() / "sorter" / "Kilosort4"


def _resolve_matlab_cmd(matlab_path: Path | None) -> str | None:
    if matlab_path is not None:
        mp = Path(matlab_path).expanduser().resolve()
        if mp.is_file() and mp.name.lower() in {"matlab", "matlab.exe"}:
            return str(mp)
        if mp.is_dir():
            candidates = (
                mp / "matlab",
                mp / "matlab.exe",
                mp / "bin" / "matlab",
                mp / "bin" / "matlab.exe",
            )
            for candidate in candidates:
                if candidate.is_file():
                    return str(candidate.resolve())
            raise FileNotFoundError(
                "MATLAB executable was not found under directory: "
                f"{mp}. Checked: " + ", ".join(str(c) for c in candidates)
            )
        raise FileNotFoundError(
            f"Invalid matlab_path: {mp}. Provide MATLAB executable or MATLAB/bin directory."
        )

    matlab_cmd = shutil.which("matlab")
    if matlab_cmd is not None:
        return matlab_cmd

    if _is_windows():
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        root = Path(program_files) / "MATLAB"
        if root.exists():
            versions = sorted([d for d in root.iterdir() if d.is_dir()], reverse=True)
            for vdir in versions:
                candidate = vdir / "bin" / "matlab.exe"
                if candidate.exists():
                    return str(candidate)
    return None


def _inject_matlab_shim(
    matlab_cmd: str,
    matlab_log: Path,
    *,
    matlab_max_workers: int | None = None,
) -> Path:
    shim_dir = _matlab_shim_dir() / f"{matlab_log.stem}_{_path_identity(matlab_log)}"
    shim_dir.mkdir(parents=True, exist_ok=True)
    matlab_job_storage = shim_dir / "jobs"
    matlab_job_storage.mkdir(parents=True, exist_ok=True)
    matlab_job_storage_text = str(matlab_job_storage).replace("'", "''")
    requested_workers = None if matlab_max_workers is None else int(matlab_max_workers)
    if requested_workers is not None and requested_workers < 1:
        requested_workers = 1
    startup_lines = [
        "try",
        "    parallel.gpu.enableCUDAForwardCompatibility(true);",
        "catch",
        "end",
    ]
    if requested_workers is not None:
        startup_lines.extend(
            [
                "try",
                "    if isempty(getCurrentTask())",
                f"        requested_workers = {requested_workers};",
                "        c = parcluster('Processes');",
                f"        c.JobStorageLocation = '{matlab_job_storage_text}';",
                "        detected_max_workers = c.NumWorkers;",
                "        pool_workers = min(requested_workers, detected_max_workers);",
                "        if pool_workers >= 1",
                "            c.NumWorkers = pool_workers;",
                "            try",
                "                c.PreferredPoolNumWorkers = pool_workers;",
                "            catch",
                "            end",
                "            try",
                "                c.NumThreads = 1;",
                "            catch",
                "            end",
                "            pool = gcp('nocreate');",
                "            if ~isempty(pool) && pool.NumWorkers ~= pool_workers",
                "                delete(pool);",
                "                pool = [];",
                "            end",
                "            if isempty(pool)",
                "                parpool(c, pool_workers);",
                "            end",
                "        end",
                "    end",
                "catch ME",
                "    fprintf(2, 'Warning: failed to configure MATLAB process pool: %s\\n', ME.message);",
                "end",
            ]
        )
    startup_m = shim_dir / "startup.m"
    startup_m.write_text("\n".join(startup_lines) + "\n", encoding="utf-8")

    if _is_windows():
        existing_matlabpath = os.environ.get("MATLABPATH", "")
        os.environ["MATLABPATH"] = (
            str(shim_dir)
            if not existing_matlabpath
            else str(shim_dir) + os.pathsep + existing_matlabpath
        )
        shim_path = shim_dir / "matlab.bat"
        matlab_engine_log = str(matlab_log) + ".matlab.log"
        matlab_stdout_log = str(matlab_log) + ".stdout.log"
        shim_path.write_text(
            (
                "@echo off\r\n"
                f'set "MATLAB_LOG={matlab_log}"\r\n'
                f'set "MATLAB_ENGINE_LOG={matlab_engine_log}"\r\n'
                f'set "MATLAB_STDOUT_LOG={matlab_stdout_log}"\r\n'
                f'if not exist "{matlab_log.parent}" mkdir "{matlab_log.parent}"\r\n'
                '> "%MATLAB_LOG%" echo [matlab-shim] starting MATLAB\r\n'
                f'>> "%MATLAB_LOG%" echo [matlab-shim] matlab: "{matlab_cmd}"\r\n'
                f'"{matlab_cmd}" -logfile "%MATLAB_ENGINE_LOG%" %* > "%MATLAB_STDOUT_LOG%" 2>&1\r\n'
                "set MATLAB_EXIT=%ERRORLEVEL%\r\n"
                '>> "%MATLAB_LOG%" echo [matlab-shim] MATLAB exit code %MATLAB_EXIT%\r\n'
                'if exist "%MATLAB_ENGINE_LOG%" (\r\n'
                '  >> "%MATLAB_LOG%" echo [matlab-shim] MATLAB -logfile output follows\r\n'
                '  type "%MATLAB_ENGINE_LOG%" >> "%MATLAB_LOG%"\r\n'
                ")\r\n"
                'if exist "%MATLAB_STDOUT_LOG%" (\r\n'
                '  >> "%MATLAB_LOG%" echo [matlab-shim] MATLAB stdout/stderr follows\r\n'
                '  type "%MATLAB_STDOUT_LOG%" >> "%MATLAB_LOG%"\r\n'
                ")\r\n"
                "exit /b %MATLAB_EXIT%\r\n"
            ),
            encoding="utf-8",
        )
        _prepend_to_windows_path(str(shim_dir))
        return shim_path

    startup_matlab_path = str(startup_m).replace("'", "''")
    startup_command = shlex.quote(f"run('{startup_matlab_path}'); ")
    matlab_cmd_shell = shlex.quote(matlab_cmd)
    matlab_log_shell = shlex.quote(str(matlab_log))
    shim_path = shim_dir / "matlab"
    shim_path.write_text(
        (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"startup_command={startup_command}\n"
            "args=(\"$@\")\n"
            "for ((i=0; i<${#args[@]}; i++)); do\n"
            "  if [[ \"${args[$i]}\" == \"-r\" ]] && (( i + 1 < ${#args[@]} )); then\n"
            "    args[$((i + 1))]=\"${startup_command}${args[$((i + 1))]}; try, delete(gcp('nocreate')); catch, end; exit\"\n"
            "    break\n"
            "  fi\n"
            "done\n"
            f"matlab_log={matlab_log_shell}\n"
            "matlab_stdio_log=\"${matlab_log}.stdio\"\n"
            ": > \"$matlab_stdio_log\"\n"
            "cleanup_stdio_log() { rm -f -- \"$matlab_stdio_log\"; }\n"
            "trap cleanup_stdio_log EXIT\n"
            f"{matlab_cmd_shell} -logfile \"$matlab_log\" \"${{args[@]}}\" </dev/null >\"$matlab_stdio_log\" 2>&1 &\n"
            "matlab_pid=$!\n"
            "monitor_pid=\"\"\n"
            "(\n"
            "  shutdown_seen_at=0\n"
            "  final_pass_seen=0\n"
            "  all_batches_done=0\n"
            "  near_complete_seen=0\n"
            "  last_log_activity_at=$(date +%s)\n"
            "  while kill -0 \"$matlab_pid\" 2>/dev/null; do\n"
            "    if IFS= read -r -t 1 line; then\n"
            "      last_log_activity_at=$(date +%s)\n"
            "      if [[ \"$line\" =~ batch[[:space:]]([0-9]+)/([0-9]+) ]]; then\n"
            "        if [[ \"${BASH_REMATCH[1]}\" == \"${BASH_REMATCH[2]}\" ]]; then\n"
            "          all_batches_done=1\n"
            "        fi\n"
            "        if (( ${BASH_REMATCH[2]} - ${BASH_REMATCH[1]} <= 100 )); then\n"
            "          near_complete_seen=1\n"
            "        fi\n"
            "      fi\n"
            "      if [[ \"$line\" == *\"Running the final template matching pass\"* ]]; then\n"
            "        final_pass_seen=1\n"
            "        shutdown_seen_at=0\n"
            "      fi\n"
            "      if [[ \"$line\" == *\"batch \"* ]]; then\n"
            "        shutdown_seen_at=0\n"
            "      fi\n"
            "      if [[ \"$line\" == *\"IdleTimeout has been reached.\"* ]]; then\n"
            "        shutdown_seen_at=$(date +%s)\n"
            "      fi\n"
            "      if (( final_pass_seen == 1 || all_batches_done == 1 || near_complete_seen == 1 )) && [[ \"$line\" == *\"Parallel pool using the 'Processes' profile is shutting down.\"* ]]; then\n"
            "        shutdown_seen_at=$(date +%s)\n"
            "      fi\n"
            "    fi\n"
            "    if (( shutdown_seen_at > 0 )); then\n"
            "      now=$(date +%s)\n"
            "      required_outputs_ready=0\n"
            "      if [[ -f spike_times.npy && -f spike_clusters.npy && -f templates.npy && -f params.py ]]; then\n"
            "        required_outputs_ready=1\n"
            "      fi\n"
            "      if (( required_outputs_ready == 1 && now - shutdown_seen_at >= 120 && now - last_log_activity_at >= 30 )); then\n"
            "        if kill -0 \"$matlab_pid\" 2>/dev/null; then\n"
            "          printf '%s\\n' \"[matlab-shim] MATLAB appears stuck after parallel pool shutdown with output files present; sending SIGTERM\" >> \"$matlab_log\"\n"
            "          kill -TERM \"$matlab_pid\" 2>/dev/null || true\n"
            "          sleep 15\n"
            "        fi\n"
            "        if kill -0 \"$matlab_pid\" 2>/dev/null; then\n"
            "          printf '%s\\n' \"[matlab-shim] MATLAB still alive; sending SIGKILL\" >> \"$matlab_log\"\n"
            "          kill -KILL \"$matlab_pid\" 2>/dev/null || true\n"
            "        fi\n"
            "        break\n"
            "      fi\n"
            "    fi\n"
            "  done < <(tail -n0 -F \"$matlab_log\" 2>/dev/null)\n"
            ") >/dev/null 2>&1 &\n"
            "monitor_pid=$!\n"
            "if wait \"$matlab_pid\"; then\n"
            "  exit_code=0\n"
            "else\n"
            "  exit_code=$?\n"
            "fi\n"
            "if [[ -n \"$monitor_pid\" ]]; then\n"
            "  kill \"$monitor_pid\" 2>/dev/null || true\n"
            "  wait \"$monitor_pid\" 2>/dev/null || true\n"
            "fi\n"
            "if (( exit_code != 0 )) && [[ -s \"$matlab_stdio_log\" ]]; then\n"
            "  printf '%s\\n' '[matlab-shim] MATLAB launcher stdout/stderr follows' >> \"$matlab_log\"\n"
            "  cat -- \"$matlab_stdio_log\" >> \"$matlab_log\"\n"
            "fi\n"
            "exit \"$exit_code\"\n"
        ),
        encoding="utf-8",
    )
    shim_path.chmod(0o755)
    _prepend_to_path(str(shim_dir))
    return shim_path


def _load_params(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            params = json.load(f)
    elif suffix in {".yaml", ".yml"}:
        with open(path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config format: {path}. Use .yaml/.yml/.json")
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    _validate_no_inf_strings(params, path)
    return params


def _yaml_safe_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _yaml_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_safe_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _save_sorter_config_snapshot(
    *,
    output_folder: Path,
    source_config_path: Path,
    resolved_params: dict[str, Any],
) -> None:
    output_folder.mkdir(parents=True, exist_ok=True)
    source_suffix = source_config_path.suffix.lower() or ".yaml"
    source_copy = output_folder / f"sorter_config_source{source_suffix}"
    resolved_copy = output_folder / "sorter_config_resolved.yaml"
    try:
        if source_config_path.exists():
            shutil.copy2(source_config_path, source_copy)
        with open(resolved_copy, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                _yaml_safe_value(resolved_params),
                f,
                sort_keys=True,
                allow_unicode=False,
            )
        print(f"Saved sorter config snapshot: {source_copy}")
        print(f"Saved resolved sorter params: {resolved_copy}")
    except Exception as exc:
        print(f"Warning: failed to save sorter config snapshot: {exc}")


def _validate_no_inf_strings(obj: Any, cfg_path: Path, parent_key: str = "") -> None:
    inf_tokens = {"inf", "+inf", "infinity", "+infinity", ".inf", "-inf", "-infinity", "-.inf"}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{parent_key}.{k}" if parent_key else str(k)
            _validate_no_inf_strings(v, cfg_path, key)
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            key = f"{parent_key}[{i}]" if parent_key else f"[{i}]"
            _validate_no_inf_strings(v, cfg_path, key)
        return
    if isinstance(obj, str) and obj.strip().lower() in inf_tokens:
        raise ValueError(
            f"Invalid string infinity token at '{parent_key}' in {cfg_path}. "
            "Use YAML numeric infinity literal (.inf) instead of quoted string."
        )


def _resolve_sr_nch(
    sampling_frequency: float | None,
    num_channels: int | None,
    xml_path: Path | None,
) -> tuple[float, int]:
    if sampling_frequency is not None and num_channels is not None:
        return float(sampling_frequency), int(num_channels)

    if xml_path is None:
        raise ValueError("sampling_frequency/num_channels or xml_path is required")

    meta = load_xml_metadata(xml_path)
    sr = float(sampling_frequency) if sampling_frequency is not None else float(meta.sr)
    nch = int(num_channels) if num_channels is not None else int(meta.n_channels)
    return sr, nch


def _safe_eval_int_expr(expr: str, variables: dict[str, int]) -> int:
    node = ast.parse(expr, mode="eval")

    def _eval(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return int(n.value)
        if isinstance(n, ast.Name):
            if n.id not in variables:
                raise ValueError(f"Unknown variable in expression: {n.id}")
            return int(variables[n.id])
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            val = _eval(n.operand)
            return +val if isinstance(n.op, ast.UAdd) else -val
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod)):
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, ast.Add):
                return left + right
            if isinstance(n.op, ast.Sub):
                return left - right
            if isinstance(n.op, ast.Mult):
                return left * right
            if isinstance(n.op, (ast.Div, ast.FloorDiv)):
                return left // right
            if isinstance(n.op, ast.Mod):
                return left % right
        raise ValueError(f"Unsupported expression: {expr}")

    return int(_eval(node))


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "on"}:
            return True
        if v in {"0", "false", "no", "off"}:
            return False
    return bool(value)


def _get_kilosort1_allowed_param_keys() -> set[str]:
    global _KILOSORT1_ALLOWED_PARAM_KEYS
    if _KILOSORT1_ALLOWED_PARAM_KEYS is not None:
        return _KILOSORT1_ALLOWED_PARAM_KEYS
    try:
        keys = set(ss.KilosortSorter.default_params().keys())
    except Exception:
        keys = set()
    _KILOSORT1_ALLOWED_PARAM_KEYS = keys
    return keys


def _get_kilosort4_allowed_param_keys() -> set[str]:
    global _KILOSORT4_ALLOWED_PARAM_KEYS
    if _KILOSORT4_ALLOWED_PARAM_KEYS is not None:
        return _KILOSORT4_ALLOWED_PARAM_KEYS
    try:
        keys = set(ss.Kilosort4Sorter.default_params().keys()).union(_JOB_KWARG_KEYS)
    except Exception:
        keys = set()
    _KILOSORT4_ALLOWED_PARAM_KEYS = keys
    return keys


def _get_kilosort25_allowed_param_keys() -> set[str]:
    global _KILOSORT25_ALLOWED_PARAM_KEYS
    if _KILOSORT25_ALLOWED_PARAM_KEYS is not None:
        return _KILOSORT25_ALLOWED_PARAM_KEYS
    try:
        keys = set(ss.Kilosort2_5Sorter.default_params().keys()).union(_JOB_KWARG_KEYS)
    except Exception:
        keys = set()
    _KILOSORT25_ALLOWED_PARAM_KEYS = keys
    return keys


def _get_active_channel_count(chanmap_mat_path: Path | None, num_channels: int) -> int:
    if chanmap_mat_path is None or not chanmap_mat_path.exists():
        return int(num_channels)
    try:
        mat = loadmat(str(chanmap_mat_path), simplify_cells=True)
        chanmap_raw = mat.get("chanMap0ind", mat.get("chanMap", None))
        if chanmap_raw is not None:
            chanmap = np.asarray(chanmap_raw).reshape(-1).astype(np.int64)
            if "chanMap0ind" not in mat:
                chanmap = chanmap - 1
            valid = (chanmap >= 0) & (chanmap < int(num_channels))
        else:
            valid = np.ones((int(num_channels),), dtype=bool)
        connected = mat.get("connected")
        if connected is None:
            active = int(np.count_nonzero(valid))
            return active if active > 0 else int(num_channels)
        connected_arr = (np.asarray(connected).reshape(-1).astype(float) > 0)
        n = min(valid.size, connected_arr.size)
        active = int(np.count_nonzero(valid[:n] & connected_arr[:n]))
        return active if active > 0 else int(num_channels)
    except Exception:
        return int(num_channels)


def _normalize_kilosort_params(
    params: dict[str, Any],
    *,
    num_channels: int,
    chanmap_mat_path: Path | None,
    active_channel_count: int | None = None,
) -> dict[str, Any]:
    normalized = {
        _KILOSORT1_WRAPPER_ALIASES.get(key, key): value
        for key, value in params.items()
    }

    if "detect_threshold" in normalized:
        normalized["detect_threshold"] = abs(float(normalized["detect_threshold"]))

    for key in _KILOSORT1_BOOL_PARAMS:
        if key in normalized:
            normalized[key] = _coerce_bool(normalized[key])

    for key in _KILOSORT1_FLOAT_VECTOR_PARAMS:
        if key not in normalized:
            continue
        value = normalized[key]
        if isinstance(value, (list, tuple)):
            normalized[key] = [float(v) for v in value]

    ntbuff_raw = normalized.get("ntbuff", 64)
    ntbuff = int(float(ntbuff_raw))
    normalized["ntbuff"] = ntbuff

    nt_raw = normalized.get("NT", None)
    if isinstance(nt_raw, str):
        normalized["NT"] = _safe_eval_int_expr(nt_raw.replace(" ", ""), {"ntbuff": ntbuff})
    elif nt_raw is None:
        normalized["NT"] = int(32 * 1028 + ntbuff)
    else:
        normalized["NT"] = int(float(nt_raw))

    nfilt_raw = normalized.get("Nfilt", None)
    if nfilt_raw is None:
        n_active = (
            int(active_channel_count)
            if active_channel_count is not None and int(active_channel_count) > 0
            else _get_active_channel_count(chanmap_mat_path, num_channels)
        )
        templatemultiplier = 8
        nfilt = n_active * templatemultiplier
        normalized["Nfilt"] = int(nfilt - (nfilt % 32))
    else:
        normalized["Nfilt"] = int(float(nfilt_raw))

    allowed_keys = _get_kilosort1_allowed_param_keys()
    if allowed_keys:
        dropped = sorted(k for k in normalized.keys() if k not in allowed_keys)
        if dropped:
            print("Dropped unsupported Kilosort1 params: " + ", ".join(dropped))
        normalized = {k: v for k, v in normalized.items() if k in allowed_keys}

    return normalized


def _normalize_kilosort4_params(params: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(params)

    for key in _KILOSORT4_BOOL_PARAMS:
        if key in normalized:
            normalized[key] = _coerce_bool(normalized[key])

    allowed_keys = _get_kilosort4_allowed_param_keys()
    if allowed_keys:
        dropped = sorted(k for k in normalized.keys() if k not in allowed_keys)
        if dropped:
            print("Dropped unsupported Kilosort4 params: " + ", ".join(dropped))
        normalized = {k: v for k, v in normalized.items() if k in allowed_keys}
    return normalized


def _normalize_kilosort25_params(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized = {
        _KILOSORT25_WRAPPER_ALIASES.get(key, key): value
        for key, value in params.items()
        if key not in _KILOSORT25_OPS_OVERRIDE_KEYS
    }
    ops_overrides = {k: params[k] for k in _KILOSORT25_OPS_OVERRIDE_KEYS if k in params}

    if "detect_threshold" in normalized:
        normalized["detect_threshold"] = abs(float(normalized["detect_threshold"]))

    for key in _KILOSORT25_BOOL_PARAMS:
        if key in normalized:
            normalized[key] = _coerce_bool(normalized[key])

    for key in _KILOSORT25_FLOAT_VECTOR_PARAMS:
        if key not in normalized:
            continue
        value = normalized[key]
        if isinstance(value, (list, tuple)):
            normalized[key] = [float(v) for v in value]

    normalized["ntbuff"] = int(float(normalized.get("ntbuff", 64)))

    if "NT" in normalized:
        nt_raw = normalized["NT"]
        if isinstance(nt_raw, str):
            normalized["NT"] = _safe_eval_int_expr(nt_raw.replace(" ", ""), {"ntbuff": int(normalized["ntbuff"])})
        elif nt_raw is not None:
            normalized["NT"] = int(float(nt_raw))

    for key in {"nblocks", "nPCs", "nfilt_factor", "preclust_threshold", "wave_length"}:
        if key in normalized and normalized[key] is not None:
            normalized[key] = int(float(normalized[key]))

    # SpikeInterface defaults do_correction=True for Kilosort2.5. When nblocks=0,
    # drift correction is effectively disabled and the generated master script can
    # still try to save rez.dshift at the end, which crashes because that field was
    # never created. Keep these settings consistent in the runner.
    if int(normalized.get("nblocks", 5)) == 0:
        normalized["do_correction"] = False

    for key in {"AUCsplit", "freq_min", "lam", "minFR", "minfr_goodchannels", "scaleproc", "sig", "sigmaMask", "whiteningRange"}:
        if key in normalized and normalized[key] is not None:
            normalized[key] = float(normalized[key])

    for key in {"GPU", "nSkipCov", "nskip", "reorder", "useRAM"}:
        if key in ops_overrides and ops_overrides[key] is not None:
            value = ops_overrides[key]
            if isinstance(value, bool):
                ops_overrides[key] = float(value)
            elif isinstance(value, (int, float)):
                ops_overrides[key] = float(value)

    if "mergeShapeEnable" in ops_overrides:
        ops_overrides["mergeShapeEnable"] = _coerce_bool(ops_overrides["mergeShapeEnable"])

    for key in {"mergeShapeMinCorr", "mergeShapeExcludeMs", "mergeShapeWindowMs", "mergeTemplateSimThr"}:
        if key in ops_overrides and ops_overrides[key] is not None:
            ops_overrides[key] = float(ops_overrides[key])

    allowed_keys = _get_kilosort25_allowed_param_keys()
    if allowed_keys:
        dropped = sorted(k for k in normalized.keys() if k not in allowed_keys)
        if dropped:
            print("Dropped unsupported Kilosort2.5 params: " + ", ".join(dropped))
        normalized = {k: v for k, v in normalized.items() if k in allowed_keys}

    return normalized, ops_overrides


def _pop_kilosort4_auto_geom_options(
    params: dict[str, Any],
) -> tuple[dict[str, Any], bool, dict[str, Any]]:
    cleaned = dict(params)
    enabled = _coerce_bool(cleaned.pop("auto_geom_from_probe", False))
    options = {
        "max_channel_distance_factor": float(cleaned.pop("auto_geom_max_channel_distance_factor", 1.25)),
        "gap_factor": float(cleaned.pop("auto_geom_gap_factor", 2.5)),
        "max_xcenters_cap": int(float(cleaned.pop("auto_geom_max_xcenters_cap", 12))),
    }
    return cleaned, enabled, options


def _collect_probe_contact_positions(probe_like: Any) -> np.ndarray:
    positions: list[np.ndarray] = []
    if hasattr(probe_like, "probes"):
        probes = getattr(probe_like, "probes")
        for probe in probes:
            pos = np.asarray(getattr(probe, "contact_positions", []), dtype=float)
            if pos.ndim == 2 and pos.shape[0] > 0 and pos.shape[1] >= 2:
                positions.append(pos[:, :2])
    else:
        pos = np.asarray(getattr(probe_like, "contact_positions", []), dtype=float)
        if pos.ndim == 2 and pos.shape[0] > 0 and pos.shape[1] >= 2:
            positions.append(pos[:, :2])
    if not positions:
        return np.zeros((0, 2), dtype=float)
    return np.vstack(positions)

def _pairwise_channel_distances(pos: np.ndarray) -> np.ndarray:
    diff = pos[:, None, :] - pos[None, :, :]
    D = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(D, np.inf)
    return D


def _estimate_contact_pitch(values: np.ndarray, *, fallback: float) -> float:
    unique_values = np.unique(np.round(values.astype(float), 6))
    if unique_values.size <= 1:
        return float(fallback)
    diffs = np.diff(np.sort(unique_values))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return float(fallback)
    return float(np.median(diffs))


def _estimate_shank_components(pos: np.ndarray, spacing_scale: float) -> list[np.ndarray]:
    n_ch = int(pos.shape[0])
    radius = max(1.6 * float(spacing_scale), 1.0)
    D = _pairwise_channel_distances(pos)
    neighbors = [list(np.where(D[i] <= radius)[0]) for i in range(n_ch)]

    visited = np.zeros(n_ch, dtype=bool)
    comps: list[np.ndarray] = []
    for i in range(n_ch):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            u = int(stack.pop())
            comp.append(u)
            for v in neighbors[u]:
                vv = int(v)
                if not visited[vv]:
                    visited[vv] = True
                    stack.append(vv)
        comps.append(np.asarray(comp, dtype=int))
    return comps


def auto_geom_params_from_probe(
    probe: Any,
    *,
    max_channel_distance_factor: float = 1.25,
    gap_factor: float = 2.5,
    max_xcenters_cap: int = 12,
) -> dict[str, Any]:
    """
    Derive Kilosort4 geometry parameters from probe contact positions.
    Works for Probe and ProbeGroup-like objects exposing contact positions.
    """
    pos = _collect_probe_contact_positions(probe)
    if pos.shape[0] == 0:
        return {}

    n_ch = int(pos.shape[0])
    if n_ch == 1:
        return {
            "dmin": 20.0,
            "dminx": 32.0,
            "max_channel_distance": 20.0,
            "x_centers": None,
        }
    D = _pairwise_channel_distances(pos)
    nn = np.asarray(D.min(axis=1), dtype=float)

    finite_nn = nn[np.isfinite(nn) & (nn > 0)]
    nn_med_raw = float(np.median(finite_nn)) if finite_nn.size > 0 else 20.0

    if nn_med_raw < 1e-3:
        scale = 1e6
    elif nn_med_raw < 1.0:
        scale = 1e3
    else:
        scale = 1.0

    pos = pos * scale
    x = pos[:, 0]
    y = pos[:, 1]
    nn_med = nn_med_raw * scale
    D = _pairwise_channel_distances(pos)
    dmin = max(1.0, _estimate_contact_pitch(y, fallback=nn_med))
    dminx = max(16.0, _estimate_contact_pitch(x, fallback=32.0))
    comps = _estimate_shank_components(pos, max(nn_med, dmin, dminx))

    min_inter = np.inf
    if len(comps) > 1:
        centroids = np.asarray([[float(x[c].mean()), float(y[c].mean())] for c in comps], dtype=float)
        Dc = np.sqrt(np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=-1))
        np.fill_diagonal(Dc, np.inf)
        min_inter = float(np.min(Dc))

    local_radius = max(1.75 * min(dmin, dminx), 1.75 * nn_med)
    local_counts = np.sum(D <= local_radius, axis=1) + 1
    neighborhood_order = int(np.median(local_counts)) if local_counts.size > 0 else 2
    kth_index = max(1, min(n_ch - 1, max(2, neighborhood_order // 2))) - 1
    sorted_distances = np.sort(D, axis=1)
    kth_distances = sorted_distances[:, kth_index]
    kth_distances = kth_distances[np.isfinite(kth_distances) & (kth_distances > 0)]
    if kth_distances.size == 0:
        base_distance = nn_med
    else:
        base_distance = float(np.median(kth_distances))
    max_channel_distance = max(20.0, float(max_channel_distance_factor) * base_distance)
    if np.isfinite(min_inter):
        max_channel_distance = min(max_channel_distance, 0.45 * min_inter)

    gap_thr = max(50.0, float(gap_factor) * max(nn_med, dminx))
    x_centers_total = 0
    for comp in comps:
        x_comp = np.unique(np.round(x[comp], 6))
        if x_comp.size == 0:
            continue
        if x_comp.size == 1:
            x_centers_total += 1
            continue
        x_sorted = np.sort(x_comp)
        groups: list[list[float]] = [[float(x_sorted[0])]]
        for xv in x_sorted[1:]:
            xvf = float(xv)
            if (xvf - groups[-1][-1]) <= gap_thr:
                groups[-1].append(xvf)
            else:
                groups.append([xvf])

        for group in groups:
            n_unique_x = len(group)
            x_centers_total += max(1, int(np.ceil(n_unique_x / 2.0)))

    if x_centers_total <= 1:
        x_centers = None
    else:
        x_centers = int(min(x_centers_total, int(max_xcenters_cap)))

    return {
        "dmin": float(dmin),
        "dminx": float(dminx),
        "max_channel_distance": float(max_channel_distance),
        "x_centers": x_centers,
    }


def _auto_geom_params_from_recording(recording: Any, **kwargs: Any) -> dict[str, Any]:
    probe_like: Any | None = None
    if hasattr(recording, "get_probegroup"):
        try:
            probe_like = recording.get_probegroup()
        except Exception:
            probe_like = None
    if probe_like is None and hasattr(recording, "get_probe"):
        try:
            probe_like = recording.get_probe()
        except Exception:
            probe_like = None
    if probe_like is None:
        return {}
    try:
        return auto_geom_params_from_probe(probe_like, **kwargs)
    except Exception as exc:
        print(f"Warning: failed to derive Kilosort4 geometry params from probe: {exc}")
        return {}


def _merge_sorter_job_kwargs(
    params: dict[str, Any],
    job_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    merged = dict(params)
    if not job_kwargs:
        return merged
    for k, v in job_kwargs.items():
        if k in _JOB_KWARG_KEYS and v is not None:
            merged[k] = v
    n_jobs = merged.get("n_jobs", None)
    try:
        n_jobs_val = None if n_jobs is None else float(n_jobs)
    except (TypeError, ValueError):
        n_jobs_val = None
    has_chunk_setting = any(
        merged.get(k, None) is not None
        for k in ("chunk_size", "chunk_memory", "total_memory", "chunk_duration")
    )
    if n_jobs_val is not None and n_jobs_val != 1.0 and not has_chunk_setting:
        merged["chunk_duration"] = "1s"
        print(
            "No chunk_* job kwargs provided for n_jobs!=1. "
            "Setting chunk_duration='1s' for sorter binary export."
        )
    return merged


def _resolve_active_channels_0based(
    *,
    num_channels: int,
    chanmap_mat_path: Path | None,
    exclude_channels_0based: list[int] | None,
    active_channels_0based: list[int] | None = None,
) -> list[int]:
    all_channels = list(range(int(num_channels)))
    active_from_chanmap: list[int] | None = None

    if chanmap_mat_path is not None:
        # Validate before the legacy parsing block: malformed maps must not
        # silently restore channels that connected=False was meant to exclude.
        load_channel_layout(chanmap_mat_path, int(num_channels))
        try:
            mat = loadmat(str(chanmap_mat_path), simplify_cells=True)
            chanmap_raw = mat.get("chanMap0ind", mat.get("chanMap", None))
            connected_raw = mat.get("connected", None)

            if chanmap_raw is not None:
                chanmap = np.asarray(chanmap_raw).reshape(-1).astype(np.int64)
                if "chanMap0ind" not in mat:
                    chanmap = chanmap - 1
                chanmap = chanmap[(chanmap >= 0) & (chanmap < int(num_channels))]
            else:
                chanmap = np.arange(int(num_channels), dtype=np.int64)

            if connected_raw is not None:
                connected = np.asarray(connected_raw).reshape(-1)
                if connected.size == chanmap.size:
                    conn_mask = connected.astype(float) > 0
                    chanmap = chanmap[conn_mask]
                elif connected.size == int(num_channels) and chanmap_raw is None:
                    chanmap = np.flatnonzero(connected.astype(float) > 0).astype(np.int64)

            # Preserve channel order from chanMap while removing duplicates.
            active_from_chanmap = []
            seen: set[int] = set()
            for ch in chanmap.tolist():
                ch_i = int(ch)
                if ch_i not in seen:
                    active_from_chanmap.append(ch_i)
                    seen.add(ch_i)
        except Exception:
            active_from_chanmap = None

    if active_channels_0based is not None:
        allowed = set(validate_channel_ids(active_channels_0based, int(num_channels), name="active_channels_0based"))
        if not allowed:
            raise ValueError("active_channels_0based did not contain any valid channels.")
        base_source = active_from_chanmap if active_from_chanmap is not None else all_channels
        base = [ch for ch in base_source if ch in allowed]
    else:
        base = active_from_chanmap if active_from_chanmap is not None else all_channels

    excluded_set = set(validate_channel_ids(exclude_channels_0based or [], int(num_channels), name="exclude_channels_0based"))
    active = [ch for ch in base if ch not in excluded_set]
    if not active:
        raise NoActiveChannels(
            "No active channels remain for sorting after applying chanMap/reject channels."
        )
    return active


def _chanmap_connected_channels_0based(chanmap_mat_path: Path, num_channels: int) -> list[int]:
    mat = load_channel_layout(chanmap_mat_path, num_channels)
    chanmap_raw = mat.get("chanMap0ind", mat.get("chanMap", None))
    if chanmap_raw is None:
        raw_channels = np.arange(int(num_channels), dtype=np.int64)
    else:
        raw_channels = np.asarray(chanmap_raw).reshape(-1).astype(np.int64)
        if "chanMap0ind" not in mat:
            raw_channels = raw_channels - 1
    valid = (raw_channels >= 0) & (raw_channels < int(num_channels))
    channels = raw_channels[valid]

    connected_raw = mat.get("connected", None)
    if connected_raw is not None:
        connected = np.asarray(connected_raw).reshape(-1).astype(float) > 0
        if connected.size == raw_channels.size:
            channels = raw_channels[valid & connected[: raw_channels.size]]
        elif connected.size == channels.size:
            channels = channels[connected[: channels.size]]

    out: list[int] = []
    seen: set[int] = set()
    for ch in channels.tolist():
        ch_i = int(ch)
        if ch_i not in seen:
            out.append(ch_i)
            seen.add(ch_i)
    return out


def build_sorter_partitions(
    *,
    mode: str,
    chanmap_mat_path: Path | None,
    num_channels: int,
    excluded_channels_0based: list[int] | None = None,
) -> list[SorterPartition]:
    mode_normalized = str(mode).strip().lower()
    if mode_normalized not in {"all", "probe", "shank"}:
        raise ValueError(f"Unsupported sorter partition mode: {mode}")

    excluded = sorted(set(validate_channel_ids(excluded_channels_0based or [], int(num_channels), name="excluded_channels_0based")))
    excluded_set = set(excluded)

    if mode_normalized == "all":
        channels = (
            _chanmap_connected_channels_0based(Path(chanmap_mat_path), num_channels)
            if chanmap_mat_path is not None
            else list(range(int(num_channels)))
        )
        active = [ch for ch in channels if ch not in excluded_set]
        return [
            SorterPartition(
                name="all_channels",
                mode="all",
                channels_0based=active,
                channels_1based=[ch + 1 for ch in active],
                excluded_channels_0based=excluded,
                status="pending" if active else "skipped",
                skip_reason=None if active else "no_active_channels",
            )
        ]

    if chanmap_mat_path is None or not Path(chanmap_mat_path).exists():
        raise ValueError(f"sorter partition mode '{mode_normalized}' requires chanMap.mat")

    mat = load_channel_layout(chanmap_mat_path, num_channels)
    chanmap_raw = mat.get("chanMap0ind", mat.get("chanMap", None))
    if chanmap_raw is None:
        raise ValueError("chanMap.mat must contain chanMap0ind or chanMap for sorter partitioning.")
    channels = np.asarray(chanmap_raw).reshape(-1).astype(np.int64)
    if "chanMap0ind" not in mat:
        channels = channels - 1

    probe_ids = np.asarray(mat.get("probe_ids", np.ones_like(channels))).reshape(-1).astype(np.int64)
    shank_ids = np.asarray(mat.get("kcoords", np.ones_like(channels))).reshape(-1).astype(np.int64)
    connected = np.asarray(mat.get("connected", np.ones_like(channels))).reshape(-1).astype(float) > 0
    n = min(channels.size, probe_ids.size, shank_ids.size, connected.size)
    rows: list[tuple[int, int, int]] = []
    for ch, probe_id, shank_id, is_connected in zip(
        channels[:n], probe_ids[:n], shank_ids[:n], connected[:n], strict=True
    ):
        ch_i = int(ch)
        if not is_connected:
            excluded_set.add(ch_i)
        rows.append((ch_i, int(probe_id), int(shank_id)))

    if mode_normalized == "probe":
        grouped: dict[int, list[int]] = {}
        for ch, probe_id, _shank_id in rows:
            grouped.setdefault(probe_id, []).append(ch)
        partitions = [
            SorterPartition(
                name=f"probe{probe_id}",
                mode="probe",
                probe_id=probe_id,
                channels_0based=[ch for ch in channels_for_probe if ch not in excluded_set],
                channels_1based=[ch + 1 for ch in channels_for_probe if ch not in excluded_set],
                excluded_channels_0based=excluded,
            )
            for probe_id, channels_for_probe in sorted(grouped.items())
        ]
    else:
        grouped_shanks: dict[tuple[int, int], list[int]] = {}
        for ch, probe_id, shank_id in rows:
            grouped_shanks.setdefault((probe_id, shank_id), []).append(ch)
        partitions = [
            SorterPartition(
                name=f"probe{probe_id}_shank{shank_id}",
                mode="shank",
                probe_id=probe_id,
                shank_id=shank_id,
                channels_0based=[ch for ch in channels_for_shank if ch not in excluded_set],
                channels_1based=[ch + 1 for ch in channels_for_shank if ch not in excluded_set],
                excluded_channels_0based=excluded,
            )
            for (probe_id, shank_id), channels_for_shank in sorted(grouped_shanks.items())
        ]

    from dataclasses import replace
    return [p if p.channels_0based else replace(p, status="skipped", skip_reason="no_active_channels")
            for p in partitions]


def write_sorter_partition_manifest(
    *,
    output_dir: Path,
    mode: str,
    sorter: str,
    partitions: list[SorterPartition],
    filename: str = SORTER_PARTITION_MANIFEST,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "mode": mode,
        "sorter": sorter,
        "partitions": [asdict(p) for p in partitions],
    }
    manifest_path = output_dir / filename
    # Publishing only after serialization succeeds leaves a previous completed
    # manifest available when a sorter attempt fails between partitions.
    return atomic_write_json(manifest_path, payload)


def _patch_params_py(
    params_path: Path,
    *,
    dat_path: Path,
    n_channels_dat: int,
    hp_filtered: bool | None = None,
    dtype: str | None = None,
) -> None:
    if not params_path.exists():
        return
    dat_relative = os.path.relpath(str(dat_path), start=str(params_path.parent))
    dat_literal = repr(str(dat_relative))
    lines = params_path.read_text(encoding="utf-8").splitlines()

    out_lines: list[str] = []
    dat_set = False
    nch_set = False
    hp_set = False
    dtype_set = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("dat_path"):
            out_lines.append(f"dat_path = {dat_literal}")
            dat_set = True
        elif stripped.startswith("n_channels_dat"):
            out_lines.append(f"n_channels_dat = {int(n_channels_dat)}")
            nch_set = True
        elif stripped.startswith("hp_filtered") and hp_filtered is not None:
            out_lines.append(f"hp_filtered = {bool(hp_filtered)}")
            hp_set = True
        elif stripped.startswith("dtype") and dtype is not None:
            out_lines.append(f"dtype = {np.dtype(dtype).str!r}")
            dtype_set = True
        else:
            out_lines.append(line)

    if not dat_set:
        out_lines.append(f"dat_path = {dat_literal}")
    if not nch_set:
        out_lines.append(f"n_channels_dat = {int(n_channels_dat)}")
    if hp_filtered is not None and not hp_set:
        out_lines.append(f"hp_filtered = {bool(hp_filtered)}")
    if dtype is not None and not dtype_set:
        out_lines.append(f"dtype = {np.dtype(dtype).str!r}")

    params_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _patch_phy_outputs_for_raw_dat(
    *,
    output_folder: Path,
    raw_dat_path: Path,
    n_channels_dat: int,
    hp_filtered: bool | None = None,
    dtype: str | None = None,
) -> None:
    for params_path in output_folder.rglob("params.py"):
        _patch_params_py(
            params_path,
            dat_path=raw_dat_path,
            n_channels_dat=n_channels_dat,
            hp_filtered=hp_filtered,
            dtype=dtype,
        )


def _patch_channel_map_for_raw_dat(
    *,
    output_folder: Path,
    active_channels_0based: list[int],
    n_channels_dat: int,
) -> None:
    active = np.asarray(active_channels_0based, dtype=np.int64)
    if active.size == 0:
        return
    for channel_map_path in output_folder.rglob("channel_map.npy"):
        try:
            channel_map = np.load(str(channel_map_path)).astype(np.int64, copy=False)
            if channel_map.size == 0:
                continue
            if np.all((channel_map >= 0) & (channel_map < active.size)):
                mapped = active[channel_map]
            else:
                raise ValueError("Native channel_map must index the sorter recording")
            np.save(str(channel_map_path), mapped.astype(np.int64, copy=False))
        except Exception as exc:
            raise ValueError(f"Cannot map native Phy channels to binary columns: {channel_map_path}") from exc


def _write_phy_shanks_from_chanmap(
    output_folder: Path, chanmap_mat_path: Path | None, num_channels: int,
    *, separate_overlapping_positions: bool = False,
) -> None:
    if chanmap_mat_path is None or not Path(chanmap_mat_path).exists():
        return
    try:
        layout = load_channel_layout(Path(chanmap_mat_path), num_channels)
        if "kcoords" not in layout:
            return
        for path in output_folder.rglob("channel_map.npy"):
            write_phy_shank_metadata(
                path.parent, source_channel_ids=layout["chanMap0ind"],
                shank_ids=layout["kcoords"],
                probe_ids=layout.get("probe_ids", np.zeros_like(layout["chanMap0ind"])),
                exported_channel_ids=np.load(path),
                separate_overlapping_positions=separate_overlapping_positions,
            )
    except (ValueError, TypeError, OSError) as exc:
        warnings.warn(f"Could not export Phy shank metadata: {exc}", RuntimeWarning, stacklevel=2)


def _patch_cluster_info_channels_for_raw_dat(
    *,
    output_folder: Path,
    active_channels_0based: list[int],
    n_channels_dat: int,
) -> None:
    active = np.asarray(active_channels_0based, dtype=np.int64)
    if active.size == 0 or np.array_equal(active, np.arange(n_channels_dat)):
        return
    for cluster_info_path in output_folder.rglob("cluster_info.tsv"):
        try:
            with open(cluster_info_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            if "ch" not in fieldnames:
                continue
            changed = False
            for row in rows:
                raw_ch = row.get("ch", "")
                try:
                    ch = int(float(str(raw_ch).strip()))
                except ValueError:
                    continue
                if 0 <= ch < active.size:
                    row["ch"] = str(int(active[ch]))
                    changed = True
            if not changed:
                continue
            with open(cluster_info_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        except Exception as exc:
            print(f"Warning: failed to patch cluster_info.tsv channel ids for raw dat: {exc}")


def _list_process_table() -> list[dict[str, Any]]:
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,cmd="],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return []

    processes: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        processes.append({"pid": pid, "ppid": ppid, "cmd": parts[2]})
    return processes


def _find_sorter_runtime_root_pids(output_folder: Path) -> list[int]:
    output_str = str(Path(output_folder).resolve())
    roots: list[int] = []
    for proc in _list_process_table():
        cmd = str(proc.get("cmd", ""))
        if output_str not in cmd:
            continue
        if (
            "run_kilosort.sh" in cmd
            or "kilosort_master(" in cmd
            or "matlab_shim/matlab" in cmd
        ):
            roots.append(int(proc["pid"]))
    return sorted(set(roots))


def _collect_descendant_pids(root_pids: list[int]) -> list[int]:
    if not root_pids:
        return []
    by_ppid: dict[int, list[int]] = {}
    for proc in _list_process_table():
        by_ppid.setdefault(int(proc["ppid"]), []).append(int(proc["pid"]))

    seen: set[int] = set()
    stack = list(root_pids)
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(by_ppid.get(pid, []))
    return sorted(seen)


def _kill_processes(pids: list[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(int(pid), sig)
        except ProcessLookupError:
            continue
        except Exception:
            continue


def _cleanup_sorter_runtime_processes(output_folder: Path, *, wait_timeout_s: float = 5.0) -> None:
    root_pids = _find_sorter_runtime_root_pids(output_folder)
    if not root_pids:
        return

    target_pids = _collect_descendant_pids(root_pids)
    if not target_pids:
        return

    _kill_processes(list(reversed(target_pids)), signal.SIGTERM)
    deadline = time.time() + float(wait_timeout_s)
    while time.time() < deadline:
        survivors = [pid for pid in target_pids if Path(f"/proc/{pid}").exists()]
        if not survivors:
            return
        time.sleep(0.2)

    survivors = [pid for pid in target_pids if Path(f"/proc/{pid}").exists()]
    if survivors:
        _kill_processes(list(reversed(survivors)), signal.SIGKILL)


def _trace_sorter_stage(
    stage: str,
    *,
    output_folder: Path,
    sorter_name: str,
) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    runtime_root_pids = _find_sorter_runtime_root_pids(output_folder)
    print(
        f"[sorter-trace {timestamp}] {stage} "
        f"sorter={sorter_name} output_folder={output_folder} runtime_root_pids={runtime_root_pids}"
    )

def _flatten_sorter_output_folder(output_folder: Path) -> None:
    sorter_output = output_folder / "sorter_output"
    if not sorter_output.exists() or not sorter_output.is_dir():
        return
    entries = list(sorter_output.iterdir())
    conflicts = [output_folder / e.name for e in entries if (output_folder / e.name).exists()]
    if conflicts:
        conflict_list = ", ".join(str(p.name) for p in conflicts[:5])
        raise RuntimeError(
            f"Cannot flatten sorter_output due to existing files in {output_folder}: {conflict_list}"
        )
    for e in entries:
        shutil.move(str(e), str(output_folder / e.name))
    sorter_output.rmdir()


def _rewrite_kilosort_ops_nchan_from_chanmap(
    *,
    sorter_output_folder: Path,
    n_channels_total: int | None = None,
    criterion_noise_channels_default: float = 0.2,
) -> None:
    chanmap_path = Path(sorter_output_folder) / "chanMap.mat"
    ops_path = Path(sorter_output_folder) / "ops.mat"
    if not chanmap_path.exists() or not ops_path.exists():
        return
    try:
        chanmap = loadmat(str(chanmap_path), simplify_cells=True)
        ops = loadmat(str(ops_path), simplify_cells=True).get("ops")
        if not isinstance(ops, dict):
            return
        connected = chanmap.get("connected", None)
        if connected is not None:
            connected_arr = np.asarray(connected).reshape(-1)
            n_active = int(np.count_nonzero(connected_arr > 0))
        else:
            chan_map = np.asarray(chanmap.get("chanMap", [])).reshape(-1)
            n_active = int(chan_map.size)
        if n_active <= 0:
            return
        ops["Nchan"] = float(n_active)
        if n_channels_total is not None and int(n_channels_total) > 0:
            ops["NchanTOT"] = float(int(n_channels_total))
        # Some Kilosort1 forks require this field in ops.
        if "criterionNoiseChannels" not in ops or ops.get("criterionNoiseChannels") is None:
            ops["criterionNoiseChannels"] = float(criterion_noise_channels_default)
        savemat(str(ops_path), {"ops": ops})
    except Exception as exc:
        print(f"Warning: failed to rewrite Kilosort ops Nchan from chanMap: {exc}")


def _to_matlab_ops_value(value: Any) -> Any:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int):
        return float(value)
    return value


def _apply_kilosort_ops_overrides(*, sorter_output_folder: Path, ops_overrides: dict[str, Any]) -> None:
    if not ops_overrides:
        return
    ops_path = Path(sorter_output_folder) / "ops.mat"
    if not ops_path.exists():
        return
    try:
        payload = loadmat(str(ops_path), simplify_cells=True)
        ops = payload.get("ops")
        if not isinstance(ops, dict):
            return
        for key, value in ops_overrides.items():
            ops[key] = _to_matlab_ops_value(value)
        savemat(str(ops_path), {"ops": ops})
    except Exception as exc:
        print(f"Warning: failed to apply Kilosort ops overrides: {exc}")


def _copy_chanmap_for_kilosort(
    chanmap_mat_path: Path,
    dst: Path,
    *,
    n_channels_total: int | None = None,
) -> None:
    try:
        loaded = loadmat(str(chanmap_mat_path))
    except Exception:
        shutil.copy2(str(chanmap_mat_path.resolve()), str(dst))
        return
    payload = {k: v for k, v in loaded.items() if not k.startswith("__")}
    chanmap0ind = payload.get("chanMap0ind")
    chanmap_raw = chanmap0ind
    if chanmap_raw is None:
        chanmap = payload.get("chanMap")
        if chanmap is not None:
            chanmap_raw = np.asarray(chanmap).reshape(-1).astype(np.int64) - 1
    if chanmap_raw is None:
        shutil.copy2(str(chanmap_mat_path.resolve()), str(dst))
        return

    raw_0based = np.asarray(chanmap_raw).reshape(-1).astype(np.int64)
    if n_channels_total is not None and int(n_channels_total) > 0:
        n_final = int(n_channels_total)
        if raw_0based.size > n_final:
            valid = (raw_0based >= 0) & (raw_0based < n_final)
            for key, value in list(payload.items()):
                arr = np.asarray(value)
                if arr.size != raw_0based.size:
                    continue
                filtered = arr.reshape(-1)[valid]
                payload[key] = filtered.reshape(-1, 1)
            raw_0based = raw_0based[valid]

    # Kilosort reads `chanMap` directly. Older pipeline outputs could have
    # chanMap=1..N while chanMap0ind held the real .dat channel ids. Keep both
    # fields synchronized with the final recording channel ids.
    payload["chanMap0ind"] = raw_0based.reshape(-1, 1)
    payload["chanMap"] = raw_0based.astype(np.float64).reshape(-1, 1) + 1.0
    savemat(str(dst), payload)


@contextmanager
def _kilosort_chanmap_override(
    sorter_cls: type,
    *,
    chanmap_mat_path: Path | None,
    ops_overrides: dict[str, Any] | None = None,
    active_channels_0based: list[int] | None = None,
):
    has_map = chanmap_mat_path is not None and Path(chanmap_mat_path).exists()
    if not has_map and not ops_overrides and active_channels_0based is None:
        yield
        return

    original = getattr(sorter_cls, "_generate_channel_map_file", None)
    original_ops = getattr(sorter_cls, "_generate_ops_file", None)

    def _copy_channel_map(_recording, sorter_output_folder):
        dst = Path(sorter_output_folder) / "chanMap.mat"
        n_channels_total = (
            int(_recording.get_num_channels())
            if hasattr(_recording, "get_num_channels")
            else None
        )
        if has_map:
            _copy_chanmap_for_kilosort(
                Path(chanmap_mat_path), dst, n_channels_total=n_channels_total,
            )
        else:
            original(_recording, sorter_output_folder)
        if active_channels_0based is not None:
            mat = loadmat(dst)
            ids = np.asarray(mat["chanMap0ind"]).reshape(-1)
            connected = np.asarray(mat.get("connected", np.ones(ids.size))).reshape(-1) > 0
            mat["connected"] = (connected & np.isin(ids, active_channels_0based)).reshape(-1, 1)
            savemat(dst, {key: value for key, value in mat.items() if not key.startswith("__")})

    def _patched_generate_ops_file(_cls, recording, params, sorter_output_folder, binary_file_path):
        original_ops(recording, params, sorter_output_folder, binary_file_path)
        if has_map or active_channels_0based is not None:
            _rewrite_kilosort_ops_nchan_from_chanmap(
                sorter_output_folder=Path(sorter_output_folder),
                n_channels_total=int(recording.get_num_channels()),
            )
        if ops_overrides:
            _apply_kilosort_ops_overrides(
                sorter_output_folder=Path(sorter_output_folder),
                ops_overrides=ops_overrides,
            )

    if has_map or active_channels_0based is not None:
        sorter_cls._generate_channel_map_file = staticmethod(_copy_channel_map)
    sorter_cls._generate_ops_file = classmethod(_patched_generate_ops_file)
    try:
        yield
    finally:
        if original is not None:
            sorter_cls._generate_channel_map_file = original
        if original_ops is not None:
            sorter_cls._generate_ops_file = original_ops


@contextmanager
def _kilosort1_chanmap_override(chanmap_mat_path: Path | None):
    with _kilosort_chanmap_override(
        ss.KilosortSorter,
        chanmap_mat_path=chanmap_mat_path,
        ops_overrides=None,
    ):
        yield


@contextmanager
def _kilosort4_package_override(kilosort4_path: Path | None):
    target_path = Path(kilosort4_path) if kilosort4_path is not None else _default_kilosort4_path()
    if target_path is None:
        yield
        return

    import_root = Path(target_path).resolve()
    if not import_root.exists():
        raise FileNotFoundError(f"Kilosort4 path not found: {import_root}")

    if (import_root / "kilosort").is_dir():
        package_root = import_root
    elif import_root.name == "kilosort" and import_root.is_dir():
        package_root = import_root.parent
    else:
        raise FileNotFoundError(
            "Kilosort4 path must point to a repository root containing a "
            f"'kilosort' package directory, or to the package directory itself: {import_root}"
        )

    package_root_str = str(package_root)
    original_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "kilosort" or name.startswith("kilosort.")
    }
    original_sys_path = list(sys.path)
    original_pythonpath = os.environ.get("PYTHONPATH")
    original_is_installed = ss.Kilosort4Sorter.is_installed
    original_get_sorter_version = ss.Kilosort4Sorter.get_sorter_version
    original_check_sorter_version = ss.Kilosort4Sorter.check_sorter_version

    for name in list(sys.modules):
        if name == "kilosort" or name.startswith("kilosort."):
            del sys.modules[name]

    sys.path.insert(0, package_root_str)
    if original_pythonpath:
        os.environ["PYTHONPATH"] = package_root_str + os.pathsep + original_pythonpath
    else:
        os.environ["PYTHONPATH"] = package_root_str

    ss.Kilosort4Sorter.is_installed = classmethod(lambda cls: True)
    ss.Kilosort4Sorter.get_sorter_version = classmethod(lambda cls: "4.1.2")
    ss.Kilosort4Sorter.check_sorter_version = classmethod(lambda cls: None)

    try:
        print(f"Kilosort4 package path set to: {package_root}")
        yield
    finally:
        ss.Kilosort4Sorter.is_installed = original_is_installed
        ss.Kilosort4Sorter.get_sorter_version = original_get_sorter_version
        ss.Kilosort4Sorter.check_sorter_version = original_check_sorter_version
        for name in list(sys.modules):
            if name == "kilosort" or name.startswith("kilosort."):
                del sys.modules[name]
        sys.path[:] = original_sys_path
        if original_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = original_pythonpath
        sys.modules.update(original_modules)


def _cleanup_temp_wh_dat(output_folder: Path) -> None:
    candidates = [
        output_folder / "temp_wh.dat",
        output_folder / "sorter_output" / "temp_wh.dat",
    ]
    for p in candidates:
        if not p.exists() or not p.is_file():
            continue
        try:
            size_bytes = p.stat().st_size
            p.unlink()
            print(f"Removed Kilosort temporary file: {p} ({size_bytes} bytes)")
        except Exception as exc:
            print(f"Warning: failed to remove Kilosort temporary file {p}: {exc}")


def execute_sorting_job(
    *,
    sorter: str,
    dat_path: Path,
    xml_path: Path,
    output_folder: Path,
    config_path: Path | None = None,
    kilosort1_path: Path | None = None,
    kilosort25_path: Path | None = None,
    kilosort4_path: Path | None = None,
    matlab_path: Path | None = None,
    matlab_max_workers: int = _default_parallel_n_jobs(),
    chanmap_mat_path: Path | None = None,
    dtype: str = "int16",
    gain_to_uV: float = 0.195,
    offset_to_uV: float = 0.0,
    sampling_frequency: float | None = None,
    num_channels: int | None = None,
    active_channels_0based: list[int] | None = None,
    exclude_channels_0based: list[int] | None = None,
    job_kwargs: dict[str, Any] | None = None,
    remove_existing_folder: bool = True,
    docker_image: str | None = None,
    preprocess_for_sorting: bool = False,
    input_is_preprocessed: bool = False,
    bandpass_min_hz: float = 500.0,
    bandpass_max_hz: float = 8000.0,
    reference: str = "local",
    local_radius_um: tuple[float, float] = (50.0, 200.0),
    sorter_verbose: bool = False,
    cleanup_temp_wh: bool = True,
    terasort_path: Path | None = None,
    terasort_resume: bool = False,
) -> Path:
    sorter_input = sorter.lower()
    if sorter_input not in _SORTER_ALIASES:
        installed = ", ".join(_INSTALLED_SORTERS)
        raise ValueError(
            f"Unsupported sorter: {sorter}. installed sorter: {installed}"
        )
    sorter_name = _SORTER_ALIASES[sorter_input]
    # A valid no-work selection must not depend on MATLAB/CUDA availability or
    # initialize sorter configuration, logs, or output directories.
    sr, nch = _resolve_sr_nch(sampling_frequency, num_channels, xml_path)
    if not np.isfinite(sr) or sr <= 0 or nch <= 0:
        raise ValueError("sampling_frequency must be finite and positive; num_channels must be positive")
    resolved_active_channels_0based = _resolve_active_channels_0based(
        num_channels=nch,
        chanmap_mat_path=Path(chanmap_mat_path) if chanmap_mat_path is not None else None,
        exclude_channels_0based=exclude_channels_0based,
        active_channels_0based=active_channels_0based,
    )
    from .disk_space import require_disk_space, sorting_space_components

    from .paths import check_phy_output, preserve_output, reject_links, require_separate_paths

    for source in (dat_path, xml_path, chanmap_mat_path, config_path):
        if source is not None:
            require_separate_paths(output_folder, source)
    reject_links(output_folder)
    previous = None
    if Path(output_folder).exists():
        if not remove_existing_folder:
            raise FileExistsError(f"Existing sorter output retained: {output_folder}")
        check_phy_output(Path(output_folder))
        previous = Path(output_folder).stat()

    # Reject insufficient space before resolving MATLAB or creating sorter logs.
    # KS4 uses its configured file-lifecycle estimate after parameter resolution.
    if sorter_input != "kilosort4":
        require_disk_space(
            Path(output_folder), sorting_space_components(Path(dat_path).stat().st_size),
            stage="Sorting",
        )
    if sorter_input == "terasort":
        from .terasort_runner import execute_terasort_job, normalize_terasort_config
        cfg_path = (config_path or _default_sorter_config_path(sorter_input)).resolve()
        params = normalize_terasort_config(_load_params(cfg_path))
        result = execute_terasort_job(
            dat_path=Path(dat_path), chanmap_path=chanmap_mat_path,
            output_folder=Path(output_folder),
            terasort_path=terasort_path or (_repo_root() / "sorter" / "TeraSort"),
            sampling_frequency=sr, num_channels=nch,
            gain_to_uV=gain_to_uV, offset_to_uV=offset_to_uV, dtype=dtype,
            active_channels_0based=resolved_active_channels_0based,
            input_is_preprocessed=input_is_preprocessed, params=params,
            resume=terasort_resume)
        _save_sorter_config_snapshot(output_folder=result, source_config_path=cfg_path, resolved_params=params)
        _write_phy_shanks_from_chanmap(
            result, chanmap_mat_path, nch, separate_overlapping_positions=True,
        )
        _patch_params_py(result / "params.py", dat_path=Path(dat_path), n_channels_dat=nch,
                         hp_filtered=bool(input_is_preprocessed), dtype=dtype)
        return result
    matlab_cmd: str | None = None
    ks4_auto_geom_enabled = False
    ks4_auto_geom_options: dict[str, Any] = {}
    ks25_ops_overrides: dict[str, Any] = {}
    kilosort4_import_root: Path | None = None
    matlab_log: Path | None = None
    output_folder = Path(output_folder).resolve()

    if sorter_input in _MATLAB_SORTER_INPUTS:
        if sorter_input == "kilosort":
            ks_path = (kilosort1_path or _default_kilosort1_path()).resolve()
            if not ks_path.exists():
                raise FileNotFoundError(f"KiloSort1 path not found: {ks_path}")
        else:
            ks_path = (kilosort25_path or _default_kilosort25_path()).resolve()
            if not ks_path.exists():
                raise FileNotFoundError(f"Kilosort2.5 path not found: {ks_path}")

        matlab_cmd = _resolve_matlab_cmd(matlab_path)

        if matlab_cmd is None:
            raise RuntimeError(
                "MATLAB executable was not found. "
                "Add MATLAB to PATH or set PreprocessConfig(matlab_path=Path('/path/to/matlab')). "
                "On Windows, matlab_path can point to matlab.exe."
            )

        matlab_bin = str(Path(matlab_cmd).parent)
        if _is_windows():
            _prepend_to_windows_path(matlab_bin)
        else:
            _prepend_to_path(matlab_bin)
            _ensure_matlab_shell_env()
        print(f"Prepended MATLAB bin to PATH for this run: {matlab_bin}")

        matlab_log = _matlab_log_path(output_folder)
        matlab_log.parent.mkdir(parents=True, exist_ok=True)
        matlab_log.write_text("", encoding="utf-8")
        shim_path = _inject_matlab_shim(
            matlab_cmd,
            matlab_log,
            matlab_max_workers=matlab_max_workers,
        )
        print(f"Injected MATLAB shim: {shim_path}")
        print(f"MATLAB output will be logged to: {matlab_log}")
        print(f"MATLAB log will be saved to sorter output: {_sorter_matlab_log_path(output_folder)}")

        matlab_resolved = shutil.which("matlab")
        if matlab_resolved is None:
            raise RuntimeError(
                "Failed to resolve 'matlab' command even after PATH injection. "
                f"matlab_path={matlab_cmd}, shim={shim_path}"
            )
        print(f"Resolved matlab command: {matlab_resolved}")

        if sorter_input == "kilosort":
            ss.KilosortSorter.set_kilosort_path(str(ks_path))
            print(f"Kilosort path set to: {ks_path}")
        else:
            ss.Kilosort2_5Sorter.set_kilosort2_5_path(str(ks_path))
            print(f"Kilosort2.5 path set to: {ks_path}")
    elif sorter_input == "kilosort4":
        kilosort4_import_root = (kilosort4_path or _default_kilosort4_path()).resolve()
        if not kilosort4_import_root.exists():
            raise FileNotFoundError(f"Kilosort4 path not found: {kilosort4_import_root}")

    cfg_path = (config_path or _default_sorter_config_path(sorter_input)).resolve()
    params = _load_params(cfg_path)
    if sorter_input == "kilosort4":
        params, ks4_auto_geom_enabled, ks4_auto_geom_options = _pop_kilosort4_auto_geom_options(params)
    print(f"Loaded sorter params: {cfg_path}")

    ignored_channels_0based = sorted(set(range(int(nch))) - set(resolved_active_channels_0based))
    # Plain preprocessed full-session runs keep the channel count unchanged so
    # bad channels remain zeroed in the full binary. Explicit partition runs
    # still need a selected-channel recording view.
    sorter_active_channels_0based = (
        list(range(int(nch)))
        if input_is_preprocessed and active_channels_0based is None
        else resolved_active_channels_0based
    )
    sorter_uses_channel_subset = len(sorter_active_channels_0based) != int(nch)

    if sorter_input == "kilosort":
        params = _normalize_kilosort_params(
            params,
            num_channels=nch,
            chanmap_mat_path=Path(chanmap_mat_path) if chanmap_mat_path is not None else None,
            active_channel_count=len(resolved_active_channels_0based),
        )
        print(f"Resolved Kilosort params: NT={params.get('NT')} Nfilt={params.get('Nfilt')} ntbuff={params.get('ntbuff')}")
    elif sorter_input in {"kilosort2.5", "kilosort2_5", "kilosort25"}:
        params, ks25_ops_overrides = _normalize_kilosort25_params(params)
        # The MATLAB skip branch reads fbinary using Nchan, not NchanTOT.
        # It therefore needs a compact recording when channels are excluded.
        if params.get("skip_kilosort_preprocessing", False):
            sorter_active_channels_0based = resolved_active_channels_0based
            sorter_uses_channel_subset = sorter_active_channels_0based != list(range(int(nch)))
        print("Resolved Kilosort2.5 params")
    elif sorter_input == "kilosort4":
        global _KILOSORT4_ALLOWED_PARAM_KEYS
        with _kilosort4_package_override(kilosort4_import_root):
            _KILOSORT4_ALLOWED_PARAM_KEYS = None
            params = _normalize_kilosort4_params(params)
        if ignored_channels_0based:
            # Channel slicing already removes these channels and the wrapper
            # exports a compact probe map. Original binary indices are only
            # valid when the sorter recording still has the full width.
            params["bad_channels"] = (
                [] if sorter_uses_channel_subset else ignored_channels_0based
            )
        print("Resolved Kilosort4 params")
    params = _merge_sorter_job_kwargs(params, job_kwargs)

    # KS4 allocations depend on the exported width and configured file lifecycle.
    if sorter_input == "kilosort4":
        require_disk_space(
            Path(output_folder), sorting_space_components(
                Path(dat_path).stat().st_size, sorter=sorter_input,
                num_channels=nch,
                partition_channel_counts=[len(sorter_active_channels_0based)],
                config_path=cfg_path,
            ),
            stage="Sorting",
        )
    dat_path = Path(dat_path).resolve()
    recording = se.read_binary(
        str(dat_path),
        sampling_frequency=sr,
        dtype=dtype,
        num_channels=nch,
        gain_to_uV=gain_to_uV,
        offset_to_uV=offset_to_uV,
    )

    if chanmap_mat_path is not None and Path(chanmap_mat_path).exists():
        recording = attach_probe_from_chanmap(recording, Path(chanmap_mat_path))

    if hasattr(recording, "get_channel_ids") and list(recording.get_channel_ids()) != list(range(int(nch))):
        present = set(int(ch) for ch in recording.get_channel_ids())
        sorter_active_channels_0based = [ch for ch in resolved_active_channels_0based if ch in present]

    if len(sorter_active_channels_0based) != int(nch):
        recording = select_recording_channels(recording, sorter_active_channels_0based)
        print(
            "Sorting with active channels only: "
            f"{len(sorter_active_channels_0based)}/{int(nch)}"
        )
    if hasattr(recording, "get_channel_ids"):
        sorter_active_channels_0based = [int(ch) for ch in recording.get_channel_ids()]
        sorter_uses_channel_subset = sorter_active_channels_0based != list(range(int(nch)))
    if sorter_input == "kilosort4":
        params["bad_channels"] = [] if sorter_uses_channel_subset else ignored_channels_0based
    if sorter_input == "kilosort4" and hasattr(recording, "get_property"):
        shanks = recording.get_property("artifact_group_shank")
        if shanks is not None:
            recording.set_property("group", np.asarray(shanks))
    effective_preprocess_for_sorting = bool(preprocess_for_sorting) and not bool(input_is_preprocessed)
    if effective_preprocess_for_sorting:
        recording = apply_preprocessing(
            recording_raw=recording,
            bandpass_min_hz=bandpass_min_hz,
            bandpass_max_hz=bandpass_max_hz,
            reference=reference,
            local_radius_um=local_radius_um,
        )
        print("Applied preprocessing to sorter input recording")
    elif input_is_preprocessed:
        print("Skipping sorter-side preprocessing/channel exclusion: using preprocessed binary input as-is")
    if sorter_input == "kilosort4" and ks4_auto_geom_enabled:
        auto_geom_params = _auto_geom_params_from_recording(recording, **ks4_auto_geom_options)
        if auto_geom_params:
            params.update(auto_geom_params)
            print(
                "Applied Kilosort4 probe-geometry params: "
                + ", ".join(f"{k}={auto_geom_params[k]}" for k in sorted(auto_geom_params.keys()))
            )
        else:
            print("Kilosort4 auto geometry params requested, but no probe geometry was available.")

    run_kwargs: dict[str, Any] = {
        "sorter_name": sorter_name,
        "recording": recording,
        "folder": output_folder,
        "verbose": bool(sorter_verbose),
        "with_output": True,
        **params,
        # Even a late collision must never authorize recursive removal.
        "remove_existing_folder": False,
    }
    if docker_image:
        run_kwargs["docker_image"] = docker_image

    if previous is not None:
        check_phy_output(output_folder)
        if not os.path.samestat(previous, output_folder.stat()):
            raise ValueError(f"Sorter output changed during preparation: {output_folder}")
        print(f"Preserved previous sorter output at {preserve_output(output_folder)}")
    print(f"Running sorter={sorter_name} -> {output_folder}")
    try:
        chanmap_override_path = (
            Path(chanmap_mat_path)
            if chanmap_mat_path is not None and not sorter_uses_channel_subset
            else None
        )
        if sorter_input == "kilosort":
            override_ctx = _kilosort_chanmap_override(
                ss.KilosortSorter,
                chanmap_mat_path=chanmap_override_path,
                ops_overrides=None,
                active_channels_0based=resolved_active_channels_0based if not sorter_uses_channel_subset else None,
            )
        elif sorter_input in {"kilosort2.5", "kilosort2_5", "kilosort25"}:
            override_ctx = _kilosort_chanmap_override(
                ss.Kilosort2_5Sorter,
                chanmap_mat_path=chanmap_override_path,
                ops_overrides=ks25_ops_overrides,
                active_channels_0based=resolved_active_channels_0based if not sorter_uses_channel_subset else None,
            )
        elif sorter_input == "kilosort4":
            override_ctx = _kilosort4_package_override(
                Path(kilosort4_path) if kilosort4_path is not None else None
            )
        else:
            override_ctx = nullcontext()
        _trace_sorter_stage(
            "before ss.run_sorter",
            output_folder=output_folder,
            sorter_name=sorter_name,
        )
        with override_ctx:
            _ = ss.run_sorter(**run_kwargs)
        _trace_sorter_stage(
            "after ss.run_sorter",
            output_folder=output_folder,
            sorter_name=sorter_name,
        )
    except Exception as err:
        _trace_sorter_stage(
            f"ss.run_sorter raised {type(err).__name__}",
            output_folder=output_folder,
            sorter_name=sorter_name,
        )
        if sorter_input not in _MATLAB_SORTER_INPUTS:
            raise RuntimeError(
                f"Sorting failed for sorter={sorter_name}. Original error: {err}"
            ) from err
        # Surface MATLAB-side failure reasons (GPU, license/service, etc).
        runtime_matlab_log = matlab_log or _matlab_log_path(output_folder)
        final_matlab_log = _persist_matlab_log(runtime_matlab_log, output_folder)
        hint = ""
        cause = "MATLAB runtime error"
        if final_matlab_log.exists():
            log_tail = final_matlab_log.read_text(encoding="utf-8", errors="replace")[-3000:]
            if bool(sorter_verbose):
                print(f"\n[MATLAB log: {final_matlab_log}]")
                print(log_tail)
            if "higher compute capability" in log_tail:
                cause = "possible GPU initialization error"
                hint = (
                    "\nDetected MATLAB CUDA compatibility error. "
                    "Try updating NVIDIA driver/CUDA runtime visible to MATLAB, "
                    "or use a MATLAB release with support for your GPU architecture."
                )
            elif (
                "Unable to communicate with required MathWorks services (error 5001)" in log_tail
                or "support/lme/5001" in log_tail
            ):
                cause = "MATLAB license/service communication error (5001)"
                hint = (
                    "\nDetected MATLAB licensing/service error 5001. "
                    "Check MathWorks login/license activation for this host and outbound connectivity, "
                    "or configure a valid offline/network license (e.g., MLM_LICENSE_FILE)."
                )
            elif (
                "License Manager Error -15" in log_tail
                or "support/lme/15" in log_tail
                or "Feature: Statistics_Toolbox" in log_tail
            ):
                cause = "MATLAB license server communication error (-15)"
                hint = (
                    "\nDetected MATLAB license-server error -15 while checking out Statistics Toolbox. "
                    "The sorter reached MATLAB execution, but the license server was unreachable or not running. "
                    "Check network access to the license server, verify license environment variables "
                    "(for example MLM_LICENSE_FILE), and confirm that Statistics Toolbox is available for this host."
                )
        raise RuntimeError(
            f"Kilosort failed ({cause}). "
            f"Check MATLAB log at: {final_matlab_log}, then re-run the cell.{hint}\nOriginal error: {err}"
        ) from err
    finally:
        if sorter_input in _MATLAB_SORTER_INPUTS:
            if matlab_log is not None:
                _persist_matlab_log(matlab_log, output_folder)
            _trace_sorter_stage(
                "before runtime cleanup",
                output_folder=output_folder,
                sorter_name=sorter_name,
            )
            _cleanup_sorter_runtime_processes(output_folder)
            _trace_sorter_stage(
                "after runtime cleanup",
                output_folder=output_folder,
                sorter_name=sorter_name,
            )
    _save_sorter_config_snapshot(
        output_folder=output_folder,
        source_config_path=cfg_path,
        resolved_params=params,
    )
    _flatten_sorter_output_folder(output_folder)
    if sorter_name == "kilosort2_5" and (output_folder / "params.py").exists():
        if read_phy_params(output_folder).get("pipeline_phy_export_basis") != "input_binary_v1":
            raise ValueError(
                "This Kilosort2.5 exporter has no verified input-binary channel/whitening contract. "
                "Use the bundled Kilosort2.5 rezToPhy.m; existing native output was not redirected."
            )
    _patch_phy_outputs_for_raw_dat(
        output_folder=output_folder,
        raw_dat_path=dat_path,
        n_channels_dat=int(nch),
        hp_filtered=bool(input_is_preprocessed),
        dtype=dtype,
    )
    if sorter_uses_channel_subset:
        _patch_channel_map_for_raw_dat(
            output_folder=output_folder,
            active_channels_0based=sorter_active_channels_0based,
            n_channels_dat=int(nch),
        )
        _patch_cluster_info_channels_for_raw_dat(
            output_folder=output_folder,
            active_channels_0based=sorter_active_channels_0based,
            n_channels_dat=int(nch),
        )
    _write_phy_shanks_from_chanmap(output_folder, chanmap_mat_path, int(nch))
    if sorter_input in _MATLAB_SORTER_INPUTS and cleanup_temp_wh:
        _cleanup_temp_wh_dat(output_folder)
    print(
        "Patched output metadata for raw.dat compatibility: "
        f"n_channels_dat={int(nch)}, active={len(resolved_active_channels_0based)}"
    )
    _trace_sorter_stage(
        "before return output folder",
        output_folder=output_folder,
        sorter_name=sorter_name,
    )
    print("Sorter finished")
    return output_folder


def run_sorter_cli(args: argparse.Namespace) -> None:
    xml_path = Path(args.xml_path) if args.xml_path else None
    if xml_path is None:
        raise ValueError("--xml-path is required")

    try:
        _ = execute_sorting_job(
            sorter=args.sorter,
            dat_path=Path(args.dat_path),
            xml_path=xml_path,
            output_folder=Path(args.output_folder),
            config_path=Path(args.config) if args.config else None,
            kilosort1_path=Path(args.kilosort1_path) if args.kilosort1_path else None,
            kilosort25_path=Path(args.kilosort25_path) if args.kilosort25_path else None,
            kilosort4_path=Path(args.kilosort4_path) if args.kilosort4_path else None,
            matlab_path=Path(args.matlab_path) if args.matlab_path else None,
            matlab_max_workers=int(args.matlab_max_workers),
            chanmap_mat_path=Path(args.chanmap) if args.chanmap else None,
            dtype=args.dtype,
            gain_to_uV=args.gain_to_uV,
            offset_to_uV=args.offset_to_uV,
            sampling_frequency=args.sampling_frequency,
            num_channels=args.num_channels,
            active_channels_0based=_parse_cli_int_list(args.active_channels),
            exclude_channels_0based=_parse_cli_int_list(args.exclude_channels),
            job_kwargs=None,
            remove_existing_folder=args.remove_existing_folder,
            docker_image=args.docker_image,
            preprocess_for_sorting=False,
            **({"terasort_path": Path(args.terasort_path) if args.terasort_path else None,
                "terasort_resume": args.terasort_resume,
                "input_is_preprocessed": args.input_is_preprocessed}
               if str(args.sorter).lower() == "terasort" else {}),
            sorter_verbose=bool(args.sorter_verbose),
            cleanup_temp_wh=not bool(args.keep_temp_wh_dat),
        )
    except NoActiveChannels as exc:
        print(f"Skipping sorter {args.sorter}: reason=no_active_channels ({exc})")


def _parse_cli_int_list(text: str | None) -> list[int] | None:
    if text is None:
        return None
    stripped = str(text).strip()
    if not stripped:
        return None
    values: list[int] = []
    for part in stripped.replace(";", ",").split(","):
        item = part.strip()
        if not item:
            continue
        values.append(int(item))
    return values


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run spike sorting from config file (YAML/JSON)")
    p.add_argument("--sorter", default="kilosort", help="Sorter name (kilosort, kilosort2.5, or kilosort4)")
    p.add_argument(
        "--config",
        default=None,
        help="Config path (.yaml/.yml/.json). If omitted, uses sorter-specific default config.",
    )
    p.add_argument(
        "--kilosort1-path",
        default="sorter/KiloSort1",
        help="Kilosort1 folder path (used only when --sorter kilosort).",
    )
    p.add_argument(
        "--kilosort2-5-path",
        dest="kilosort25_path",
        default="sorter/Kilosort2.5",
        help="Kilosort2.5 folder path (used only when --sorter kilosort2.5).",
    )
    p.add_argument(
        "--kilosort4-path",
        default="sorter/Kilosort4",
        help="Kilosort4 repository root path containing the kilosort package (used only when --sorter kilosort4).",
    )
    p.add_argument(
        "--matlab-path",
        default=None,
        help="Optional MATLAB executable or MATLAB bin directory path",
    )
    p.add_argument(
        "--matlab-max-workers",
        type=int,
        default=_default_parallel_n_jobs(),
        help="Cap MATLAB process-pool workers; uses min(requested, profile/device max).",
    )

    p.add_argument("--dat-path", required=True, help="Path to input dat file")
    p.add_argument("--xml-path", default=None, help="Optional XML path for sr/nChannels")
    p.add_argument("--chanmap", default=None, help="Optional chanMap.mat path to attach probe geometry")
    p.add_argument("--sampling-frequency", type=float, default=None, help="Sampling frequency (Hz)")
    p.add_argument("--num-channels", type=int, default=None, help="Number of channels")
    p.add_argument(
        "--active-channels",
        default=None,
        help="Comma-separated 0-based channel IDs to sort. Keeps Phy metadata patched to full dat channel IDs.",
    )
    p.add_argument(
        "--exclude-channels",
        default=None,
        help="Comma-separated 0-based channel IDs to exclude from sorting.",
    )

    p.add_argument("--dtype", default="int16", help="Binary dtype")
    p.add_argument("--gain-to-uV", type=float, default=0.195, help="gain_to_uV")
    p.add_argument("--offset-to-uV", type=float, default=0.0, help="offset_to_uV")

    p.add_argument("--output-folder", required=True, help="Sorter output folder")
    p.add_argument("--remove-existing-folder", action="store_true", help="Delete existing output folder")
    p.add_argument("--docker-image", default=None, help="Optional docker image")
    p.add_argument("--sorter-verbose", action="store_true", help="Enable verbose sorter logs")
    p.add_argument(
        "--keep-temp-wh-dat",
        action="store_true",
        help="Keep Kilosort1 temp_wh.dat (default behavior removes it after sorting).",
    )
    p.add_argument("--terasort-path", default=None, help="TeraSort checkout with .venv or Python executable")
    p.add_argument("--terasort-resume", action="store_true", help="Resume the same TeraSort native run")
    p.add_argument("--input-is-preprocessed", action="store_true", help="TeraSort input is already filtered/referenced")
    return p


if __name__ == "__main__":
    parser = build_parser()
    run_sorter_cli(parser.parse_args())
