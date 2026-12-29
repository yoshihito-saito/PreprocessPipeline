"""Read-only Run monitoring data shared by the background reader and GUI."""

from dataclasses import dataclass
import os
from pathlib import Path
import re

from src.execution.models import StageName, StageStatus
from src.execution.store import RunStore, read_json


_TAIL_BYTES = 128 * 1024
_PROGRESS_FRAME = re.compile(
    rb"(Estimating thresholds|Scanning chunks):\s*\d+%\|[^|]*\|\s*"
    rb"(\d{1,12})/(\d{1,12})\s*\[([\d:]+)<([\d:]+|\?),\s*[^\]]+\]\s*"
)


@dataclass(frozen=True)
class ArtifactProgress:
    phase: str
    current: int
    total: int
    elapsed: str
    eta: str | None


def artifact_progress_frames(payload: bytes) -> tuple[bytes, list[ArtifactProgress]]:
    """Parse documented detector tqdm frames, including a complete unflushed redraw."""
    lines = re.split(rb"[\r\n]", payload)
    tail = lines[-1]
    progress = []
    for index, line in enumerate(lines):
        match = _PROGRESS_FRAME.fullmatch(line)
        if match is None:
            continue
        phase, current, total, elapsed, eta = match.groups()
        count, size = int(current), int(total)
        if size and count <= size:
            progress.append(ArtifactProgress(
                phase.decode(), count, size, elapsed.decode(),
                eta.decode() if eta != b"?" and 0 < count < size else None,
            ))
        if index == len(lines) - 1:
            tail = b""
    return tail if len(tail) <= 4096 else b" ", progress


def selected_attempt_view(stage_view: dict) -> dict | None:
    attempts = stage_view.get("attempts") or []
    selected = stage_view.get("selected_attempt")
    attempt = next((item for item in attempts if item.get("attempt") == selected),
                   attempts[-1] if attempts else {})
    return attempt if attempt and attempt.get("status") != StageStatus.SUPERSEDED.value else None


def retry_attempt_pending(state: dict) -> bool:
    """The ledger still selects a superseded Attempt until its replacement exists."""
    return any(view.get("enabled") and view.get("status") == StageStatus.SUPERSEDED.value
               for view in (state.get("stages") or {}).values())


def force_stop_scope(state: dict) -> tuple[tuple, tuple]:
    """List potentially live jobs and Attempts that are waiting for their Job IDs."""
    stages = state.get("stages") or {}
    jobs = []
    waiting = []
    upstream = {}
    for stage in StageName:
        view = stages.get(stage.value) or {}
        if not view.get("enabled"):
            continue
        selected = view.get("selected_attempt")
        for attempt in view.get("attempts") or []:
            status = attempt.get("status")
            observed = (attempt.get("latest_observation") or {}).get("status") or {}
            if (status in {StageStatus.COMPLETED.value, StageStatus.FAILED.value, StageStatus.CANCELLED.value}
                    or attempt.get("result") is not None or attempt.get("failure") is not None
                    or (observed.get("terminal") and (
                        observed.get("successful") is not None
                        or observed.get("state") in {"cancelled", "canceled"}
                    ))):
                continue
            number = attempt["attempt"]
            registered = attempt.get("jobs") or []
            jobs.extend((stage.value, number, str(job["job_id"]))
                        for job in registered if str(job.get("job_id") or "").strip())
            if registered:
                if any(not str(job.get("job_id") or "").strip() for job in registered):
                    waiting.append((stage.value, number))
                continue
            if number != selected:
                continue
            deps = (attempt.get("spec") or {}).get("upstream_attempts", upstream)
            ready = all(
                upstream.get(name) == dependency
                and (stages.get(name) or {}).get("status") == StageStatus.COMPLETED.value
                for name, dependency in deps.items()
            )
            if (status in {StageStatus.SUBMITTED.value, StageStatus.RUNNING.value, StageStatus.LOST.value}
                    or (status == StageStatus.PENDING.value and ready)):
                waiting.append((stage.value, number))
        upstream[stage.value] = selected
    return tuple(jobs), tuple(waiting)


def run_action_identity(state: dict, *, stopping: bool = False) -> tuple:
    """Facts relevant to an approved interaction, excluding progress and poll timestamps."""
    return (
        state.get("run_id"), state.get("resolved_backend"),
        tuple(
            (name, view.get("enabled"), view.get("selected_attempt"), view.get("status"), tuple(
                (attempt["attempt"], attempt.get("status"), bool(attempt.get("cancel_requested")),
                 tuple(tuple(sorted(job.items())) for job in attempt.get("jobs") or []))
                for attempt in view.get("attempts") or []
            ))
            for name, view in sorted((state.get("stages") or {}).items())
        ),
        force_stop_scope(state) if stopping else (),
    )


def read_progress_state(run_dir: Path) -> dict:
    # Snapshot writes can lag both new attempts and terminal observations.
    return RunStore(run_dir).derive_state()


@dataclass(frozen=True)
class LogCursor:
    device: int
    inode: int
    offset: int


@dataclass(frozen=True)
class LogChunk:
    cursor: LogCursor
    payload: bytes
    reset: bool
    skipped_prefix: int
    caught_up: bool


def _progress_log_paths(run_dir: Path, state: dict):
    stages = state.get("stages") or {}
    store = RunStore(run_dir)
    for stage in StageName:
        attempt = selected_attempt_view(stages.get(stage.value) or {}) or {}
        number = int(attempt.get("attempt") or 0)
        if number > 0:
            directory = store.attempt_dir(stage, number)
            yield directory / "stdout.log"
            yield directory / "stderr.log"

    attempt = selected_attempt_view(stages.get(StageName.PREPROCESS.value) or {}) or {}
    outputs = (attempt.get("result") or {}).get("outputs") or {}
    preprocess_data = outputs.get("preprocess_result") or {}
    folder = str(preprocess_data.get("local_output_dir") or "").strip()
    if folder:
        try:
            manifest = read_json(Path(folder) / "sorter_partition_manifest.json")
            for partition in manifest.get("partitions") or []:
                if output := partition.get("output_folder"):
                    output_dir = Path(output).expanduser()
                    yield output_dir / "sorter_output" / "kilosort.log"
                    yield output_dir / "kilosort.log"
        except (OSError, ValueError):
            pass


def read_progress_logs(run_dir: Path, state: dict, cursors: dict[Path, LogCursor]) -> dict[Path, LogChunk]:
    chunks = {}
    budget = 4 * _TAIL_BYTES
    for path in dict.fromkeys(_progress_log_paths(run_dir, state)):
        if budget <= 0:
            break
        prior = cursors.get(path)
        try:
            with path.open("rb") as handle:
                info = os.fstat(handle.fileno())
                reset = prior is not None and (
                    (prior.device, prior.inode) != (info.st_dev, info.st_ino) or prior.offset > info.st_size
                )
                limit = min(budget, _TAIL_BYTES)
                skipped_prefix = max(0, info.st_size - limit) if prior is None or reset else 0
                offset = skipped_prefix if prior is None or reset else prior.offset
                handle.seek(offset)
                payload = handle.read(limit)
                budget -= len(payload)
                cursor = LogCursor(info.st_dev, info.st_ino, handle.tell())
                chunks[path] = LogChunk(cursor, payload, reset, skipped_prefix, cursor.offset >= info.st_size)
        except OSError:
            if prior is not None:
                chunks[path] = LogChunk(prior, b"", False, 0, False)
    return chunks


def read_run_progress(run_dir: Path, cursors: dict[Path, LogCursor]) -> tuple[dict, dict[Path, LogChunk]]:
    state = read_progress_state(run_dir)
    chunks = read_progress_logs(run_dir, state, cursors)
    # A retry can supersede the selected Attempt while the monitor is reading logs.
    store = RunStore(run_dir)
    for key, view in (state.get("stages") or {}).items():
        attempt = selected_attempt_view(view) if view.get("enabled") else None
        if attempt and (store.attempt_dir(key, attempt["attempt"]) / "superseded.json").is_file():
            return read_progress_state(run_dir), {}
    return state, chunks
