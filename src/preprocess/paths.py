from __future__ import annotations

import json
from importlib import metadata
import os
import stat
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse
from urllib.request import url2pathname


PROJECT_ROOT_ENV = "PREPROCESS_PIPELINE_ROOT"
DIST_NAMES = ("preprocess-pipeline", "preprocess_pipeline")
PROJECT_ROOT_ERROR = (
    "Could not find the PreprocessPipeline repository root with a sorter/ folder. "
    f"Set {PROJECT_ROOT_ENV} to the PreprocessPipeline checkout, or reinstall from the checkout "
    "with `python -m pip install . --no-deps --force-reinstall`."
)


def _candidate_ancestors(path: Path) -> Iterable[Path]:
    current = path.expanduser()
    if current.is_file():
        current = current.parent
    try:
        current = current.resolve()
    except OSError:
        current = current.absolute()
    yield current
    yield from current.parents


def is_project_root(path: Path) -> bool:
    sorter_dir = path / "sorter"
    return sorter_dir.is_dir() and (
        (path / "config").is_dir()
        or (path / "pyproject.toml").is_file()
        or (path / "src" / "preprocess").is_dir()
        or (sorter_dir / "KiloSort1").exists()
        or (sorter_dir / "Kilosort1_config.yaml").is_file()
    )


def _direct_url_roots() -> Iterable[Path]:
    for dist_name in DIST_NAMES:
        try:
            dist = metadata.distribution(dist_name)
        except metadata.PackageNotFoundError:
            continue
        direct_url = dist.read_text("direct_url.json")
        if not direct_url:
            continue
        try:
            data = json.loads(direct_url)
        except json.JSONDecodeError:
            continue
        url = str(data.get("url", "")).strip()
        parsed = urlparse(url)
        if parsed.scheme != "file":
            continue
        path = Path(url2pathname(parsed.path)).expanduser()
        if parsed.netloc and os.name == "nt":
            path = Path(f"//{parsed.netloc}{url2pathname(parsed.path)}")
        yield path


def find_project_root(start: Path | None = None) -> Path:
    override = os.environ.get(PROJECT_ROOT_ENV, "").strip()
    if override:
        root = Path(override).expanduser().resolve()
        if not is_project_root(root):
            raise FileNotFoundError(
                f"{PROJECT_ROOT_ENV} does not point to a PreprocessPipeline root with sorter/: {root}"
            )
        return root

    starts: list[Path] = []
    if start is not None:
        starts.append(start)
    starts.extend(_direct_url_roots())
    starts.append(Path.cwd())
    starts.append(Path(__file__).resolve())

    seen: set[Path] = set()
    for candidate in starts:
        for root in _candidate_ancestors(candidate):
            if root in seen:
                continue
            seen.add(root)
            if is_project_root(root):
                return root

    raise FileNotFoundError(PROJECT_ROOT_ERROR)


def resolve_project_path(value: str | Path, *, root: Path | None = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (root or find_project_root()) / path
    return path.resolve()


def reject_links(path: Path) -> None:
    """Check the original spelling before resolve() hides links or junctions."""
    path = Path(path).expanduser().absolute()
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        # A mounted Windows volume has a Volume GUID target. Never exempt
        # a directory junction, a symlink, or the selected item itself.
        if (os.name == "nt" and part != path
                and getattr(info, "st_reparse_tag", None) == stat.IO_REPARSE_TAG_MOUNT_POINT):
            import re

            if re.fullmatch(r"\\\\\?\\Volume\{[0-9A-Fa-f-]{36}\}\\?", os.readlink(part)):
                continue
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Refusing linked path or reparse point: {part}")


def require_separate_paths(left: Path, right: Path) -> None:
    """Reject equality and nesting, including aliases of existing ancestors."""
    left, right = (Path(p).expanduser().resolve() for p in (left, right))
    for root, child in ((left, right), (right, left)):
        if child.is_relative_to(root) or (
            root.exists() and any(root.samefile(p) for p in (child, *child.parents) if p.exists())
        ):
            raise ValueError(f"Path overlaps protected input or output: {left} and {right}")


def require_new_path(path: Path) -> None:
    reject_links(path)
    if path.exists():
        raise FileExistsError(f"Existing item preserved. Choose a new destination: {path}")


def preserve_output(path: Path) -> Path:
    """Keep prior verified results on the same filesystem before a rebuild."""
    import time

    reject_links(path)
    suffix = time.strftime("%Y-%m-%d_%H%M%S")
    preserved = path.with_name(f"{path.name}.preserved-{suffix}")
    counter = 1
    while preserved.exists() or preserved.is_symlink():
        preserved = path.with_name(f"{path.name}.preserved-{suffix}-{counter}")
        counter += 1
    path.rename(preserved)
    return preserved


def check_phy_output(folder: Path) -> None:
    """Require a complete existing Phy export, not a directory selected by name."""
    reject_links(folder)
    from src.execution.session import _PHY_REQUIRED, _validate_phy_output
    from .transfer import check_working_tree

    check_working_tree(folder, folder.name, deleting=True)
    for name in _PHY_REQUIRED:
        reject_links(folder / name)
        if not (folder / name).is_file():
            raise FileExistsError(f"Unverified Phy directory. Preserving {folder}")
    _validate_phy_output(folder)
