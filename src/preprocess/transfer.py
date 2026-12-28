"""Ownership and inventory checks shared by GUI and Python copies."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

import yaml

from .paths import reject_links, require_separate_paths


CONTRACT = ".preprocess-output-contract.json"
BACKUPS = ".preprocess-output-backups"
BACKUP_INDEX = ".archived-files.json"
MANIFEST = "preprocessSession_manifest.json"
RUN = "preprocess_run.yaml"


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def file_evidence(path: Path) -> dict:
    """Bind producer evidence to the actual file, with bounded reads for long recordings."""
    path = path.resolve(strict=True)
    info = path.stat()
    block = 64 * 1024
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        if info.st_size <= 3 * block:
            digest.update(reader.read())
        else:
            for pos in (0, (info.st_size - block) // 2, info.st_size - block):
                reader.seek(pos)
                digest.update(reader.read(block))
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "device": info.st_dev,
            "inode": info.st_ino, "sample_sha256": digest.hexdigest()}


def dat_evidence(result, *, save_raw=False, reused=None) -> dict:
    """Record fresh files only. A reused file keeps its original evidence."""
    if result.dat_path is None or not Path(result.dat_path).is_file():
        return {}
    reused, prior = reused or ({}, {})
    main = Path(result.dat_path)
    paths = {Path(p) for p in result.intermediate_dat_paths.values() if Path(p).suffix == ".dat"}
    if save_raw:
        paths.add(main.with_name(f"{result.basename}_raw.dat"))
    evidence = {}
    for path in paths | {main}:
        current = file_evidence(path)
        if path in reused:
            previous = reused[path]
            if previous != current:
                raise ValueError(f"Reused DAT changed during preprocessing: {path}")
            evidence[path] = previous
        else:
            evidence[path] = current
    inputs = {str(Path(p).resolve(strict=True)): file_evidence(Path(p)) for p in result.subsession_paths}
    if main in reused and prior.get("output") and inputs != prior["inputs"]:
        raise ValueError(f"Inputs changed while reusing {main}")
    # A legacy byte comparison is not a producer receipt. Repeat that check
    # when needed instead of promoting a fresh observation to creation proof.
    result_evidence = {"sidecars": {p.name: evidence[p] for p in paths
                                     if p not in reused or p.name in prior.get("sidecars", {})}}
    if main not in reused:
        result_evidence.update(output=evidence[main], inputs=inputs)
    elif prior.get("output"):
        result_evidence.update(output=prior["output"], inputs=prior["inputs"])
    return result_evidence


def is_multiday_recovery(path: Path) -> bool:
    return bool(re.fullmatch(r"\.multiday-publish-[0-9a-f]{32}", path.name)) and path.is_dir()


def same_metadata(source: Path, target: Path, basename: str) -> bool:
    """Recognize byte-identical session and multi-day metadata at storage."""
    from .multiday import MULTI_DAY_MANIFEST, MULTI_DAY_SELECTED_SUBEPOCHS_CSV

    if source.name not in (f"{basename}.xml", f"{basename}.rhd", MULTI_DAY_MANIFEST, MULTI_DAY_SELECTED_SUBEPOCHS_CSV):
        return False
    reject_links(source)
    reject_links(target)
    return (source.is_file() and target.is_file() and source.stat().st_size == target.stat().st_size
            and file_digest(source) == file_digest(target))


def fingerprint(path: Path) -> tuple:
    reject_links(path)
    info = path.stat()
    if not path.is_dir() and not path.is_file():
        raise ValueError(f"Unsupported output: {path}")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def inventory(root: Path) -> dict[Path, tuple]:
    """Capture names and identities before transfer, including empty folders."""
    items = {}

    def visit(path):
        items[path] = fingerprint(path)
        if path.is_dir():
            for child in path.iterdir():
                visit(child)

    visit(root)
    return items


def remove_inventory(items: dict[Path, tuple]) -> None:
    """Do not enumerate again during cleanup. A late addition prevents rmdir."""
    for path in sorted(items, key=lambda p: len(p.parts), reverse=True):
        current = fingerprint(path)
        if path.is_dir():
            if current[:3] != items[path][:3]:
                raise ValueError(f"Directory changed during cleanup: {path}")
            path.rmdir()
        elif current == items[path]:
            path.unlink()
        else:
            raise ValueError(f"File changed during cleanup: {path}")


def check_working_tree(root: Path, basename: str, *, deleting: bool) -> None:
    def scan(folder):
        for item in folder.iterdir():
            if item.name.lower() in {"amplifier.dat", "continuous.dat", "structure.oebin",
                                      "neuropixels_ap.dat", "info.rhd", "wild_preprocess_run.json"}:
                raise ValueError(f"Local output contains original recording data: {item}")
            reject_links(item)
            if deleting and (item.name.lower() in {
                "neuropixels_probes.txt", "neuropixels_capture_status.txt", "neuropixels_lf.dat"
            } or item.match("neuropixels_probe*_metadata.json")
                    or item.name.lower().endswith((".rhs", ".ap.bin", ".ap.meta"))
                    or (item.suffix.lower() == ".rhd" and item != root / f"{basename}.rhd"
                        and BACKUPS not in item.relative_to(root).parts)):
                raise ValueError(f"Possible original recording. Retaining {item}")
            if item.is_dir():
                scan(item)
            elif not item.is_file():
                raise ValueError(f"Unsupported output item: {item}")

    scan(root)


def local_receipts(root: Path, original: Path | None, *, during_preprocessing: bool = False) -> dict:
    """Only native receipts can identify a working copy. Never trust a relocation."""
    manifest = {}
    completed = {}
    found = False
    reject_links(root / CONTRACT)
    native = valid_contract(root / CONTRACT, root)
    params = root / "preprocessSession_params.json"
    reject_links(params)
    if params.is_file():
        config = json.loads(params.read_text(encoding="utf-8"))
        work_parent = config.get("localpath") or config.get("output_dir")
        if work_parent:
            if not root.parent.samefile(work_parent):
                raise ValueError(f"Storage copy is not a working directory. Retaining {root}")
            native = True
    for name, output_key, source_key in (
        (RUN, "session_output_dir", "source_basepath"), (MANIFEST, "local_output_dir", "basepath")
    ):
        path = root / name
        reject_links(path)
        if not path.is_file():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("relocated_to_storage"):
            raise ValueError(f"Archive or invalid receipt. Retaining {root}")
        saved = (data.get("analysis") or {}).get("settings") or {}
        source = data.get(source_key) or saved.get("source_basepath") or saved.get("basepath")
        if not source or not Path(source).is_absolute() or not Path(source).is_dir():
            raise ValueError(f"Missing original recording path in {path}")
        require_separate_paths(root, Path(source))
        days = saved.get("multi_day_session_paths") or []
        for day in days:
            require_separate_paths(root, Path(day))
            if original is not None:
                require_separate_paths(original, Path(day))
        if days and original is not None:
            from .multiday import MULTI_DAY_MANIFEST

            staged = root / MULTI_DAY_MANIFEST
            reject_links(staged)
            if not same_metadata(staged, original / MULTI_DAY_MANIFEST, root.name):
                raise ValueError(f"Unverified multi-day session. Retaining {root}")
            source = json.loads(staged.read_text(encoding="utf-8"))["server_basepath"]
        output = Path(data.get(output_key) or "")
        if (not output.is_absolute() or not root.samefile(output)
                or (original is not None and not original.samefile(source))
                or (saved.get("local_root") and not root.parent.samefile(saved["local_root"]))):
            raise ValueError(f"Cannot verify local output ownership from {path}")
        if saved.get("local_root"):
            native = True
        if name == MANIFEST:
            manifest = data
        else:
            stage = (data.get("stages") or {}).get("preprocess") or {}
            result = stage.get("result") or {}
            validation = result.get("validation") or {}
            outputs = result.get("outputs") or {}
            pre = outputs.get("preprocess_result") or {}
            inv = validation.get("output_inventory") or {}
            if (pre and stage.get("status") == result.get("status") == "completed"
                    and result.get("stage") == "preprocess" and validation.get("passed") is True
                    and result.get("analysis_sha256")
                    and result["analysis_sha256"] == (stage.get("spec") or {}).get("analysis_sha256")
                    and (stage.get("spec") or {}).get("attempt") == result.get("attempt")
                    and (days or Path(source).samefile(pre["basepath"]))
                    and pre.get("local_output_dir") and root.samefile(pre["local_output_dir"])):
                provenance = (data.get("stage_provenance") or {}).get("preprocess") or data.get("provenance") or {}
                completed = {**pre, "inventory": inv, "dat_evidence": (inv.get("metadata") or {}).get("dat_evidence"),
                             "input_snapshot": (provenance.get("inputs") or {}).get("inputs", []),
                             "input_days": saved.get("multi_day_session_paths") or []}
        found = True
    if not found or not native or (not during_preprocessing and (root / ".pipeline-active-run.json").exists()):
        raise ValueError(f"Cannot verify local output ownership. Retaining {root}")
    return completed or manifest


def generated_dat(path: Path, manifest: dict) -> bool:
    """An unchecked concatenation must have independently surviving inputs."""
    if not path.is_file() or not manifest.get("dat_path") or not manifest.get("subsession_paths"):
        return False
    source = Path(manifest["basepath"]).resolve(strict=True)
    if (manifest.get("basename") != path.stem or not path.samefile(manifest["dat_path"])
            or path.stat().st_nlink != 1):
        return False
    inv = manifest.get("inventory")
    if inv is not None:
        from src.execution.session import validate_output_inventory

        entries = [entry for entry in inv.get("entries", []) if entry.get("role") == "dat"]
        if len(entries) != 1 or not path.samefile(entries[0]["path"]):
            return False
        try:
            validate_output_inventory({**inv, "entries": entries}, label="Working DAT")
        except RuntimeError:
            return False
    evidence = manifest.get("dat_evidence") or {}
    previous = {Path(item["path"]): item for item in manifest.get("input_snapshot", [])}
    roots = [Path(day).resolve(strict=True) for day in manifest.get("input_days", [])] or [source]
    inputs = []
    for value in manifest["subsession_paths"]:
        raw = Path(value).resolve(strict=True)
        if (not raw.is_file() or not raw.stat().st_size or raw.samefile(path)
                or not any(raw.is_relative_to(root) for root in roots)):
            return False
        require_separate_paths(path.parent, raw)
        if raw in previous and any(previous[raw].get(k) != v for k, v in (
                ("size", raw.stat().st_size), ("mtime_ns", raw.stat().st_mtime_ns))):
            return False
        if evidence.get("output") and evidence["inputs"].get(str(raw)) != file_evidence(raw):
            return False
        inputs.append(raw)
    if evidence.get("output"):
        return (set(evidence["inputs"]) == set(map(str, inputs))
                and evidence["output"] == file_evidence(path))
    # Old, unfiltered concatenations can still be proven directly. A matching
    # path and length alone cannot authorize removal of an older filtered DAT.
    return _matches_concatenation(path, inputs)


def _matches_concatenation(path: Path, inputs: list[Path]) -> bool:
    if not inputs or any(not p.is_file() or not p.stat().st_size or p.samefile(path) for p in inputs):
        return False
    if path.stat().st_size != sum(p.stat().st_size for p in inputs):
        return False
    with path.open("rb") as combined:
        for raw in inputs:
            with raw.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    if combined.read(len(chunk)) != chunk:
                        return False
        return not combined.read(1)


def verified_dat_files(root: Path, paths, *, archiving: bool = False, prior=None) -> dict:
    """Authorize only DATs from the previous producer, never by filename alone."""
    files = [p for p in paths if p.suffix.lower() == ".dat" and p.is_file()]
    if not files:
        return {}
    if prior is None:
        try:
            prior = local_receipts(root, None, during_preprocessing=True)
        except (OSError, ValueError, yaml.YAMLError):
            if not archiving:
                raise
            return {}
    proof = prior.get("dat_evidence") or {}
    sidecars = proof.get("sidecars") or {}
    verified = {}
    for path in files:
        reject_links(path)
        if path.parent != root:
            raise ValueError(f"DAT outside working session: {path}")
        if path.name == f"{prior.get('basename')}.dat":
            try:
                if generated_dat(path, prior):
                    # Legacy raw concatenations were independently compared in full.
                    verified[path] = proof.get("output") or file_evidence(path)
            except (OSError, ValueError, KeyError):
                if not archiving:
                    raise
        elif path.name in sidecars:
            if sidecars[path.name] == file_evidence(path):
                verified[path] = sidecars[path.name]
        elif path in map(Path, (prior.get("intermediate_dat_paths") or {}).values()):
            sources = [Path(p).parent / path.name for p in prior.get("subsession_paths", [])]
            if _matches_concatenation(path, sources):
                verified[path] = file_evidence(path)
        if path not in verified and not archiving:
            raise ValueError(f"Unregistered or changed DAT. Cannot reuse {path}")
    return verified


def reusable_dat_files(root: Path, basename: str, overwrite: bool) -> tuple[dict, dict] | None:
    if overwrite:
        return None
    from src.execution.session import preprocess_products

    files = [p for p in preprocess_products(root, basename) if p.suffix == ".dat" and p.is_file()]
    if not files:
        return None
    prior = local_receipts(root, None, during_preprocessing=True)
    return verified_dat_files(root, files, prior=prior), prior.get("dat_evidence") or {}


def valid_contract(path: Path, session: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (isinstance(data, dict) and data.get("schema") == "preprocess-output-contract-v1"
                and bool(data.get("stage_fingerprint")) and bool(data.get("input_provenance_sha256"))
                and session.samefile(data["session_dir"]))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def verified_backups(root: Path, basename: str, *, allow_partial: bool = False) -> dict[Path, tuple]:
    """Only retire producer snapshots with a matching contract and known files."""
    from src.execution.session import _known_preprocess_outputs

    backups = root / BACKUPS
    reject_links(backups)
    if not backups.is_dir():
        return {}
    items = inventory(backups)

    def confirmed(folder):
        if (not re.fullmatch(r"\d{8}T\d{6}-\d{6}Z", folder.name)
                or not folder.is_dir() or not valid_contract(folder / CONTRACT, root)):
            return False
        index = folder / BACKUP_INDEX
        if not index.is_file():
            return False
        try:
            recorded = json.loads(index.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return False
        products = _known_preprocess_outputs(folder, basename)
        allowed = set(products) | {folder / CONTRACT, index} | {p.parent for p in products}
        if any(p != folder and p.is_relative_to(folder) and p not in allowed for p in items):
            return False
        if recorded != {p.relative_to(folder).as_posix(): file_evidence(p) for p in products}:
            return False
        return True

    for folder in backups.iterdir():
        if not confirmed(folder):
            if not allow_partial:
                return {}
            items = {p: info for p, info in items.items() if p != backups and not p.is_relative_to(folder)}
    return items


def replacement_plan(root: Path, destination: Path, basename: str, conflicts: list[Path],
                     original: Path | None, prior_dat: dict[str, str]) -> dict[Path, tuple]:
    """Allow session products at the recording root, never an epoch or a tree."""
    from src.execution.session import preprocess_products

    if original is None or not original.samefile(destination):
        raise FileExistsError(f"Unverified storage destination. Existing items retained at {destination}")
    products = preprocess_products(destination, basename)
    products.update(destination / name for name in (
        RUN, "preprocess.log", "preprocessSession.log", "preprocessSession_params.mat",
        "sorter_partition_manifest.json", "quality_metrics.csv"))
    plan = {}
    for target in conflicts:
        reject_links(target)
        source = root / target.relative_to(destination)
        if (not target.is_file() or not source.is_file() or target.stat().st_nlink != 1
                or target.samefile(source)):
            raise FileExistsError(f"Cannot replace a directory or linked item: {target}")
        known = target in products
        if target.parent == destination / "config":
            known = target.name == "pipeline_gui.json" or target.name.endswith("_config.yaml")
        if target.suffix.lower() == ".dat":
            # Only a digest computed by an earlier verified publication at this
            # destination can identify a replaceable binary. Epoch count cannot.
            known = known and prior_dat.get(target.name) == file_digest(target)
        if not known:
            raise FileExistsError(f"Cannot verify an existing derived output: {target}")
        plan[target] = fingerprint(target)
    return plan


def stored_dat_digests(root: Path) -> dict[str, str]:
    for filename, key in ((RUN, "session_output_dir"), (MANIFEST, "local_output_dir")):
        receipt = root / filename
        reject_links(receipt)
        if not receipt.is_file():
            continue
        record = yaml.safe_load(receipt.read_text(encoding="utf-8"))
        if (isinstance(record, dict) and record.get("relocated_to_storage") is True
                and record.get(key) and root.samefile(record[key])):
            values = record.get("storage_dat_sha256") or {}
            return {key: value for key, value in values.items()
                    if isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)}
    return {}
