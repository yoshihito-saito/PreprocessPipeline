"""Ownership and inventory checks shared by GUI and Python copies."""
from __future__ import annotations

from dataclasses import dataclass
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


COPY_RECORD = ".preprocess-copy.json"


def _behavior_keys(name):
    return {f"{name}.animal.behavior.mat": "behavior", f"{name}.IMU.timeseries.mat": "IMU"}


def _candidate_paths(root, name, scope):
    """Enumerate named products, never arbitrary session children or raw epoch trees."""
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Invalid session name for copy")
    if scope in {"Behavior", "All"}:
        for filename in _behavior_keys(name):
            yield root / filename
    if scope not in {"Ephys", "All"}:
        return
    from src.execution.session import preprocess_products

    for path in preprocess_products(root, name):
        if (path.name.lower().endswith("digitalin.events.mat")
                and path.name not in ("digitalIn.events.mat", f"{name}.DigitalIn.events.mat")):
            continue
        if path.name.endswith(".dat.layout.json") and path.name not in (
            "analogin.dat.layout.json", "digitalin.dat.layout.json",
        ):
            continue
        if path.suffix.lower() != ".rhd":
            yield path
    for filename in (RUN, "preprocess.log", "preprocessSession.log", "preprocessSession_params.mat",
                     "sorter_partition_manifest.json", "multi_day_manifest.json", "multi_day_selected_subepochs.csv",
                     f"{name}.lfp-viewer.session.mat"):
        yield root / filename
    from .gui.lfp_detection import TARGETS, event_path
    for target in TARGETS:
        yield event_path(root, name, target)
    config = root / "config"
    reject_links(config)
    if config.is_dir():
        yield config / "pipeline_gui.json"
        yield from config.glob("*_config.yaml")
    if root.is_dir():
        for child in root.iterdir():
            if (child.name.startswith(("Kilosort_", "Kilosort2_5_", "Kilosort2.5_", "Kilosort4_"))
                    or child.name.endswith("_spi")) and ".preserved-" not in child.name:
                reject_links(child)
                if child.is_dir() and (child / "spike_times.npy").is_file():
                    yield child


def _product_stamp(path, version=None):
    if not path.is_dir():
        return list(fingerprint(path) if version is None else version[0])
    # Editing a file inside an existing sorter directory need not change the
    # directory mtime. Include child identities in the recorded version.
    return hashlib.sha256(repr(version or _copy_stamp(path)).encode()).hexdigest()


def _product_stamps(root, name, scope):
    result = {}
    for path in _candidate_paths(root, name, scope):
        reject_links(path)
        if path.exists():
            result[path.relative_to(root).as_posix()] = _product_stamp(path)
    return result


def _read_changes(root, name):
    path = root / COPY_RECORD
    reject_links(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("schema") != "preprocess-copy-1" or data.get("name") != name
            or data.get("root") != str(root.resolve()) or path.stat().st_nlink != 1
            or data.get("scope") not in {"Behavior", "Ephys"}):
        raise ValueError(f"Unrecognized local transfer record: {path}")
    return data


@dataclass
class OutputChanges:
    root: Path
    name: str
    scope: str
    before: dict
    original: str = ""

    @classmethod
    def capture(cls, root, name, scope, original=None):
        from .behavior_output import require_local
        require_local(root)
        reject_links(root)
        _read_changes(root, name)
        if original is not None:
            require_separate_paths(root, original)
        return cls(root, name, scope, _product_stamps(root, name, scope),
                   str(original.resolve()) if original is not None else "")

    def save(self, *, run_id=None, completed=None):
        """Record only files produced by this operation. Do not scan Storage."""
        from .io import atomic_write_json
        from .behavior_output import require_local

        if not self.root.is_dir():
            return
        require_local(self.root)
        _read_changes(self.root, self.name)
        data = dict(schema="preprocess-copy-1", root=str(self.root.resolve()),
                    name=self.name, scope=self.scope, original=self.original)
        if run_id:
            prepared = {}
            if completed:
                after = _product_stamps(self.root, self.name, self.scope)
                prepared = {rel: stamp for rel, stamp in after.items()
                            if rel in completed and self.before.get(rel) != stamp}
            data.update(run_id=run_id, before=self.before, prepared=prepared)
        else:
            after = _product_stamps(self.root, self.name, self.scope)
            data["files"] = {rel: stamp for rel, stamp in after.items()
                             if self.before.get(rel) != stamp and (completed is None or rel in completed)}
        atomic_write_json(self.root / COPY_RECORD, data)


def finish_output_changes(root, name, *, saved=None, run_id=None, stages=()):
    """Freeze actual outputs at Run completion, before the session claim is released."""
    from .io import atomic_write_json

    data = _read_changes(root, name)
    if not data and saved is not None:
        # A detector-only run can create the local folder after the initial capture.
        OutputChanges.capture(root, name, "Ephys").save(completed=set())
        data = _read_changes(root, name)
    if not data or data["scope"] != "Ephys":
        return
    if run_id:
        if data.get("run_id") != run_id:
            return
        completed = {RUN, "preprocess.log"}
        for summary in stages:
            result = (summary or {}).get("result") or {}
            if result.get("adopted"):
                continue
            outputs = result.get("outputs") or {}
            paths = list(outputs.get("validated_paths") or [])
            paths.extend(outputs.get("sorter_output_dirs") or [])
            paths.extend(item["output_folder"] for item in outputs.get("postprocess_results") or [])
            if outputs.get("sorter_partition_manifest_path"):
                completed.add("sorter_partition_manifest.json")
            for value in paths:
                path = Path(value).resolve()
                if path.is_relative_to(root.resolve()):
                    completed.add(path.relative_to(root.resolve()).as_posix())
        prepared = data.get("prepared") or {}
        after = _product_stamps(root, name, "Ephys")
        data["files"] = {
            rel: stamp for rel, stamp in after.items()
            if data["before"].get(rel) != stamp and (rel in completed or prepared.get(rel) == stamp)
        }
        for key in ("before", "run_id", "prepared"):
            data.pop(key, None)
        atomic_write_json(root / COPY_RECORD, data)
    if saved is not None:
        if data.get("run_id"):
            raise ValueError("The preceding Run has no verified copy record. Review results manually.")
        from .behavior_output import require_local
        require_local(root)
        if saved.parent.resolve() != root.resolve() or saved not in set(_candidate_paths(root, name, "Ephys")):
            raise ValueError("Unexpected event output")
        data["files"][saved.name] = list(fingerprint(saved))
        atomic_write_json(root / COPY_RECORD, data)


@dataclass(frozen=True)
class CopyItem:
    source: Path
    target: Path
    action: str
    note: str = ""
    source_stamp: tuple = ()
    target_stamp: tuple = ()
    size: int = 0

    @property
    def eligible(self):
        return self.action in {"New", "Replace"}


def _copy_stamp(path):
    identity = fingerprint(path)
    if path.is_dir():
        return identity, tuple((p.relative_to(path), s) for p, s in sorted(inventory(path).items()))
    if path.stat().st_nlink != 1:
        raise ValueError(f"Hard-linked file is protected: {path}")
    return identity, ()


def _check_analysis_mat(path, name):
    key = _behavior_keys(name).get(path.name)
    if key:
        from .behavior_output import check_saved_product
        check_saved_product(path, key)
        return True
    if path.name.endswith(".events.mat"):
        from .gui.lfp_detection import TARGETS, event_path
        from .io import validate_mat_output
        for target, (_, field, *_) in TARGETS.items():
            if path == event_path(path.parent, name, target):
                product = validate_mat_output(path, field)[field]
                if not isinstance(product, dict) or not product.get("detectorinfo", {}).get("preprocessPipeline"):
                    raise ValueError(f"Unverified event producer: {path}")
                return True
    return False


def _preserve_storage_file(path, name):
    # Session annotations and reviewed detections can retain their original
    # producer marker after manual editing. It cannot authorize replacement.
    if path.name.lower().endswith(".events.mat"):
        from .gui.lfp_detection import TARGETS, event_path
        if any(path == event_path(path.parent, name, target) for target in TARGETS):
            return True
    return (path.suffix.lower() in {".dat", ".lfp", ".xml", ".rhd", ".bin"}
            or path.name.lower() == "chanmap.mat"
            or path.name.lower().endswith((".session.mat", ".lfp_metadata.json")))


def review_copy(root, destination, name, original, *, overwrite, include_dat, manual=False):
    """Freeze candidate paths and versions before asking for confirmation."""
    from .behavior_output import require_local

    require_local(root)
    reject_links(root)
    reject_links(destination)
    require_separate_paths(root, destination)
    if original is not None:
        require_separate_paths(root, original)
        if original.resolve() != destination.resolve():
            require_separate_paths(destination, original)
    if not root.is_dir():
        raise ValueError("Select the Local work session with the results to copy.")
    data = None if manual else _read_changes(root, name)
    if data and data.get("original") and (original is None or Path(data["original"]) != original.resolve()):
        raise ValueError("The latest local analysis belongs to a different Basepath. Check the selected session.")
    scope = data["scope"] if data else "All"
    recent = data.get("files", {}) if data else None
    rows = []
    for src in sorted(set(_candidate_paths(root, name, scope))):
        rel = src.relative_to(root).as_posix()
        if recent is not None and rel not in recent:
            continue
        dst = destination / rel
        reject_links(src)
        reject_links(dst)
        if not src.exists() and recent is None:
            continue
        try:
            if src.name == f"{name}.lfp_metadata.json" and (destination / f"{name}.lfp").exists():
                raise ValueError("The existing Storage LFP must retain its own metadata.")
            version = _copy_stamp(src)
            if recent is not None and _product_stamp(src, version) != recent[rel]:
                raise ValueError("Changed since analysis. Review manually.")
            if src.name == f"{name}.dat" and not include_dat:
                raise ValueError("Copy basename.dat is off")
            _check_analysis_mat(src, name)
            size = sum(s[3] for _, s in version[1]) if src.is_dir() else version[0][3]
            if not dst.exists():
                rows.append(CopyItem(src, dst, "New", source_stamp=version, size=size))
                continue
            if src.is_dir() or not dst.is_file():
                raise ValueError("Existing directory or curation retained")
            if _preserve_storage_file(dst, name):
                raise ValueError("Existing recording, metadata or potentially curated result retained")
            old = _copy_stamp(dst)
            if src.samefile(dst):
                raise ValueError("Source and destination refer to the same file")
            if old[0][3] == size and file_digest(src) == file_digest(dst):
                rows.append(CopyItem(src, dst, "Unchanged", "Identical content"))
                continue
            if not overwrite:
                rows.append(CopyItem(src, dst, "Skip", "Overwrite is off"))
                continue
            replacement_plan(root, destination, name, [dst], original, {})
            rows.append(CopyItem(src, dst, "Replace", "", version, (old, file_digest(dst)), size))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rows.append(CopyItem(src, dst, "Protected", str(exc)))
    return rows, recent is not None


def verify_copy_items(root, destination, name, items, *, overwrite, include_dat):
    allowed = set(_candidate_paths(root, name, "All"))
    seen = set()
    for item in items:
        src, dst = item.source, item.target
        if (not item.eligible or src not in allowed or dst != destination / src.relative_to(root)
                or dst in seen or (item.action == "Replace" and not overwrite)
                or (not include_dat and src.name == f"{name}.dat")):
            raise ValueError(f"Unexpected transfer selection: {dst}")
        seen.add(dst)
        reject_links(dst)
        if _copy_stamp(src) != item.source_stamp:
            raise ValueError(f"Local result changed after preview: {src}")
        if item.action == "Replace":
            if _preserve_storage_file(dst, name):
                raise ValueError(f"Protected storage file: {dst}")
            if (_copy_stamp(dst), file_digest(dst)) != item.target_stamp:
                raise ValueError(f"Storage changed after preview: {dst}")
        elif dst.exists():
            raise FileExistsError(f"Storage file appeared after preview: {dst}")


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
        if target.parent == destination and _check_analysis_mat(target, basename):
            if not _check_analysis_mat(source, basename):
                raise FileExistsError(f"Cannot verify local analysis output: {source}")
            known = True
        else:
            known = target in products
        if target.name in {"chanMap.mat", f"{basename}.xml"} or target.suffix.lower() == ".rhd":
            known = False
        if target.parent == destination / "config":
            known = target.name == "pipeline_gui.json" or target.name.endswith("_config.yaml")
        if target.suffix.lower() == ".dat":
            # Only a digest computed by an earlier verified publication at this
            # destination can identify a replaceable binary. Epoch count cannot.
            raw_names = {"amplifier.dat", "continuous.dat", "neuropixels_ap.dat", "neuropixels_lf.dat"}
            if any((destination / marker).exists() for marker in (*raw_names, "info.rhd", "structure.oebin")):
                raw_names.update(("analogin.dat", "digitalin.dat", "time.dat", "supply.dat", "auxiliary.dat"))
            known = (known and target.name.lower() not in raw_names
                     and prior_dat.get(target.name) == file_digest(target))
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
