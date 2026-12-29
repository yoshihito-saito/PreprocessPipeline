"""Import immutable AsterSort export rows, independently of Phy and sorting."""
import csv
import hashlib
import json
import posixpath
import re
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.io import savemat
from scipy.signal import butter, detrend, sosfiltfilt

from src.phy_metadata import read_phy_params
from .channel_layout import channel_map_geometry, load_channel_layout
from .segments import read_segments
from .session_lineage import ASTER_CONTINUITY, make_aster_continuity, source_stamp


def _toml(path):
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _same_inputs(actual, expected):
    # File identity handles Windows extended drive and UNC spellings without
    # collapsing distinct recordings that happen to have matching basenames.
    try:
        return len(actual) == len(expected) and all(Path(a).samefile(b) for a, b in zip(actual, expected))
    except OSError:
        return False


def _export_name(name):
    return bool(re.fullmatch(r"all|probe_-?\d+|Astersort_(?:probe\d+|all)_\d{8}_\d{6}_\d+", name, re.I))


def discover_runs(local, storage):
    """Look one level below each session. Prefer the working copy of a given run."""
    seen = set()
    for location, root in (("Local", local), ("Storage", storage)):
        if root is None or not root.is_dir():
            continue
        candidates = [root] if (root / "sorting_run.toml").is_file() else sorted(
            p for p in root.iterdir() if p.name.casefold() not in seen and p.is_dir()
            and (p / "sorting_run.toml").is_file()
        )
        for run in candidates:
            key = run.name.casefold()
            if key not in seen:
                seen.add(key)
                yield location, run


def _stored(path):
    return PurePosixPath(str(path).replace("\\", "/"))


def _old_run(run, report):
    """A relocated run must bind each export to one original directory."""
    previous = report.get("work_directory")
    if not previous or _same_inputs([previous], [run]):
        return None
    old = _stored(previous)
    if (old.name != run.name or ".." in old.parts
            or _stored(report.get("configuration_snapshot", "")) != old / "configuration.toml"
            or not (run / "configuration.toml").is_file()):
        raise ValueError(f"Cannot identify relocated AsterSort run: {run}")
    return old


def _matches_export(folder, recorded, old):
    if old is None:
        return _same_inputs([recorded], [folder])
    return _stored(recorded) == old / folder.name


def exports(folder):
    """Resolve completed native exports. Never reinterpret an incomplete run as Phy."""
    folder = folder.resolve()
    individual = _export_name(folder.name) and not (folder / "sorting_run.toml").exists()
    run = folder.parent if individual else folder
    final = run / "sorting_run.toml"
    direct = (folder / "native_sorting.toml").is_file()
    children = sorted(p for p in run.glob("*") if _export_name(p.name) and p.is_dir())
    config = run / "configuration.toml"
    jobs = {p.stem for p in run.glob("probe_*.toml") if _export_name(p.stem)}
    native_run = (final.exists() or jobs
                  or (run / "selected_input.json").exists()
                  or (run / "selected_channels.toml").exists()
                  or any((p / "native_sorting.toml").exists() for p in children))
    if not native_run and config.is_file():
        # A generic configuration.toml can also accompany a conventional Phy export.
        table = _toml(config).get("input", {})
        native_run = isinstance(table, dict) and {"n_channels_dat", "sample_rate_hz"} <= table.keys()
    if not direct and not native_run and not (folder / "spike_detection_channels.npy").exists():
        return []
    if individual and not direct:
        raise ValueError(f"Incomplete AsterSort export: missing {folder / 'native_sorting.toml'}")
    paths = [folder] if direct else children
    old = None
    if final.exists():
        report = _toml(final)
        old = _old_run(run, report)
        results = report.get("results", [])
        expected = {}
        for item in results:
            # Pass an absolute native path to samefile on Windows. Converting a
            # PurePosixPath via its parts can turn C:/... into drive-relative C:...
            recorded = item["output_directory"]
            target = _stored(recorded) if old is not None else Path(recorded)
            if individual and target.name != folder.name:
                continue
            if target.name in expected or not any(
                    p.name == target.name and _matches_export(p, recorded, old) for p in paths):
                raise ValueError(f"Missing or mismatched AsterSort output {target} in {final}")
            expected[target.name] = set(item["selected_probe_ids"])
        planned = {f"probe_{p}" for ids in expected.values() for p in ids}
        if not individual and jobs and jobs != planned:
            raise ValueError(f"Planned probe jobs disagree with completed outputs: {final}")
        if not expected or set(expected) != {p.name for p in paths}:
            raise ValueError(f"Incomplete AsterSort results or unexpected exports: {final}")
    elif not direct or (not individual and native_run):
        raise ValueError(f"Unfinished AsterSort run: missing {final}. Select a completed individual export.")
    for path in paths:
        receipt = path / "native_sorting.toml"
        if not receipt.is_file():
            raise ValueError(f"Incomplete AsterSort export: missing {receipt}")
        native = _toml(receipt)
        if ("output_directory" in native or old is not None) and not _matches_export(
                path, native.get("output_directory", ""), old):
            raise ValueError(f"Wrong output_directory in {receipt}")
        port = re.fullmatch(r"probe_(-?\d+)|Astersort_probe(\d+)_\d{8}_\d{6}_\d+", path.name, re.I)
        if port and native.get("selected_probe_ids") != [int(port[1] or port[2])]:
            raise ValueError(f"Probe selection disagrees with directory: {receipt}")
        if native.get("algorithm") != "AsterSort":
            raise ValueError(f"Not an AsterSort receipt: {receipt}")
        if final.exists() and set(native.get("selected_probe_ids", [])) != expected[path.name]:
            raise ValueError(f"Probe selection differs between {receipt} and {final}")
        _check_pending(path)
        for name in ("params.py", "spike_times.npy", "spike_clusters.npy", "cluster_group.tsv", "channel_map.npy"):
            if not (path / name).is_file():
                raise ValueError(f"Incomplete AsterSort export: missing {path / name}")
    return paths


def _vector(folder, name):
    data = np.load(folder / name, allow_pickle=False)
    if data.dtype.kind not in "iu" or data.ndim != 1 or np.any(data < 0) or np.any(data > 2**53):
        raise ValueError(f"Expected nonnegative integer rows: {folder / name}")
    return data.astype(np.int64, copy=False)


def _validate_contacts(folder, run, columns, channels, probes, geometry, width, tables, native, retained_map, archive):
    # Native channel_map is indexed by active contact; its values are DAT columns.
    report = run / "sorting_run.toml"
    verified = (folder / "channel_probe.npy").is_file() or any("probe_ids" in t for _, t in tables)
    # AsterSort writes interaction_groups in active contact order, just like
    # channel_map.npy. The ordinary export groups are kcoords, not probe IDs.
    if "interaction_groups" in native:
        groups = np.asarray(native["interaction_groups"])
        if groups.dtype.kind not in "iu" or not np.array_equal(groups, probes):
            raise ValueError(f"Probe mapping disagrees with interaction_groups: {folder / 'native_sorting.toml'}")
        verified = True
    if retained_map is not None:
        # Shared preprocessing can cover more columns than a single export.
        source = np.asarray(retained_map["columns"])
        groups = np.asarray(retained_map["groups"])
        if (source.ndim != 1 or source.dtype.kind not in "iu" or groups.dtype.kind not in "iu"
                or groups.shape != (len(source), 2) or len(np.unique(source)) != len(source)
                or np.any(source < 0) or np.any(source >= width)):
            raise ValueError(f"Invalid retained_recording.toml geometry: {run}")
        by_column = dict(zip(source, groups[:, 0]))
        if not np.array_equal([by_column.get(c) for c in columns], probes):
            raise ValueError(f"Probe mapping disagrees with retained_recording.toml geometry: {run}")
        verified = True
    effective = _toml(report).get("effective_chanmap") if report.is_file() else None
    if not effective and len(set(probes)) > 1 and not verified:
        effective = next((table["chanmap"] for _, table in tables if table.get("chanmap")), None)
    if effective:
        path = archive.resolve(effective) if archive else Path(effective)
        layout = load_channel_layout(path, width)
        index = {int(c): i for i, c in enumerate(layout["chanMap0ind"])}
        if not set(columns).issubset(index):
            raise ValueError(f"Missing active DAT columns in {path}")
        rows = [index[c] for c in columns]
        if not layout["connected"][rows].all():
            raise ValueError(f"Disconnected active DAT column in {path}")
        if "probe_ids" in layout:
            if not np.array_equal(np.asarray(layout["probe_ids"]).ravel()[rows], probes):
                raise ValueError(f"Probe mapping disagrees with effective_chanmap: {path}")
        for key in ("xcoords", "ycoords", "zcoords"):
            if key in layout and key in geometry and not np.array_equal(
                    np.asarray(layout[key]).ravel()[rows], np.asarray(geometry[key])[channels]):
                raise ValueError(f"Column coordinates disagree with {path}: {key}")
    for name, axes, dtype in (("channel_positions.npy", "xy", np.float32),
                              ("channel_positions_xyz_um.npy", "xyz", np.float64)):
        path = folder / name
        if path.is_file():
            saved = np.load(path, allow_pickle=False)
            expected = np.array([geometry[axis + "coords"] for axis in axes], dtype=dtype).T
            if not np.array_equal(saved, expected[channels]):
                raise ValueError(f"Column coordinates disagree with {path}")
    # The effective map may be the same mutable file as the session map.
    # Neither a current map nor positions independently prove saved probe IDs.
    if len(set(probes)) > 1 and not verified:
        raise ValueError(f"Cannot verify probe identity per DAT column. Restore saved probe IDs or metadata grouping: {run}")


def _matches_time(actual_ns, ns, relocated):
    # BioHPC archive copies preserve microseconds. Require the exact truncated
    # value, never a time window around an arbitrary changed file.
    return isinstance(ns, int) and (actual_ns == ns or (relocated and actual_ns == ns // 1000 * 1000))


class _Archive:
    """Resolve only receipt-bound files within a moved run and the chosen session."""

    def __init__(self, run, old, report, info):
        self.run, self.old = run, old
        self.paths = {}
        source = Path(info["sourceRoot"]).resolve()
        proof = run / "preprocessing" / "retained_recording.toml"
        if (_stored(report.get("retained_source", "")) != old / "preprocessing" / proof.name
                or not proof.is_file()):
            raise ValueError(f"Cannot verify moved sources. Restore the original retained_recording.toml in {run}.")
        saved = _toml(proof)
        inputs = saved["source_input"]
        original = _stored(inputs["path"])
        rows = info["segments"]
        refs = [saved["source"], *saved.get("additional_sources", [])]
        if (saved.get("format") != "astersort_upstream_recording_1"
                or not saved.get("producer_version") or original.name != source.name
                or len(refs) != len(rows) or len(refs) != len(inputs["paths"])
                or saved["samples"] != rows[-1]["stop"]):
            raise ValueError(f"Incompatible archived AsterSort session: {proof}")
        for row, ref, recorded in zip(rows, refs, inputs["paths"], strict=True):
            actual = Path(row["path"]).resolve()
            # Bind the full original session-relative path, not just the DAT name.
            stored = original.joinpath(*actual.relative_to(source).parts)
            if (_stored(ref["path"]) != stored or _stored(recorded) != stored or stored in self.paths):
                raise ValueError(f"Archived source order or directory mismatch: {actual}")
            self.paths[stored] = actual
        self.proof = proof
        self.saved = saved
        retained = _stored(saved["retained"]["path"])
        if retained.parent == old.parent and retained.name == source.name + ".dat":
            # A local result folder can refer to a retained DAT still on Storage.
            payload = run.parent / retained.name
            self.paths[retained] = payload if payload.is_file() else source / retained.name
        self.paths[old.parent / "chanMap.mat"] = Path(info["mapPath"])

    def resolve(self, recorded):
        old = _stored(recorded)
        if old in self.paths:
            return self.paths[old]
        if not old.is_relative_to(self.old) or ".." in old.parts:
            raise ValueError(f"Unbound path in moved AsterSort output: {recorded}")
        candidate = self.run.joinpath(*old.relative_to(self.old).parts).resolve()
        if not candidate.is_relative_to(self.run):
            raise ValueError(f"Linked AsterSort path leaves the selected run: {candidate}")
        return candidate

    def param(self, folder, path):
        return self.resolve(posixpath.normpath(str(self.old / folder.name / _stored(path))))


def _source_columns(folder, receipt, info, geometry):
    segments = info["segments"]
    width = segments[0]["width"]
    rate = info["rate"]
    params = read_phy_params(folder / "params.py")
    run = folder.parent if _export_name(folder.name) and not (folder / "sorting_run.toml").exists() else folder
    report = run / "sorting_run.toml"
    manifest = _toml(report) if report.exists() else {}
    old = _old_run(run, manifest)
    archive = _Archive(run, old, manifest, info) if old else None
    resolve = archive.resolve if archive else Path
    if receipt["sample_rate_hz"] != rate or (not receipt.get("producer_version") and not archive):
        raise ValueError(f"Invalid AsterSort rate or producer version: {folder}")
    if (params.get("sample_rate") != rate or params.get("n_channels_dat") != width
            or params.get("offset", 0) != 0 or params.get("dtype") not in ("int16", "float32", "<i2", "<f4")):
        raise ValueError(f"Incompatible AsterSort rate, width, dtype or byte offset: {folder / 'params.py'}")
    source_paths = [Path(s["path"]) for s in segments]
    sample_map = run / "source_segments.json"
    selection = run / "selected_input.json"
    tables = [(archive.proof, archive.saved["source_input"])] if archive else []
    config = run / "configuration.toml"
    if config.is_file():
        tables.append((config, _toml(config)["input"]))
    if sample_map.exists():
        data = json.loads(sample_map.read_text(encoding="utf-8"))
        if (data["sample_axis"] != "zero_based_half_open" or data["sample_rate_hz"] != rate
                or data["n_channels_dat"] != width or data["n_samples"] != segments[-1]["stop"]
                or data["byte_order"] != "little" or np.dtype(data["dtype"]) != np.dtype("<i2")):
            raise ValueError(f"Incompatible acquisition clock or layout: {sample_map}")
        if len(data["segments"]) != len(segments):
            raise ValueError(f"Source segment count mismatch: {sample_map}")
        for saved, row in zip(data["segments"], segments):
            if (not _same_inputs([resolve(saved["path"])], [row["path"]])
                    or saved["start_sample"] != row["start"] or saved["stop_sample"] != row["stop"]
                    or saved.get("file_bytes") != (row["stop"] - row["start"]) * width * 2
                    or not _matches_time(row["mtime_ns"], saved.get("mtime_ns"), archive is not None)):
                raise ValueError(f"Source segment order, identity or coverage mismatch: {sample_map}")
    if selection.exists():
        selected = json.loads(selection.read_text(encoding="utf-8"))
        encoded = json.dumps(selected, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if sample_map.exists() and hashlib.sha256(encoded.encode()).hexdigest() != data["selection_sha256"]:
            raise ValueError(f"Stale source selection: {selection}")
        tables.append((selection, selected["input"]))
        if not _same_inputs([resolve(s["path"]) for s in selected["segments"]], source_paths):
            raise ValueError(f"AsterSort input order mismatch: {selection}")
    for receipt_path, table in tables:
        calibration = table.get("calibration")
        if calibration and (not np.all(np.asarray(info["gain"]) == calibration["gain_to_uv"])
                            or not np.all(np.asarray(info["offset"]) == calibration["offset_to_uv"])):
            raise ValueError(f"AsterSort gain/offset mismatch: {receipt_path}")
        if (table["n_channels_dat"] != width or table["sample_rate_hz"] != rate
                or table.get("byte_offset", 0) or table["byte_order"] != "little"
                or np.dtype(table["dtype"]) != np.dtype("<i2")
                or not _same_inputs([resolve(p) for p in (table.get("paths") or [table["path"]])], source_paths)):
            raise ValueError(f"AsterSort input mismatch: {receipt_path}")
    paths = params.get("dat_path", [])
    paths = [paths] if isinstance(paths, str) else paths
    resolved = [archive.param(folder, path) if archive else (folder / path).resolve() for path in paths]
    retained = False
    retained_map = None
    sidecar = folder / "retained_zarr.toml"
    storage = params.get("astersort_retained_format")
    if (storage is not None or sidecar.exists()) and (storage != "zarr" or paths or not sidecar.is_file()):
        raise ValueError(f"Inconsistent retained Zarr settings: {sidecar} and {folder / 'params.py'}")
    if not _same_inputs(resolved, source_paths):
        if (not sample_map.exists() and not tables) or len(resolved) > 1 or any(
                path.samefile(src) for path in resolved for src in source_paths):
            raise ValueError(f"Cannot verify original DAT paths/order in {folder / 'params.py'}")
        if resolved:
            payload = resolved[0]
            frame_size = np.dtype(params["dtype"]).itemsize * width
            retained = resolved[0].stat().st_size == segments[-1]["stop"] * frame_size
            if not retained:
                raise ValueError(f"Retained DAT coverage mismatch: {resolved[0]}")
        elif storage == "zarr":
            zarr = _toml(sidecar)
            if (zarr["samples"] != segments[-1]["stop"] or zarr["channels"] != width
                    or zarr["sample_rate_hz"] != rate or np.dtype(zarr["dtype"]) != np.dtype(params["dtype"])):
                raise ValueError(f"Retained Zarr coverage mismatch: {sidecar}")
            payload = resolve(zarr["path"]) / "astersort.complete"
            retained = True
        else:
            raise ValueError(f"Missing AsterSort recording: {folder / 'params.py'}")
        proof = run / "preprocessing" / "retained_recording.toml"
        source_receipt = manifest.get("retained_source")
        if source_receipt:
            proof = resolve(source_receipt)
        if not proof.is_file():
            raise ValueError(f"Cannot identify retained recording in {folder / 'params.py'}. Restore {proof}.")
        saved = archive.saved if archive else _toml(proof)
        refs = [saved["source"], *saved.get("additional_sources", []), saved["retained"]]
        if (saved["samples"] != segments[-1]["stop"]
                or np.dtype(saved["retained_dtype"]) != np.dtype(params["dtype"])
                or not _same_inputs([resolve(ref["path"]) for ref in refs], [*source_paths, payload])):
            raise ValueError(f"Retained recording source mismatch: {proof}")
        for ref in refs:
            stat = resolve(ref["path"]).stat()
            ns = ref["modified_seconds"] * 10**9 + ref["modified_nanoseconds"]
            if stat.st_size != ref["bytes"] or not _matches_time(stat.st_mtime_ns, ns, archive is not None):
                raise ValueError(f"Changed recording in {proof}: {ref['path']}")
        if saved.get("preprocessing", {}).get("grouping") == "metadata":
            retained_map = saved["geometry"]
    elif archive:
        raise ValueError(f"The archived run requires its retained DAT reference: {folder}")
    elif np.dtype(params["dtype"]) != np.dtype("<i2"):
        raise ValueError(f"Original DAT dtype mismatch: {folder / 'params.py'}")
    columns = _vector(folder, "channel_map.npy")
    if (not len(columns) or len(np.unique(columns)) != len(columns)
            or set(columns).intersection(receipt.get("bad_columns", []))):
        raise ValueError(f"Invalid active source columns: {folder}")
    for row in segments:
        if row["width"] != width or row["columns"] != segments[0]["columns"]:
            raise ValueError("AsterSort requires the same source layout in every segment.")
    inverse = {col: i for i, col in enumerate(segments[0]["columns"])}
    if not set(columns).issubset(inverse):
        raise ValueError(f"AsterSort columns outside session ephys map: {folder}")
    channels = np.array([inverse[c] for c in columns])
    probes = np.asarray(geometry.get("probe_ids", [0] * info["channels"]), dtype=int)[channels]
    ids = set(probes)
    if folder.name == "all" and "probe_ids" not in geometry:
        raise ValueError("A combined AsterSort export needs a session chanMap with probe_ids.")
    for receipt_path, table in tables:
        if (set(columns).intersection(table.get("excluded_columns", []))
                or set(columns).intersection(table.get("selection_excluded_columns", []))
                or ("probe_ids" in table and (len(table["probe_ids"]) != width
                    or not np.array_equal(np.asarray(table["probe_ids"])[columns], probes)))):
            raise ValueError(f"Incompatible original AsterSort column or probe selection: {receipt_path}")
    if (("selected_probe_ids" in receipt and set(receipt["selected_probe_ids"]) != ids)
            or ((folder / "channel_probe.npy").exists()
                and not np.array_equal(probes, _vector(folder, "channel_probe.npy")))):
        raise ValueError(f"Probe mapping disagrees with chanMap: {folder}")
    _validate_contacts(folder, run, columns, channels, probes, geometry, width, tables, receipt, retained_map, archive)
    return channels, probes, retained, archive


def _check_pending(folder):
    directory = folder / "curation_recordings"
    pending = next(directory.glob("*/pending_save.json"), None)
    if pending:
        raise ValueError(f"Interrupted AsterSort save. Recover in AsterSort first: {pending}")
    for transaction in directory.glob("*/saves/*/transaction.json"):
        if json.loads(transaction.read_text(encoding="utf-8"))["status"] == "prepared":
            raise ValueError(f"Interrupted AsterSort save. Recover in AsterSort first: {transaction}")


def _check_sources(folder, sources, archive=None):
    # Same reference fields as AsterSort curation_records.file_reference.
    roles = {"params": "params.py", "spike_samples": "spike_times.npy",
             "channel_map": "channel_map.npy", "amplitudes": "amplitudes.npy",
             "spike_attribute/detection_channels": "spike_detection_channels.npy",
             "channel_positions": "channel_positions.npy", "channel_probes": "channel_probe.npy",
             "channel_positions_xyz_um": "channel_positions_xyz_um.npy",
             "templates": "templates.npy", "pc_features": "pc_features.npy",
             "pc_channels": "pc_feature_ind.npy", "pc_spike_rows": "pc_feature_spike_ids.npy",
             "retained_zarr/sidecar": "retained_zarr.toml"}
    params = read_phy_params(folder / "params.py")
    paths = params.get("dat_path", [])
    for index, path in enumerate([paths] if isinstance(paths, str) else paths):
        roles[f"raw_recording/{index}"] = archive.param(folder, path) if archive else path
    resolve = archive.resolve if archive else Path
    if "retained_zarr/sidecar" in sources:
        zarr = resolve(_toml(folder / "retained_zarr.toml")["path"])
        roles.update({"retained_zarr/metadata": zarr / "zarr.json",
                      "retained_zarr/manifest": zarr / "astersort.complete"})
    if {key for key in sources if key.startswith("raw_recording/")} != {
            key for key in roles if key.startswith("raw_recording/")}:
        raise ValueError(f"Stale raw recording references: {folder}")
    for role, name in roles.items():
        expected = folder / name
        if role in sources or expected.is_file():
            if role not in sources or not expected.samefile(resolve(sources[role]["path"])):
                raise ValueError(f"Missing or mismatched AsterSort review source: {expected}")
    for ref in sources.values():
        source = resolve(ref["path"])
        stat = source.stat()
        if stat.st_size != ref["size"] or not _matches_time(stat.st_mtime_ns, ref["mtime_ns"], archive is not None):
            raise ValueError(f"Changed AsterSort review source: {source}")
        if source.suffix == ".npy":
            array = np.load(source, mmap_mode="r", allow_pickle=False)
            if list(array.shape) != ref["shape"] or array.dtype.str != ref["dtype"]:
                raise ValueError(f"Changed AsterSort review source shape: {source}")


def _alignment(folder, assignments, times, groups, rows, boundaries, archive=None):
    """Mirror viewer phase.restore, including the original-row binding."""
    directory = folder / "curation_recordings"
    review = directory / "review_order.json"
    path = directory / "phase_offsets.npz"
    if not review.exists() and not path.exists():
        return {}, {}
    state = json.loads(review.read_text(encoding="utf-8")) if review.exists() else {}
    assignment = hashlib.sha256(assignments.astype("<i8", copy=False)).hexdigest()
    if review.exists() and (state.get("schema_version") != 2 or assignment != state["assignment_sha256_i8"]
                  or {int(k): v for k, v in state["metadata"]["group"].items()} != groups):
        raise ValueError(f"Stale AsterSort assignments or labels: {review}")
    if review.exists():
        _check_sources(folder, state["sources"], archive)
        if "order" in state and sorted(state["order"]) != sorted(rows):
            raise ValueError(f"Stale AsterSort review order: {review}")
        curated = state.get("curated", [])
        if len(set(curated)) != len(curated) or any(
                unit not in rows or groups[unit] not in ("good", "mua") for unit in curated):
            raise ValueError(f"Invalid curated labels: {review}")
    context = state.get("native_context", {})
    phase = context.get("manual_phase")
    if not path.exists() and phase is None:
        return state, {}
    if not path.is_file():
        raise ValueError(f"Missing manual alignment: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if not archive.files and phase is None:
            return state, {}
        if "binding" not in archive or not state.get("sources"):
            raise ValueError(f"Missing phase binding or review_order.json: {path}")
        sources = state["sources"]
        basis_path = folder / "merge/pca.npy"
        basis = np.load(basis_path, allow_pickle=False)
        templates = np.load(folder / "templates.npy", mmap_mode="r")
        pcs = np.load(folder / "pc_features.npy", mmap_mode="r")
        if (templates.ndim != 3 or basis.shape != (6, templates.shape[1])
                or basis.dtype.kind != "f" or not np.isfinite(basis).all()
                or pcs.ndim != 3 or pcs.shape[1] != 6 or pcs.dtype != np.float32
                or not pcs.flags.c_contiguous):
            raise ValueError(f"Invalid manual alignment PC basis or features: {folder}")
        pc_columns = np.load(folder / "pc_feature_ind.npy", allow_pickle=False)
        n_active = len(np.load(folder / "channel_map.npy", mmap_mode="r"))
        if (pc_columns.shape != (len(templates), pcs.shape[2]) or not pcs.shape[2]
                or not np.all(np.isfinite(pc_columns) & (pc_columns == np.floor(pc_columns))
                              & (pc_columns >= 0) & (pc_columns < n_active))
                or np.any(np.diff(np.sort(pc_columns, axis=1), axis=1) == 0)):
            raise ValueError(f"Invalid PC column map: {folder / 'pc_feature_ind.npy'}")
        subset = None
        if (folder / "pc_feature_spike_ids.npy").exists():
            subset = _vector(folder, "pc_feature_spike_ids.npy")
            if len(subset) != len(pcs) or np.any(np.diff(subset) <= 0) or np.any(subset >= len(times)):
                raise ValueError(f"Invalid PC subset: {folder}")
        elif len(pcs) != len(times):
            raise ValueError(f"Missing PC subset rows: {folder}")
        inputs = [assignment, hashlib.sha256(basis_path.read_bytes()).hexdigest(), sources]
        digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode())
        offsets = {}
        for key in sorted((k for k in archive.files if k != "binding"), key=int):
            unit = int(key)
            delta = archive[key]
            if (str(unit) != key or unit in offsets or unit not in rows
                    or delta.shape != rows[unit].shape or delta.dtype != np.int64 or not np.any(delta)
                    or np.any(delta <= -basis.shape[1]) or np.any(delta >= basis.shape[1])):
                raise ValueError(f"Invalid phase offsets for cluster {key}: {path}")
            original = times[rows[unit]]
            if (not np.array_equal(np.searchsorted(boundaries, original, side="right"),
                                   np.searchsorted(boundaries, original + delta, side="right"))
                    or (subset is not None and not np.isin(rows[unit][delta != 0], subset).all())):
                raise ValueError(f"Phase offset crosses segment or lacks PC data: {path}")
            offsets[unit] = delta
            digest.update(np.array([unit, len(delta)], dtype="<i8").tobytes())
            digest.update(delta.astype("<i8", copy=False).tobytes())
        if (not offsets or digest.hexdigest() != archive["binding"].item()
                or (phase is not None and phase["sha256"] != digest.hexdigest())):
            raise ValueError(f"Stale phase offsets. Restore the matching AsterSort save: {path}")
        return state, offsets


def _units(folder, info, geometry, labels):
    native = _toml(folder / "native_sorting.toml")
    channels, channel_probes, retained, archive = _source_columns(folder, native, info, geometry)
    probes = set(channel_probes)
    times = _vector(folder, "spike_times.npy")
    assignments = _vector(folder, "spike_clusters.npy")
    boundaries = np.array([0] + [s["stop"] for s in info["segments"]])
    if (len(times) != len(assignments) or np.any(times >= boundaries[-1])
            or native.get("exported_spikes", len(times)) != len(times)):
        raise ValueError(f"Spike rows or recording coverage mismatch: {folder}")
    # export.rs writes learned-template peak DAT columns in immutable spike
    # order. These are detection evidence, not manual unit assignments.
    detection = None
    if (folder / "spike_detection_channels.npy").is_file():
        detection = _vector(folder, "spike_detection_channels.npy")
        columns = np.asarray(info["segments"][0]["columns"])[channels]
        if len(detection) != len(times) or not np.isin(detection, columns).all():
            raise ValueError(f"Invalid detection rows or inactive source columns: {folder}")
        by_column = np.full(info["segments"][0]["width"], -1, dtype=int)
        by_column[columns] = channel_probes
    groups = {}
    selected = set()
    with (folder / "cluster_group.tsv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            unit = int(row["cluster_id"])
            if unit in groups:
                raise ValueError(f"Duplicate cluster label: {folder}")
            if row["group"] is None:
                raise ValueError(f"Missing group field for cluster {unit}: {folder / 'cluster_group.tsv'}")
            groups[unit] = row["group"]
            label = row["group"].strip().lower()
            if label in ("unsorted", ""):
                label = "unclassified"
            if label in labels:
                selected.add(unit)
    # Large imports are split between units, never within an aligned spike train.
    order = np.argsort(assignments, kind="stable")
    rows = {int(assignments[r[0]]): r for r in np.split(order, np.flatnonzero(
        np.diff(assignments[order])) + 1) if len(r)}
    if not rows.keys() <= groups.keys():
        raise ValueError(f"Missing cluster labels: {folder}")
    # The viewer sees one physical axis for a retained stream, otherwise
    # each original DAT is a separate axis for manual phase validation.
    state, offsets = _alignment(folder, assignments, times, groups, rows,
                                boundaries[[0, -1]] if retained else boundaries, archive)
    context = state.get("native_context", {})
    amps = folder / "amplitudes.npy"
    amplitudes = np.load(amps, mmap_mode="r") if amps.exists() else None
    if amplitudes is not None and amplitudes.shape != times.shape:
        raise ValueError(f"Amplitude rows mismatch: {folder}")
    units = []
    for unit, indices in rows.items():
        if unit not in selected:
            continue
        centers = times[indices] + offsets.get(unit, 0)
        rank = np.argsort(centers, kind="stable")
        indices = indices[rank]
        ts = centers[rank]
        origin = context.get("label_origins", {}).get(str(unit), {})
        if not origin:
            origin = {"source": "unknown" if state else "export"}
        record = dict(cluID=unit, ts=ts[:, None], times=ts[:, None] / info["rate"],
                      ids=indices[:, None] + 1, total=len(ts), asterSortExport=str(folder),
                      asterSortVersion=native.get("producer_version", "unreported"), asterSortLabel=groups[unit],
                      asterSortOrigin=json.dumps(origin, sort_keys=True),
                      asterSortCurated=int(unit in state.get("curated", [])),
                      asterSortReviewed=context.get("reviewed_labels", {}).get(str(unit), ""),
                      asterSortPhase=(ts - times[indices])[:, None])
        segment = np.searchsorted(boundaries, times[indices], side="right")
        record["asterSortOriginalSegment"] = segment[:, None]
        record["asterSortCrossedBoundary"] = (segment != np.searchsorted(boundaries, ts, side="right"))[:, None]
        evidence = probes if detection is None else set(by_column[detection[indices]])
        if len(evidence) != 1:
            reason = ("missing spike_detection_channels.npy" if detection is None
                      else f"detections span probes {sorted(map(int, evidence))}")
            raise ValueError(f"{folder}, cluster {unit}: {reason}. Cannot assign one CellExplorer electrode group.")
        probe = next(iter(evidence))
        candidates = channels[channel_probes == probe]
        if "connected" in geometry:
            candidates = candidates[geometry["connected"][candidates]]
        if not len(candidates):
            raise ValueError(f"No usable waveform channels for cluster {unit} on probe {probe}: {folder}")
        record.update(
            asterSortProbeID=probe if "probe_ids" in geometry else np.nan,
            asterSortProbeEvidence=("detection columns" if detection is not None else "export scope")
            if "probe_ids" in geometry else "unlabeled map",
            asterSortDetectionColumns=(detection[indices, None] if detection is not None else np.empty((0, 1))),
            asterSortPeakCandidates=candidates + 1,
        )
        if amplitudes is not None:
            record["amplitudes"] = amplitudes[indices, None]
        units.append(record)
    _check_pending(folder)
    return probes, units


def _waveforms(samples, channels, info, raw):
    # Match the bundled CellExplorer window and band, using complete windows
    # within one acquisition only. Boundary spikes always remain in spikes.ts.
    rate = info["rate"]
    radius = round(.002 * rate)
    keep = int(np.ceil(.0008 * rate))
    wide = int(np.ceil(.0012 * rate))
    sos = butter(3, (500, 8000), btype="bandpass", fs=rate, output="sos")
    segments = info["segments"]
    stops = np.array([s["stop"] for s in segments])
    starts = np.array([s["start"] for s in segments])
    idx = np.searchsorted(stops, samples, side="right")
    valid = np.flatnonzero((samples - radius >= starts[idx]) & (samples + radius <= stops[idx]))
    # For boundary-only units keep the center and reflect within its own
    # acquisition. Mark this explicitly so padding cannot be mistaken for data.
    padded = not len(valid)
    if padded:
        valid = np.arange(len(samples))
    chosen = valid[np.linspace(0, len(valid) - 1, min(len(valid), 600), dtype=int)]
    accum = np.zeros((2, 2, 2 * wide, info["channels"]))
    for start in range(0, len(chosen), 16):
        windows = []
        for i in chosen[start:start + 16]:
            segment = segments[idx[i]]
            center = samples[i] - segment["start"]
            data = raw[idx[i]]
            lo, hi = center-radius, center+radius
            window = data[max(0, lo):hi, segment["columns"]]
            if padded:
                window = np.pad(window, ((max(0, -lo), max(0, hi-len(data))), (0, 0)), mode="reflect")
            windows.append(window * info["gain"][idx[i]] + info["offset"][idx[i]])
        block = np.asarray(windows, dtype=float)
        for k, traces in enumerate((detrend(block, axis=1), sosfiltfilt(sos, block, axis=1))):
            values = traces[:, radius-wide:radius+wide]
            accum[k, 0] += values.sum(axis=0)
            accum[k, 1] += (values ** 2).sum(axis=0)
    count = len(chosen)
    means = accum[:, 0] / count
    std = np.sqrt(np.maximum(0, accum[:, 1] - count * means ** 2) / max(1, count - 1))
    central = slice(wide-keep, wide+keep)
    peak = np.ptp(means[1, central], axis=0)
    best = channels[np.argsort(-peak[channels], kind="stable")]
    ch = best[0]
    if not np.isfinite(peak[ch]) or peak[ch] <= 0 or np.count_nonzero(peak[channels] == peak[ch]) != 1:
        raise ValueError("No unique waveform peak on the supported probe. Cannot assign an electrode group.")
    result = dict(maxWaveformCh=ch, maxWaveformCh1=ch+1, peakVoltage=peak[ch],
                  maxWaveform_all=best+1, channels_all=np.arange(1, info["channels"]+1),
                  timeWaveform=np.arange(-keep, keep)*1000/rate,
                  timeWaveform_all=np.arange(-wide, wide)*1000/rate, waveformCount=count, waveformPadded=int(padded))
    for k, name in enumerate(("rawWaveform", "filtWaveform")):
        result[name] = means[k, central, ch]
        result[name + "_all"] = means[k].T
        result[name + "_std"] = std[k, central, ch]
    return result


# SpikeGLX IMROTbl.cpp dispatches these revisions to T2003 and T2013.
# Both use maxVolts=0.62 V, maxInt=2048 and AP gain=100.
_NP2_IMRO_FAMILY = {
    "NP2003": 2003, "NP2004": 2003, "NP2005": 2003, "NP2006": 2003,
    "NP2013": 2013, "NP2014": 2013,
}


def voltage_scale(paths, folders, ports):
    """Return µV/count, offset and provenance for the selected WILD-X AP session."""
    from .wildx_np import _read_key_values
    from .wildx_sync import metadata

    calibrations = set()
    for run in {folder.parent for folder in folders}:
        config = run / "configuration.toml"
        selected = run / "selected_input.json"
        retained = run / "preprocessing" / "retained_recording.toml"
        tables = []
        if config.is_file():
            tables.append(_toml(config).get("input", {}))
        if selected.is_file():
            tables.append(metadata(selected).get("input", {}))
        if retained.is_file():
            tables.append(_toml(retained).get("source_input", {}))
        for table in tables:
            calibration = table.get("calibration")
            if calibration:
                calibrations.add((float(calibration["gain_to_uv"]), float(calibration["offset_to_uv"])))
    if len(calibrations) > 1:
        raise ValueError("Selected exports disagree on voltage calibration.")
    if calibrations:
        gain, offset = calibrations.pop()
        if not np.isfinite([gain, offset]).all() or gain <= 0:
            raise ValueError("Invalid AsterSort voltage calibration.")
        return gain, offset, "AsterSort input calibration"

    # Probe identity is session-wide. Encoding belongs to each individual DAT.
    # The preview already compares the IMRO contents and known serials across epochs.
    models = {}
    reference = None
    for dat in paths:
        root = dat.parent
        status = root / ("np2_sd_export_status.txt" if (root / "dat_merge.json").exists()
                         else "neuropixels_np2usb_status.txt")
        if not status.is_file() or (root / "adc_calibration.json").exists():
            return None
        encoding = _read_key_values(status)
        if (encoding.get("sample_encoding") != "np2_signed_nominal_v1"
                or encoding.get("sample_transform") != "2048 - raw12"
                or encoding.get("sample_range") != "-2047..2048"):
            return None
        info = root / "probe_info.json"
        if not info.is_file():
            continue
        for probe in metadata(info)["probes"]:
            if not probe["active"]:
                continue
            port = probe["physical_port"]
            identity = probe.get("identity") or {}
            if not identity.get("available"):
                continue
            part = identity.get("part") or identity.get("model")
            if not part:
                continue
            if port not in ports or models.setdefault(port, part) != part:
                raise ValueError(f"Conflicting WILD-X probe identity on port {port} in {root}")
            if part not in _NP2_IMRO_FAMILY:
                return None
            if reference is None:
                reference = root
    if reference is None:
        return None
    for port in ports:
        with (reference / f"probe_{port}.imro").open(encoding="utf-8-sig") as stream:
            header = re.match(r"\((\d+),384\)", stream.read(32).lstrip())
        if header is None:
            return None
        family = _NP2_IMRO_FAMILY.get("NP" + header[1])
        if family is None:
            return None
        if port in models and family != _NP2_IMRO_FAMILY[models[port]]:
            raise ValueError(f"IMRO and hardware model disagree on WILD-X port {port}.")
    parts = ", ".join(sorted(set(models.values())))
    return 0.62e6 / 2048 / 100, 0., (
        f"{parts} nominal (SpikeGLX 0.62 V / 2048 / 100), session reference {reference.name}"
    )


def _import_geometry(base, info, source_root):
    path = base / "chanMap.mat"
    layout = load_channel_layout(path, info["channels"])
    geometry = channel_map_geometry(layout)
    geometry["connected"] = layout["connected"][np.argsort(layout["chanMap0ind"])]
    geometry["connected"][info["bad_channels"]] = False
    if geometry["chanMap0ind"] != list(range(info["channels"])):
        raise ValueError("chanMap must cover every session channel.")
    info["mapPath"] = str(path)
    if source_root is not None:
        info["sourceRoot"] = str(source_root)
    return geometry


def _protect_results(base):
    if (list(base.glob(f"{base.name}.*.cellinfo.mat"))
            or any((base / f"{name}.mat").exists() for name in ("cell_metrics", "spikes", "mono_res"))):
        raise ValueError("Existing CellExplorer results left untouched. Use a fresh processed session.")


def prepare_local_session(base, source, paths, folders, map_path, bad_channels, scale, *,
                          unconfirmed=False, refresh=False, defer_refresh=False):
    """Stage missing WILD-X merged AP metadata beside local Behavior results, without copying DATs."""
    import os
    import shutil
    import tempfile

    from .behavior_output import require_local
    from .mergepoints import _merged_ap_timeline, merged_ap_layout, save_mergepoints_events_mat
    from .metafile import SessionXmlMeta
    from .paths import reject_links, require_separate_paths
    from .segments import encode_segments
    from .session import build_session_struct, save_session_mat

    require_local(base)
    require_separate_paths(base, source)
    reject_links(base)
    _protect_results(base)
    if base.name != source.name or not paths or any(p.name != "neuropixels_ap.dat" for p in paths):
        raise ValueError("Use the original WILD-X session and a matching Local work folder.")
    existing_session = base / f"{base.name}.session.mat"
    reject_links(existing_session)
    prior = existing_session.read_bytes() if refresh and existing_session.is_file() else None
    if (base / f"{base.name}.dat").exists() or (existing_session.exists() and prior is None):
        raise ValueError("Use a fresh local session for the segmented WILD-X import.")
    lfp_rate = None
    if prior is not None and (base / f"{base.name}.lfp").is_file():
        from scipy.io import loadmat
        existing = loadmat(existing_session, simplify_cells=True, variable_names=["session"])["session"]
        old = existing["extracellular"].get("srLfp")
        if old is not None and np.size(old) and str(old).strip():
            lfp_rate = float(old)
    ap = merged_ap_layout(paths)
    rate, width, counts, _ = ap
    merge = _merged_ap_timeline(paths, layout=ap)
    name = base.name
    gain, offset, basis = scale
    if not np.isfinite([gain, offset]).all() or gain <= 0:
        raise ValueError("A positive voltage calibration in µV/count is required.")
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cell-explorer-", dir=base) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        session_name = f"{name}.session.mat"
        merge_name = f"{name}.MergePoints.events.mat"
        for key in ("chanMap.mat", merge_name, session_name):
            reject_links(base / key)
        existing = base / "chanMap.mat"
        shutil.copyfile(existing if existing.exists() else map_path, stage / "chanMap.mat")
        layout = load_channel_layout(stage / "chanMap.mat", width)
        geometry = channel_map_geometry(layout)
        if geometry["chanMap0ind"] != list(range(width)) or "probe_ids" not in geometry:
            raise ValueError("A full probe-labelled session chanMap is required.")
        from .channel_layout import assert_channel_map_geometry
        assert_channel_map_geometry(layout, load_channel_layout(map_path, width), context="Selected WILD-X session")
        bad = sorted(set(bad_channels) | set(layout["chanMap0ind"][~layout["connected"]]))
        if not set(bad) <= set(range(width)):
            raise ValueError("Bad channel outside session chanMap")
        groups = {}
        for column, group in enumerate(zip(geometry["probe_ids"], geometry["kcoords"], strict=True)):
            groups.setdefault(group, []).append(column)
        ordered = list(groups.values())
        xml = SessionXmlMeta(None, None, "Original WILD-X AP segments", "AsterSort", ordered, ordered, bad)
        session = build_session_struct(
            source_basepath=source, local_basepath=base, session_basepath_mode="local", basename=name,
            dat_path=None, sr=rate, sr_lfp=lfp_rate, n_channels=width, bad_channels_1based=[c+1 for c in bad],
            merge_data=merge, xml_meta=xml, detect_sorting=False,
        )
        n = len(paths)
        encoded = encode_segments(paths, merge, rate, width, [None]*n, [width]*n, (
            (count, np.full(width, gain), np.full(width, offset)) for count in counts
        ))
        coords = {k: np.array(geometry[k+"coords"]) for k in "xyz" if k+"coords" in geometry}
        session["extracellular"].update(
            recordingSegments=encoded, segmentedOnly=True, leastSignificantBit=float(gain),
            chanCoords=dict(coords, source="PreprocessPipeline chanMap.mat"),
            voltageCalibrationSource=basis, voltageOffsetUV=offset,
            unconfirmedProbeSettings=bool(unconfirmed),
        )
        if (base / merge_name).exists():
            shutil.copyfile(base / merge_name, stage / merge_name)
        save_mergepoints_events_mat(stage / merge_name, merge, overwrite=False)
        save_session_mat(stage / session_name, session, overwrite=False)
        info = read_segments(stage, require_omitted=True)
        geometry = _import_geometry(stage, info, source)
        seen = set()
        for folder in folders:
            native = _toml(folder / "native_sorting.toml")
            _, probes, _, archive = _source_columns(folder, native, info, geometry)
            if seen.intersection(probes):
                raise ValueError("Select each probe once, without overlapping combined exports.")
            seen.update(probes)
            review = folder / "curation_recordings" / "review_order.json"
            if review.exists():
                _check_sources(folder, json.loads(review.read_text(encoding="utf-8"))["sources"], archive)
        # The map and timeline remain immutable. Publish session metadata last.
        for key in ("chanMap.mat", merge_name, session_name):
            target = base / key
            if key != session_name and target.is_file():
                if target.read_bytes() != (stage / key).read_bytes():
                    raise ValueError(f"Local metadata changed during import: {target}")
                continue
            if key == session_name and prior is not None:
                if target.read_bytes() != prior:
                    raise ValueError(f"Local session changed during refresh: {target}")
                if defer_refresh:
                    # The caller will publish the session with the matching LFP.
                    return prior, (stage / key).read_bytes(), info
                os.replace(stage / key, target)
            else:
                os.link(stage / key, target)


def _unit_bytes(unit, channels, rate):
    # MAT v5 numeric cells are double. Reserve room for each cell header.
    keep, wide = int(np.ceil(.0008 * rate)), int(np.ceil(.0012 * rate))
    values = sum(v.size for v in unit.values() if isinstance(v, np.ndarray))
    text = sum(len(v.encode("utf-8")) for v in unit.values() if isinstance(v, str))
    waves = 4 * wide * channels + 10 * keep + 2 * wide + 2 * channels
    return 16384 + text + 8 * (values + waves)


def _check_handoff_size(units, channels, rate):
    _check_handoff_bytes(65536 + sum(_unit_bytes(u, channels, rate) for u in units))


def _handoff_parts(units, channels, rate):
    size, start = 65536, 0
    for index, unit in enumerate(units):
        added = _unit_bytes(unit, channels, rate)
        if size + added >= 2**31 and index > start:
            yield units[start:index]
            size, start = 65536, index
        size += added
        _check_handoff_bytes(size)
    yield units[start:]


def _check_handoff_bytes(size):
    if size >= 2**31:
        raise ValueError("AsterSort handoff exceeds the safe MAT v5 size (2 GiB). "
                         "Select a smaller probe or label set in a fresh session.")


def _spike_fields(units, fields):
    spikes = {}
    for key in fields:
        values = [u.get(key, np.empty((0, 1))) for u in units]
        if np.isscalar(values[0]) and not isinstance(values[0], str):
            spikes[key] = np.asarray(values, dtype=float)
        else:
            cells = np.empty(len(units), dtype=object)
            for i, value in enumerate(values):
                cells[i] = value.astype(float, copy=False) if isinstance(value, np.ndarray) else value
            spikes[key] = cells
    return spikes


def prepare_import(base, folders, output, labels=("good",), *, channel_regions=None, source_paths=None, source_root=None):
    """Write only a private MATLAB handoff after validating all selected exports."""
    if len(folders) > 1 and any(folder.name == "all" for folder in folders):
        raise ValueError("Select each probe once, without overlapping combined exports.")
    _protect_results(base)
    session_path = base / f"{base.name}.session.mat"
    continuity = make_aster_continuity(session_path)
    info = read_segments(base)
    if source_paths is not None and not _same_inputs([row["path"] for row in info["segments"]], source_paths):
        raise ValueError(
            "The processed session uses different source segments or a different order. "
            "Select the processed session matching the current acquisition before importing AsterSort."
        )
    geometry = _import_geometry(base, info, source_root)
    handoff = {"coordinates": {axis: np.asarray(geometry[axis + "coords"], dtype=float)
                               for axis in "xyz" if axis + "coords" in geometry}}
    if channel_regions is not None:
        if not set(channel_regions).issubset(range(1, info["channels"] + 1)):
            raise ValueError("GUI region labels refer to channels missing from the processed session.")
        handoff["channelRegions"] = np.array([
            channel_regions.get(i, "").strip() for i in range(1, info["channels"] + 1)
        ], dtype=object)
    seen = set()
    units = []
    for folder in folders:
        if exports(folder) != [folder]:
            raise ValueError(f"Expected AsterSort export: {folder}")
        try:
            probes, records = _units(folder, info, geometry, labels)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Incomplete AsterSort handoff in {folder}. Check source and curation receipts: {exc}") from exc
        if seen.intersection(probes):
            raise ValueError("Select each probe once, without overlapping combined exports.")
        seen.update(probes)
        units.extend(records)
    if not units:
        raise ValueError("No units matched the selected AsterSort labels.")
    parts = list(_handoff_parts(units, info["channels"], info["rate"]))
    raw = [np.memmap(s["path"], dtype="<i2", mode="r", shape=(s["stop"]-s["start"], s["width"]))
           for s in info["segments"]]
    spikes = dict(UID=np.arange(1, len(units)+1, dtype=float), sr=info["rate"],
                  numcells=float(len(units)), basename=base.name,
                  processinginfo=dict(function="AsterSort", params=dict(WaveformsSource="original segments")))
    has_amplitudes = any("amplitudes" in u for u in units)
    if len(parts) > 1:
        handoff["spikePartCount"] = len(parts)
    for i, batch in enumerate(parts, 1):
        for unit in batch:
            eligible = unit["ts"][~unit["asterSortCrossedBoundary"]]
            if not eligible.size:
                raise ValueError(f"All waveform centers cross original boundaries for cluster {unit['cluID']}")
            unit.update(_waveforms(eligible, unit["asterSortPeakCandidates"] - 1, info, raw))
        fields = set(batch[0])
        if has_amplitudes:
            fields.add("amplitudes")
        payload = _spike_fields(batch, sorted(fields))
        if len(parts) == 1:
            spikes.update(payload)
        else:
            with Path(f"{output}.{i}.mat").open("xb") as stream:
                savemat(stream, {"unitFields": payload}, appendmat=False)
            del payload
            for unit in batch:
                unit.clear()
    with Path(output).open("xb") as stream:
        if source_stamp(session_path) != continuity["beforeStamp"]:
            raise ValueError("Session metadata changed while preparing native AsterSort import.")
        savemat(stream, {**handoff, "spikes": spikes, ASTER_CONTINUITY: json.dumps(continuity)}, appendmat=False)
