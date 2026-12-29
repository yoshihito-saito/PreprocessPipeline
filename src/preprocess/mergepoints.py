from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from .io import (
    atomic_savemat, build_acquisition_catalog, discover_subsessions,
    load_xml_metadata, validate_mat_output,
)
from .wildx_np import epoch_metadata, session_recordings

from .metafile import MergePointsData


def compute_mergepoints(
    dat_paths: list[Path],
    n_channels: int,
    dtype: str,
    sampling_frequency: float,
    foldernames: list[str],
    sample_counts: list[int] | None = None,
) -> MergePointsData:
    if sample_counts is not None:
        if len(sample_counts) != len(dat_paths):
            raise ValueError(
                "sample_counts must align with dat_paths for mergepoints: "
                f"{len(sample_counts)} != {len(dat_paths)}"
            )
        n_samp = [int(n) for n in sample_counts]
    else:
        itemsize = np.dtype(dtype).itemsize
        frame_bytes = int(n_channels) * int(itemsize)
        if frame_bytes <= 0:
            raise ValueError(f"Invalid frame size for mergepoints: n_channels={n_channels}, dtype={dtype}")
        n_samp = []
        for p in dat_paths:
            bytes_ = int(p.stat().st_size)
            if bytes_ % frame_bytes != 0:
                raise ValueError(
                    f"Dat size is not divisible by frame size for mergepoints: "
                    f"{p} size={bytes_}, frame_bytes={frame_bytes}"
                )
            n_samp.append(int(bytes_ // frame_bytes))

    if (not np.isfinite(sampling_frequency) or sampling_frequency <= 0 or len(n_samp) != len(foldernames)
            or not n_samp or min(n_samp) <= 0 or len(set(foldernames)) != len(foldernames)):
        raise ValueError("MergePoints needs distinct recordings, positive sample counts and a valid sample rate")
    n_samp_arr = np.asarray(n_samp, dtype=np.int64)
    cumsum = np.cumsum(n_samp_arr)
    starts = np.concatenate(([0], cumsum[:-1]))

    timestamps_samples = np.column_stack((starts, cumsum))
    timestamps_sec = timestamps_samples / float(sampling_frequency)
    firstlast = np.column_stack((np.zeros_like(n_samp_arr), n_samp_arr))

    return MergePointsData(
        timestamps_sec=timestamps_sec,
        timestamps_samples=timestamps_samples,
        firstlasttimepoints_samples=firstlast,
        foldernames=foldernames,
    )


def catalog_mergepoints(catalog, rate, *, dtype="<i2", np_recordings=()):
    """The same recording boundaries serve Ephys, Behavior and downstream readers."""
    data = compute_mergepoints(catalog.amplifier_paths, catalog.amplifier_channels, dtype, rate,
                               catalog.subsession_names, catalog.sample_counts)
    if np_recordings:
        data.source_epochs = epoch_metadata(np_recordings)
    return data


def merged_ap_layout(paths):
    """Check the same saved AP sample and probe grid for Behavior and Signal Viewer."""
    from .wildx_sync import ap_layout, metadata, _ap_rows

    layouts = [ap_layout(p.parent) for p in paths]
    if len({(rate, width) for _, rate, width in layouts}) != 1:
        raise ValueError("Selected AP recordings have different sampling rates or channel counts")
    _, rate, width = layouts[0]
    ports = None
    for path, (rows, _, _) in zip(paths, layouts, strict=True):
        folder = path.parent
        first = metadata(folder / "first_sample_timestamps.json")
        probes = _ap_rows(rate, first, rows)
        if (any(p["channels"] != width for p in probes.values())
                or width != 384 * len(probes) or (ports is not None and ports != sorted(probes))):
            raise ValueError(f"AP probe layout differs from the stored columns in {folder}")
        ports = sorted(probes)
    return rate, width, [v[0] for v in layouts], ports


def _merged_ap_timeline(paths, *, layout=None):
    rate, width, counts, _ = merged_ap_layout(paths) if layout is None else layout
    names, captures = [], []
    for path in paths:
        folder = path.parent
        capture = folder.parent if folder.name.startswith("segment_") else folder
        captures.append(capture)
        names.append(f"{capture.name}/{folder.name}" if capture != folder else folder.name)
    data = compute_mergepoints(paths, width, "<i2", rate, names, counts)
    data.source_epochs = [
        dict(name=name, capture=str(capture), segment=str(p.parent), sourceFile=str(p),
             sourceStartSample=0, sourceStopSample=int(stop - start),
             startSample=int(start), stopSample=int(stop), startTime=start / rate, stopTime=stop / rate)
        for p, name, capture, (start, stop) in zip(paths, names, captures, data.timestamps_samples, strict=True)
    ]
    return data


def prepare_behavior_timeline(base, output, basename, *, order=None, exclusions=None, natural=False):
    """Materialize missing boundaries in the working directory, without staging any DAT."""
    base, output = Path(base).resolve(), Path(output).resolve()
    if Path(basename).name != basename or not basename:
        raise ValueError("Invalid session name")
    name = f"{basename}.MergePoints.events.mat"
    target = output / name
    prior = next((p for p in (target, base / name) if p.is_file()), None)
    if prior and not order and not exclusions:
        return prior
    paths = discover_subsessions(base, True, None, [], subsession_order=order,
                                 subsession_exclusions=exclusions, subsession_order_is_default=natural,
                                 timeline_only=True)
    if not paths:
        if prior:
            return prior
        return None
    is_ap = all(p.name == "neuropixels_ap.dat" for p in paths)
    if is_ap and any(not (p.parent / "neuropixels_probes.txt").is_file() for p in paths):
        data = _merged_ap_timeline(paths)
    else:
        recordings = session_recordings(paths) if is_ap else []
        xml = next((d / f"{basename}.xml" for d in (output, base)
                    if (d / f"{basename}.xml").is_file()), None)
        meta = load_xml_metadata(xml) if xml and not is_ap else None
        if not is_ap and not meta and any(not p.is_dir() for p in paths):
            raise ValueError("Intan timing requires the session XML or existing MergePoints")
        catalog = build_acquisition_catalog(paths, meta.n_channels if meta else 0, "<i2")
        rate = catalog.sampling_frequency or (meta.sr if meta else None)
        if not rate or (meta and meta.sr != rate):
            raise ValueError("Inconsistent or missing acquisition sample rate")
        data = catalog_mergepoints(catalog, rate, np_recordings=recordings)
    if prior:
        return _check_mergepoints(prior, data)
    if output == base:
        raise ValueError("Select a separate local working directory for the new MergePoints file")
    from .behavior_output import require_local
    require_local(output)
    return save_mergepoints_events_mat(target, data, overwrite=False)


def _check_mergepoints(path, data):
    existing = validate_mat_output(Path(path), "MergePoints")["MergePoints"]
    try:
        # simplify_cells squeezes a single epoch from (1, 2) to (2,).
        timestamps = np.atleast_2d(np.asarray(existing["timestamps"], dtype=float))
        timestamps_samples = np.atleast_2d(np.asarray(existing["timestamps_samples"], dtype=float))
        firstlast = np.atleast_2d(np.asarray(existing["firstlasttimpoints_samples"], dtype=float))
        foldernames = [str(item) for item in np.asarray(existing["foldernames"], dtype=object).reshape(-1)]
    except Exception as exc:
        raise ValueError(f"Invalid existing MergePoints output: {path}") from exc
    same = (
        timestamps.shape == np.asarray(data.timestamps_sec).shape
        and np.allclose(timestamps, data.timestamps_sec, rtol=0, atol=1e-9)
        and timestamps_samples.shape == np.asarray(data.timestamps_samples).shape
        and np.array_equal(timestamps_samples, data.timestamps_samples)
        and firstlast.shape == np.asarray(data.firstlasttimepoints_samples).shape
        and np.array_equal(firstlast, data.firstlasttimepoints_samples)
        and foldernames == [str(item) for item in data.foldernames]
    )
    if same and data.source_epochs:
        prior = existing.get("sourceEpochs", [])
        prior = [prior] if isinstance(prior, dict) else np.asarray(prior, dtype=object).reshape(-1).tolist()
        same = len(prior) == len(data.source_epochs) and all(
            isinstance(old, dict) and all(old.get(key) == value for key, value in new.items())
            for old, new in zip(prior, data.source_epochs))
    if not same:
        raise ValueError(f"Existing MergePoints output is incompatible with current inputs: {path}")
    return Path(path)


def save_mergepoints_events_mat(path: Path, data: MergePointsData, *, overwrite: bool = True) -> Path:
    if Path(path).exists() and not overwrite:
        return _check_mergepoints(path, data)
    merge_points = {
        "timestamps": data.timestamps_sec,
        # neurocode MAT output stores these as MATLAB double
        "timestamps_samples": np.asarray(data.timestamps_samples, dtype=np.float64),
        "firstlasttimpoints_samples": np.asarray(data.firstlasttimepoints_samples, dtype=np.float64),
        "foldernames": np.asarray(data.foldernames, dtype=object),
        "detectorinfo": {
            "detectorname": "preprocessSession.py",
            "detectiondate": datetime.now().strftime("%Y-%m-%d"),
        },
    }
    if data.source_epochs:
        merge_points["sourceEpochs"] = np.asarray(data.source_epochs, dtype=object)
        merge_points["sampleIntervalConvention"] = "zero-based half-open [start, stop)"
    return atomic_savemat(Path(path), {"MergePoints": merge_points}, required_key="MergePoints")
