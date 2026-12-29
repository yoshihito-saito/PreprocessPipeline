"""Read producer-qualified WILDX clocks and map retained rows to session seconds."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

AP = "neuropixels_ap.dat"
GPIO = "gpio_rtc_events.timestamps.calibrated.csv"
IMU = "imu_samples.timestamps.calibrated.csv"


def metadata(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a recording object in {path}")
    return result


def uid(value):
    """USB captures may store a full device path, while the origin uses its UID."""
    matches = re.findall(r"(?i)(?<![0-9a-f])[0-9a-f]{24}(?![0-9a-f])", str(value))
    if len(matches) != 1 or matches[0].lower() in ("0" * 24, "f" * 24):
        return None
    return matches[0].lower()


def tool_checkout(name, variable):
    """Use a configured checkout or a sibling of the main source repository."""
    if os.environ.get(variable):
        return Path(os.environ[variable]).resolve(strict=True)
    root = Path(__file__).resolve().parents[2]
    pointer = root / ".git"
    if pointer.is_file():
        gitdir = (root / pointer.read_text().strip().removeprefix("gitdir: ")).resolve()
        root = next((p.parent for p in gitdir.parents if p.name == ".git"), root)
    path = root.parent / name
    if not path.is_dir():
        raise FileNotFoundError(f"Set {variable} to the {name} checkout")
    return path


def _sd_clock(folder: Path) -> bool:
    path = folder / "recording_start_utc.json"
    return path.is_file() and metadata(path).get("sd_bound_first_sync") is True


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_stamp(path: Path) -> tuple:
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino,
            file_digest(path) if path.suffix.lower() == ".json" else None)


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Epoch:
    name: str
    folder: Path
    capture: Path
    start: int
    stop: int
    rate: float
    first: int = 0
    frame_range: tuple[int, int] | None = None
    event_range: tuple[int, int] | None = None
    camera_frames: int | None = None

    @property
    def seconds(self):
        return self.start / self.rate, self.stop / self.rate

    def stamp(self):
        return (self.name, str(self.capture), self.start, self.stop, self.rate, self.first,
                self.frame_range, self.event_range, self.camera_frames, source_stamp(self.folder / AP))


def ordered_ap_sources(directories, ignored):
    """Order by acquisition UTC, independently of the sorting software."""
    starts = {}
    for folder in directories:
        path = folder / AP
        if not path.is_file() or not path.stat().st_size or any(
                token.casefold() in str(folder).casefold() for token in ignored):
            continue
        settings = metadata(folder / "recording_settings.json")
        value = settings.get("recording_start_time_utc_host")
        if not value:
            receipt = metadata(folder / "recording_start_utc.json")
            if receipt.get("utc_valid") is not True:
                raise ValueError(f"Missing verified acquisition start in {folder}")
            value = receipt["recording_start_utc"]
        start = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if start.tzinfo is None or start in starts:
            raise ValueError(f"Ambiguous WILDX acquisition order in {folder}")
        starts[start.astimezone(timezone.utc)] = path
    return [starts[key] for key in sorted(starts)]


def ap_layout(folder: Path):
    """Prefer an identified merge over acquisition settings for per-probe exports."""
    settings = metadata(folder / "recording_settings.json")
    output = settings["output"]
    width, rate = int(output["channel_count_per_dat"]), float(output["ap_sample_rate_hz"])
    if width < 1 or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid WILDX AP layout")
    receipt = folder / "dat_merge.json"
    band = None
    if receipt.is_file():
        merge = metadata(receipt)
        ports = merge["physical_probe_order"]
        bands = [b for b in merge["bands"] if b["band"] == "ap"]
        if (merge["schema_version"] != 1 or merge["sample_format"] != "little-endian int16"
                or not ports or ports != sorted(set(ports)) or merge["channels_per_probe"] != 384
                or len(bands) != 1 or bands[0]["file"] != AP or len(bands[0]["segments"]) != 1
                or any(settings.get(k, 0) != 0 for k in ("source_gap_count", "missing_source_ticks", "dropped_source_blocks"))
                or settings.get("lossless", True) is not True or settings.get("export_complete", True) is not True):
            raise ValueError(f"Unverified WILDX merge or source continuity in {folder}")
        band = bands[0]
        segment = band["segments"][0]
        count = band["rows"]
        tails = segment["unpaired_rows"]
        merged = 384 * len(ports)
        if (width != (384 if output["dat_layout"] == "per_probe" else merged)
                or band["channels"] != merged or segment["merged_row_offset"] != 0
                or segment["merged_rows"] != count or len(tails) != len(ports)
                or any(type(v) is not int or v < 0 for v in tails) or min(tails) != 0
                or band["unpaired_rows"] != tails or segment["input_row_offsets"] != [0] * len(ports)
                or segment["input_rows"] != [count + v for v in tails]):
            raise ValueError(f"Saved AP rows conflict with per-probe merge receipt in {folder}")
        width = merged
    elif settings.get("dat_merge_receipt") or output.get("dat_layout") == "per_probe" and width == 384:
        raise ValueError(f"Missing merge receipt for per-probe AP data in {folder}")
    rows, remainder = divmod((folder / AP).stat().st_size, width * 2)
    if not rows or remainder or (band and rows != band["rows"]):
        raise ValueError(f"AP stream disagrees with saved channel count or row layout in {folder}")
    return rows, rate, width


def _span(info, field):
    if field not in info:
        return None
    span = np.asarray(info[field], float).reshape(-1)
    if (len(span) != 2 or not np.isfinite(span).all() or not np.array_equal(span, np.floor(span))
            or not 0 <= span[0] < span[1]):
        raise ValueError(f"Invalid half-open {field} for {info['name']}")
    return int(span[0]), int(span[1])


def session_epochs(base: Path, output: Path, basename: str) -> list[Epoch]:
    """Use saved half-open row intervals, never infer the order of multiple captures."""
    from .products import existing_product

    # Validate the selected timeline against its actual AP sources below. A
    # previous Storage export can have different MAT headers or an older order.
    merge_file = existing_product(output, base, f"{basename}.MergePoints.events.mat")
    if merge_file is None:
        if (base / AP).is_file() or (output / "wildx_np_metadata.json").is_file():
            raise ValueError("WILDX needs MergePoints with verified AP source ranges, even for one recording.")
        return []
    merge = loadmat(merge_file, simplify_cells=True)["MergePoints"]
    names = np.atleast_1d(merge["foldernames"]).astype(str).tolist()
    sources = np.atleast_1d(merge.get("sourceEpochs", [])).tolist()
    if not sources and not (base / AP).is_file() and not any((base / n / AP).is_file() for n in names):
        return []
    if not sources or len(sources) != len(names):
        raise ValueError("Source epoch count disagrees with MergePoints")
    intervals = np.asarray(merge["timestamps_samples"], float).reshape(-1, 2)
    times = np.asarray(merge["timestamps"], float).reshape(-1, 2)
    if (not np.isfinite(intervals).all() or np.any(intervals != np.floor(intervals))
            or len(names) != len(set(names)) or len(intervals) != len(names)
            or times.shape != intervals.shape or np.any(intervals[:, 1] <= intervals[:, 0])
            or not np.array_equal(intervals[:, 0], np.r_[0, intervals[:-1, 1]])):
        raise ValueError("Ambiguous WILDX session intervals or recording order")
    resolved = []
    for i, (name, (start, stop)) in enumerate(zip(names, intervals.astype(np.int64))):
        info = sources[i]
        folder = Path(info["segment"]).resolve()
        capture = Path(info["capture"]).resolve()
        if (not folder.is_relative_to(base.resolve()) or not folder.is_relative_to(capture)
                or (not capture.is_relative_to(base.resolve()) and folder != base.resolve())):
            raise ValueError(f"Check WILDX source folder for {name}")
        if (info["name"] != name or info["startSample"] != start or info["stopSample"] != stop
                     or Path(info["sourceFile"]).resolve() != folder / AP):
            raise ValueError(f"WILDX recording identity changed for {name}")
        first, last = int(info["sourceStartSample"]), int(info["sourceStopSample"])
        if (first < 0 or first != info["sourceStartSample"] or last != info["sourceStopSample"]
                or last - first != stop - start):
            raise ValueError(f"Source sample range disagrees for {name}")
        rows, rate, _ = ap_layout(folder)
        if last > rows:
            raise ValueError(f"AP length mismatch for {name}")
        frame_range = _span(info, "cameraFrameRange")
        count = info.get("cameraFrameCount")
        if count is not None and (int(count) != count or count <= 0 or (frame_range and count < frame_range[1])):
            raise ValueError(f"Invalid source video length for {name}")
        epoch = Epoch(name, folder, capture, int(start), int(stop), float(rate), first,
                      frame_range, _span(info, "gpioEventRange"), int(count) if count is not None else None)
        if not np.isfinite(rate) or rate <= 0 or not np.allclose(times[i], epoch.seconds, rtol=0, atol=1e-9):
            raise ValueError("AP sampling rate disagrees with the session timeline")
        resolved.append(epoch)
    if len({e.folder for e in resolved}) != len(resolved):
        raise ValueError("The same WILDX source is selected more than once")
    receipt = merge_file.parent / "wildx_np_metadata.json"
    if receipt.is_file():
        data = metadata(receipt)
        expected = [(Path(item["ap_file"]).resolve(), item["ap_samples"]) for item in data["sources"]]
        if (expected != [(e.folder / AP, e.stop - e.start) for e in resolved]
                or float(data["sampling_frequency"]) != resolved[0].rate
                or any(e.first != 0 for e in resolved)):
            raise ValueError("WILDX source order or length disagrees with saved NP metadata")
    return resolved


def _table_path(epoch: Epoch, kind: str) -> Path | None:
    filename = GPIO if kind == "gpio" else IMU
    candidates = {d / filename for d in (epoch.folder, epoch.capture) if (d / filename).is_file()}
    if kind == "gpio":
        candidates.update(p for p in epoch.capture.glob("BLE-*/" + GPIO) if p.is_file())
    if kind == "imu" and not candidates and (epoch.folder / "analogin_encoding.txt").exists():
        return epoch.folder / "analogin_encoding.txt"
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous {kind} inputs for {epoch.name}")
    return next(iter(candidates), None)


def inputs(epochs: list[Epoch], kind: str):
    """Return a distinct table owner per epoch and a cheap receipt for reuse."""
    paths = []
    identity = []
    for epoch in epochs:
        table = _table_path(epoch, kind)
        item = [epoch.stamp()]
        for name in ("dat_merge.json", "recording_settings.json"):
            if (epoch.folder / name).is_file():
                item.append(source_stamp(epoch.folder / name))
        if table:
            for earlier, previous in zip(epochs, paths):
                if table.resolve() == previous:
                    a, b = earlier.event_range, epoch.event_range
                    if kind != "gpio" or not a or not b or max(a[0], b[0]) < min(a[1], b[1]):
                        raise ValueError("A shared GPIO log requires distinct, disjoint gpioEventRange values.")
            paths.append(table.resolve())
            if table.name == "analogin_encoding.txt":
                bundle = [epoch.folder / f for f in ("analogin.dat", "analogin_validity.dat", "imu_grid_segments.csv",
                                                     "imu_grid_gaps.csv", "first_sample_timestamps.json",
                                                     "recording_start_utc.json", "recording_settings.json")]
            else:
                bundle = [table.parent / (kind + "_timestamp_calibration.json"),
                          epoch.folder / "first_sample_timestamps.json", epoch.folder / "recording_settings.json"]
                if kind != "gpio" or not _sd_clock(epoch.folder):
                    bundle.extend([epoch.folder / "timestamp_calibration.json",
                                   epoch.folder / (AP + ".timestamps.calibrated.dat")])
                elif not (metadata(bundle[0]).get("np_reference") or {}).get("valid"):
                    from .wildx_clock import evidence
                    bundle.extend(evidence(epoch.folder, table.parent))
                    fit = epoch.folder / "fine_clock_fit_status.json"
                    if fit.is_file():
                        bundle.append(fit)
                for root in dict.fromkeys([epoch.folder, epoch.capture, table.parent]):
                    bundle.extend(root / f for f in ("recording_start_utc.json", "recording_start_pc_estimate.json")
                                  if (root / f).is_file())
            for path in [table, *bundle]:
                item.append(source_stamp(path))
        else:
            paths.append(None)
        identity.append(item)
    if not any(paths):
        raise FileNotFoundError(f"No calibrated WILDX {kind} input. Check the selected capture and its clock export.")
    return paths, fingerprint([kind, 3 if kind == "imu" else 2, identity])


def _ap_rows(rate, first, rows):
    probes = [p for p in first["rows"] if p["band"] == "ap" and p["data_file"] == AP]
    by_probe = {p["probe"]: p for p in probes}
    if (not probes or len(probes) != len(by_probe) or any(
            p["dat_rows"] != rows or p["rate_numerator"] / p["rate_denominator"] != rate
            or len(p["segments"]) != 1 or p["segments"][0]["row_offset"] != 0
            or p["segments"][0]["row_count"] != rows
            or p["segments"][0]["first_source_tick"] != p["decoder_first_row_source_tick"]
            for p in probes)):
        raise ValueError("Discontinuous AP source or inconsistent sample grid")
    return by_probe


def start_reference(epoch: Epoch):
    """Bind the validated STARTBYTE to sample zero of the saved reference probe."""
    start = metadata(epoch.folder / "recording_start_utc.json")
    first = metadata(epoch.folder / "first_sample_timestamps.json")
    probes = _ap_rows(epoch.rate, first, ap_layout(epoch.folder)[0])
    streams = [s for s in start["streams"] if s.get("data_file") == AP and s.get("band") == "ap"]
    if (start.get("schema") != 1 or start.get("format") != "neuropixels.recording_start_utc"
            or start.get("np_start_byte_sync_confirmed") is not True
            or start.get("reference") != "lowest_selected_probe_first_validated_start_byte"
            or start.get("reference_quality") != "producer_validated_start_byte"
            or start.get("reference_probe") != min(probes)
            or len(streams) != len(probes) or {s["probe"] for s in streams} != set(probes)
            or not all(start.get(k) for k in ("device_identity", "session_id", "capture_generation"))
            or not uid(start["device_identity"])
            or (first.get("device_identity") and uid(first["device_identity"]) != uid(start["device_identity"]))
            or any(first.get(k) is not None and first[k] != start[k]
                   for k in ("session_id", "capture_generation"))):
        raise ValueError("Cannot bind NP start to this capture and AP reference probe")
    for s in streams:
        row = probes[s["probe"]]
        if (s.get("data_present") is not True or s.get("sample_index") != 0
                or s["sample_rate_numerator"] / s["sample_rate_denominator"] != epoch.rate
                or s["offset_source_hz"] != row["source_hz"] or row["source_hz"] <= 0
                or s["offset_source_ticks"] != row["decoder_first_row_source_tick"] - start["reference_source_tick"]):
            raise ValueError("Inconsistent start and saved AP row clock")
    return start, min(streams, key=lambda s: s["probe"])


def _gpio_origin(epoch, path, report, table, host, ok):
    receipt = report.get("np_reference") or {}
    if report.get("continued_raw_session") and epoch.event_range is None:
        raise ValueError("Continued GPIO sessions require explicit nonoverlapping event ranges")
    owner = path.parent.resolve()
    shared = (epoch.event_range is not None and epoch.capture != epoch.folder
              and host != "recorded_sd_clock" and (owner == epoch.capture or (
                  owner.parent == epoch.capture and owner.name.lower().startswith("ble-"))))
    root = epoch.capture if shared else epoch.folder
    raw = report.get("raw_source_folder")
    if shared and (not raw or Path(raw).resolve() not in {root, owner}):
        raise ValueError("Shared GPIO log has no matching acquisition folder")
    if not receipt.get("valid"):
        if (host == "recorded_sd_clock" or host != report.get("host_epoch") or report.get("continued_raw_session")
                or not raw or Path(raw).resolve() not in ({root, owner} if shared else {root})):
            raise ValueError("GPIO has no unique capture origin for this AP stream")
        return None
    if shared:
        owners = [d for d in dict.fromkeys([root, owner]) if (d / "recording_start_utc.json").is_file()
                  and file_digest(d / "recording_start_utc.json") == receipt["sha256"].lower()]
        if not owners:
            raise ValueError("The shared GPIO receipt does not identify the capture or its BLE source")
        root = owners[0]
    if shared:
        # The absolute PC samples belong to this capture. Each segment is
        # inverted against its own AP clock without reusing capture row zero.
        start = metadata(root / "recording_start_utc.json")
        first = metadata(epoch.folder / "first_sample_timestamps.json")
        if (not uid(first.get("device_identity"))
                or uid(first["device_identity"]) != uid(start.get("device_identity"))
                or start.get("usb_bound_first_sync") is not True):
            raise ValueError("Shared GPIO and AP segment have different capture evidence")
    else:
        start, row = start_reference(epoch)
    origin = receipt["pc_origin_file"]
    if (receipt["file"] != "recording_start_utc.json"
            or origin not in ("recording_start_utc.json", "recording_start_pc_estimate.json")
            or receipt["sha256"].lower() != file_digest(root / receipt["file"])
            or receipt["pc_origin_sha256"].lower() != file_digest(root / origin)):
        raise ValueError("GPIO start reference is stale or belongs to another capture")
    pc = metadata(root / origin)
    source = report["host_epoch"]
    if (not source or source == "recorded_sd_clock" or receipt["host_epoch"] != source
            or pc.get("reference") != "lowest_selected_probe_first_validated_start_byte"
            or pc.get("reference_quality") != "producer_validated_start_byte"
            or (pc.get("pc_host_epoch") or pc.get("usb_host_epoch")) != source
            or pc.get("clock_reference") != "pc_wall_clock" or pc.get("network_correction_applied") is not False
            or not all(pc.get(k) is True for k in ("utc_valid", "np_start_byte_sync_confirmed",
                       "reference_clock_mapping_qualified", "receipt_source_clock_mapping_flag"))
            or bool(pc.get("sd_bound_first_sync")) == bool(pc.get("usb_bound_first_sync"))
            or (pc.get("sd_bound_first_sync") and (
                pc.get("sd_fine_clock_mapping_qualified") is not True
                or float(pc["sd_ap_hz"]) != epoch.rate
                or not re.fullmatch(r"[\da-fA-F]{64}", str(pc.get("sd_fine_clock_sector_sha256")))
                or not int(pc["sd_bound_token_hex"], 16)))
            or bool(pc.get("sd_bound_first_sync")) != (host == "recorded_sd_clock")
            or not uid(start["device_identity"]) or uid(receipt["device_identity"]) != uid(start["device_identity"])
            or uid(pc["device_identity"]) != uid(start["device_identity"])
            or any(not start[k] or receipt[k] != start[k] or pc[k] != start[k]
                   for k in ("session_id", "capture_generation"))):
        raise ValueError("GPIO and recording identity or clock qualification differs")
    mapped = table.np_start_reference_status.eq("mapped").to_numpy()
    relative = table.np_start_relative_seconds.to_numpy(float)
    lo, hi = (table[f"np_start_relative_{side}_seconds"].to_numpy(float) for side in ("lower", "upper"))
    # The producer rounds the PC event bounds outwards to integer microseconds.
    pc_lo = table.pc_lower_unix_seconds.to_numpy(float)[ok] - pc["utc_upper_us"] / 1e6
    pc_hi = table.pc_upper_unix_seconds.to_numpy(float)[ok] - pc["utc_lower_us"] / 1e6
    if (not np.array_equal(mapped, ok) or report["np_relative_mapped_events"] != ok.sum()
            or not np.array_equal(np.isfinite(relative), ok) or np.any(np.diff(relative[ok]) < 0)
            or not np.allclose(lo[ok], pc_lo, rtol=0, atol=2e-6)
            or not np.allclose(hi[ok], pc_hi, rtol=0, atol=2e-6)
            or not np.allclose(relative[ok], (lo[ok] + hi[ok]) / 2, rtol=0, atol=1e-9)
            or np.any(lo[ok] > hi[ok])):
        raise ValueError("Inconsistent NP-relative GPIO clock or bounds")
    return None if shared else row["offset_source_ticks"] / row["offset_source_hz"]


def _clock(epoch: Epoch):
    """Accept one qualified AP row clock per source. Do not guess through a reset."""
    folder = epoch.folder
    cal = metadata(folder / "timestamp_calibration.json")
    anchor_path = folder / "first_sample_timestamps.json"
    first = metadata(anchor_path)
    if (cal.get("status") != "processed" or cal.get("schema_version") != 1 or first.get("schema") != 1
            or cal.get("first_sample_metadata_sha256", "").lower() != file_digest(anchor_path)):
        raise ValueError("AP first-sample evidence is missing or has changed")
    count, rate, _ = ap_layout(folder)
    ap = [s for s in cal["streams"] if s["stream"] == AP]
    if (len(ap) != 1 or ap[0].get("timestamp_basis") != "digital_source_anchor"
            or ap[0].get("anchor_status") != "applied" or ap[0].get("status") != "written"
            or ap[0].get("file") != AP + ".timestamps.calibrated.dat" or len(ap[0]["models"]) != 1):
        raise ValueError(f"{epoch.name}: no single applied WILDX AP source anchor")
    ap = ap[0]
    model = ap["models"][0]
    host = first.get("host_epoch") or "recorded_sd_clock"
    rows = int(ap["rows"])
    period = float(model["us_per_sample"]) / 1e6
    if (model["session"] != host or (first.get("pc_clock") or {}).get("host_epoch", host) != host
            or model["kind"] != "digital_source_anchor" or model["reference_clock"] != "pc_monotonic_anchor"
            or model["first_sample"] != 0 or model["last_sample"] != rows - 1
            or not np.isfinite(period) or period <= 0 or rows < epoch.first + epoch.stop - epoch.start
            or count != rows or rate != epoch.rate
            or not np.isclose(float(model["nominal_us_per_sample"]), 1e6 / epoch.rate, rtol=1e-9)):
        raise ValueError(f"{epoch.name}: unbound or inconsistent AP clock, rate or sample count")
    probes = _ap_rows(epoch.rate, first, rows)
    if ap["reference_probe"] != min(probes) or not all(p["pc_time_valid"] for p in probes.values()):
        raise ValueError("Missing AP source origin or mismatched reference probe")
    return ap, model, host, rows, period


def _inverse(epoch, ap, rows, period, pc):
    """Invert the actual stored reference-probe clock in bounded memory."""
    path = epoch.folder / ap["file"]
    if path.stat().st_size != rows * 8:
        raise ValueError("AP timestamp length does not match the recording")
    result = np.full(len(pc), np.nan)
    # PC seconds near Unix epoch values have finite double precision.
    with path.open("rb") as stream:
        previous = None
        offset = 0
        while offset < rows:
            chunk = np.fromfile(stream, dtype="<f8", count=min(1_000_000, rows - offset))
            if not chunk.size:
                raise ValueError("AP timestamps truncated during read")
            sample = offset
            offset += len(chunk)
            if previous is None:
                expected = float(ap["models"][0]["reference_utc_us"]) / 1e6
                if not np.isfinite(expected) or abs(chunk[0] - expected) > 4 * np.spacing(expected):
                    raise ValueError("Calibrated timestamp origin differs from AP receipt")
            if previous is not None:
                chunk = np.r_[previous, chunk]
                sample -= 1
            previous = chunk[-1]
            if not np.isfinite(chunk).all() or chunk[0] <= 0:
                raise ValueError("AP timestamp has no valid clock")
            delta = np.diff(chunk)
            if np.any(delta <= 0) or np.any(abs(delta - period) > 4 * np.spacing(chunk[-1])):
                raise ValueError("AP timestamp grid has a discontinuity or conflicts with its saved model")
            a, b = np.searchsorted(pc, chunk[0]), np.searchsorted(pc, chunk[-1], side="right")
            if b > a:
                result[a:b] = sample + np.interp(pc[a:b], chunk, np.arange(len(chunk), dtype=float))
    inside = (result >= epoch.first) & (result < epoch.first + epoch.stop - epoch.start)
    return np.where(inside, (epoch.start + (result - epoch.first)) / epoch.rate, np.nan)


def read_clocked_table(epoch: Epoch, path: Path, kind: str):
    report = metadata(path.parent / (kind + "_timestamp_calibration.json"))
    gpio = kind == "gpio"
    if gpio and _sd_clock(epoch.folder):
        # The fine SD start is an independent clock path. It needs AP row
        # evidence, but no legacy PC timestamps or USB rate estimator.
        host = "recorded_sd_clock"
        start = metadata(epoch.folder / "recording_start_utc.json")
        ap = {"reference_probe": start["reference_probe"]}
        model = {"drift_estimated": False, "us_per_sample": 1e6 / epoch.rate,
                 "rate_basis": "nominal SD AP rate, drift not measured"}
    else:
        ap, model, host, rows, period = _clock(epoch)
        if host == "recorded_sd_clock":
            raise ValueError("The SD path requires a qualified, capture-bound start")
    n, key = ("events", "event_index") if gpio else ("samples", "sample_index")
    table = pd.read_csv(path, float_precision="round_trip", dtype={"host_epoch": str})
    source_host = report["host_epoch"]
    if (not len(table) or report.get("schema") != 1 or not source_host
            or report.get("status") != ("written" if gpio else "processed")
            or report["file" if gpio else "csv"] != path.name
            or (host != source_host and (not gpio or host != "recorded_sd_clock"))
            or not table.host_epoch.eq(source_host).all()
            or report[n] != len(table) or not np.array_equal(table[key], np.arange(len(table)))):
        raise ValueError(f"Unmatched {kind} host epoch or source row identity in {path}")
    if not gpio:
        first = metadata(epoch.folder / "first_sample_timestamps.json")

        identity = uid(report.get("device_identity"))
        device = first.get("device_identity")
        if not device and (epoch.folder / "recording_start_utc.json").is_file():
            device = metadata(epoch.folder / "recording_start_utc.json").get("device_identity")
        if (host == "recorded_sd_clock" or report.get("sample_identity_bound") is not True or not identity
                or uid(device) != identity
                or path.parent.resolve() != epoch.folder or file_digest(path) != report["csv_sha256"].lower()):
            raise ValueError("Native IMU is not bound to the selected recording on a shared host clock")
    expected = "mapped" if gpio else "mapped_i2c_completion_proxy"
    ok = table.status.eq(expected).to_numpy()
    pc = table.pc_unix_seconds.to_numpy(dtype=float)
    lower, upper = (table[f"pc_{side}_unix_seconds"].to_numpy(float) for side in ("lower", "upper"))
    if (ok.sum() != report["mapped_" + n] or not np.array_equal(ok, np.isfinite(pc))
            or not np.isfinite(lower[ok]).all() or not np.isfinite(upper[ok]).all()
            or np.any(lower[ok] > pc[ok]) or np.any(upper[ok] < pc[ok])
            or np.any(np.diff(pc[ok]) < 0)):
        raise ValueError(f"Inconsistent {kind} calibration bounds or clock reversal")
    times = np.full(len(pc), np.nan)
    details = {"extrapolated": np.zeros(len(table), bool)}
    replay = gpio and host == "recorded_sd_clock" and not (report.get("np_reference") or {}).get("valid")
    offset = _gpio_origin(epoch, path, report, table, host, ok) if gpio and not replay else None
    if replay:
        if report.get("continued_raw_session") and epoch.event_range is None:
            raise ValueError("Continued GPIO sessions require explicit nonoverlapping event ranges")
        if path.parent != epoch.folder:
            # A separate BLE directory must match the original acquisition label
            # as well as the archived host and device clock evidence.
            original = re.split(r"[\\/]", (report.get("raw_source_folder") or "").rstrip("/\\"))[-1]
            if path.parent.name.casefold() != original.casefold():
                raise ValueError("GPIO acquisition folder disagrees with the saved BLE owner")
        from .wildx_clock import map_events
        times, details = map_events(epoch, path.parent, source_host, table, ok)
    elif host == "recorded_sd_clock":
        # Only a qualified relative reference connects SD and PC. Never compare wall clocks.
        if offset is None or model["drift_estimated"]:
            raise ValueError("Cannot bind the SD recording to the GPIO origin and rate")
        source_rows = (table.np_start_relative_seconds.to_numpy(float) - offset) * epoch.rate
        inside = ok & (source_rows >= epoch.first) & (source_rows < epoch.first + epoch.stop - epoch.start)
        times[inside] = (epoch.start + source_rows[inside] - epoch.first) / epoch.rate
    else:
        times[ok] = _inverse(epoch, ap, rows, period, pc[ok])
    clock = dict(recording=epoch.name, hostEpoch=source_host, referenceProbe=ap["reference_probe"],
                 clockMethod="qualifiedStartRelative" if host == "recorded_sd_clock" else "apRowInverse",
                 startToRowZeroSeconds=offset if offset is not None else np.nan,
                 driftEstimated=bool(model["drift_estimated"]), periodUs=model["us_per_sample"],
                 timeReference="neural_session_seconds", accuracy="unmeasured",
                 sourceFile=str(path), rateBasis=model.get("rate_basis", "unknown"),
                 firstSample=epoch.first, destinationStart=epoch.start, sampleRate=epoch.rate)
    clock.update(details)
    if gpio and epoch.event_range is not None:
        a, b = epoch.event_range
        if b > len(table):
            raise ValueError("Requested GPIO range exceeds the source log")
        table, times = table.iloc[a:b], times[a:b]
        clock["extrapolated"] = clock["extrapolated"][a:b]
    return table, times, clock
