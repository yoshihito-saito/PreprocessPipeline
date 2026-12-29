"""Replay the producer's SD counter evidence in an isolated local directory."""
from __future__ import annotations

from decimal import Decimal as D
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

# Normalized UTF-8 source at WILDX Console b573278. Only these sources may
# be compiled. A recording never chooses a tool, library or source path.
_SOURCES = {
    "NpFineClockRecording": "6a39d4fce413c6ad8956669395982c8bb7a1a528db11ba0e4aba009987c4f142",
    "NpFineClockWire": "467a49ec001c35931d05660c5de4743015c4fa7d49055b652cbe007236828eaf",
    "NpFineClockFit": "3519b30df65f53caca548d22446ea5f08811b4de85f54642e49acf724c155f74",
    "NpFirstSyncWire": "0afe9bf09e12723ee6a4c4bf8e457b271e3abab5e2382e1fbc18c32f00fa5f4e",
    "NpFirstSyncSd": "5b8399e247c481e7f97db1bb05ac7d40db6db441ba796d2686ea17ddd7734c84",
    "NpFirstSyncUtc": "6bed6257d3d8b0ee5bfa17c7a85e086b65b728432ac76e5b14b87c782246c4a2",
    "NpRecordingUtc": "20882a75d61d3745ab1d2bd87df79a056c0f7c48f39cb8babc7a60502444e8cf",
}
_DRIVER = Path(__file__).with_name("wildx_clock_bridge.cs")
_SECTORS = ("recorded_clock.bin", "first_source_clock_sector6.bin", "fine_source_clock_status.json")
_LIMIT = 1024


def evidence(folder: Path, owner: Path):
    files = [folder / name for name in _SECTORS]
    journals = {}
    for root in dict.fromkeys((folder, owner)):
        for path in sorted(root.glob("ble_clock_*.jsonl")):
            if path.name in journals and not path.samefile(journals[path.name]):
                from .wildx_sync import file_digest
                if file_digest(path) != file_digest(journals[path.name]):
                    raise ValueError("Different BLE journals share one name. Check capture ownership.")
            journals[path.name] = path
    if not journals or len(journals) > 64:
        raise ValueError(f"No unique set of archived BLE timing journals for {folder}")
    return [*files, *journals.values()]


def _compiler():
    if os.environ.get("WILDX_CSC"):
        return Path(os.environ["WILDX_CSC"]).resolve(strict=True)
    root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio"
    for path in sorted(root.glob("*/*/MSBuild/Current/Bin/Roslyn/csc.exe"), reverse=True):
        return path
    raise RuntimeError("Set WILDX_CSC to the Visual Studio Roslyn compiler for SD replay")


def _execute(cmd, work):
    result = subprocess.run(cmd, cwd=work, capture_output=True, text=True, errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError("WILDX clock replay failed: " + (result.stderr or result.stdout)[-1024:])


def _replay(files):
    from .behavior_output import require_local
    from .wildx_sync import tool_checkout

    require_local(Path(tempfile.gettempdir()))
    source = tool_checkout("WILDX_console", "WILDX_CONSOLE_ROOT") / "USB512_interface" / "USB512_interface"
    with tempfile.TemporaryDirectory(prefix="wildx-clock-") as directory:
        work = Path(directory)
        names = []
        for name, expected in _SOURCES.items():
            filename = name + ".cs"
            text = (source / filename).read_text(encoding="utf-8-sig")
            if hashlib.sha256(text.encode()).hexdigest() != expected:
                raise ValueError(f"Incompatible clock engine {filename}. Use WILDX Console b573278.")
            if name == "NpFineClockFit":
                text = text.replace("const int MaximumPoints=256;", f"const int MaximumPoints={_LIMIT};")
            (work / filename).write_text(text, encoding="utf-8")
            names.append(filename)
        shutil.copyfile(_DRIVER, work / _DRIVER.name)
        _execute([str(_compiler()), "/nologo", "/target:exe", "/optimize+", "/out:Replay.exe",
                  "/r:System.Web.Extensions.dll", "/r:System.Core.dll", "/codepage:65001",
                  _DRIVER.name, *names], work)
        for file in files:
            shutil.copyfile(file, work / file.name)
        _execute([str(work / "Replay.exe")], work)
        return _read(work / "fine_clock_fit_status.json")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), parse_float=D)


def _bound(report, files):
    from .wildx_sync import file_digest

    records = {item["file"]: item["sha256"].lower() for item in report.get("files", [])}
    return (report.get("qualified") is True and report.get("fit", {}).get("qualified") is True
            and records == {p.name: file_digest(p) for p in files if p.suffix != ".json"})


def map_events(epoch, owner, host, table, mapped):
    """Map onsets via the feasible midpoint, retaining both support and edge flags."""
    from .wildx_sync import start_reference, uid

    start, ref = start_reference(epoch)
    files = evidence(epoch.folder, owner)
    fit_file = epoch.folder / "fine_clock_fit_status.json"
    report = _read(fit_file) if fit_file.exists() else {}
    reused = _bound(report, files)
    if not reused:
        report = _replay(files)
    if not _bound(report, files):
        raise ValueError("SD replay does not match this capture's archived clock inputs")
    fit, binding, pc = report["fit"], report["binding"], report["pc_clock"]
    points = report["selected_points"]
    if (not uid(start["device_identity"]) or uid(report["device_uid"]) != uid(start["device_identity"])
            or report["record_token_hex"].upper() != start["sd_bound_token_hex"].upper()
            or report["reference_tick"] != start["reference_source_tick"] or pc["host_epoch"] != host
            or binding["ap_hz"] != epoch.rate or binding["family"] != start["logger_version"]
            or any(binding[k] != start[v] for k, v in (
                ("session", "session_id"), ("capture_generation", "capture_generation"),
                ("domain", "counter_domain"), ("counter_hz", "counter_hz"), ("source_epoch", "source_epoch")))
            or not 2 <= len(points) == fit["points"] <= _LIMIT or fit["rate_bound_determines_precision"]):
        raise ValueError("Incompatible SD timing evidence, rate, host, or capture identity")

    # Intersect every causal send/receive constraint at the center of the
    # producer's data-only slope interval. Keep the counter origin centered.
    center = (D(report["target_counter_lower"]) + D(report["target_counter_upper"])) / 2
    slope = (D(fit["rate_lower_us_per_counter"]) + D(fit["rate_upper_us_per_counter"])) / 2
    hz = D(binding["counter_hz"])

    def relative(qpc):
        return D(qpc - pc["origin_qpc"]) * 1_000_000 / pc["qpc_frequency"]

    low = max(relative(p["last_send_qpc"]) - slope * (p["rx_counter"] + 1 - p["request_min_counter"] - center)
              for p in points)
    high = min(relative(p["first_reply_qpc"]) - slope * (p["tx_counter"] + p["reply_min_counter"] - center)
               for p in points)
    if low > high or slope <= 0 or hz <= 0:
        raise ValueError("No feasible positive SD clock line")
    intercept = (low + high) / 2
    offset = D(ref["offset_source_ticks"]) / ref["offset_source_hz"]
    period = slope * hz / D(epoch.rate)
    observed = np.array([float((D(op(p[field] for p in points)) - center) / hz - offset)
                         for op, field in ((min, "rx_counter"), (max, "tx_counter"))])
    raw = table.pc_unix_seconds.to_numpy(float)
    # Subtract integral Unix seconds first to avoid cancellation on Windows.
    whole, fraction = divmod(pc["origin_pc_unix_us"], 1_000_000)
    seconds = ((raw - whole) * 1e6 - fraction - float(intercept)) / float(slope * hz) - float(offset)
    rows = seconds * epoch.rate
    inside = mapped & (rows >= epoch.first) & (rows < epoch.first + epoch.stop - epoch.start)
    edge = (seconds < observed[0]) | (seconds > observed[1])
    # Only continuous, validated AP segments qualify. Keep edges explicit
    # and never extend the GPIO clock outside the producer's own observations.
    if not np.any(inside & ~edge):
        raise ValueError("SD clock observations do not overlap the retained event interval")
    times = np.where(inside, (epoch.start + rows - epoch.first) / epoch.rate, np.nan)
    details = dict(clockMethod="sdCausalAffine", clockFitSource="saved" if reused else "localReplay",
                   replayVersion="WILDX b573278", pointLimit=_LIMIT, pointCount=len(points),
                   driftEstimated=True, periodUs=float(period), rateBasis="verified BLE counter exchanges",
                   startToRowZeroSeconds=float(offset), pcEpochUs=pc["origin_pc_unix_us"],
                   relativeStartUs=float(intercept), observedLocalSeconds=observed, extrapolated=inside & edge,
                   originBoundsUs=np.asarray([report["pc_lower_unix_us"], report["pc_upper_unix_us"]]),
                   rateBoundsUs=np.asarray([float(fit["rate_lower_us_per_counter"]),
                                            float(fit["rate_upper_us_per_counter"])]),
                   sessionId=start["session_id"], captureGeneration=start["capture_generation"],
                   probeOffsetsSeconds=np.array([s["offset_source_ticks"] / s["offset_source_hz"]
                                                 for s in start["streams"] if s.get("data_file") == ref["data_file"]]))
    return times, details
