"""TeraSort runner: 3-D/double-sided manifests, config keys and sorter inputs."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import savemat

import src.preprocess.terasort_runner as tr

REPO = Path(__file__).resolve().parents[2]
TERASORT_SOURCE = REPO / "sorter" / "TeraSort"
REAL_3D_MAP = Path(os.environ.get("PP_TEST_CHANMAP3D", "/data/Preprocess/chanMap3d.mat"))


def double_sided_map(path: Path, *, rows: int = 12, pitch: float = 20.0, shuffle: bool = True,
                     zcoords=True, sides=True, probes=(1,)) -> dict:
    """Two faces (z = -15/+15) of a two-column shank per probe; returns the arrays."""
    x, y, z, side, shank, probe = [], [], [], [], [], []
    for probe_id in probes:
        for face, depth in ((0, -15.0), (1, 15.0)):
            for row in range(rows):
                for column in (0.0, 20.0):
                    x.append(column); y.append(row * pitch); z.append(depth)
                    side.append(face); shank.append(1); probe.append(probe_id)
    n = len(x)
    order = np.random.default_rng(3).permutation(n) if shuffle else np.arange(n)
    data = {"chanMap0ind": order, "chanMap": order + 1, "connected": np.ones(n),
            "xcoords": np.asarray(x), "ycoords": np.asarray(y), "kcoords": np.asarray(shank),
            "probe_ids": np.asarray(probe)}
    if zcoords is True:
        data["zcoords"] = np.asarray(z)
    elif zcoords is not None:
        data["zcoords"] = np.asarray(zcoords, dtype=float)
    if sides is True:
        data["sidecoords"] = np.asarray(side, dtype=float)
    elif sides is not None:
        data["sidecoords"] = np.asarray(sides, dtype=float)
    savemat(path, data)
    return data


def manifest_for(tmp_path: Path, chanmap: Path, n: int, active=None, **kwargs) -> dict:
    dat = tmp_path / "rec.dat"
    np.zeros((100, n), "<i2").tofile(dat)
    return tr.build_terasort_manifest(
        dat_path=dat, chanmap_path=chanmap, num_channels=n, sampling_frequency=20000.0,
        gain_to_uV=0.195, active_channels_0based=list(range(n)) if active is None else active,
        input_is_preprocessed=True, **kwargs)


def test_flat_maps_keep_the_pinned_planar_manifest(tmp_path):
    """Planar, all-zero-Z and single-face maps keep the pre-3-D manifest exactly."""
    expected = None
    for name, extra in (("flat", dict(zcoords=None, sides=None)),
                        ("zero_z", dict(zcoords=np.zeros(48), sides=None)),
                        ("one_face", dict(zcoords=np.zeros(48), sides=np.ones(48)))):
        path = tmp_path / f"{name}.mat"
        data = double_sided_map(path, shuffle=False, **extra)
        manifest = manifest_for(tmp_path, path, 48, active=[5, 0, 9])
        probe = manifest["probes"][0]
        assert set(probe) == {"probe_id", "sample_rate_hz", "gain_uv_per_count", "n_channels_dat",
                              "channel_map", "input_is_preprocessed", "geometry", "bad_channels",
                              "segments", "gaps"}
        assert probe["geometry"] == {"x_um": data["xcoords"][[5, 0, 9]].tolist(),
                                     "y_um": data["ycoords"][[5, 0, 9]].tolist(),
                                     "shank": [1, 1, 1]}
        expected = expected or manifest
        assert manifest == expected


def test_double_sided_chanmap_gives_xyz_faces_and_neighborhood(tmp_path):
    path = tmp_path / "chanMap3d.mat"
    data = double_sided_map(path, probes=(1, 2))
    n = len(data["xcoords"])
    by_channel = np.empty(n, np.int64)
    by_channel[data["chanMap0ind"]] = np.arange(n)
    active = [7, 3, 40, 95, 50]
    rows = by_channel[active]
    probe = manifest_for(tmp_path, path, n, active=active)["probes"][0]
    geometry = probe["geometry"]
    assert probe["channel_map"] == active
    assert geometry["x_um"] == data["xcoords"][rows].tolist()
    assert geometry["z_um"] == data["zcoords"][rows].tolist()
    assert geometry["face"] == data["sidecoords"][rows].astype(int).tolist()
    # Repeated local shank 1 on probes 1 and 2 stays two groups.
    assert geometry["shank"] == [1 if data["probe_ids"][r] == data["probe_ids"][rows[0]] else 2 for r in rows]
    assert probe["neighborhood"] == {"same_face_min_channels": 10, "same_face_radius_um": 150.0}
    custom = manifest_for(tmp_path, path, n, active=active,
                          neighborhood={"same_face_min_channels": 0, "same_face_radius_um": 120})
    assert custom["probes"][0]["neighborhood"] == {"same_face_min_channels": 0, "same_face_radius_um": 120.0}


def test_face_labels_without_depth_and_depth_without_labels(tmp_path):
    path = tmp_path / "faces_only.mat"
    double_sided_map(path, zcoords=None)
    geometry = manifest_for(tmp_path, path, 48)["probes"][0]["geometry"]
    assert "z_um" not in geometry and sorted(set(geometry["face"])) == [0, 1]
    path = tmp_path / "depth_only.mat"
    double_sided_map(path, sides=None)
    probe = manifest_for(tmp_path, path, 48)["probes"][0]
    assert "face" not in probe["geometry"] and "neighborhood" not in probe
    assert sorted(set(probe["geometry"]["z_um"])) == [-15.0, 15.0]


def test_invalid_depth_or_face_labels_are_rejected(tmp_path):
    path = tmp_path / "bad_side.mat"
    double_sided_map(path, sides=np.r_[np.zeros(47), 0.5])
    with pytest.raises(ValueError, match="sidecoords"):
        manifest_for(tmp_path, path, 48)
    path = tmp_path / "bad_z.mat"
    double_sided_map(path, zcoords=np.r_[np.zeros(47), np.inf], sides=None)
    with pytest.raises(ValueError, match="zcoords"):
        manifest_for(tmp_path, path, 48)


def test_same_face_config_is_validated_and_bounded_only():
    params = tr.normalize_terasort_config({"same_face_min_channels": 12, "same_face_radius_um": 140})
    assert params["same_face_min_channels"] == 12 and params["same_face_radius_um"] == 140
    for bad in ({"same_face_min_channels": True}, {"same_face_min_channels": 33},
                {"same_face_min_channels": -1}, {"same_face_min_channels": 2.0},
                {"same_face_radius_um": -1}, {"same_face_radius_um": float("nan")},
                {"same_face_radius_um": "150"}):
        with pytest.raises(ValueError, match="same_face"):
            tr.normalize_terasort_config(bad)
    with pytest.raises(ValueError, match="Bounded controls"):
        tr.normalize_terasort_config({"mode": "kilosort4", "same_face_min_channels": 10})


def run_job(tmp_path, monkeypatch, chanmap, n, params):
    """Run execute_terasort_job with the sorter replaced by a fake Phy writer."""
    dat = tmp_path / "rec.dat"
    np.zeros((100, n), "<i2").tofile(dat)
    calls = []

    def fake_run(command, check, env):
        calls.append(command)
        output = Path(command[command.index("--results-dir" if "--results-dir" in command
                                           else "--phy-flat-output") + 1])
        output.mkdir(parents=True, exist_ok=True)
        for name in ("params.py", "spike_times.npy", "spike_clusters.npy", "templates.npy"):
            (output / name).write_bytes(b"")
        np.save(output / "channel_map.npy", np.arange(n))

    monkeypatch.setattr(tr, "_python_executable", lambda path: Path("/usr/bin/python3"))
    monkeypatch.setattr(tr, "_source_identity", lambda *args: {"module": "x", "sha256": "0"})
    monkeypatch.setattr(tr.subprocess, "run", fake_run)
    output = tmp_path / "Terasort_out"
    tr.execute_terasort_job(
        dat_path=dat, chanmap_path=chanmap, output_folder=output, terasort_path=tmp_path,
        sampling_frequency=20000.0, num_channels=n, gain_to_uV=0.195, offset_to_uV=0.0,
        dtype="int16", active_channels_0based=list(range(n)), input_is_preprocessed=True,
        params=params)
    return calls[0], output


def test_kilosort4_mode_passes_physical_xyz_and_faces(tmp_path, monkeypatch):
    path = tmp_path / "chanMap3d.mat"
    data = double_sided_map(path)
    command, output = run_job(tmp_path, monkeypatch, path, 48, {"mode": "kilosort4"})
    probe = json.loads(Path(command[command.index("--probe-json") + 1]).read_text())
    by_channel = np.empty(48, np.int64)
    by_channel[data["chanMap0ind"]] = np.arange(48)
    assert probe["xc"] == data["xcoords"][by_channel].tolist()  # physical x, not x + z
    assert probe["zc"] == data["zcoords"][by_channel].tolist()
    assert probe["face"] == data["sidecoords"][by_channel].astype(int).tolist()
    flat = tmp_path / "flat"
    flat.mkdir()
    double_sided_map(flat / "flat.mat", zcoords=None, sides=None)
    command, _ = run_job(flat, monkeypatch, flat / "flat.mat", 48, {"mode": "kilosort4"})
    probe = json.loads(Path(command[command.index("--probe-json") + 1]).read_text())
    assert set(probe) == {"chanMap", "xc", "yc", "kcoords", "n_chan"}


def test_bounded_mode_pins_same_face_settings_in_the_manifest(tmp_path, monkeypatch):
    path = tmp_path / "chanMap3d.mat"
    double_sided_map(path)
    command, _ = run_job(tmp_path, monkeypatch, path, 48,
                         {"same_face_min_channels": 12, "same_face_radius_um": 140})
    assert not any(part.startswith("--same") for part in command)  # manifest-only settings
    manifest = json.loads(Path(command[command.index("--manifest") + 1]).read_text())
    assert manifest["probes"][0]["neighborhood"] == {"same_face_min_channels": 12,
                                                     "same_face_radius_um": 140.0}


@pytest.mark.skipif(not (TERASORT_SOURCE / "src" / "terasort" / "session_geometry.py").is_file(),
                    reason="bundled TeraSort source unavailable")
def test_neighborhood_summary_uses_terasort_rule(tmp_path):
    path = tmp_path / "chanMap3d.mat"
    double_sided_map(path, rows=16)
    from src.preprocess.channel_layout import load_channel_layout
    layout = load_channel_layout(path, 64)
    geometry = tr.terasort_geometry(layout, list(range(64)))
    summary = tr.terasort_neighborhood_summary(geometry, TERASORT_SOURCE)
    assert summary["algorithm"] == "xyz75_same_face_min_extension_v1"
    assert summary["active_channels"] == 64 and summary["faces"] == 2
    assert summary["width"] <= 32 and summary["same_face_min_channels"] == 10
    assert summary["reached_same_face_target"] == summary["double_sided_templates"] == 64
    assert tr.terasort_neighborhood_summary(geometry, None) is None
    flat = tr.terasort_geometry({**layout, "zcoords": np.zeros(64), "sidecoords": np.zeros(64)},
                                list(range(64)))
    assert tr.terasort_neighborhood_summary(flat, TERASORT_SOURCE) is None
    too_wide = tr.terasort_geometry(layout, list(range(64)), {"same_face_min_channels": 32})
    with pytest.raises(ValueError, match="CUDA matcher"):
        tr.terasort_neighborhood_summary(too_wide, TERASORT_SOURCE)


@pytest.mark.skipif(not REAL_3D_MAP.is_file(), reason="real double-sided chanMap not available")
def test_real_double_sided_map_matches_terasort_session_manifest():
    """Same counts that `terasort session-manifest` prints for this map."""
    from src.preprocess.channel_layout import load_channel_layout
    layout = load_channel_layout(REAL_3D_MAP, 256)
    active = [int(c) for c, on in zip(layout["chanMap0ind"], layout["connected"]) if on]
    summary = tr.terasort_neighborhood_summary(tr.terasort_geometry(layout, active), TERASORT_SOURCE)
    assert (summary["active_channels"], summary["width"], summary["reached_same_face_target"]) == (225, 26, 187)


def test_preflight_reports_terasort_neighborhoods_and_nt(tmp_path, monkeypatch):
    from src.preprocess.gui import preflight
    path = tmp_path / "chanMap3d.mat"
    double_sided_map(path, rows=16)
    config = tmp_path / "TeraSort_config.yaml"
    config.write_text("mode: bounded\nnt: 41\n", encoding="utf-8")
    settings = SimpleNamespace(preprocess=SimpleNamespace(reject_channels=[]),
                               resolved_xml_path=lambda: None, xml_excluded_channels=lambda ids: set())
    monkeypatch.setattr(preflight, "_xml_metadata_from_path", lambda path: (30000.0, 64))
    checks = {c.label: c for c in preflight._terasort_checks(settings, path, TERASORT_SOURCE, config)}
    assert checks["TeraSort nt"].status == "warn" and "nt=61" in checks["TeraSort nt"].detail
    assert checks["TeraSort neighborhoods"].status == "ok"
    assert "64 of 64 double-sided contacts reach 10" in checks["TeraSort neighborhoods"].detail
    config.write_text("mode: bounded\nnt: 41\nsame_face_min_channels: 32\n", encoding="utf-8")
    monkeypatch.setattr(preflight, "_xml_metadata_from_path", lambda path: (20000.0, 64))
    checks = {c.label: c for c in preflight._terasort_checks(settings, path, TERASORT_SOURCE, config)}
    assert checks["TeraSort nt"].status == "ok"
    assert checks["TeraSort neighborhoods"].status == "error"
    config.write_text("mode: kilosort4\nks4_backend: cublas\nks4_settings: {n_templates: 6}\n", encoding="utf-8")
    checks = {c.label: c for c in preflight._terasort_checks(settings, path, TERASORT_SOURCE, config)}
    assert checks["TeraSort geometry"].status == "warn" and "cuBLAS" in checks["TeraSort geometry"].detail
