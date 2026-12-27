import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from src.execution.session import _legacy_preprocess_result, preprocess_output_inventory, validate_output_inventory
from src.execution.worker import _preprocess_result_from_dict
from src.preprocess.astersort import exports, prepare_import
from src.preprocess.gui.config_model import PipelineGuiSettings
from src.preprocess.gui.run_pipeline import run_pipeline
from src.preprocess.segments import read_segments


def recording(root, *, single=False):
    source = root / "raw/session"
    source.mkdir(parents=True)
    xml = source / "session.xml"
    groups = "".join("<group><channels>" + "".join(
        f"<channel>{c}</channel>" for c in range(i, i+4)
    ) + "</channels></group>" for i in (0, 4))
    xml.write_text("<session><acquisitionSystem><nChannels>8</nChannels><sampleRate>20000</sampleRate>"
                   f"</acquisitionSystem><anatomicalDescription><channelGroups>{groups}</channelGroups>"
                   "</anatomicalDescription></session>")
    rng = np.random.default_rng(1)
    epochs = [("epoch1", 80016)] if single else [("epoch1", 40007), ("epoch2", 40009)]
    for name, n in epochs:
        folder = source / name
        folder.mkdir()
        x = rng.integers(-12, 13, size=(n, 8), dtype=np.int16)
        for t in range(200, n-50, 400):
            x[t-1:t+2, 2] += [-200, -700, -300]
            x[t-1:t+2, 6] += [-100, -500, -100]
        x.tofile(folder / "amplifier.dat")
        np.arange(n, dtype=np.int32).tofile(folder / "time.dat")
    settings = PipelineGuiSettings(basepath=str(source), local_root=str(root / "local"), xml_path=str(xml))
    p = settings.preprocess
    p.probe_assignments = [{"type": "linear", "groups": [i], "x_offset": 200*i} for i in range(2)]
    p.digital_inputs = p.state_score = p.do_preprocess = p.run_sorter = p.save_concatenated_dat = False
    p.preprocess_worker_count = 1
    return PipelineGuiSettings.from_json(settings.to_json())


def export(root, info, probe=1, *, physical=True):
    folder = root / "run" / ("all" if not probe else f"probe_{probe}")
    folder.mkdir(parents=True)
    ids = [probe] if probe else [1, 2]
    (folder / "native_sorting.toml").write_text(
        f'algorithm = "AsterSort"\nproducer_version = "0.25.1"\nsample_rate_hz = 20000\nselected_probe_ids = {ids}\n')
    if physical:
        with (folder / "native_sorting.toml").open("a") as stream:
            stream.write(f"interaction_groups = {[p for p in ids for _ in range(4)]}\n")
    paths = [s["path"] for s in info["segments"]]
    (folder / "params.py").write_text(
        f"n_channels_dat = 8\ndtype = 'int16'\nsample_rate = 20000\noffset = 0\ndat_path = {paths!r}\n")
    np.save(folder / "channel_map.npy", [4*(p-1)+c for p in ids for c in (3, 1, 0, 2)])
    samples = np.r_[100, 101, 101, 104, np.arange(200, 40000, 400), 40006, 40007,
                    40007 + np.arange(200, 40000, 400), 79999]
    labels = np.full(len(samples), 42, dtype=np.int32)
    labels[-2:] = [7, 9]
    np.save(folder / "spike_times.npy", samples)
    np.save(folder / "spike_clusters.npy", labels)
    # Native detection channels are source DAT columns, not channel_map row numbers.
    detection = np.full(len(labels), 2 if probe == 1 else 6, dtype="<i4")
    detection[:4] = [2, 3, 2, 3] if probe == 1 else [6, 7, 6, 7]
    np.save(folder / "spike_detection_channels.npy", detection)
    np.save(folder / "amplitudes.npy", np.arange(len(labels), dtype=np.float32))
    (folder / "cluster_group.tsv").write_text("cluster_id\tgroup\n42\tgood\n7\tmua\n9\tunclassified\n")
    return folder


def report(run, folders, chanmap):
    text = f"effective_chanmap = {json.dumps(str(chanmap))}\n"
    for folder in folders:
        ids = [1, 2] if folder.name == "all" else [int(folder.name[6:])]
        text += f"[[results]]\noutput_directory = {json.dumps(str(folder))}\nselected_probe_ids = {ids}\n"
    (run / "sorting_run.toml").write_text(text)


def manual(folder, *, cross=None, phase=True):
    directory = folder / "curation_recordings"
    directory.mkdir()
    (folder / "merge").mkdir()
    basis = folder / "merge/pca.npy"
    np.save(basis, np.eye(6, 61, dtype=np.float32))
    np.save(folder / "templates.npy", np.ones((3, 61, 4), dtype=np.float32))
    labels = np.load(folder / "spike_clusters.npy")
    np.save(folder / "pc_features.npy", np.ones((len(labels), 6, 4), dtype=np.float32))
    deltas = np.zeros(np.count_nonzero(labels == 42), dtype="<i8")
    deltas[:4] = [2, -1, 1, -2]
    np.save(folder / "pc_feature_ind.npy", np.tile(np.arange(4, dtype="<u4"), (3, 1)))
    if cross is not None:
        times = np.load(folder / "spike_times.npy")[labels == 42]
        deltas[times == 40006] = cross
    from src.phy_metadata import read_phy_params
    names = {"params": "params.py", "spike_samples": "spike_times.npy", "amplitudes": "amplitudes.npy",
             "spike_attribute/detection_channels": "spike_detection_channels.npy",
             "channel_map": "channel_map.npy", "templates": "templates.npy",
             "pc_features": "pc_features.npy", "pc_channels": "pc_feature_ind.npy"}
    names.update({f"raw_recording/{i}": path for i, path in enumerate(read_phy_params(folder)["dat_path"])})
    if (folder / "retained_zarr.toml").exists():
        names.update({"retained_zarr/sidecar": "retained_zarr.toml",
                      "retained_zarr/manifest": "data.zarr/astersort.complete",
                      "retained_zarr/metadata": "data.zarr/zarr.json"})
    refs = {}
    for role, name in names.items():
        path = folder / name
        ref = dict(path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
        if path.suffix == ".npy":
            array = np.load(path)
            ref.update(shape=list(array.shape), dtype=array.dtype.str)
        refs[role] = ref
    assignment = hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest()
    fields = [assignment, hashlib.sha256(basis.read_bytes()).hexdigest(), refs]
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode())
    digest.update(np.array([42, len(deltas)], dtype="<i8").tobytes() + deltas.tobytes())
    state = dict(schema_version=2, sources=refs, assignment_sha256_i8=assignment, curated=[42],
                 metadata=dict(group={42: "good", 7: "mua", 9: "unclassified"}),
                 native_context=dict(manual_phase=dict(sha256=digest.hexdigest()),
                                     label_origins={42: dict(source="human", group="good")}))
    state["order"] = np.unique(labels).tolist()
    state["metadata"]["group"] = {int(k): v for k, v in (line.split("\t") for line in
                                    (folder / "cluster_group.tsv").read_text().splitlines()[1:])}
    if not phase:
        state["native_context"].pop("manual_phase")
    (directory / "review_order.json").write_text(json.dumps(state))
    if not phase:
        return
    archive = directory / "phase_offsets.npz"
    np.savez(archive, binding=digest.hexdigest(), **{"42": deltas})
    return archive


def fixture(root):
    settings = recording(root)
    run_pipeline(settings, "all")
    base = settings.local_output_dir
    info = read_segments(base, require_omitted=True)
    first = export(root, info)
    second = export(root, info, 2)
    report(first.parent, [first, second], base / "chanMap.mat")
    archive = manual(second)
    output = root / "handoff.mat"
    prepare_import(base, exports(first.parent), output)
    return settings, first, second, archive, output


def test_segmented_import(tmp_path, monkeypatch):
    from src.preprocess import pipeline

    writer = pipeline.write_concatenated_dat
    monkeypatch.setattr(pipeline, "write_concatenated_dat", lambda **kwargs: pytest.fail("DAT write"))
    settings, first, second, archive, output = fixture(tmp_path)
    base = settings.local_output_dir
    assert not (base / "session.dat").exists() and not (base / "session_raw.dat").exists()
    previous, _ = _legacy_preprocess_result(base, settings)
    result = _preprocess_result_from_dict(previous)
    assert result.dat_path is None and result.subsession_sample_counts == [40007, 40009]
    inventory = preprocess_output_inventory(result, settings.to_preprocess_config())
    validate_output_inventory(inventory, label="test")
    spikes = loadmat(output, simplify_cells=True)["spikes"]
    assert spikes["cluID"].tolist() == [42, 42]
    assert spikes["UID"].tolist() == [1, 2]
    assert spikes["maxWaveformCh1"].tolist() == [3, 7]
    assert spikes["asterSortCurated"].tolist() == [0, 1]
    for i, folder in enumerate((first, second)):
        ts = np.load(folder / "spike_times.npy")[:-2]
        if i:
            ts[:4] = [102, 100, 102, 102]
        order = np.argsort(ts, kind="stable")
        np.testing.assert_array_equal(spikes["ts"][i], ts[order])
        np.testing.assert_array_equal(spikes["times"][i], ts[order] / 20000.)
        np.testing.assert_array_equal(spikes["amplitudes"][i], order)
        np.testing.assert_array_equal(spikes["ids"][i], order+1)
        np.testing.assert_array_equal(spikes["asterSortDetectionColumns"][i],
                                      np.load(folder / "spike_detection_channels.npy")[order])
        assert spikes["total"][i] == len(ts)
        assert spikes["waveformCount"][i] == len(ts)-2
    combined = export(tmp_path / "combined", read_segments(base), 0)
    report(combined.parent, [combined], base / "chanMap.mat")
    output = tmp_path / "combined.mat"
    prepare_import(base, [combined], output)
    good = loadmat(output, simplify_cells=True)["spikes"]
    # Probe 1 has the stronger synchronous signal. This unit was detected on probe 2.
    assert np.ptp(good["filtWaveform_all"][2]) > np.ptp(good["filtWaveform_all"][6])
    assert good["asterSortProbeID"] == 2 and good["maxWaveformCh1"] == 7
    assert set(good["maxWaveform_all"]) == {5, 6, 7, 8}
    output = tmp_path / "other.mat"
    prepare_import(base, [combined], output, ["mua", "unclassified"])
    selected = loadmat(output, simplify_cells=True)["spikes"]
    assert selected["cluID"].tolist() == [7, 9]
    assert selected["waveformPadded"].tolist() == [0, 1]
    detections = combined / "spike_detection_channels.npy"
    delta = np.load(detections)
    delta[0] = 2
    np.save(detections, delta)
    with pytest.raises(ValueError, match="cluster 42: detections span"):
        prepare_import(base, [combined], output)
    original_is_file = Path.is_file
    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_file", lambda path: path != detections and original_is_file(path))
        with pytest.raises(ValueError, match="missing spike_detection_channels"):
            prepare_import(base, [combined], output)
    with pytest.raises(ValueError, match="each probe once"):
        prepare_import(base, [combined, second], output)
    with np.load(archive) as saved:
        offsets = saved["42"]
    np.savez(archive, binding="stale", **{"42": offsets})
    with pytest.raises(ValueError, match="Stale phase"):
        prepare_import(base, [second], output)
    params = first / "params.py"
    params.write_text(params.read_text().replace("20000", "30000"))
    with pytest.raises(ValueError, match="rate"):
        prepare_import(base, [first], output)
    stale = base / "session.mono_res.cellinfo.mat"
    stale.write_bytes(b"existing")
    with pytest.raises(ValueError, match="left untouched"):
        prepare_import(base, [first], output)
    assert stale.read_bytes() == b"existing"
    monkeypatch.setattr(pipeline, "write_concatenated_dat", writer)
    settings.local_root = str(tmp_path / "normal")
    settings.preprocess.save_concatenated_dat = True
    run_pipeline(settings, "preprocess")
    normal = settings.local_output_dir
    assert (normal / "session.dat").stat().st_size == 80016*16
    assert (base / "session.lfp").read_bytes() == (normal / "session.lfp").read_bytes()
    assert read_segments(normal) == read_segments(base)
    settings.preprocess.save_concatenated_dat = False
    settings.preprocess.overwrite = True
    with pytest.raises(ValueError, match="Existing DAT"):
        run_pipeline(settings, "all")
    assert (normal / "session.dat").stat().st_size == 80016*16


def test_gui_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.preprocess.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        settings = recording(tmp_path)
        settings.postprocess.astersort_labels = ["good", "mua"]
        window._apply_settings(settings)
        loaded = PipelineGuiSettings.from_json(window._collect_settings().to_json())
        assert loaded.postprocess.astersort_labels == ["good", "mua"]
        assert not loaded.to_preprocess_config().save_concatenated_dat
        assert loaded.to_preprocess_config().sorter is None
        assert PipelineGuiSettings.from_json("{}").preprocess.save_concatenated_dat
        folder = export(tmp_path, {"segments": []})
        report(folder.parent, [folder], tmp_path / "chanMap.mat")
        sibling = folder.with_name(folder.name + "_spi")
        sibling.mkdir()
        (sibling / "params.py").touch()
        window._set_cell_explorer_sorting_folders([str(folder.parent), str(folder)])
        assert window._resolve_cell_explorer_sorting_dirs(settings) == [folder]
        window._set_cell_explorer_sorting_folders([str(sibling)])
        assert window._resolve_cell_explorer_sorting_dirs(settings) == [sibling]
    finally:
        window.deleteLater()
        app.processEvents()


def test_source_receipts_and_resume(tmp_path):
    from src.execution.session import _revalidate_previous_outputs, stage_fingerprints
    from src.execution.worker import StageName

    settings = recording(tmp_path)
    config = settings.preprocess
    analysis = {"settings": json.loads(settings.to_json())}
    segmented = stage_fingerprints(analysis)
    analysis["settings"]["preprocess"]["save_concatenated_dat"] = True
    normal = stage_fingerprints(analysis)
    del analysis["settings"]["preprocess"]["save_concatenated_dat"]
    assert stage_fingerprints(analysis) == normal
    assert normal["preprocess"] != segmented["preprocess"]
    for attr in ("save_raw", "run_sorter"):
        setattr(config, attr, True)
        with pytest.raises(ValueError, match="Disable Run sorter"):
            run_pipeline(settings, "all")
        assert not settings.local_output_dir.exists()
        setattr(config, attr, False)

    config.make_lfp = False
    run_pipeline(settings, "preprocess")
    base = settings.local_output_dir
    previous, _ = _legacy_preprocess_result(base, settings)
    result = _preprocess_result_from_dict(previous)
    inventory = preprocess_output_inventory(result, settings.to_preprocess_config())
    completed = {"outputs": {"preprocess_result": previous, "output_inventory": inventory}}
    assert _revalidate_previous_outputs(StageName.PREPROCESS, completed)
    info = read_segments(base)
    folder = export(tmp_path, info)
    paths = [s["path"] for s in info["segments"]]
    table = dict(n_channels_dat=8, sample_rate_hz=20000, byte_order="little", dtype="int16",
                 paths=paths, calibration=dict(gain_to_uv=0.195, offset_to_uv=0))
    segments = [dict(path=s["path"], start_sample=s["start"], stop_sample=s["stop"],
                     file_bytes=Path(s["path"]).stat().st_size, mtime_ns=s["mtime_ns"])
                for s in info["segments"]]

    def receipts():
        selected = dict(input=table, segments=segments)
        encoded = json.dumps(selected, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        (folder.parent / "selected_input.json").write_text(encoded, encoding="utf-8")
        sample_map = dict(table, segments=segments, n_samples=80016, sample_axis="zero_based_half_open",
                          selection_sha256=hashlib.sha256(encoded.encode()).hexdigest())
        (folder.parent / "source_segments.json").write_text(json.dumps(sample_map))

    receipts()
    retained_stream(folder, "zarr")
    output = tmp_path / "import.mat"
    prepare_import(base, [folder], output)
    table["calibration"]["gain_to_uv"] = 0.5
    receipts()
    with pytest.raises(ValueError, match="gain"):
        prepare_import(base, [folder], output)
    table["calibration"]["gain_to_uv"] = 0.195
    segments.reverse()
    receipts()
    with pytest.raises(ValueError, match="order"):
        prepare_import(base, [folder], output)
    segments.reverse()
    receipts()
    np.save(folder / "channel_map.npy", [7, 6, 5, 4])
    with pytest.raises(ValueError, match="Probe mapping"):
        prepare_import(base, [folder], output)
    np.save(folder / "channel_map.npy", [1, 9])
    with pytest.raises(ValueError, match="columns"):
        prepare_import(base, [folder], output)
    merge_file = base / "session.MergePoints.events.mat"
    merge = loadmat(merge_file, simplify_cells=True)["MergePoints"]
    merge["timestamps_samples"][0, 1] += 1
    savemat(merge_file, {"MergePoints": merge})
    with pytest.raises(ValueError, match="MergePoints"):
        _revalidate_previous_outputs(StageName.PREPROCESS, completed)
    assert _legacy_preprocess_result(base, settings) is None
    with pytest.raises(ValueError, match="MergePoints"):
        prepare_import(base, [folder], output)


def test_persistent_worker(tmp_path):
    from src.execution.controller import create_run
    from src.execution.models import BackendName, StageName
    from src.execution.session import _revalidate_previous_outputs
    from src.execution.store import RunStore
    from src.execution.worker import _run_preprocess

    settings = recording(tmp_path)
    settings.execution.workspace = str(tmp_path / "workspace")
    settings.execution.requested_backend = "local"
    settings.execution.preprocess.cpus = 1
    execution = settings.execution.to_execution_config(resolved_backend=BackendName.LOCAL)
    store = RunStore(create_run(settings=settings, execution=execution, mode="all"))
    assert store.load_run()["enabled_stages"] == ["preprocess"]
    spec = store.load_attempt_spec(StageName.PREPROCESS, 1)
    outputs = _run_preprocess(store, spec)
    assert outputs["preprocess_result"]["dat_path"] is None
    assert _revalidate_previous_outputs(StageName.PREPROCESS, {"outputs": outputs})
    assert not (settings.local_output_dir / "session.dat").exists()


def test_manual_partition_uses_export_rows(tmp_path):
    from src.preprocess.astersort import _units

    info = {"rate": 20000, "channels": 8,
            "segments": [dict(path=str(tmp_path / "input.dat"), width=8, columns=list(range(8)), stop=80016)]}
    (tmp_path / "input.dat").touch()
    folder = export(tmp_path, info)
    assignments = np.load(folder / "spike_clusters.npy")
    # A saved split leaves non-contiguous first-unit membership. The merged
    # unit's offsets belong to its surviving rows, independent of time rank.
    assignments[[1, 7, 9]] = 7
    np.save(folder / "spike_clusters.npy", assignments)
    archive = manual(folder)
    _, units = _units(folder, info, {"probe_ids": [1]*4+[2]*4}, ["good"])
    rows = np.flatnonzero(assignments == 42)
    with np.load(archive) as saved:
        expected = np.load(folder / "spike_times.npy")[rows] + saved["42"]
    rank = np.argsort(expected, kind="stable")
    np.testing.assert_array_equal(units[0]["ts"].ravel(), expected[rank])
    np.testing.assert_array_equal(units[0]["ids"].ravel(), rows[rank]+1)
    assignments[1] = 42
    np.save(folder / "spike_clusters.npy", assignments)
    with pytest.raises(ValueError, match="Stale AsterSort assignments"):
        _units(folder, info, {"probe_ids": [1]*4+[2]*4}, ["good"])


def test_gui_anatomy_and_mode_conflict(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.preprocess.gui.app import MainWindow

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    settings = recording(tmp_path)
    run_pipeline(settings, "preprocess")
    base = settings.local_output_dir
    folder = export(tmp_path, read_segments(base))
    csv = base / "anatomical_map.csv"
    csv.write_text("Old,Other\n")
    window = MainWindow()
    try:
        window._apply_settings(settings)
        assert window._aster_sort_anatomy(settings) == {1: "Old", 5: "Other"}
        latest = tmp_path / "latest.csv"
        latest.write_text(",,\n,,\nCA1,OFC\n")
        monkeypatch.setattr("src.preprocess.gui.app.QFileDialog.getOpenFileName",
                            lambda *args: (str(latest), ""))
        window._load_anatomical_map()
        regions = window._aster_sort_anatomy(settings)
        assert regions == {3: "CA1", 7: "OFC"}
        output = tmp_path / "handoff.mat"
        prepare_import(base, [folder], output, channel_regions=regions)
        labels = loadmat(output, simplify_cells=True)["channelRegions"]
        assert labels[2] == "CA1" and labels[6] == "OFC"
        assert csv.read_text() == "Old,Other\n"
        latest.write_text(",\n")
        window._load_anatomical_map()
        assert window._aster_sort_anatomy(settings) == {}
        changed = {k: v for k, v in loadmat(base / "chanMap.mat").items() if not k.startswith("_")}
        changed["xcoords"][0] += 10
        settings.chanmap_path = str(tmp_path / "changed.mat")
        savemat(settings.chanmap_path, changed)
        with pytest.raises(ValueError, match="geometry differs"):
            window._aster_sort_anatomy(settings)
    finally:
        window.deleteLater()
        app.processEvents()
    settings.preprocess.save_concatenated_dat = True
    settings.preprocess.overwrite = False
    session = base / "session.session.mat"
    original = session.read_bytes()
    with pytest.raises(ValueError, match="without a DAT"):
        run_pipeline(settings, "preprocess")
    assert session.read_bytes() == original
    assert not (base / "session.dat").exists()
    assert read_segments(base, require_omitted=True)


def retained_stream(folder, kind, *, grouping="metadata", proof_present=True):
    from src.phy_metadata import read_phy_params
    params = folder / "params.py"
    originals = read_phy_params(folder)["dat_path"]
    if kind == "zarr":
        data = folder / "data.zarr"
        data.mkdir()
        (data / "astersort.complete").touch()
        (data / "zarr.json").write_text("{}")
        (folder / "retained_zarr.toml").write_text(
            f'path = {json.dumps(str(data))}\nsamples = 80016\nchannels = 8\ndtype = "int16"\nsample_rate_hz = 20000\n')
        storage = "dat_path = []\nastersort_retained_format = 'zarr'\n"
    else:
        data = folder / "retained.dat"
        data.write_bytes(bytes(80016*16))
        storage = f"dat_path = {[str(data)]!r}\n"
    def identity(path):
        stat = Path(path).stat()
        sec, ns = divmod(stat.st_mtime_ns, 10**9)
        return (f"path = {json.dumps(str(path))}\nbytes = {stat.st_size}\n"
                f"modified_seconds = {sec}\nmodified_nanoseconds = {ns}\n")

    params.write_text("n_channels_dat = 8\ndtype = 'int16'\nsample_rate = 20000\noffset = 0\n" + storage)
    if not proof_present:
        return
    proof = folder.parent / "preprocessing/retained_recording.toml"
    proof.parent.mkdir()
    payload = data / "astersort.complete" if kind == "zarr" else data
    columns = [5, 0, 6, 1, 7, 2, 4, 3]
    groups = [[1 + c//4, 9] if grouping == "metadata" else [0, 0] for c in columns]
    fmt = "zarr" if kind == "zarr" else "recording"
    proof.write_text(f'format = "astersort_upstream_{fmt}_1"\nsamples = 80016\nretained_dtype = "int16"\n'
                     + "[source]\n" + identity(originals[0])
                     + "".join("[[additional_sources]]\n" + identity(p) for p in originals[1:])
                     + "[retained]\n" + identity(payload)
                     + f'[preprocessing]\ngrouping = "{grouping}"\n[geometry]\ncolumns = {columns}\ngroups = {groups}\n')


def configuration(folder, paths):
    (folder.parent / "configuration.toml").write_text(
        f'[input]\npaths = {json.dumps(paths)}\nn_channels_dat = 8\nsample_rate_hz = 20000\n'
        'byte_order = "little"\ndtype = "int16"\n')


def processed(root):
    settings = recording(root)
    settings.preprocess.make_lfp = False
    run_pipeline(settings, "preprocess")
    return settings.local_output_dir


def test_phase_boundaries(tmp_path):
    base = processed(tmp_path)
    from src.preprocess.gui.config_model import resolve_existing_session_settings
    resume = PipelineGuiSettings(basepath=str(base))
    assert resolve_existing_session_settings(resume) and resume.local_output_dir == base
    info = read_segments(base)
    for kind in ("dat", "zarr", "original", "outside", "only"):
        folder = export(tmp_path / kind, info)
        configuration(folder, [s["path"] for s in info["segments"]])
        if kind != "original":
            retained_stream(folder, "zarr" if kind == "zarr" else "dat")
        if kind in ("outside", "only"):
            samples = np.load(folder / "spike_times.npy")
            samples[:-2] = 40006
            if kind == "outside":
                samples[1] = 0
            np.save(folder / "spike_times.npy", samples)
        manual(folder, cross=2)
        output = folder.parent / "output.mat"
        if kind in ("original", "outside"):
            with pytest.raises(ValueError, match="Phase offset"):
                prepare_import(base, [folder], output, ["mua"])
            assert not output.exists()
            continue
        prepare_import(base, [folder], folder.parent / "mua.mat", ["mua"])
        if kind == "only":
            with pytest.raises(ValueError, match="All waveform centers"):
                prepare_import(base, [folder], output)
            assert not output.exists()
            continue
        prepare_import(base, [folder], output)
        spikes = loadmat(output, simplify_cells=True)["spikes"]
        cross = spikes["asterSortCrossedBoundary"].astype(bool)
        assert cross.sum() == 1 and spikes["ts"][cross].item() == 40008
        assert spikes["asterSortOriginalSegment"][cross].item() == 1
        assert spikes["ids"][cross].item() == 105 and spikes["total"] == 205
        assert spikes["waveformCount"] == 203


def test_selection_and_binding(tmp_path):
    from src.preprocess.astersort import _units
    base = processed(tmp_path)
    info = read_segments(base)
    folder = export(tmp_path, info)
    labels = np.load(folder / "spike_clusters.npy")
    labels[[0, 2]] = 17
    np.save(folder / "spike_clusters.npy", labels)
    (folder / "cluster_group.tsv").write_text("cluster_id\tgroup\n42\tgood\n7\tunsorted\n9\t\n17\tunclassified\n")
    manual(folder, phase=False)
    geometry = {"probe_ids": [1]*4+[2]*4}
    _, units = _units(folder, info, geometry, ["unclassified"])
    assert [u["asterSortLabel"] for u in units] == ["unsorted", "", "unclassified"]
    assert [u["total"] for u in units] == [1, 1, 2]
    assert [u["cluID"] for u in _units(folder, info, geometry, ["good"])[1]] == [42]
    output = tmp_path / "labels.mat"
    prepare_import(base, [folder], output, ["unclassified"])
    assert loadmat(output, simplify_cells=True)["spikes"]["cluID"].tolist() == [7, 9, 17]
    pending = folder / "curation_recordings/session/pending_save.json"
    pending.parent.mkdir()
    pending.write_text('{"status":"staging"}')
    with pytest.raises(ValueError, match="pending_save"):
        prepare_import(base, [folder], tmp_path / "pending.mat")
    for name in ("spike_times", "spike_detection_channels"):
        altered = export(tmp_path / name, info)
        manual(altered, phase=False)
        file = altered / (name + ".npy")
        values = np.load(file)
        values[0] += 1
        np.save(file, values)
        import os
        os.utime(file, ns=(file.stat().st_atime_ns, file.stat().st_mtime_ns - 10**9))
        with pytest.raises(ValueError, match="Changed AsterSort review source"):
            prepare_import(base, [altered], tmp_path / "changed.mat")
    assert not (tmp_path / "changed.mat").exists()
    raw = export(tmp_path / "raw", info)
    configuration(raw, [s["path"] for s in info["segments"]])
    retained_stream(raw, "dat")
    other = raw / "different.dat"
    other.write_bytes(bytes(80016*16))
    params = raw / "params.py"
    params.write_text(params.read_text().replace("retained.dat", "different.dat"))
    with pytest.raises(ValueError, match="Retained recording source mismatch"):
        prepare_import(base, [raw], tmp_path / "changed.mat")


def test_mat_size():
    from src.preprocess.astersort import _check_handoff_size
    # Virtual views only, no allocation proportional to the spike count.
    limit = (2**31 - 65536 - 16384 - 8*(4*24*8 + 10*16 + 2*24 + 2*8)) // 8
    _check_handoff_size([dict(ts=np.broadcast_to(0, (limit-1,)))], 8, 20000)
    with pytest.raises(ValueError, match="MAT v5"):
        _check_handoff_size([dict(ts=np.broadcast_to(0, (limit,)))], 8, 20000)


def test_contacts_and_paths(tmp_path, monkeypatch):
    import os
    from src.preprocess.astersort import _same_inputs

    base = processed(tmp_path)
    info = read_segments(base)
    folder = export(tmp_path, info, 0)
    layout = loadmat(base / "chanMap.mat", simplify_cells=True)
    columns = np.load(folder / "channel_map.npy")
    xy = np.column_stack([layout["xcoords"], layout["ycoords"]])[columns].astype("<f4")
    np.save(folder / "channel_positions.npy", xy)
    effective = tmp_path / "effective.mat"
    savemat(effective, {k: v for k, v in layout.items() if not k.startswith("_")})
    report(folder.parent, [folder], effective)
    paths = [s["path"] for s in info["segments"]]
    extended = ["\\\\?\\" + path for path in paths] if os.name == "nt" else paths
    configuration(folder, extended)
    prepare_import(base, exports(folder.parent), tmp_path / "ok.mat")
    for wrong in (paths[::-1], [paths[0], paths[0]]):
        configuration(folder, wrong)
        with pytest.raises(ValueError, match="configuration.toml"):
            prepare_import(base, [folder], tmp_path / "wrong.mat")
    configuration(folder, paths)
    with monkeypatch.context() as patch:
        # Avoid network access. Check that both spellings reach the OS identity comparison.
        unc = r"\\server\share\a.dat"
        long_unc = r"\\?\UNC\server\share\a.dat"
        patch.setattr(Path, "samefile", lambda a, b: (a, b) == (Path(long_unc), unc))
        assert _same_inputs([long_unc], [unc])
        assert not _same_inputs([long_unc], [r"\\other\share\a.dat"])
    layout["probe_ids"][[2, 6]] = layout["probe_ids"][[6, 2]]
    savemat(effective, {k: v for k, v in layout.items() if not k.startswith("_")})
    with pytest.raises(ValueError, match="effective_chanmap"):
        prepare_import(base, [folder], tmp_path / "swapped.mat")
    report(folder.parent, [folder], base / "chanMap.mat")
    xy[0, 0] += 1
    np.save(folder / "channel_positions.npy", xy)
    with pytest.raises(ValueError, match="channel_positions"):
        prepare_import(base, [folder], tmp_path / "positions.mat")
    np.save(folder / "channel_positions.npy", np.column_stack([layout["xcoords"], layout["ycoords"]])[columns])
    session_path = base / "session.session.mat"
    session = loadmat(session_path, struct_as_record=False)["session"].item()
    session.channelTags.item().Bad.item().channels = np.array([7])
    savemat(session_path, dict(session=session))
    layout = loadmat(base / "chanMap.mat", simplify_cells=True)
    layout["connected"][7] = 0
    savemat(base / "chanMap.mat", {k: v for k, v in layout.items() if not k.startswith("_")})
    # The independent sorting map still included all channels.
    layout["connected"][7] = 1
    savemat(effective, {k: v for k, v in layout.items() if not k.startswith("_")})
    report(folder.parent, [folder], effective)
    prepare_import(base, [folder], tmp_path / "masked.mat")
    spikes = loadmat(tmp_path / "masked.mat", simplify_cells=True)["spikes"]
    assert set(spikes["asterSortPeakCandidates"]) == {5, 6}
    assert spikes["maxWaveformCh1"] in (5, 6)
    assert np.ptp(spikes["filtWaveform_all"][6]) > spikes["peakVoltage"]
    layout["connected"][4:] = 0
    savemat(base / "chanMap.mat", {k: v for k, v in layout.items() if not k.startswith("_")})
    with pytest.raises(ValueError, match="No usable waveform"):
        prepare_import(base, [folder], tmp_path / "masked_all.mat")


def test_incomplete_gui_and_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.preprocess.gui.app import MainWindow, _cell_explorer_folder_status
    from src.preprocess.gui.preflight import run_preflight

    app = QApplication.instance() or QApplication([])
    settings = recording(tmp_path)
    settings.preprocess.save_raw = True
    assert any(c.label == "Segmented recording" and c.status == "error" for c in run_preflight(settings, "all"))
    with pytest.raises(ValueError, match="Disable Run sorter"):
        run_pipeline(settings, "all")
    settings.preprocess.save_raw = False
    first = export(tmp_path, {"segments": []})
    second = first.with_name("probe_2")
    second.mkdir()
    (second / "params.py").touch()
    window = MainWindow()
    try:
        for path in (first.parent, second):
            window._set_cell_explorer_sorting_folders([str(path)])
            assert "Invalid AsterSort" in _cell_explorer_folder_status(path)
            with pytest.raises(ValueError):
                window._resolve_cell_explorer_sorting_dirs(settings)
        assert exports(first) == [first]
        report(first.parent, [first, second], tmp_path / "map.mat")
        with pytest.raises(ValueError, match="native_sorting.toml"):
            exports(first.parent)
        assert exports(first) == [first]
        report(first.parent, [second], tmp_path / "map.mat")
        with pytest.raises(ValueError, match="Incomplete"):
            exports(first)
        phy = tmp_path / "phy"
        (phy / "sorter_output").mkdir(parents=True)
        (phy / "sorter_output/params.py").touch()
        window._set_cell_explorer_sorting_folders([str(phy)])
        assert _cell_explorer_folder_status(phy) == "ok"
        assert window._resolve_cell_explorer_sorting_dirs(settings) == [phy / "sorter_output"]
    finally:
        window.deleteLater()
        app.processEvents()


def test_source_map_anatomy(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.preprocess.gui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    settings = recording(tmp_path)
    settings.preprocess.make_lfp = False
    run_pipeline(settings, "preprocess")
    base = settings.local_output_dir
    session_path = base / "session.session.mat"
    # Keep nested MATLAB structs (mat_struct round-tripping wraps them in cells).
    session = loadmat(session_path)["session"]
    extra = session["extracellular"].item()
    info = json.loads(extra["recordingSegments"].item().item())
    columns = [0, 2, 3, 4, 6, 7, 8, 9]
    for row in info["segments"]:
        data = np.fromfile(row["path"], dtype="<i2").reshape(-1, 8)
        expanded = np.zeros((len(data), 10), dtype="<i2")
        expanded[:, columns] = data
        path = Path(row["path"]).with_name("continuous.dat")
        expanded.tofile(path)
        row.update(path=str(path), width=10, columns=columns, mtime_ns=path.stat().st_mtime_ns)
    extra["recordingSegments"][0, 0] = json.dumps(info)
    savemat(session_path, dict(session=session))
    current = loadmat(base / "chanMap.mat")
    current.update(chanMap0ind=np.array(columns), chanMap=np.array(columns)+1)
    settings.chanmap_path = str(tmp_path / "acquisition.mat")
    savemat(settings.chanmap_path, {k: v for k, v in current.items() if not k.startswith("_")})
    window = MainWindow()
    try:
        window._apply_settings(settings)
        # Capture labels on the processed map, then switch only the map path.
        assert window._apply_chanmap_file_to_controls(base / "chanMap.mat")
        csv = tmp_path / "regions.csv"
        csv.write_text(",\n,\nCA1,OFC\n")
        monkeypatch.setattr("src.preprocess.gui.app.QFileDialog.getOpenFileName", lambda *a: (str(csv), ""))
        window._load_anatomical_map()
        assert window._channel_regions == {3: "CA1", 7: "OFC"}
        monkeypatch.setattr(window, "_select_open_file", lambda *a: settings.chanmap_path)
        window._browse_chanmap()
        switched = window._collect_settings()
        assert switched.chanmap_path == settings.chanmap_path
        regions = window._aster_sort_anatomy(switched)
        assert regions == {3: "CA1", 7: "OFC"}
        folders = [export(tmp_path, info, probe) for probe in (1, 2)]
        for folder in folders:
            params = folder / "params.py"
            params.write_text(params.read_text().replace("n_channels_dat = 8", "n_channels_dat = 10"))
            for name in ("channel_map.npy", "spike_detection_channels.npy"):
                np.save(folder / name, np.asarray(columns)[np.load(folder / name)])
        manual(folders[1])
        report(folders[0].parent, folders, Path(switched.chanmap_path))
        window._set_cell_explorer_sorting_folders([str(folders[0].parent)])
        output = tmp_path / "handoff.mat"
        prepare_import(base, window._resolve_cell_explorer_sorting_dirs(switched), output, channel_regions=regions)
        saved = loadmat(output, simplify_cells=True)
        assert saved["spikes"]["maxWaveformCh1"].tolist() == [3, 7]
        assert saved["channelRegions"][2] == "CA1" and saved["channelRegions"][6] == "OFC"
        # Labels actually entered in acquisition space still need one conversion.
        raw_xml = tmp_path / "source.xml"
        xml = Path(settings.xml_path).read_text().replace("<nChannels>8", "<nChannels>10")
        for i in reversed(range(len(columns))):
            xml = xml.replace(f"<channel>{i}</channel>", f"<channel>{columns[i]}</channel>")
        raw_xml.write_text(xml)
        window.xml_path.setText(str(raw_xml))
        window._load_anatomical_map()
        assert window._channel_regions == {4: "CA1", 9: "OFC"}
        assert window._aster_sort_anatomy(window._collect_settings()) == regions
        settings.chanmap_path = str(tmp_path / "changed.mat")
        current["xcoords"][1] += 2
        savemat(settings.chanmap_path, {k: v for k, v in current.items() if not k.startswith("_")})
        with pytest.raises(ValueError, match="geometry differs"):
            window._aster_sort_anatomy(settings)
    finally:
        window.deleteLater()
        app.processEvents()


def test_single_segment_gui_import(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from src.preprocess.gui.app import MainWindow
    from src.preprocess.gui.preflight import run_preflight

    app = QApplication.instance() or QApplication([])
    settings = recording(tmp_path, single=True)
    window = MainWindow()
    try:
        window._apply_settings(settings)
        settings = window._collect_settings()
        assert not any(c.label == "Segmented recording" for c in run_preflight(settings, "all"))
        run_pipeline(settings, "all")
        base = settings.local_output_dir
        info = read_segments(base, require_omitted=True)
        assert len(info["segments"]) == 1 and (base / "session.lfp").is_file()
        folder = export(tmp_path, info)
        report(folder.parent, [folder], base / "chanMap.mat")
        (folder.parent / "probe_1.toml").touch()
        window._set_cell_explorer_sorting_folders([str(folder.parent)])
        output = tmp_path / "handoff.mat"
        prepare_import(base, window._resolve_cell_explorer_sorting_dirs(settings), output,
                       window._aster_labels, channel_regions=window._aster_sort_anatomy(settings))
        spikes = loadmat(output, simplify_cells=True)["spikes"]
        assert spikes["total"] == 205 and spikes["maxWaveformCh1"] == 3
        assert np.all(spikes["asterSortOriginalSegment"] == 1)
        (folder.parent / "probe_2.toml").touch()
        with pytest.raises(ValueError, match="Planned probe jobs"):
            window._resolve_cell_explorer_sorting_dirs(settings)
        assert exports(folder) == [folder]
    finally:
        window.deleteLater()
        app.processEvents()


def test_saved_probe_evidence(tmp_path):
    base = processed(tmp_path)
    info = read_segments(base)
    paths = [s["path"] for s in info["segments"]]
    chanmap = base / "chanMap.mat"
    folders = {}
    for name, physical, grouping in (("native", True, "single"), ("metadata", False, "metadata"),
                                     ("unbound", False, "single")):
        folder = export(tmp_path / name, info, 0, physical=physical)
        folders[name] = folder
        # All detections stay on column 6, so swapping its probe could otherwise
        # silently move the entire unit without triggering a mixed-probe error.
        detections = folder / "spike_detection_channels.npy"
        np.save(detections, np.full_like(np.load(detections), 6))
        configuration(folder, paths)
        retained_stream(folder, "zarr", grouping=grouping)
        report(folder.parent, [folder], chanmap)
        output = folder.parent / "handoff.mat"
        if name == "unbound":
            with pytest.raises(ValueError, match="Cannot verify probe identity"):
                prepare_import(base, [folder], output)
            assert not output.exists()
        else:
            prepare_import(base, [folder], output)
            spikes = loadmat(output, simplify_cells=True)["spikes"]
            assert spikes["asterSortProbeID"] == 2 and spikes["maxWaveformCh1"] == 7
    # The session and the effective map refer to one mutable synthetic file.
    layout = loadmat(chanmap, simplify_cells=True)
    layout["probe_ids"][[2, 6]] = layout["probe_ids"][[6, 2]]
    savemat(chanmap, {k: v for k, v in layout.items() if not k.startswith("_")})
    for name, cause in (("native", "interaction_groups"), ("metadata", "retained_recording.toml")):
        folder = folders[name]
        output = folder.parent / "wrong.mat"
        with pytest.raises(ValueError, match=cause):
            prepare_import(base, [folder], output)
        assert not output.exists()


def test_unfinished_zarr_probe(tmp_path):
    base = processed(tmp_path)
    info = read_segments(base)
    for present in (True, False):
        folder = export(tmp_path / str(present), info)
        configuration(folder, [s["path"] for s in info["segments"]])
        retained_stream(folder, "zarr", proof_present=present)
        output = folder.parent / "handoff.mat"
        assert exports(folder) == [folder]
        if present:
            prepare_import(base, [folder], output)
            assert loadmat(output, simplify_cells=True)["spikes"]["total"] == 205
        else:
            with pytest.raises(ValueError, match="retained_recording.toml"):
                prepare_import(base, [folder], output)
            assert not output.exists()
