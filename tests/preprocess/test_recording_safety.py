"""Recording safety at public and non-GUI output boundaries."""

from pathlib import Path
import stat
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.execution.session import _known_preprocess_outputs
from src.postprocess.metafile import PostprocessConfig
from src.postprocess.pipeline import _resolve_analyzer_cache_root
from src.preprocess.gui.config_model import PipelineGuiSettings
from src.preprocess.gui.preflight import run_preflight
from src.preprocess.io import copy_results_to_basepath, resolve_local_output_dir, rezToPhy
from src.preprocess.metafile import PreprocessConfig
from src.preprocess.multiday import prepare_multi_day_basepath
from src.preprocess.sorter_runner import execute_sorting_job


@pytest.fixture(autouse=True)
def forbid_removal(tmp_path, monkeypatch):
    remove = Mock(side_effect=AssertionError("Unexpected deletion or replacement"))
    for op in ("shutil.rmtree", "shutil.move", "os.rename", "os.replace", "os.unlink"):
        monkeypatch.setattr(op, remove)
    yield
    remove.assert_not_called()


def test_api_copy_only_to_new_paths(tmp_path):
    raw, work = tmp_path / "raw", tmp_path / "work"
    raw.mkdir()
    work.mkdir()
    (raw / "digitalin.dat").write_bytes(b"original")
    (work / "digitalin.dat").write_bytes(b"other")
    for source, target in ((raw, tmp_path), (tmp_path, raw), (raw, raw)):
        with pytest.raises(ValueError, match="overlaps"):
            copy_results_to_basepath(local_output_dir=source, basepath=target)
    with pytest.raises(ValueError, match="ownership"):
        copy_results_to_basepath(local_output_dir=raw, basepath=work, delete_local=True)
    with pytest.raises(FileExistsError):
        copy_results_to_basepath(local_output_dir=work, basepath=raw)
    dest = tmp_path / "empty"
    dest.mkdir()
    (work / "sorter").mkdir()
    (work / "sorter/result").write_bytes(b"ok")
    assert copy_results_to_basepath(local_output_dir=work, basepath=dest) == dest
    assert (dest / "sorter/result").read_bytes() == b"ok"
    assert (raw / "digitalin.dat").read_bytes() == b"original"


def test_recording_cannot_be_work_cache_or_sorter_output(tmp_path):
    raw = tmp_path / "S"
    raw.mkdir()
    dat = raw / "recording.dat"
    dat.write_bytes(b"original")
    for folder in (tmp_path, raw, raw / "nested"):
        with pytest.raises(ValueError, match="outside"):
            resolve_local_output_dir(raw, "S", PreprocessConfig(basepath=raw, localpath=folder))
    with pytest.raises(ValueError, match="overlaps"):
        resolve_local_output_dir(raw / "epoch", "S", PreprocessConfig(basepath=raw, localpath=tmp_path))
    with pytest.raises(FileExistsError, match="cache"):
        _resolve_analyzer_cache_root(PostprocessConfig(analyzer_cache_dir=raw), tmp_path / "post")
    with pytest.raises(ValueError, match="overlaps"):
        execute_sorting_job(sorter="kilosort4", dat_path=dat, xml_path=raw / "S.xml",
                            output_folder=raw, sampling_frequency=20000, num_channels=4)
    (raw / ".phy").mkdir()
    with pytest.raises(FileExistsError):
        rezToPhy({}, raw)
    assert dat.read_bytes() == b"original"


def test_multiday_checks_even_unselected_inputs(tmp_path):
    first, second = tmp_path / "day1", tmp_path / "day2"
    first.mkdir()
    second.mkdir()
    settings = PipelineGuiSettings(basepath=str(first), local_root=str(tmp_path / "work"),
                                   multi_day_enabled=True, multi_day_name=second.name,
                                   multi_day_session_paths=[str(first), str(second)])
    assert any(check.label == "Local output" and check.status == "error"
               for check in run_preflight(settings, "preprocess"))
    with pytest.raises(ValueError, match="overlaps"):
        prepare_multi_day_basepath(session_paths=[first, second], name=second.name,
                                   selected_subepoch_paths=[first], local_root=tmp_path / "work")
    assert not list(second.iterdir())


def test_reparse_points_rejected_before_backup_or_copy(tmp_path, monkeypatch):
    linked = tmp_path / "digitalin.dat"
    linked.write_bytes(b"original")
    dest = tmp_path / "dest"
    dest.mkdir()
    original = Path.lstat

    def lstat(path):
        if path == linked:
            return SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="reparse point"):
        _known_preprocess_outputs(tmp_path, "S")
    with pytest.raises(ValueError, match="reparse point"):
        copy_results_to_basepath(local_output_dir=dest, basepath=linked)
    assert linked.read_bytes() == b"original"


@pytest.mark.parametrize("size", [192 * 1024, 192 * 1024 + 1])
def test_bounded_evidence_read_threshold(tmp_path, size):
    import hashlib
    from src.preprocess.transfer import file_evidence

    item = tmp_path / "combined.dat"
    data = (bytes(range(251)) * 800)[:size]
    item.write_bytes(data)
    block = 64 * 1024
    middle = (size - block) // 2
    expected = data if size <= 3 * block else data[:block] + data[middle:middle + block] + data[-block:]
    assert file_evidence(item)["sample_sha256"] == hashlib.sha256(expected).hexdigest()


def test_legacy_producer_detects_same_size_replacement(tmp_path):
    from src.preprocess.io import save_params_and_manifest
    from src.preprocess.metafile import PreprocessResult
    from src.preprocess.transfer import generated_dat, local_receipts

    raw, work = tmp_path / "raw/S", tmp_path / "work/S"
    raw.mkdir(parents=True)
    work.mkdir(parents=True)
    stream, dat = raw / "amplifier.dat", work / "S.dat"
    stream.write_bytes(b"original")
    dat.write_bytes(b"filtered")
    result = PreprocessResult(
        basepath=raw, basename="S", local_output_dir=work, dat_path=dat, lfp_path=None,
        session_mat_path=work / "S.session.mat", mergepoints_mat_path=work / "S.MergePoints.events.mat",
        analog_event_paths=[], digital_event_paths=[], intermediate_dat_paths={},
        n_channels=1, sr=20000, sr_lfp=None, bad_channels_0based=[], bad_channels_1based=[],
        subsession_paths=[stream], subsession_sample_counts=[4],
    )
    save_params_and_manifest(PreprocessConfig(basepath=raw, localpath=work.parent, save_log_mat=False),
                             result, work)
    record = local_receipts(work, raw)
    assert generated_dat(dat, record)
    dat.write_bytes(b"replaced")
    assert not generated_dat(dat, record)


@pytest.mark.parametrize("name", ["S.xml", "S.rhd"])
def test_public_copy_preserves_different_metadata(tmp_path, name):
    raw, work = tmp_path / "raw/S", tmp_path / "work/S"
    for folder, contents in ((raw, b"original"), (work, b"other")):
        folder.mkdir(parents=True)
        (folder / name).write_bytes(contents)
    with pytest.raises(FileExistsError):
        copy_results_to_basepath(local_output_dir=work, basepath=raw)
    assert (raw / name).read_bytes() == b"original"


def test_verified_phy_and_cache_are_reusable(tmp_path, monkeypatch):
    import numpy as np
    from src.preprocess.paths import check_phy_output, preserve_output

    folder = tmp_path / "Kilosort_1"
    folder.mkdir()
    for name in ("spike_times.npy", "spike_clusters.npy", "templates.npy"):
        np.save(folder / name, np.ones((2, 1)))
    (folder / "params.py").write_text("sample_rate = 20000")
    check_phy_output(folder)
    moves = []
    monkeypatch.setattr(Path, "rename", lambda p, dst: moves.append((p, dst)))
    preserved = preserve_output(folder)
    assert moves == [(folder, preserved)]
    assert preserved.parent == folder.parent
    cache = tmp_path / "cache"
    (cache / "split").mkdir(parents=True)
    (cache / "split/pipeline_input_identity.json").write_text('{"identity":"verified"}')
    for overwrite in (False, True):
        config = PostprocessConfig(analyzer_cache_dir=cache, overwrite=overwrite)
        assert _resolve_analyzer_cache_root(config, tmp_path / "post") == cache


@pytest.mark.skipif(not hasattr(stat, "IO_REPARSE_TAG_MOUNT_POINT"), reason="Windows volume tags")
def test_volume_ancestor_does_not_exempt_directory_junctions(tmp_path, monkeypatch):
    import os
    from src.preprocess.paths import reject_links

    parent = tmp_path / "volume"
    parent.mkdir()
    original = Path.lstat

    def lstat(path):
        if path == parent:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                                   st_reparse_tag=stat.IO_REPARSE_TAG_MOUNT_POINT)
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(os, "readlink", lambda p: r"\\?\Volume{00000000-0000-0000-0000-000000000000}" + "\\")
    reject_links(parent / "work")
    with pytest.raises(ValueError, match="reparse"):
        reject_links(parent)
    monkeypatch.setattr(os, "readlink", lambda p: str(tmp_path / "other"))
    with pytest.raises(ValueError, match="reparse"):
        reject_links(parent / "work")
