from __future__ import annotations

import errno
from pathlib import Path
import json
import os

import pytest
import yaml

from src.execution.models import (
    AnalysisConfig,
    BackendName,
    ExecutionConfig,
    RequestedBackend,
    ResourceSpec,
    StageName,
)

from src.preprocess.gui.app import (
    MainWindow,
    _default_output_storage_dir,
    _move_local_output_to_basepath,
    _move_local_output_to_storage,
)
from src.preprocess.gui.config_model import PipelineGuiSettings, load_local_session_resume


def test_move_outputs_can_clean_local_session_folder(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import Mock

    remove = Mock()
    monkeypatch.setattr("src.preprocess.gui.app.shutil.rmtree", remove)
    basepath = tmp_path / "sessionA"
    local_root = tmp_path / "preprocess_tmp"
    local_session = local_root / "sessionA"
    basepath.mkdir()
    local_session.mkdir(parents=True)
    (local_session / "preprocess_run.yaml").write_text(yaml.safe_dump(
        dict(session_output_dir=str(local_session), source_basepath=str(basepath))))
    (local_session / "sessionA.dat").write_bytes(b"dat")
    (local_session / "sessionA.rhd").write_bytes(b"rhd")
    (local_session / "sessionA.xml").write_text("<session />", encoding="utf-8")
    (local_session / "quality_metrics.csv").write_text("cluster_id\n1\n", encoding="utf-8")

    result = _move_local_output_to_basepath(
        PipelineGuiSettings(basepath=str(basepath), local_root=str(local_root)),
        move_dat=False,
        overwrite=False,
        clean_after_move=True,
    )

    assert (basepath / "quality_metrics.csv").exists()
    assert (basepath / "sessionA.xml").read_text(encoding="utf-8") == "<session />"
    remove.assert_any_call(local_session)
    assert local_session.exists()
    assert result["cleaned"] is True
    assert result["clean_after_move"] is True
    assert {item["name"] for item in result["skipped"]} == {
        "sessionA.dat",
        "sessionA.rhd",
    }


def test_multiday_default_storage_creates_named_sibling_of_basepath(
    tmp_path: Path,
) -> None:
    day1 = tmp_path / "storage" / "animal_day1"
    day2 = tmp_path / "storage" / "animal_day2"
    local_root = tmp_path / "preprocess_tmp"
    local_session = local_root / "animal_multiday"
    day1.mkdir(parents=True)
    day2.mkdir()
    local_session.mkdir(parents=True)
    (local_session / "quality_metrics.csv").write_text("cluster_id\n1\n", encoding="utf-8")
    settings = PipelineGuiSettings(
        basepath=str(day1),
        local_root=str(local_root),
        multi_day_enabled=True,
        multi_day_session_paths=[str(day1), str(day2)],
        multi_day_name="animal_multiday",
    )

    expected = tmp_path / "storage" / "animal_multiday"
    assert _default_output_storage_dir(settings) == expected.resolve()

    result = _move_local_output_to_storage(
        settings,
        move_dat=False,
        overwrite=False,
        clean_after_move=False,
    )

    assert (expected / "quality_metrics.csv").exists()
    assert (local_session / "quality_metrics.csv").exists()
    assert result["storage_dir"] == str(expected.resolve())
    assert result["cleaned"] is False


def test_copy_without_local_cleanup_preserves_all_source_items(tmp_path: Path) -> None:
    basepath = tmp_path / "storage" / "session"
    local_root = tmp_path / "local"
    source = local_root / "session"
    basepath.mkdir(parents=True)
    source.mkdir(parents=True)
    (source / "quality_metrics.csv").write_text("cluster_id\n1\n", encoding="utf-8")
    (source / "session.dat").write_bytes(b"dat")
    (source / "session.xml").write_text("<session />", encoding="utf-8")
    (source / "session.rhd").write_bytes(b"rhd")

    _move_local_output_to_storage(
        PipelineGuiSettings(basepath=str(basepath), local_root=str(local_root)),
        move_dat=False,
        overwrite=False,
        clean_after_move=False,
    )

    assert (basepath / "quality_metrics.csv").exists()
    assert (basepath / "session.xml").read_text(encoding="utf-8") == "<session />"
    assert (source / "quality_metrics.csv").exists()
    assert (source / "session.dat").exists()
    assert (source / "session.xml").read_text(encoding="utf-8") == "<session />"
    assert (source / "session.rhd").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits do not describe Windows ACLs")
def test_copy_makes_entire_destination_tree_world_readable_writable(tmp_path: Path) -> None:
    destination = tmp_path / "storage" / "session"
    source = tmp_path / "local" / "session"
    destination.mkdir(parents=True)
    source.mkdir(parents=True)
    existing = destination / "existing.txt"
    existing.write_text("existing", encoding="utf-8")
    copied_dir = source / "results"
    copied_dir.mkdir()
    copied_file = copied_dir / "result.mat"
    copied_file.write_bytes(b"result")

    destination.chmod(0o750)
    existing.chmod(0o600)
    copied_dir.chmod(0o700)
    copied_file.chmod(0o600)

    _move_local_output_to_storage(
        PipelineGuiSettings(basepath=str(destination), local_root=str(source.parent)),
        move_dat=False,
        overwrite=False,
        clean_after_move=False,
    )

    assert destination.stat().st_mode & 0o777 == 0o777
    assert existing.stat().st_mode & 0o666 == 0o666
    assert (destination / "results").stat().st_mode & 0o777 == 0o777
    assert (destination / "results" / "result.mat").stat().st_mode & 0o666 == 0o666


@pytest.mark.parametrize("clean_after_move", [False, True])
def test_move_preserves_existing_destination_session_xml(
    tmp_path: Path, clean_after_move: bool
) -> None:
    destination = tmp_path / "storage" / "session"
    source = tmp_path / "local" / "session"
    destination.mkdir(parents=True)
    source.mkdir(parents=True)
    (destination / "session.xml").write_text("<destination />", encoding="utf-8")
    (source / "session.xml").write_text("<source />", encoding="utf-8")
    (source / "result.mat").write_bytes(b"result")

    result = _move_local_output_to_storage(
        PipelineGuiSettings(basepath=str(destination), local_root=str(source.parent)),
        move_dat=False,
        overwrite=False,
        clean_after_move=clean_after_move,
    )

    assert (destination / "session.xml").read_text(encoding="utf-8") == "<destination />"
    if clean_after_move:
        assert not source.exists()
    else:
        assert (source / "session.xml").read_text(encoding="utf-8") == "<source />"
        assert (source / "result.mat").read_bytes() == b"result"
    assert {item["name"]: item["reason"] for item in result["skipped"]}[
        "session.xml"
    ] == "destination session XML already exists"


def test_move_atomically_preserves_destination_xml_created_during_publication(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "storage" / "session"
    source = tmp_path / "local" / "session"
    destination.mkdir(parents=True)
    source.mkdir(parents=True)
    source_xml = source / "session.xml"
    destination_xml = destination / "session.xml"
    source_xml.write_text("<source />", encoding="utf-8")
    (source / "result.mat").write_bytes(b"result")
    original_link = os.link

    def link_with_late_destination(src, dst, *args, **kwargs):
        if Path(dst) == destination_xml:
            destination_xml.write_text("<late-destination />", encoding="utf-8")
        return original_link(src, dst, *args, **kwargs)

    monkeypatch.setattr("src.preprocess.gui.app.os.link", link_with_late_destination)

    result = _move_local_output_to_storage(
        PipelineGuiSettings(basepath=str(destination), local_root=str(source.parent)),
        move_dat=False,
        overwrite=True,
        clean_after_move=False,
    )

    assert destination_xml.read_text(encoding="utf-8") == "<late-destination />"
    assert source_xml.read_text(encoding="utf-8") == "<source />"
    assert (destination / "result.mat").read_bytes() == b"result"
    assert (source / "result.mat").read_bytes() == b"result"
    assert {item["name"]: item["reason"] for item in result["skipped"]}[
        "session.xml"
    ] == "destination session XML appeared during transfer"
    assert "session.xml" not in {item["name"] for item in result["inventory"]["move"]}


def test_move_rolls_back_xml_when_staged_link_cleanup_fails(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "storage" / "session"
    source = tmp_path / "local" / "session"
    destination.mkdir(parents=True)
    source.mkdir(parents=True)
    source_xml = source / "session.xml"
    source_xml.write_text("<source />", encoding="utf-8")
    original_unlink = Path.unlink
    failed = False

    def unlink_with_staging_failure(path, *args, **kwargs):
        nonlocal failed
        if (
            not failed
            and path.name == "session.xml"
            and ".move-staging-" in path.parent.name
        ):
            failed = True
            raise OSError("injected staged-link cleanup failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink_with_staging_failure)

    with pytest.raises(OSError, match="injected staged-link cleanup failure"):
        _move_local_output_to_storage(
            PipelineGuiSettings(basepath=str(destination), local_root=str(source.parent)),
            move_dat=False,
            overwrite=False,
            clean_after_move=False,
        )

    assert source_xml.read_text(encoding="utf-8") == "<source />"
    assert not (destination / "session.xml").exists()
    assert not list(destination.glob(".session.move-staging-*"))


def test_move_xml_uses_no_clobber_copy_when_hard_links_are_unsupported(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "storage" / "session"
    source = tmp_path / "local" / "session"
    destination.mkdir(parents=True)
    source.mkdir(parents=True)
    (source / "session.xml").write_text("<source />", encoding="utf-8")
    monkeypatch.setattr(
        "src.preprocess.gui.app.os.link",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError(errno.EOPNOTSUPP, "hard links unsupported")
        ),
    )

    _move_local_output_to_storage(
        PipelineGuiSettings(basepath=str(destination), local_root=str(source.parent)),
        move_dat=False,
        overwrite=False,
        clean_after_move=False,
    )

    assert (destination / "session.xml").read_text(encoding="utf-8") == "<source />"
    assert (source / "session.xml").read_text(encoding="utf-8") == "<source />"


def test_explicit_storage_destination_overrides_multiday_default(
    tmp_path: Path,
) -> None:
    day1 = tmp_path / "raw" / "day1"
    day2 = tmp_path / "raw" / "day2"
    local_root = tmp_path / "preprocess_tmp"
    local_session = local_root / "combined"
    custom = tmp_path / "selected-storage"
    day1.mkdir(parents=True)
    day2.mkdir()
    local_session.mkdir(parents=True)
    custom.mkdir()
    (local_session / "result.mat").write_bytes(b"result")
    settings = PipelineGuiSettings(
        basepath=str(day1),
        local_root=str(local_root),
        multi_day_enabled=True,
        multi_day_session_paths=[str(day1), str(day2)],
        multi_day_name="combined",
    )

    result = _move_local_output_to_storage(
        settings,
        destination_dir=custom,
        move_dat=False,
        overwrite=False,
        clean_after_move=False,
    )

    assert (custom / "result.mat").exists()
    assert not (day1.parent / "combined").exists()
    assert result["storage_dir"] == str(custom.resolve())


def test_browse_save_dir_updates_basepath_but_retains_local_move_source(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    basepath = tmp_path / "raw" / "session-a"
    local_root = tmp_path / "preprocess_tmp"
    custom = tmp_path / "selected-storage"
    basepath.mkdir(parents=True)
    custom.mkdir()
    window = MainWindow()
    try:
        window.basepath.setText(str(basepath))
        window.local_root.setText(str(local_root))
        assert window.move_outputs.text() == "Copy outputs to storage"
        assert window.move_clean_local.text() == "Delete local after verified copy"
        assert window.move_clean_local.isChecked() is False
        assert window.move_storage_dir.text() == str(basepath.resolve())
        monkeypatch.setattr(window, "_select_directory", lambda *_args: str(custom))

        window._browse_move_storage_dir()

        assert window.basepath.text() == str(custom.resolve())
        assert window.move_storage_dir.text() == str(custom.resolve())
        assert window._move_source_snapshot == (
            (local_root / "session-a").resolve(),
            "session-a",
        )
    finally:
        window.close()
        application.processEvents()


def test_move_rewrites_recovery_paths_and_copies_custom_destination_metadata(tmp_path: Path) -> None:
    local_root = tmp_path / "local"
    source = local_root / "session"
    destination = tmp_path / "storage"
    source.mkdir(parents=True)
    destination.mkdir()
    (source / "session.dat").write_bytes(b"dat")
    (source / "session.xml").write_text("<session />", encoding="utf-8")
    (source / "session.rhd").write_bytes(b"rhd")
    (tmp_path / "raw").mkdir()
    record = source / "preprocess_run.yaml"
    record.write_text(f"session_output_dir: {source}\nsource_basepath: {tmp_path / 'raw'}\n", encoding="utf-8")
    (source / "sorter_partition_manifest.json").write_text(
        json.dumps({"partitions": [{"output_folder": str(source / "Kilosort4_x")}]}),
        encoding="utf-8",
    )
    sorter_output = source / "Kilosort4_x"
    sorter_output.mkdir()
    payload = b"\x01" * (8 * 1024 * 1024 + 17)
    (sorter_output / "result.bin").write_bytes(payload)
    transfer_bytes = sum(
        path.stat().st_size
        for path in source.rglob("*")
        if path.is_file() and path.name != "session.dat"
    )
    messages: list[str] = []
    settings = PipelineGuiSettings(basepath=str(tmp_path / "raw"), local_root=str(local_root))

    result = _move_local_output_to_storage(
        settings,
        destination_dir=destination,
        source_dir=source,
        source_basename="session",
        move_dat=False,
        overwrite=False,
        clean_after_move=True,
        progress_callback=messages.append,
    )

    assert result["cleaned"] is True
    assert not source.exists()
    assert (destination / "session.xml").exists()
    assert (destination / "session.rhd").exists()
    assert str(destination) in (destination / "preprocess_run.yaml").read_text(encoding="utf-8")
    manifest = json.loads((destination / "sorter_partition_manifest.json").read_text(encoding="utf-8"))
    assert manifest["partitions"][0]["output_folder"] == str(destination / "Kilosort4_x")
    assert (destination / "Kilosort4_x" / "result.bin").read_bytes() == payload
    assert messages[0] == f"[transfer] Starting copy to storage: {source.resolve()} -> {destination.resolve()}"
    assert any(
        message.startswith(f"[transfer] Copying 100.0% ({transfer_bytes:,} / {transfer_bytes:,} bytes)")
        for message in messages
    )
    verification = next(index for index, message in enumerate(messages) if "Verifying storage output" in message)
    cleanup = next(index for index, message in enumerate(messages) if "Deleting verified local output" in message)
    assert verification < cleanup < len(messages) - 1
    assert messages[-1] == f"[transfer] Copy to storage complete: {destination.resolve()}; local output deleted: True"


def test_move_completed_session_resumes_from_custom_named_destination(tmp_path: Path) -> None:
    local_root = tmp_path / "local"
    source = local_root / "temporary-output"
    destination = tmp_path / "storage" / "chosen-folder-name"
    raw = tmp_path / "raw" / "scientific-session"
    external_workspace = tmp_path / "external-run-workspace"
    source.mkdir(parents=True)
    destination.mkdir(parents=True)
    raw.mkdir(parents=True)
    external_workspace.mkdir()
    (source / "scientific-session.dat").write_bytes(b"dat")
    (source / "scientific-session.xml").write_text("<session />", encoding="utf-8")
    (source / "scientific-session.rhd").write_bytes(b"rhd")
    settings = PipelineGuiSettings(basepath=str(raw), local_root=str(local_root))
    analysis = AnalysisConfig.create(json.loads(settings.to_json()))
    execution = ExecutionConfig(
        requested_backend=RequestedBackend.LOCAL,
        resolved_backend=BackendName.LOCAL,
        workspace=str(external_workspace),
        resources={
            StageName.PREPROCESS.value: ResourceSpec(1, 1024, None),
            StageName.SORTING.value: ResourceSpec(1, 1024, None, gpu_count=1),
            StageName.POSTPROCESS.value: ResourceSpec(1, 1024, None),
        },
    )
    (source / "preprocess_run.yaml").write_text(
        yaml.safe_dump(
            {
                "session_output_dir": str(source.resolve()),
                "analysis": analysis.to_dict(),
                "execution": execution.to_dict(),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    _move_local_output_to_storage(
        settings,
        destination_dir=destination,
        source_dir=source,
        source_basename="scientific-session",
        move_dat=False,
        overwrite=False,
        clean_after_move=True,
    )

    recovered = load_local_session_resume(destination)

    assert recovered.settings.basename == "scientific-session"
    assert recovered.settings.existing_session_dir == str(destination.resolve())
    assert recovered.settings.local_output_dir == destination.resolve()
    assert recovered.settings.execution.workspace == str(external_workspace.resolve())


def test_move_rejects_claim_backed_session_without_mutating_either_tree(tmp_path: Path) -> None:
    source = tmp_path / "local" / "session"
    destination = tmp_path / "storage"
    source.mkdir(parents=True)
    destination.mkdir()
    result = source / "result.mat"
    result.write_bytes(b"result")
    claim = source / ".pipeline-active-run.json"
    claim.write_text('{"kind": "run"}', encoding="utf-8")
    settings = PipelineGuiSettings(basepath=str(tmp_path / "raw"), local_root=str(source.parent))

    with pytest.raises(ValueError, match="Cannot move an output folder with .pipeline-active-run.json"):
        _move_local_output_to_storage(
            settings,
            destination_dir=destination,
            source_dir=source,
            source_basename="session",
            move_dat=False,
            overwrite=False,
            clean_after_move=True,
        )

    assert result.read_bytes() == b"result"
    assert claim.exists()
    assert not (destination / "result.mat").exists()


def test_move_failure_keeps_source_and_destination_unchanged(tmp_path: Path, monkeypatch) -> None:
    local_root = tmp_path / "local"
    source = local_root / "session"
    destination = tmp_path / "storage"
    source.mkdir(parents=True)
    destination.mkdir()
    source_file = source / "result.mat"
    source_file.write_bytes(b"result")
    settings = PipelineGuiSettings(basepath=str(destination), local_root=str(local_root))
    (source / "preprocess_run.yaml").write_text(yaml.safe_dump(
        dict(session_output_dir=str(source), source_basepath=str(destination))))

    import src.preprocess.gui.app as app

    real_copy2 = app.shutil.copy2

    def fail_copy(source_path, destination_path, *args, **kwargs):
        if Path(source_path).name == "result.mat":
            raise OSError("injected copy failure")
        return real_copy2(source_path, destination_path, *args, **kwargs)

    monkeypatch.setattr(app.shutil, "copy2", fail_copy)
    with pytest.raises(OSError, match="injected copy failure"):
        _move_local_output_to_storage(
            settings,
            source_dir=source,
            source_basename="session",
            move_dat=False,
            overwrite=False,
            clean_after_move=True,
        )

    assert source_file.read_bytes() == b"result"
    assert not (destination / "result.mat").exists()


def test_move_rejects_equal_size_staging_corruption_before_source_deletion(
    tmp_path: Path, monkeypatch
) -> None:
    local_root = tmp_path / "local"
    source = local_root / "session"
    destination = tmp_path / "storage"
    source.mkdir(parents=True)
    destination.mkdir()
    source_file = source / "result.mat"
    source_file.write_bytes(b"original")
    settings = PipelineGuiSettings(basepath=str(destination), local_root=str(local_root))
    (source / "preprocess_run.yaml").write_text(yaml.safe_dump(
        dict(session_output_dir=str(source), source_basepath=str(destination))))

    import src.preprocess.gui.app as app

    real_copy2 = app.shutil.copy2

    def corrupt_copy(source_path, destination_path, *args, **kwargs):
        result = real_copy2(source_path, destination_path, *args, **kwargs)
        if Path(source_path).name == "result.mat":
            Path(destination_path).write_bytes(b"corrupt!")
        return result

    monkeypatch.setattr(app.shutil, "copy2", corrupt_copy)
    with pytest.raises(IOError, match="Staged transfer validation failed"):
        _move_local_output_to_storage(
            settings,
            source_dir=source,
            source_basename="session",
            move_dat=False,
            overwrite=False,
            clean_after_move=True,
        )

    assert source_file.read_bytes() == b"original"
    assert not (destination / "result.mat").exists()


@pytest.mark.parametrize("failure", [None, "copy", "validation", "cleanup"])
def test_copy_preprocess_artifact_lifecycle(tmp_path: Path, monkeypatch, failure) -> None:
    import src.preprocess.gui.app as app

    source = tmp_path / "local" / "session"
    destination = tmp_path / "storage"
    source.mkdir(parents=True)
    destination.mkdir()
    (source / "result.mat").write_bytes(b"result")
    for root in (source, destination):
        backup = root / ".preprocess-output-backups" / "old"
        backup.mkdir(parents=True)
        (backup / "session.dat").write_bytes(b"old data")
        (root / ".preprocess-output-contract.json").write_text("{}")
    real_copy2 = app.shutil.copy2
    real_rmtree = app.shutil.rmtree

    def copy(source_path, destination_path, *args, **kwargs):
        assert Path(source_path).name == "result.mat"
        if failure == "copy":
            raise OSError("injected copy failure")
        result = real_copy2(source_path, destination_path, *args, **kwargs)
        if failure == "validation":
            Path(destination_path).write_bytes(b"broken")
        return result

    def remove(path, *args, **kwargs):
        if failure == "cleanup" and Path(path).name == ".preprocess-output-backups":
            raise PermissionError("injected cleanup failure")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(app.shutil, "copy2", copy)
    monkeypatch.setattr(app.shutil, "rmtree", remove)
    kwargs = dict(
        source_dir=source, source_basename="session", move_dat=False,
        overwrite=False, clean_after_move=False,
    )
    settings = PipelineGuiSettings(basepath=str(destination))
    if failure:
        message = {
            "copy": "injected copy failure",
            "validation": "Staged transfer validation failed",
            "cleanup": "Destination publication succeeded, but preprocess artifact cleanup failed",
        }[failure]
        with pytest.raises(OSError, match=message):
            _move_local_output_to_storage(settings, **kwargs)
        for root in (source, destination):
            assert (root / ".preprocess-output-backups" / "old" / "session.dat").read_bytes() == b"old data"
            assert (root / ".preprocess-output-contract.json").read_text() == "{}"
        assert (destination / "result.mat").exists() == (failure == "cleanup")
    else:
        result = _move_local_output_to_storage(settings, **kwargs)
        assert (destination / "result.mat").read_bytes() == b"result"
        assert {item["name"] for item in result["moved"]} == {"result.mat"}
        assert not (destination / ".preprocess-output-contract.json").exists()
        for root in (source, destination):
            assert not (root / ".preprocess-output-backups").exists()
    assert (source / ".preprocess-output-contract.json").read_text() == "{}"
    assert (source / "result.mat").read_bytes() == b"result"


def test_copy_artifact_cleanup_does_not_follow_symlinks(tmp_path: Path) -> None:
    source = tmp_path / "session"
    destination = tmp_path / "storage"
    outside = tmp_path / "outside"
    for path in (source, destination, outside):
        path.mkdir()
    (outside / "keep.dat").write_bytes(b"keep")
    (source / "result.mat").write_bytes(b"result")
    for root in (source, destination):
        (root / ".preprocess-output-backups").symlink_to(outside, target_is_directory=True)
    (destination / ".preprocess-output-contract.json").symlink_to(outside / "keep.dat")
    _move_local_output_to_storage(
        PipelineGuiSettings(basepath=str(destination)),
        source_dir=source, source_basename="session", move_dat=False,
        overwrite=False, clean_after_move=False,
    )
    assert (outside / "keep.dat").read_bytes() == b"keep"
    for root in (source, destination):
        assert not (root / ".preprocess-output-backups").is_symlink()
    assert not (destination / ".preprocess-output-contract.json").is_symlink()


def test_recording_never_becomes_disposable_output(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import src.preprocess.gui.app as gui
    from src.preprocess.gui.config_model import resolve_existing_session_settings

    raw = tmp_path / "raw/S"
    work = tmp_path / "work/S"
    other = tmp_path / "other"
    for path in (raw, work, other):
        path.mkdir(parents=True)
    (raw / "epoch").mkdir()
    (raw / "epoch/amplifier.dat").write_bytes(b"original")
    settings = PipelineGuiSettings(basepath=str(raw), local_root=str(work.parent))
    remove = Mock()
    monkeypatch.setattr(gui.shutil, "rmtree", remove)
    monkeypatch.setattr(gui.shutil, "copy2", Mock(side_effect=AssertionError("Unexpected copy")))
    monkeypatch.setattr(gui.os, "replace", Mock(side_effect=AssertionError("Unexpected publish")))
    for name in (None, "S.session.mat", "preprocessSession_manifest.json", "S.dat"):
        if name:
            (raw / name).write_text(json.dumps(dict(basepath=str(raw), local_output_dir=str(raw))))
        assert not resolve_existing_session_settings(settings)
        assert settings.local_output_dir == work
    settings.local_root = str(raw.parent)
    assert any(check.label == "Local output" and check.status == "error"
               for check in gui.run_preflight(settings, "preprocess"))
    with pytest.raises(ValueError, match="overlaps"):
        gui._move_local_output_to_storage(settings, destination_dir=other, move_dat=False,
                                          overwrite=True, clean_after_move=True)
    for folder in (raw, raw.parent, work):
        settings.local_root = str(folder.parent)
        (folder / "preprocess_run.yaml").write_text(yaml.safe_dump(
            dict(session_output_dir=str(folder), source_basepath=str(raw))))
        if folder != work:
            with pytest.raises(ValueError, match="overlaps"):
                gui._delete_verified_output(folder, settings, folder.stat())
    with pytest.raises(ValueError, match="ownership"):
        gui._delete_verified_output(other, settings, other.stat())
    nested = work / "unrelated/experiment/recording"
    nested.mkdir(parents=True)
    (nested / "continuous.dat").touch()
    with pytest.raises(ValueError, match="original recording"):
        gui._delete_verified_output(work, settings, work.stat())
    remove.assert_not_called()
    assert (raw / "epoch/amplifier.dat").read_bytes() == b"original"


def test_resume_and_storage_browse_preserve_original(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    import src.preprocess.gui.app as gui

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    raw, output, destination = tmp_path / "raw/S", tmp_path / "work/renamed", tmp_path / "storage"
    for path in (raw, output, destination):
        path.mkdir(parents=True)
    (raw / "amplifier.dat").touch()
    (output / "preprocess_run.yaml").write_text(yaml.safe_dump(
        dict(session_output_dir=str(output), source_basepath=str(raw))))
    settings = PipelineGuiSettings(basepath=str(raw), existing_session_dir=str(output),
                                   local_root=str(output.parent))
    monkeypatch.setattr(gui, "load_local_session_resume", lambda p: SimpleNamespace(
        settings=settings, run_dir=None, metadata_source="preprocess_run.yaml"))
    window = MainWindow()
    try:
        monkeypatch.setattr(window, "_select_directory", lambda *_: str(output))
        window._browse_local_session_to_resume()
        restored = window._collect_settings()
        assert restored.local_output_dir == output and restored.preprocess_source_path == raw
        monkeypatch.setattr(window, "_select_directory", lambda *_: str(destination))
        window._browse_move_storage_dir()
        window._browse_move_storage_dir()
        assert window.basepath.text() == str(destination)
        assert window._move_original_settings.preprocess_source_path == raw
        assert window._move_original_settings.local_output_dir == output
        remove = Mock()
        monkeypatch.setattr(gui.shutil, "rmtree", remove)
        gui._delete_verified_output(output, window._move_original_settings, output.stat())
        remove.assert_called_once_with(output)
        assert output.exists()
    finally:
        window.deleteLater()
        app.processEvents()
