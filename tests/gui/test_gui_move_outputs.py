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


def test_move_requires_more_than_a_matching_rewritten_receipt(tmp_path: Path, monkeypatch) -> None:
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

    settings = PipelineGuiSettings(basepath=str(basepath), local_root=str(local_root))
    with pytest.raises(ValueError, match="ownership"):
        _move_local_output_to_basepath(settings, move_dat=False, overwrite=False, clean_after_move=True)
    assert not list(basepath.iterdir())
    result = _move_local_output_to_basepath(
        settings,
        move_dat=False,
        overwrite=False,
        clean_after_move=False,
    )

    assert (basepath / "quality_metrics.csv").exists()
    assert (basepath / "sessionA.xml").read_text(encoding="utf-8") == "<session />"
    remove.assert_not_called()
    assert (local_session / "sessionA.dat").read_bytes() == b"dat"
    assert local_session.exists()
    assert result["cleaned"] is False
    assert result["clean_after_move"] is False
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
def test_copy_updates_permissions_only_on_new_items(tmp_path: Path) -> None:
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

    assert destination.stat().st_mode & 0o777 == 0o750
    assert existing.stat().st_mode & 0o777 == 0o600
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

    settings = PipelineGuiSettings(basepath=str(destination), local_root=str(source.parent))
    if clean_after_move:
        with pytest.raises(ValueError, match="ownership"):
            _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=True)
    result = _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=False)
    assert (destination / "session.xml").read_text() == "<destination />"
    assert (source / "session.xml").read_text() == "<source />"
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


def test_move_retains_xml_when_staged_link_cleanup_fails(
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
    assert (destination / "session.xml").read_text() == "<source />"
    assert next(destination.glob(".session.move-staging-*/session.xml")).read_text() == "<source />"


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


def test_browse_save_dir_preserves_basepath_and_local_source(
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

        assert window.basepath.text() == str(basepath)
        assert window.move_clean_local.isEnabled()
        assert window.move_overwrite.isEnabled()
        assert window.move_storage_dir.text() == str(custom.resolve())
        assert window._move_source_snapshot == (
            (local_root / "session-a").resolve(),
            "session-a",
        )
    finally:
        window.close()
        application.processEvents()


def test_copy_rewrites_recovery_paths_and_retains_unselected_metadata(tmp_path: Path) -> None:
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
        if path.is_file() and path.name not in {"session.dat", "session.rhd"}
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
        clean_after_move=False,
        progress_callback=messages.append,
    )

    assert result["cleaned"] is False
    assert (source / "session.dat").read_bytes() == b"dat"
    assert (destination / "session.xml").exists()
    assert not (destination / "session.rhd").exists()
    assert (source / "session.rhd").read_bytes() == b"rhd"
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
    assert verification < len(messages) - 1
    assert messages[-1] == f"[transfer] Copy to storage complete: {destination.resolve()}; local output deleted: False"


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
        clean_after_move=False,
    )

    recovered = load_local_session_resume(destination)

    assert recovered.settings.basename == "scientific-session"
    assert recovered.settings.existing_session_dir == str(destination.resolve())
    assert recovered.settings.local_output_dir == destination.resolve()
    assert recovered.settings.execution.workspace == str(external_workspace.resolve())
    with pytest.raises(ValueError, match="Archive"):
        _move_local_output_to_storage(recovered.settings, destination_dir=source, move_dat=False,
                                      overwrite=False, clean_after_move=True)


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
            clean_after_move=False,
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

    original_open = Path.open

    def fail_copy(path, mode="r", *args, **kwargs):
        if path.name == "result.mat" and mode == "xb":
            raise OSError("injected copy failure")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_copy)
    with pytest.raises(OSError, match="injected copy failure"):
        _move_local_output_to_storage(
            settings,
            source_dir=source,
            source_basename="session",
            move_dat=False,
            overwrite=False,
            clean_after_move=False,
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

    def corrupt_copy(message):
        if "Verifying staged copy: result.mat" in message:
            next(destination.glob(".*.move-staging-*/result.mat")).write_bytes(b"corrupt!")

    with pytest.raises(IOError, match="Staged transfer validation failed"):
        _move_local_output_to_storage(
            settings, progress_callback=corrupt_copy,
            source_dir=source,
            source_basename="session",
            move_dat=False,
            overwrite=False,
            clean_after_move=False,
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
    from unittest.mock import Mock

    def inject(message):
        if failure == "copy" and "Copying item:" in message:
            raise OSError("injected copy failure")
        if failure == "validation" and "Verifying staged copy:" in message:
            next(destination.glob(".*.move-staging-*/result.mat")).write_bytes(b"broken")

    remove = Mock(side_effect=AssertionError("No recursive cleanup allowed"))
    monkeypatch.setattr(app.shutil, "rmtree", remove)
    if failure == "cleanup":
        monkeypatch.setattr(Path, "rmdir", Mock(side_effect=PermissionError("injected cleanup failure")))
    kwargs = dict(
        progress_callback=inject, source_dir=source, source_basename="session", move_dat=False,
        overwrite=False, clean_after_move=False,
    )
    settings = PipelineGuiSettings(basepath=str(destination))
    if failure:
        message = {
            "copy": "injected copy failure",
            "validation": "Staged transfer validation failed",
            "cleanup": "injected cleanup failure",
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
        assert (destination / ".preprocess-output-contract.json").read_text() == "{}"
        for root in (source, destination):
            assert (root / ".preprocess-output-backups/old/session.dat").read_bytes() == b"old data"
    remove.assert_not_called()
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
    with pytest.raises(ValueError, match="linked path"):
        _move_local_output_to_storage(
            PipelineGuiSettings(basepath=str(destination)),
            source_dir=source, source_basename="session", move_dat=False,
            overwrite=False, clean_after_move=False,
        )
    assert (outside / "keep.dat").read_bytes() == b"keep"
    for root in (source, destination):
        assert (root / ".preprocess-output-backups").is_symlink()
    assert (destination / ".preprocess-output-contract.json").is_symlink()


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
        assert window.basepath.text() == str(raw)
        assert window._move_original_settings.preprocess_source_path == raw
        assert window._move_original_settings.local_output_dir == output
        remove = Mock()
        monkeypatch.setattr(gui.shutil, "rmtree", remove)
        with pytest.raises(ValueError, match="ownership"):
            gui._delete_verified_output(output, window._move_original_settings, output.stat())
        remove.assert_not_called()
        assert output.exists()
    finally:
        window.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("name", ["S", "epoch", "digitalin.dat", "S.dat"])
def test_overwrite_cannot_replace_recordings(tmp_path, name, monkeypatch):
    from unittest.mock import Mock

    raw, work = tmp_path / "raw/S", tmp_path / "work/S"
    raw.mkdir(parents=True)
    work.mkdir(parents=True)
    destination = raw.parent if name == "S" else raw
    if name.endswith(".dat"):
        original = raw / name
        (work / name).write_bytes(b"output")
    else:
        original = destination / name / "amplifier.dat"
        original.parent.mkdir(exist_ok=True)
        (work / name).mkdir()
        (work / name / "results.csv").touch()
    original.write_bytes(b"original")
    forbidden = Mock(side_effect=AssertionError("Unexpected replacement or removal"))
    monkeypatch.setattr(os, "replace", forbidden)
    monkeypatch.setattr("shutil.rmtree", forbidden)
    with pytest.raises(FileExistsError, match="Unverified|Cannot"):
        _move_local_output_to_storage(
            PipelineGuiSettings(basepath=str(raw), local_root=str(work.parent)),
            destination_dir=destination, move_dat=True, overwrite=True, clean_after_move=False,
        )
    forbidden.assert_not_called()
    assert original.read_bytes() == b"original"


def test_empty_copy_preserves_recovery_directories(tmp_path):
    raw, work = tmp_path / "raw/S", tmp_path / "work/S"
    for root in (raw, work):
        for name in (".preprocess-output-backups", ".preprocess-output-contract.json"):
            (root / name).mkdir(parents=True)
            (root / name / "recording.rhd").write_bytes(b"original")
    result = _move_local_output_to_storage(
        PipelineGuiSettings(basepath=str(raw), local_root=str(work.parent)),
        move_dat=False, overwrite=False, clean_after_move=False,
    )
    assert not result["moved"]
    assert len(list(tmp_path.rglob("recording.rhd"))) == 4


@pytest.mark.parametrize("event", ["interrupt", "late_conflict", "added", "modified", "missing"])
def test_publication_preserves_source_and_foreign_items(tmp_path, event, monkeypatch):
    from unittest.mock import Mock

    raw, work = tmp_path / "raw/S", tmp_path / "work/S"
    raw.mkdir(parents=True)
    work.mkdir(parents=True)
    (work / "metrics.csv").write_bytes(b"result")
    forbidden = Mock(side_effect=AssertionError("Unexpected removal"))
    monkeypatch.setattr("shutil.rmtree", forbidden)
    monkeypatch.setattr(os, "replace", forbidden)
    dest = raw / "metrics.csv"

    def inject(message):
        if "Publishing to storage:" in message:
            if event == "interrupt":
                raise KeyboardInterrupt
            if event == "late_conflict":
                dest.write_bytes(b"original")
            if event == "added":
                (work / "new.rhd").write_bytes(b"added")
        if "Verifying storage output:" in message:
            if event == "modified":
                dest.write_bytes(b"edited")
            if event == "missing":
                is_file = Path.is_file
                monkeypatch.setattr(Path, "is_file", lambda p: p != dest and is_file(p))

    def copy():
        return _move_local_output_to_storage(
            PipelineGuiSettings(basepath=str(raw), local_root=str(work.parent)),
            move_dat=False, overwrite=True, clean_after_move=False, progress_callback=inject,
        )

    if event == "added":
        assert not copy()["cleaned"]
        assert (work / "new.rhd").read_bytes() == b"added"
    else:
        with pytest.raises(KeyboardInterrupt if event == "interrupt" else OSError):
            copy()
    if event == "late_conflict":
        assert dest.read_bytes() == b"original"
    assert (work / "metrics.csv").read_bytes() == b"result"
    forbidden.assert_not_called()


def test_relocated_archive_never_authorizes_deletion(tmp_path):
    from src.preprocess.gui.config_model import resolve_existing_session_settings

    work, archive = tmp_path / "work/S", tmp_path / "archive/S"
    raw = work.with_name("S_raw")
    for folder in (work, archive, raw):
        folder.mkdir(parents=True)
    (work / "preprocess_run.yaml").write_text(yaml.safe_dump({
        "session_output_dir": str(work), "source_basepath": str(raw),
        "analysis": {"settings": {"basepath": str(raw), "multi_day_session_paths": [str(raw)]}},
    }))
    for name in ("S.dat", "recording_01.rhd", "other.xml"):
        (archive / name).write_bytes(b"original")
    settings = PipelineGuiSettings(basepath=str(raw), local_root=str(work.parent))
    _move_local_output_to_storage(settings, source_dir=work, destination_dir=archive,
                                  move_dat=False, overwrite=False, clean_after_move=False)
    receipt = yaml.safe_load((archive / "preprocess_run.yaml").read_text())
    assert receipt["session_output_dir"] == str(archive)
    assert receipt["source_basepath"] == str(raw)
    assert receipt["analysis"]["settings"]["multi_day_session_paths"] == [str(raw)]
    detected = PipelineGuiSettings(basepath=str(archive), local_root=str(archive.parent))
    assert resolve_existing_session_settings(detected)
    with pytest.raises(ValueError, match="Archive|original recording"):
        _move_local_output_to_storage(detected, destination_dir=tmp_path / "work",
                                      move_dat=False, overwrite=False, clean_after_move=True)
    for name in ("S.dat", "recording_01.rhd", "other.xml"):
        assert (archive / name).read_bytes() == b"original"


def _working_session(tmp_path):
    raw, work = tmp_path / "raw/S", tmp_path / "work/S"
    work.mkdir(parents=True)
    streams = []
    for name in ("epoch1", "epoch2"):
        epoch = raw / name
        epoch.mkdir(parents=True)
        (epoch / "digitalin.dat").write_bytes(b"original")
        (epoch / "amplifier.dat").write_bytes(b"raw")
        streams.append(str(epoch / "amplifier.dat"))
    (work / "S.dat").write_bytes(b"rawraw")
    (work / "preprocessSession_manifest.json").write_text(json.dumps({
        "basename": "S", "dat_path": str(work / "S.dat"), "subsession_paths": streams,
        "basepath": str(raw), "local_output_dir": str(work),
    }))
    (work / "preprocessSession_params.json").write_text(json.dumps({"localpath": str(work.parent)}))
    return raw, work, PipelineGuiSettings(basepath=str(raw), local_root=str(work.parent))


@pytest.mark.parametrize("clean", [False, True])
def test_reanalysis_keeps_epochs_and_retires_only_verified_outputs(tmp_path, monkeypatch, clean):
    raw, work, settings = _working_session(tmp_path)
    names = ("digitalin.dat", "S.lfp", "S.session.mat", "quality_metrics.csv")
    # Present synthetic old files through a virtual view. Publication creates
    # new paths on disk. Rename and removal only change the view or log intent.
    view = {}
    for name in names:
        (work / name).write_bytes(b"updated")
        prior = tmp_path / name
        prior.write_bytes(b"prior")
        view[raw / name] = prior
    backup = work / ".preprocess-output-backups/20260101T000000-000001Z"
    backup.mkdir(parents=True)
    (backup / "S.lfp").write_bytes(b"prior")
    (backup / ".preprocess-output-contract.json").write_text(json.dumps({
        "schema": "preprocess-output-contract-v1", "session_dir": str(work),
        "stage_fingerprint": "preprocess", "input_provenance_sha256": "digest",
    }))
    from src.preprocess.transfer import BACKUP_INDEX, file_evidence, file_digest

    (backup / BACKUP_INDEX).write_text(json.dumps({"S.lfp": file_evidence(backup / "S.lfp")}))
    (raw / "preprocess_run.yaml").write_text(yaml.safe_dump({
        "session_output_dir": str(raw), "relocated_to_storage": True,
        "storage_dat_sha256": {"digitalin.dat": file_digest(view[raw / "digitalin.dat"])},
    }))
    stat_path = Path.stat
    open_path = Path.open
    monkeypatch.setattr(Path, "open", lambda p, *a, **kw: open_path(view.get(p, p), *a, **kw))
    monkeypatch.setattr(Path, "stat", lambda p, **kw: stat_path(view.get(p, p), **kw))
    monkeypatch.setattr(os, "replace", lambda old, new: view.update({new: view.pop(old)}))
    removed = []
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    with pytest.raises(FileExistsError):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=clean)
    assert not removed
    result = _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=clean)
    assert result["cleaned"] is clean
    assert (work in removed) is clean
    assert (work / "S.dat" in removed) is clean
    assert backup / "S.lfp" in removed
    assert all(path in removed for path in view)
    assert all((raw / name).read_bytes() == b"updated" for name in names)
    for epoch in ("epoch1", "epoch2"):
        assert (raw / epoch / "digitalin.dat").read_bytes() == b"original"
        assert (raw / epoch / "amplifier.dat").read_bytes() == b"raw"
        assert not any(raw / epoch in path.parents for path in removed)


@pytest.mark.parametrize("change", ["added", "edited", "destination", "missing", "unchecked", "raw"])
def test_final_cleanup_revalidates_inventory_and_storage(tmp_path, monkeypatch, change):
    raw, work, settings = _working_session(tmp_path)
    (work / "quality_metrics.csv").write_bytes(b"results")
    removed = []
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))

    def intervene(message):
        if "Deleting verified local output:" not in message:
            return
        target = raw / "quality_metrics.csv"
        if change == "missing":
            real_stat = Path.stat

            def missing(path, **kwargs):
                if path == target:
                    raise FileNotFoundError(path)
                return real_stat(path, **kwargs)
            monkeypatch.setattr(Path, "stat", missing)
        elif change == "raw":
            (raw / "epoch1/amplifier.dat").write_bytes(b"changed")
        else:
            paths = {"added": work / "unexpected.rhd", "edited": work / target.name,
                     "destination": target, "unchecked": work / "S.dat"}
            paths[change].write_bytes(b"changed")

    with pytest.raises(OSError, match="Cleanup stopped"):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=False,
                                      clean_after_move=True, progress_callback=intervene)
    assert not any(p == work or work in p.parents for p in removed)


@pytest.mark.parametrize("failure", ["publish", "restore", "interrupt"])
def test_failed_overwrite_preserves_prior_bytes(tmp_path, monkeypatch, failure):
    raw, work, settings = _working_session(tmp_path)
    target = raw / "digitalin.dat"
    target.write_bytes(b"prior")
    from src.preprocess.transfer import file_digest

    (raw / "preprocess_run.yaml").write_text(yaml.safe_dump({
        "session_output_dir": str(raw), "relocated_to_storage": True,
        "storage_dat_sha256": {target.name: file_digest(target)},
    }))
    (work / target.name).write_bytes(b"updated")
    removed, moved = [], []
    real_stat = Path.stat

    def stat_path(path, **kwargs):
        if moved and path == target:
            raise FileNotFoundError(errno.ENOENT, "mock missing", str(target))
        return real_stat(target if path in moved else path, **kwargs)

    def replace(old, new):
        if old == target:
            moved.append(new)
        elif failure == "restore":
            raise OSError("injected restore failure")
        else:
            assert old == moved.pop() and new == target

    def link(src, dst):
        assert dst == target
        if failure == "interrupt":
            raise KeyboardInterrupt
        raise FileExistsError("injected publish failure")

    monkeypatch.setattr(Path, "stat", stat_path)
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else OSError):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=True)
    assert bool(moved) == (failure == "restore")
    assert not removed
    assert target.read_bytes() == b"prior"
    assert (work / target.name).read_bytes() == b"updated"


@pytest.mark.parametrize("via_api", [False, True])
def test_first_copy_can_clean_native_working_outputs(tmp_path, monkeypatch, via_api):
    from src.preprocess.io import copy_results_to_basepath

    raw, work, settings = _working_session(tmp_path)
    (work / "digitalin.dat").write_bytes(b"combined")
    (work / "S.lfp").write_bytes(b"lfp")
    removed = []
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    if via_api:
        assert copy_results_to_basepath(local_output_dir=work, basepath=raw, delete_local=True) == raw
    else:
        result = _move_local_output_to_storage(settings, move_dat=True, overwrite=False, clean_after_move=True)
        assert result["cleaned"]
    assert (raw / "digitalin.dat").read_bytes() == b"combined"
    assert (raw / "S.dat").read_bytes() == b"rawraw"
    assert (raw / "S.lfp").read_bytes() == b"lfp"
    assert work in removed
    assert all(p == work or work in p.parents or ".move-staging-" in str(p) for p in removed)


@pytest.mark.parametrize("extra", ["unselected.xml", "old.rhd", "neuropixels_lf.dat",
                                  "neuropixels_capture_status.txt", "neuropixels_probe1_metadata.json"])
def test_unverified_local_data_blocks_cleanup(tmp_path, monkeypatch, extra):
    raw, work, settings = _working_session(tmp_path)
    (work / extra).write_bytes(b"original")
    removed = []
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    with pytest.raises(ValueError, match="Retaining"):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=True)
    assert not removed
    assert (work / extra).read_bytes() == b"original"
    assert not (raw / "preprocessSession_manifest.json").exists()


def _completed_gui_session(tmp_path, monkeypatch, *, figures, epochs=2, recording=None):
    """Exercise the real persistent producer with tiny stand-ins for signal processing."""
    from contextlib import nullcontext
    from scipy.io import savemat
    from src.execution import controller, session, store, worker
    from src.preprocess import PreprocessResult
    from src.preprocess.gui import config_model

    raw, work = recording or tmp_path / "raw/S", tmp_path / "local/S"
    work.mkdir(parents=True)
    streams = []
    for index in range(epochs):
        folder = raw / f"epoch{index}"
        stream = folder / "amplifier.dat"
        if recording is None:
            folder.mkdir(parents=True)
            stream.write_bytes(b"abcd")
        streams.append(stream)
    # The second epoch has no digital stream. The combined output is zero-filled.
    if recording is None:
        (streams[0].parent / "digitalin.dat").write_bytes(b"1234")
        (raw / "S.xml").write_text("<session/>")
    settings = PipelineGuiSettings(basepath=str(raw), local_root=str(work.parent))
    settings.preprocess.run_sorter = False
    settings.preprocess.state_score = figures
    settings.preprocess.make_lfp = True
    execution = ExecutionConfig(
        requested_backend=RequestedBackend.LOCAL, resolved_backend=BackendName.LOCAL,
        workspace=str(tmp_path / "runs"),
        resources={name.value: ResourceSpec(1, 1024, 10, gpu_count=int(name == StageName.SORTING))
                   for name in StageName},
    )

    def synthetic(config, **kwargs):
        assert not config.save_manifest_json and not config.save_params_json
        for name, key in (("S.session.mat", "session"), ("S.MergePoints.events.mat", "MergePoints"),
                          ("chanMap.mat", "chanMap")):
            savemat(work / name, {key: [1, 2]})
        (work / "S.xml").write_text("<session/>")
        (work / "S.dat").write_bytes(b"processed"[:4] * epochs)
        (work / "S.lfp").write_bytes(b"lf" if recording is None else b"LF")
        from src.preprocess import events, recording as sidecars
        from src.preprocess.state_scoring import _expected_state_score_outputs

        def publish_new(source, target):
            assert target.parent == tmp_path / "signals"
            with target.open("xb") as handle:
                handle.write(source.read_bytes())

        def draw(folder, *args, **kwargs):
            path = folder / events.DIGITAL_FIGURE
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"figure" if recording is None else b"updated")

        with monkeypatch.context() as signals:
            signals.setattr(os, "replace", publish_new)
            signals.setattr(Path, "unlink", lambda *a, **k: None)
            signals.setattr(sidecars, "atomic_write_json", write_json)
            combined = sidecars.write_concatenated_dat_digitalin(
                dat_paths=[streams[0].parent / "digitalin.dat"] + [None] * (epochs - 1),
                output_dat_path=tmp_path / "signals/digitalin.dat", sampling_frequency=20000,
                num_channels=1, overwrite=False, job_kwargs={}, sample_counts=[2] * epochs)
            for item in (combined, combined.with_name("digitalin.dat.layout.json")):
                (work / item.name).write_bytes(item.read_bytes())
            signals.setattr(events, "atomic_savemat", lambda p, data, **k: savemat(p, data))
            signals.setattr(events, "_save_digital_plot", draw)
            _, digital = events.export_analog_digital_events(
                output_dir=work, basename="S", analog_inputs=False, analog_channels=None,
                analog_num_channels=0, digital_inputs=figures, digital_channels=None,
                digital_word_channels=1, sr=20000, analog_sr=None, digital_sr=None,
                analog_dat_path=None, digital_dat_path=work / "digitalin.dat",
                merge_timestamps_sec=None, overwrite=False)
        if figures:
            *_, expected = _expected_state_score_outputs(basepath=work, basename="S", save_lfp_mat=True)
            for path in expected:
                if path.suffix == ".jpg":
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(bytes.fromhex("ffd8ffd9" if recording is None else "ffd800ffd9"))
                else:
                    savemat(path, {path.name.split(".")[1]: [1, 2]})
        assert bool(digital) == figures
        return PreprocessResult(
            basepath=raw, basename="S", local_output_dir=work, dat_path=work / "S.dat",
            lfp_path=work / "S.lfp", session_mat_path=work / "S.session.mat",
            mergepoints_mat_path=work / "S.MergePoints.events.mat", analog_event_paths=[],
            digital_event_paths=digital, intermediate_dat_paths={"digitalin": work / "digitalin.dat"},
            n_channels=1, sr=20000, sr_lfp=1250, bad_channels_0based=[], bad_channels_1based=[],
            subsession_paths=streams, subsession_sample_counts=[2] * epochs,
        )

    def write_json(path, payload):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.name != "state.json" or not path.exists():
            with path.open("x") as handle:
                json.dump(payload, handle)

    def claim(**kwargs):
        path = tmp_path / "claim.json"
        write_json(path, {})
        return path

    with monkeypatch.context() as m:
        for module in (controller, worker, store, session, config_model):
            m.setattr(module, "atomic_write_json", write_json, raising=False)
            m.setattr(module, "short_file_lock", lambda *a, **k: nullcontext(), raising=False)
        m.setattr(session, "atomic_write_text", lambda p, text: p.write_text(text, encoding="utf-8"))
        m.setattr(controller, "atomic_write_bytes", lambda path, data: path.write_bytes(data))
        m.setattr(session, "acquire_session_claim", claim)
        m.setattr(session, "release_session_claim", lambda *a: None)
        m.setattr(session, "adopt_existing_outputs", lambda *a: {})
        m.setattr(controller, "_git_provenance", lambda *a: {})
        m.setattr(controller, "_environment_provenance", lambda: {})
        m.setattr(controller, "_cleanup_preprocess_partials_for_store", lambda *a, **kw: None)
        m.setattr(worker, "_configure_headless_plotting", lambda: None)
        m.setattr(worker, "_limit_thread_oversubscription", lambda: None)
        m.setattr("src.preprocess.channel_layout.channel_map_geometry_sha256", lambda *a: "geometry")
        m.setattr("src.preprocess.channel_layout.channel_map_geometry", lambda *a: {})
        m.setattr("src.preprocess.runtime_prep.prepare_preprocess_settings", lambda settings: {})
        m.setattr("src.preprocess.run_preprocess_session", synthetic)
        run = controller.create_run(settings=settings, execution=execution, mode="preprocess")
        current = store.RunStore(run)
        assert worker.execute(run, StageName.PREPROCESS, 1) == 0, current.read_attempt_fact(
            StageName.PREPROCESS, 1, "failure.json")
        record = session.finalize_successful_run(current)
        assert record["stages"]["preprocess"]["result"]["validation"]["passed"]
    assert not list(work.glob("preprocessSession*.json"))
    return raw, work, settings


@pytest.mark.parametrize("figures", [False, True])
@pytest.mark.parametrize("clean", [False, True])
def test_completed_gui_unchecked_dat(tmp_path, monkeypatch, figures, clean):
    raw, work, settings = _completed_gui_session(tmp_path, monkeypatch, figures=figures)
    removed = []
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    result = _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=clean)
    assert result["cleaned"] == clean
    assert (work / "S.dat" in removed) == clean
    assert not (raw / "S.dat").exists()
    assert (raw / "digitalin.dat").read_bytes() == b"1234" + bytes(4)
    assert (raw / "epoch0/digitalin.dat").read_bytes() == b"1234"
    if figures:
        assert (raw / "Pulses/digitalIn.png").read_bytes() == b"figure"


def _virtual_publication(monkeypatch):
    """Rename and remove only in a virtual view. Existing disk bytes never change."""
    view, removed = {}, []
    stat_path, open_path = Path.stat, Path.open

    def actual(path):
        value = view.get(path, path)
        if value is None:
            raise FileNotFoundError(errno.ENOENT, "not present", str(path))
        return value

    def replace(old, new):
        view[new] = actual(old)
        view[old] = None

    def link(old, new):
        if new.exists():
            raise FileExistsError(new)
        view[new] = actual(old)

    original_iter = Path.iterdir

    def children(path):
        names = set(original_iter(path)) | {p for p in view if p.parent == path}
        return iter(p for p in names if view.get(p, p) is not None)

    monkeypatch.setattr(Path, "iterdir", children)
    monkeypatch.setattr(Path, "stat", lambda p, **kw: stat_path(actual(p), **kw))
    monkeypatch.setattr(Path, "open", lambda p, *a, **kw: open_path(actual(p), *a, **kw))
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    monkeypatch.setattr("src.preprocess.gui.app.set_paths_world_rw", lambda paths: None)
    return removed


@pytest.mark.parametrize("figures", [False, True])
@pytest.mark.parametrize("clean", [False, True])
def test_completed_gui_reanalysis(tmp_path, monkeypatch, figures, clean):
    raw, work, settings = _completed_gui_session(tmp_path, monkeypatch, figures=figures,
                                                  epochs=2 if figures else 1)
    for name in ("Kilosort_123", "Kilosort_123_spi"):
        (work / name).mkdir()
        (work / name / "spike_times.npy").write_bytes(b"sorting")
    _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=False)
    (raw / "Kilosort_123/curated.tsv").write_bytes(b"manual")
    (raw / "info.rhd").write_bytes(b"header")
    if figures:
        (raw / "Pulses/notes").write_bytes(b"unrelated")
    raw, work, settings = _completed_gui_session(tmp_path / "rerun", monkeypatch, figures=figures,
                                                 epochs=2 if figures else 1, recording=raw)
    for name in ("Kilosort_123", "Kilosort_123_spi"):
        (work / name).mkdir()
        (work / name / "spike_times.npy").write_bytes(b"sorting")
    removed = _virtual_publication(monkeypatch)
    with pytest.raises(FileExistsError):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=clean)
    assert not removed
    result = _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=clean)
    assert result["cleaned"] == clean
    assert (work / "S.dat" in removed) == clean
    assert (raw / "digitalin.dat").read_bytes() == b"1234" + (bytes(4) if figures else b"")
    assert (raw / "S.lfp").read_bytes() == b"LF"
    assert (raw / "epoch0/digitalin.dat").read_bytes() == b"1234"
    assert (raw / "Kilosort_123/curated.tsv").read_bytes() == b"manual"
    if figures:
        assert (raw / "Pulses/digitalIn.png").read_bytes() == b"updated"
        assert (raw / "StateScoreFigures/S_SSResults.jpg").read_bytes() == bytes.fromhex("ffd800ffd9")
        assert (raw / "Pulses/notes").read_bytes() == b"unrelated"


@pytest.mark.parametrize("name", ["digitalin.dat", "S.dat"])
def test_epochs_alone_do_not_authorize_binary_replacement(tmp_path, monkeypatch, name):
    raw, work, settings = _working_session(tmp_path)
    (raw / name).write_bytes(b"unknown")
    if not (work / name).exists():
        (work / name).write_bytes(b"result")
    removed = _virtual_publication(monkeypatch)
    with pytest.raises(FileExistsError, match="Cannot verify"):
        _move_local_output_to_storage(settings, move_dat=True, overwrite=True, clean_after_move=False)
    assert not removed
    assert (raw / name).read_bytes() == b"unknown"


@pytest.mark.parametrize("kind", ["same-size", "empty-input", "other-size", "changed-input"])
def test_gui_dat_requires_producer_evidence(tmp_path, monkeypatch, kind):
    raw, work, settings = _completed_gui_session(tmp_path, monkeypatch, figures=False)
    if kind.endswith("input"):
        (raw / "epoch0/amplifier.dat").write_bytes(b"" if kind == "empty-input" else b"xxxx")
    else:
        (work / "S.dat").write_bytes(b"XXXXXXXX" if kind == "same-size" else b"X")
    removed = _virtual_publication(monkeypatch)
    with pytest.raises(ValueError, match="Retaining"):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=True)
    assert not removed


def test_api_completed_gui_matching_metadata(tmp_path, monkeypatch):
    from src.preprocess.io import copy_results_to_basepath

    raw, work, _ = _completed_gui_session(tmp_path, monkeypatch, figures=False)
    for folder in (raw, work):
        (folder / "S.rhd").write_bytes(b"header")
    prior = {p: p.stat().st_ino for p in (raw / "S.xml", raw / "S.rhd")}
    removed = []
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    assert copy_results_to_basepath(local_output_dir=work, basepath=raw, delete_local=True) == raw
    assert all(p.stat().st_ino == value for p, value in prior.items())
    assert work in removed and (raw / "S.dat").is_file()


@pytest.mark.parametrize("changed", [False, True])
def test_archived_products_are_bound_to_original_files(tmp_path, monkeypatch, changed):
    from src.execution import session
    from src.preprocess.transfer import BACKUPS, CONTRACT, verified_backups

    raw, work, settings = _completed_gui_session(tmp_path, monkeypatch, figures=True)
    notes = work / "Pulses/manual.txt"
    notes.write_bytes(b"manual")
    old = json.loads((work / CONTRACT).read_text())
    # Model a rename with exclusive copies and virtual file identities.
    moves = []
    originals = {}
    stat_path = Path.stat
    monkeypatch.setattr(Path, "stat", lambda p, **kw: stat_path(originals.get(p, p), **kw))

    def archive(source, target):
        assert work in source.parents and work / BACKUPS in target.parents
        moves.append(source)
        with target.open("xb") as handle:
            handle.write(source.read_bytes())
        originals[target] = source

    def publish(path, value):
        if path != work / CONTRACT:
            with path.open("x") as handle:
                json.dump(value, handle)

    monkeypatch.setattr(session, "_preprocess_contract_identity",
                        lambda *a: {**old, "stage_fingerprint": "different"})
    monkeypatch.setattr(session, "atomic_write_json", publish)
    monkeypatch.setattr(Path, "rename", archive)
    session.prepare_preprocess_output_contract(None, settings, overwrite=True)
    assert notes not in moves
    assert work / "Pulses/digitalIn.png" in moves
    assert work / "StateScoreFigures/S_SSResults.jpg" in moves
    folder = next((work / BACKUPS).iterdir())
    assert folder / "S.dat" in verified_backups(work, "S")
    if changed:
        prior = folder / "S.dat"
        other = tmp_path / "other.dat"
        other.write_bytes(b"replaced")
        real_stat = Path.stat
        monkeypatch.setattr(Path, "stat", lambda p, **kw: real_stat(other if p == prior else p, **kw))
        assert not verified_backups(work, "S")
    removed = []
    monkeypatch.setattr(Path, "unlink", lambda p: removed.append(p))
    monkeypatch.setattr(Path, "rmdir", lambda p: removed.append(p))
    _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=False)
    assert (folder / "S.dat" in removed) != changed
    assert (folder / "Pulses/digitalIn.png" in removed) != changed
    assert notes not in removed


def test_changed_storage_curation_stops_overwrite(tmp_path, monkeypatch):
    raw, work, settings = _working_session(tmp_path)
    for folder, value in ((work, b"old"), (raw, b"curated")):
        (folder / "Kilosort_1").mkdir()
        (folder / "Kilosort_1/cluster_group.tsv").write_bytes(value)
    removed = _virtual_publication(monkeypatch)
    with pytest.raises(OSError, match="changed sorting output"):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=True)
    assert (raw / "Kilosort_1/cluster_group.tsv").read_bytes() == b"curated"
    assert work not in removed


def test_multiday_retransfer_resolves_real_server_and_input_days(tmp_path, monkeypatch):
    from src.preprocess.multiday import MULTI_DAY_MANIFEST

    raw, work, settings = _completed_gui_session(tmp_path, monkeypatch, figures=True)
    days = [raw / "epoch0", raw / "epoch1"]
    server = tmp_path / "shared/S"
    server.mkdir(parents=True)
    staged = [server / "001", server / "002"]
    aliases = {}
    for folder, day in zip(staged, days):
        folder.mkdir()
        aliases[folder / "amplifier.dat"] = day / "amplifier.dat"
    resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda p, *a, **k: resolve(aliases.get(p, p), *a, **k))
    settings.multi_day_enabled = True
    settings.multi_day_name = "S"
    settings.multi_day_session_paths = [str(day) for day in days]
    settings.basepath = str(days[0])
    record = yaml.safe_load((work / "preprocess_run.yaml").read_text())
    record["source_basepath"] = str(days[0])
    pre = record["stages"]["preprocess"]["result"]["outputs"]["preprocess_result"]
    pre["basepath"] = str(server)
    pre["subsession_paths"] = list(map(str, aliases))
    record["analysis"]["settings"]["multi_day_session_paths"] = settings.multi_day_session_paths
    (work / "preprocess_run.yaml").write_text(yaml.safe_dump(record))
    for root in (work, server):
        (root / MULTI_DAY_MANIFEST).write_text(json.dumps({
            "schema_version": 1, "name": "S", "server_basepath": str(server),
            "source_sessions": settings.multi_day_session_paths,
            "subepochs": [{"staged_subepoch_path": str(day)} for day in staged],
        }))
    assert _default_output_storage_dir(settings) == server
    _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=False)
    removed = _virtual_publication(monkeypatch)
    _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=True)
    assert work in removed
    assert all(day not in removed for day in days)


def test_modified_previously_copied_binary_is_not_replaceable(tmp_path, monkeypatch):
    raw, work, settings = _working_session(tmp_path)
    (work / "digitalin.dat").write_bytes(b"combined")
    _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=False)
    (raw / "digitalin.dat").write_bytes(b"replaced")
    removed = _virtual_publication(monkeypatch)
    with pytest.raises(FileExistsError, match="Cannot verify"):
        _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=True)
    assert not removed and (raw / "digitalin.dat").read_bytes() == b"replaced"


@pytest.mark.parametrize("case", ["adopt", "partial", "partial-main", "partial-sidecar",
                                  "rewrite", "rewrite-main", "rewrite-sidecar", "unregistered"])
def test_same_working_session_dat_lineage(tmp_path, monkeypatch, case):
    """Run the actual adoption, worker, archive, finalize and transfer boundaries."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from src.execution import controller, session, store, worker
    from src.preprocess.recording import write_concatenated_dat
    from src.preprocess.transfer import BACKUPS, CONTRACT, verified_backups

    raw, work, settings = _completed_gui_session(tmp_path, monkeypatch, figures=False)
    first = store.RunStore(next((tmp_path / "runs/.pipeline").iterdir()))
    stage = StageName.PREPROCESS
    before = first.read_attempt_fact(stage, 1, "result.json")["outputs"]
    original = before["output_inventory"]
    prior = original["metadata"]["dat_evidence"]
    partial = case.startswith("partial")
    rewrite = case.startswith("rewrite") or case == "unregistered"
    changed = case.endswith(("-main", "-sidecar")) or case == "unregistered"
    if rewrite:
        _move_local_output_to_storage(settings, move_dat=False, overwrite=False, clean_after_move=False)

    # Alternate names point at separate synthetic bytes. No physical rename,
    # replacement or removal of an existing output takes place.
    actual, archived_ids = {}, {}
    stat_path, open_path = Path.stat, Path.open

    def stat_item(path, **kw):
        if path in archived_ids:
            return archived_ids[path]
        if actual.get(path, path) is None:
            raise FileNotFoundError(errno.ENOENT, "missing output", str(path))
        return stat_path(actual.get(path, path), **kw)

    monkeypatch.setattr(Path, "stat", stat_item)
    monkeypatch.setattr(Path, "open", lambda p, *a, **kw: open_path(actual.get(p, p), *a, **kw))
    if partial:
        actual[work / "S.lfp"] = None
    if changed:
        name = "analogin.dat" if case == "unregistered" else (
            "digitalin.dat" if case.endswith("sidecar") else "S.dat")
        replacement = tmp_path / "unowned"
        replacement.write_bytes(b"ORIGINAL")
        actual[work / name] = replacement

    def archive(path, target):
        assert work / BACKUPS in target.parents
        archived_ids[target] = path.stat()
        with open_path(target, "xb") as out:
            out.write(path.read_bytes())
        actual[path] = None

    def publish_text(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.parent == work:
            actual[path] = tmp_path / ("next-" + path.name)
        if path.name != "state.json" or not path.exists():
            with path.open("x", encoding="utf-8") as handle:
                handle.write(text)

    def publish_json(path, value):
        publish_text(path, json.dumps(value))

    calls = []

    def process(config, **kwargs):
        calls.append("preprocess")
        result = worker._preprocess_result_from_dict(before["preprocess_result"])
        if partial:
            assert not changed
            assert not result.lfp_path.exists()
            rec = SimpleNamespace(get_num_channels=lambda: 1, get_num_frames=lambda **kw: 4)
            assert write_concatenated_dat(recording=rec, output_dat_path=result.dat_path, dtype="int16",
                                          overwrite=False, job_kwargs={}) == result.dat_path
            actual.pop(result.lfp_path)
        else:
            assert rewrite and not result.dat_path.exists()
            for path in list(actual):
                if actual[path] is None and path != work / CONTRACT:
                    actual.pop(path)
        return result

    monkeypatch.setattr(Path, "rename", archive)
    for module in (controller, session, store, worker):
        monkeypatch.setattr(module, "atomic_write_json", publish_json, raising=False)
        monkeypatch.setattr(module, "short_file_lock", lambda *a, **k: nullcontext(), raising=False)
    monkeypatch.setattr(session, "atomic_write_text", publish_text)
    monkeypatch.setattr(session, "release_session_claim", lambda *a: None)
    monkeypatch.setattr(worker, "_configure_headless_plotting", lambda: None)
    monkeypatch.setattr(worker, "_limit_thread_oversubscription", lambda: None)
    monkeypatch.setattr("src.preprocess.runtime_prep.prepare_preprocess_settings", lambda *a: {})
    monkeypatch.setattr("src.preprocess.run_preprocess_session", process)
    monkeypatch.setattr("src.preprocess.channel_layout.channel_map_geometry", lambda *a: {})
    monkeypatch.setattr("src.preprocess.channel_layout.channel_map_geometry_sha256", lambda *a: "geometry")
    analysis = first.load_analysis()
    if rewrite:
        saved = dict(analysis.settings)
        saved["preprocess"] = {**saved["preprocess"], "overwrite": True, "lfp_fs": 1300}
        analysis = AnalysisConfig.create(saved, artifact_sha256=analysis.artifact_sha256)
    run = {**first.load_run(), "run_id": "repeat", "analysis_sha256": analysis.sha256,
           "stage_fingerprints": session.stage_fingerprints(analysis)}
    current = store.RunStore(tmp_path / "repeat")
    current.initialize(run=run, analysis=analysis, execution=first.load_execution())
    inputs = store.read_json(first.run_dir / "snapshots/inputs.json")
    publish_json(current.run_dir / "snapshots/inputs.json", inputs)
    controller.create_initial_attempts(current)
    action = session.adopt_existing_outputs(current)["preprocess"]
    if case == "adopt":
        assert action == "reuse"
    else:
        assert action == "run"
        status = worker.execute(current.run_dir, stage, 1)
        if partial and changed:
            assert status == 1 and calls == []
            assert "Cannot reuse" in current.read_attempt_fact(stage, 1, "failure.json")["message"]
            assert (work / name).read_bytes() == b"ORIGINAL"
            return
        assert status == 0, current.read_attempt_fact(stage, 1, "failure.json")
        assert calls == ["preprocess"]
    record = session.finalize_successful_run(current)
    inventory = record["stages"]["preprocess"]["result"]["validation"]["output_inventory"]
    assert any(e["role"] == "dat" for e in inventory["entries"])
    assert inventory["metadata"]["dat_frames"] == original["metadata"]["dat_frames"]
    if not rewrite:
        assert inventory["metadata"]["dat_evidence"] == prior
    else:
        assert bool(verified_backups(work, "S")) != changed
    if rewrite and changed:
        # An older intact snapshot must remain independently cleanable.
        from src.preprocess.transfer import BACKUP_INDEX, file_evidence
        intact = work / BACKUPS / "20250101T000000-000000Z"
        intact.mkdir()
        (intact / CONTRACT).write_bytes((work / CONTRACT).read_bytes())
        (intact / "S.lfp").write_bytes(b"prior")
        (intact / BACKUP_INDEX).write_text(json.dumps({"S.lfp": file_evidence(intact / "S.lfp")}))
    removed = _virtual_publication(monkeypatch)
    if rewrite and changed:
        with pytest.raises(ValueError, match="Retaining"):
            _move_local_output_to_storage(settings, move_dat=False, overwrite=True, clean_after_move=True)
    result = _move_local_output_to_storage(settings, move_dat=False, overwrite=rewrite, clean_after_move=not changed)
    assert result["cleaned"] == (not changed)
    if changed:
        assert intact in removed and work / BACKUPS not in removed
        archived = next(folder for folder in (work / BACKUPS).iterdir() if folder != intact) / name
        assert archived.read_bytes() == b"ORIGINAL" and archived not in removed
    elif rewrite:
        assert work / BACKUPS in removed
    assert (raw / "epoch0/amplifier.dat").read_bytes() == b"abcd"
