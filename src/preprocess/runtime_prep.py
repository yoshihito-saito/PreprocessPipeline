from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .io import prepare_chanmap, discover_subsessions
from .wildx_np import has_wildx_np_marker, session_recordings, prepare_session_metadata
from .multiday import MultiDayStagingResult, prepare_multi_day_basepath


def _staged_subsession_order(staged: MultiDayStagingResult) -> list[str]:
    basepath = staged.server_basepath
    discovered = discover_subsessions(basepath, sort_files=True, alt_sort=None, ignore_folders=[])
    by_stage = {}
    for path in discovered:
        relative = path.relative_to(basepath)
        if not relative.parts or relative.parts[0] in by_stage:
            raise ValueError(f"Expected one recording per staged multi-day epoch: {path}")
        by_stage[relative.parts[0]] = relative.as_posix()
    expected = [Path(epoch.staged_subepoch_path).name for epoch in staged.subepochs]
    if len(expected) != len(set(expected)) or set(expected) != set(by_stage):
        raise ValueError("Staged recordings do not match the published multi-day selection.")
    return [by_stage[name] for name in expected]


def prepare_preprocess_settings(settings: Any) -> dict[str, Any]:
    """Resolve runtime-only staging inputs without modifying the saved Run intent."""
    payload: dict[str, Any] = {}
    source_chanmap = settings.resolved_chanmap_path()
    if source_chanmap is not None and not source_chanmap.is_file():
        if settings.chanmap_path.strip():
            raise FileNotFoundError(f"Selected chanMap does not exist: {source_chanmap}")
        source_chanmap = None
    if settings.multi_day_enabled:
        session_paths = [Path(path) for path in settings.multi_day_session_paths if str(path).strip()]
        if len(session_paths) < 2:
            raise ValueError(
                "Multi-day preprocessing requires at least two session folders. "
                "Use Browse for multi-days and select all session folders before running."
            )
        if not settings.multi_day_name.strip():
            raise ValueError(
                "Multi-day basepath name is required. "
                "Use Browse for multi-days or enter a Multi-day name before running."
            )
        if any(not str(path).strip() for path in settings.multi_day_selected_subepoch_paths):
            raise ValueError("Multi-day epoch selection contains an empty path.")
        selected_subepoch_paths = [Path(path) for path in settings.multi_day_selected_subepoch_paths]
        staged = prepare_multi_day_basepath(
            session_paths=session_paths,
            selected_subepoch_paths=selected_subepoch_paths or None,
            local_root=settings.local_root_path,
            name=settings.multi_day_name.strip(),
            xml_path=settings.resolved_xml_path(),
            dtype="int16",
            overwrite=settings.preprocess.overwrite,
        )
        payload["staged_subsession_order"] = _staged_subsession_order(staged)
        settings.basepath = str(staged.server_basepath)
        settings.source_basepath = settings.basepath
        settings.multi_day_name = staged.name
        settings.xml_path = str(staged.server_basepath / f"{staged.name}.xml")
        payload["multi_day_result"] = {
            "name": staged.name,
            "server_basepath": str(staged.server_basepath),
            "local_basepath": str(staged.local_basepath),
            "manifest_path": str(staged.manifest_path),
            "selected_subepochs_csv_path": str(staged.selected_subepochs_csv_path),
            "subepoch_count": len(staged.subepochs),
            "selected_subepoch_count": len(selected_subepoch_paths) or len(staged.subepochs),
        }
        print(f"Prepared multi-day basepath: {staged.server_basepath}", flush=True)
        print(f"Multi-day manifest: {staged.manifest_path}", flush=True)
        print(f"Selected subepochs CSV: {staged.selected_subepochs_csv_path}", flush=True)
    if settings.basepath_path is None:
        raise ValueError("basepath is required.")
    # Preserve the selected physical map. Template generation is used only
    # when no existing map was selected before any multi-day path rewrite.
    basepath = settings.preprocess_source_path or settings.basepath_path
    basename = settings.basename
    local_output_dir = settings.local_output_dir
    xml_path = settings.resolved_xml_path()
    if basepath is not None and local_output_dir is not None:
        from .wildx_np import ensure_separate_output

        ensure_separate_output(local_output_dir, basepath)
    if basepath is not None and local_output_dir is not None and has_wildx_np_marker(basepath):
        # Match run_preprocess_session so mapped drives and UNC paths do not
        # produce different provenance for the same source recordings.
        basepath = basepath.resolve()
        recordings = session_recordings(discover_subsessions(
            basepath, sort_files=True, alt_sort=None, ignore_folders=[],
            subsession_order=settings.subsession_order, subsession_exclusions=settings.subsession_exclusions,
            subsession_order_is_default=settings.subsession_order_is_default))
        if recordings:
            xml_path, chanmap_path = prepare_session_metadata(
                recordings, output_dir=local_output_dir, basename=basename,
                reject_channels=settings.preprocess.reject_channels,
                overwrite=settings.preprocess.overwrite, source_basepath=basepath,
                lfp_fs=settings.preprocess.lfp_fs,
                probe_assignments=settings.preprocess.probe_assignments)
            settings.xml_path = str(xml_path)
            settings.chanmap_path = str(chanmap_path)
            print(f"Detected acquisition: wildx_np; prepared chanMap: {chanmap_path}", flush=True)
            payload["source_type"] = "wildx_np"
            return payload
    if basepath is None or local_output_dir is None or xml_path is None:
        raise ValueError("Cannot resolve source, output, and XML paths for chanMap generation")
    chanmap_path, bad_channels = prepare_chanmap(
        basepath=basepath,
        basename=basename,
        local_output_dir=local_output_dir,
        probe_assignments=settings.preprocess.probe_assignments,
        reject_channels=settings.preprocess.reject_channels,
        xml_path=xml_path,
        overwrite=settings.preprocess.overwrite,
        source_chanmap_path=source_chanmap,
    )
    print(f"Prepared chanMap: {chanmap_path}", flush=True)
    print(f"Bad channels: {bad_channels}", flush=True)
    settings.chanmap_path = str(chanmap_path)
    return payload


def _publish_np2_outputs(root, staged, targets, before):
    """Publish local results together. Keep recovery copies if restoration fails."""
    import os
    import uuid
    from .paths import reject_links
    from .session_lineage import source_stamp

    undo = []
    for path in before:
        reject_links(path)
        if source_stamp(path) != before[path]:
            raise ValueError(f"Local session changed during LFP preparation: {path}")
    try:
        for path in targets:
            src = staged / path.relative_to(root)
            reject_links(src)
            reject_links(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not src.is_file() or source_stamp(path) != before[path]:
                raise ValueError(f"Incomplete or changed NP2 output: {path}")
            backup = None
            if before[path] is not None:
                backup = path.with_name(f".{path.name}.prior-{uuid.uuid4().hex}")
                os.replace(path, backup)
            undo.append((path, backup, source_stamp(src)))
            os.replace(src, path)
    except BaseException:
        for path, backup, published in reversed(undo):
            try:
                reject_links(path)
                if path.exists() and source_stamp(path) != published:
                    continue
                if backup:
                    os.replace(backup, path)
                elif path.exists():
                    os.replace(path, staged / path.relative_to(root))
            except (OSError, ValueError):
                # Backups live outside the temporary folder for manual recovery.
                continue
        raise
    for path, backup, _ in undo:
        if backup and source_stamp(backup) == before[path]:
            backup.unlink()


def _session_config(settings, progress):
    config = settings.to_preprocess_config()
    if progress and sys.platform == "win32":
        # Keep interactive LFP writers inside the lifetime of the Windows GUI.
        config.job_kwargs["pool_engine"] = "thread"
    return config


def _prepare_np2_lfp(settings, paths, session, refresh, progress):
    """Stage the wideband LFP, metadata and requested sleep products on one local volume."""
    import shutil
    import tempfile
    import numpy as np
    from .gui.lfp_recording import set_np2_lfp_rate
    from .io import atomic_write_json
    from .paths import reject_links
    from .segments import read_segments
    from .session_lineage import source_stamp
    from .state_scoring import _expected_state_score_outputs, run_state_scoring
    from .wildx_np import write_full_band_lfp, independent_lf_clock, _NP2_FULL_BAND
    from .wildx_sync import fingerprint, metadata

    if progress:
        progress("LFP generation", "Checking LFP inputs")
    config = _session_config(settings, progress)
    root, name = session.parent, settings.basename
    info = refresh[2] if refresh else read_segments(root, require_omitted=True)
    merge = root / f"{name}.MergePoints.events.mat"
    lfp = root / f"{name}.lfp"
    sidecar = lfp.with_suffix(".lfp_metadata.json")
    _, sleep_lfp, _, _, outputs = _expected_state_score_outputs(
        basepath=root, basename=name, save_lfp_mat=config.state_save_lfp_mat,
    )
    before = {}
    for path in [session, merge, root / "chanMap.mat", lfp, sidecar, *outputs, sleep_lfp]:
        reject_links(path)
        if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError(f"Unexpected or linked NP2 product: {path}")
        before[path] = source_stamp(path)
    prior = any(p.exists() for p in [*outputs, sleep_lfp])
    overwrite_signal = config.overwrite and config.make_lfp
    generate = overwrite_signal or not lfp.exists()
    if prior and generate and not (config.state_score and config.overwrite):
        raise ValueError("Existing sleep scores depend on this LFP. Include state scoring and local overwrite.")
    if generate and (lfp.exists() or sidecar.exists()) and (
        not overwrite_signal or not sidecar.is_file() or metadata(sidecar).get("source") != _NP2_FULL_BAND
    ):
        raise ValueError("Preserving an incomplete or unrecognized LFP. Review Local work.")

    files = [lfp, sidecar]
    with tempfile.TemporaryDirectory(dir=root, prefix=".np2-lfp-") as tmp:
        stage = Path(tmp)
        draft = stage / session.name
        if refresh:
            if session.read_bytes() != refresh[0]:
                raise ValueError("Local session changed before the NP2 LFP refresh.")
            draft.write_bytes(refresh[1])
        else:
            shutil.copyfile(session, draft)
        data = set_np2_lfp_rate(draft, config.lfp_fs, overwrite=overwrite_signal)
        targets = []
        if generate:
            shutil.copyfile(merge, stage / merge.name)
            targets.extend(files)
        signal = write_full_band_lfp(
            paths, info, output_path=stage / lfp.name if generate else lfp,
            lfp_fs=config.lfp_fs, overwrite=False, job_kwargs=config.job_kwargs, progress=progress,
        )
        if independent_lf_clock(signal):
            raise ValueError("The saved LF clock is independent of this NP2 recording.")
        if config.state_score:
            if progress:
                progress("State scoring", "Checking LFP and sleep scoring settings")
            contract = metadata(signal.with_suffix(".lfp_metadata.json"))
            previous = contract.pop("state_scoring_input", None)
            options = {k: v for k, v in vars(config).items() if k.startswith("state_") or
                       k in {"sw_channels", "theta_channels", "emg_th_alpha", "useEMG_NREM"}}
            stamp = fingerprint([contract, info["bad_channels"], options])
            reuse = prior and not config.overwrite
            if reuse and (previous != stamp or not all(p.is_file() for p in outputs)):
                raise ValueError("Saved state scoring inputs differ or are incomplete. Review local overwrite.")
            # scipy simplifies a one-cell spike group to a flat numeric vector.
            extra = data["extracellular"]
            if int(extra["nSpikeGroups"]) == 1:
                group = np.empty(1, dtype=object)
                group[0] = extra["spikeGroups"]["channels"]
                extra["spikeGroups"]["channels"] = group
            run_state_scoring(basepath=root if reuse else stage, basename=name, session_struct=data,
                              lfp_path=signal, pulses=None, config=config, progress=progress)
            if not reuse:
                atomic_write_json(stage / sidecar.name, {**contract, "state_scoring_input": stamp})
                if sidecar not in targets:
                    targets.append(sidecar)
                targets.extend(outputs)
            files.extend(outputs)
        if draft.read_bytes() != session.read_bytes():
            targets.append(session)
        if progress:
            progress("State scoring" if config.state_score else "LFP generation", "Publishing verified files")
        _publish_np2_outputs(root, stage, targets, before)
    return files



def prepare_session_products(settings, *, merged_ap=None, refresh_session=False, progress=None) -> list[Path]:
    """Prepare session and signal products independently of spike sorting."""
    from .behavior_output import require_local
    from .paths import reject_links
    from .products import existing_product
    from .wildx_np import ensure_separate_output

    source, output = settings.preprocess_source_path, settings.local_output_dir
    if settings.multi_day_enabled or source is None or output is None or source.name != output.name:
        raise ValueError("Select one original Basepath and its matching Local work directory.")
    require_local(output)
    ensure_separate_output(output, source)
    p = settings.preprocess
    name = settings.basename
    session = output / f"{name}.session.mat"
    merge = output / f"{name}.MergePoints.events.mat"
    for path in (session, merge, output / "chanMap.mat", output / f"{name}.lfp",
                 output / "analogin.dat", output / "digitalin.dat", output / "digitalIn.events.mat"):
        reject_links(path)
    if merged_ap is not None:
        needs_lfp = p.make_lfp or p.state_score
        prior = existing_product(output, None if needs_lfp else source, session.name,
                                 overwrite=p.overwrite and refresh_session)
        if prior is not None:
            session = prior
            merge = session.parent / merge.name
        from .astersort import prepare_local_session
        from .channel_layout import assert_channel_map_geometry, load_channel_layout
        from .gpio import prepare_gpio
        from .segments import read_segments

        paths, chanmap, scale, unconfirmed = merged_ap
        if p.analog_inputs:
            raise ValueError("WILD-X NP2 does not use Analog for IMU. Clear Analog and select Behavior > IMU (WILD-X).")
        if session.exists():
            info = read_segments(session.parent, require_omitted=True)
            if [Path(row["path"]).resolve() for row in info["segments"]] != paths:
                raise ValueError("The local session uses different WILD-X segments or a different order.")
            layout = load_channel_layout(chanmap, info["channels"])
            assert_channel_map_geometry(
                layout, load_channel_layout(session.parent / "chanMap.mat", info["channels"]), context="WILD-X session",
            )
            bad = set(p.reject_channels) | set(layout["chanMap0ind"][~layout["connected"]])
            if not (p.overwrite and refresh_session) and set(info["bad_channels"]) != bad:
                raise ValueError("The local WILD-X session uses a different bad-channel selection.")
        refresh = None
        if not session.exists() or (p.overwrite and refresh_session):
            if scale is None:
                raise ValueError("The local session changed. Review the WILD-X recording again.")
            refresh = prepare_local_session(
                output, source.resolve(), paths, [], chanmap, p.reject_channels, scale,
                unconfirmed=unconfirmed, refresh=p.overwrite and refresh_session, defer_refresh=needs_lfp,
            )
        files = [session, merge, session.parent / "chanMap.mat"]
        if p.digital_inputs:
            if progress:
                progress("Session & Events", "Preparing digital events")
            if prepare_gpio(source, output, name, save=True, overwrite=p.overwrite,
                            require_local=p.overwrite) is None:
                raise ValueError("Missing WILD-X recording order for digital export.")
            files.append(existing_product(output, source, "digitalIn.events.mat"))
        if needs_lfp:
            files.extend(_prepare_np2_lfp(settings, paths, session, refresh, progress))
        return files

    from copy import deepcopy

    from .pipeline import run_preprocess_session
    from .products import saved_session_products

    reusable = saved_session_products(settings)
    if reusable is not None:
        if progress:
            progress("Session & Events", "Reused")
            if p.make_lfp:
                progress("LFP generation", "Reused")
            if p.state_score:
                progress("State scoring", "Reused")
        return reusable

    # Use the same channel selection, epoch order, event readers and LF writer as sorting.
    # Keep the verified preview paths intact for a following Postprocess step.
    job = deepcopy(settings)
    refresh_metadata = p.overwrite and refresh_session and not (output / f"{name}.dat").exists()
    job.preprocess.overwrite = refresh_metadata
    job.preprocess.run_sorter = False
    prepare_preprocess_settings(job)
    config = _session_config(job, progress)
    config.overwrite = p.overwrite
    result = run_preprocess_session(config, session_products_only=True, refresh_metadata=refresh_metadata,
                                    progress=progress)
    return [result.session_mat_path, result.mergepoints_mat_path, output / "chanMap.mat",
            *result.intermediate_dat_paths.values(), *result.digital_event_paths, *result.analog_event_paths,
            *([result.lfp_path] if result.lfp_path else []), *result.state_score_paths]
