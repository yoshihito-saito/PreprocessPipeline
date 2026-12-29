from __future__ import annotations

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


def prepare_session_products(settings, *, merged_ap=None, refresh_session=False) -> list[Path]:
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
        prior = existing_product(output, source, session.name, overwrite=p.overwrite and refresh_session)
        if prior is not None:
            session = prior
            merge = session.parent / merge.name
        from .astersort import prepare_local_session
        from .channel_layout import assert_channel_map_geometry, load_channel_layout
        from .gpio import prepare_gpio
        from .segments import read_segments

        paths, chanmap, scale, unconfirmed = merged_ap
        if p.make_lfp or p.state_score or p.analog_inputs:
            raise ValueError("Merged WILD-X AP supports Session & Events with Digital. Use Behavior for IMU.")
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
        if not session.exists() or (p.overwrite and refresh_session):
            if scale is None:
                raise ValueError("The local session changed. Review the WILD-X recording again.")
            prepare_local_session(output, source.resolve(), paths, [], chanmap, p.reject_channels,
                                  scale, unconfirmed=unconfirmed, refresh=p.overwrite and refresh_session)
        files = [session, merge, session.parent / "chanMap.mat"]
        if p.digital_inputs:
            if prepare_gpio(source, output, name, save=True, overwrite=p.overwrite,
                            require_local=p.overwrite) is None:
                raise ValueError("Missing WILD-X recording order for digital export.")
            files.append(existing_product(output, source, "digitalIn.events.mat"))
        return files

    from copy import deepcopy

    from .pipeline import run_preprocess_session
    from .products import saved_session_products

    reusable = saved_session_products(settings)
    if reusable is not None:
        return reusable

    # Use the same channel selection, epoch order, event readers and LF writer as sorting.
    # Keep the verified preview paths intact for a following Postprocess step.
    job = deepcopy(settings)
    refresh_metadata = p.overwrite and refresh_session and not (output / f"{name}.dat").exists()
    job.preprocess.overwrite = refresh_metadata
    job.preprocess.run_sorter = False
    prepare_preprocess_settings(job)
    config = job.to_preprocess_config()
    config.overwrite = p.overwrite
    result = run_preprocess_session(config, session_products_only=True, refresh_metadata=refresh_metadata)
    return [result.session_mat_path, result.mergepoints_mat_path, output / "chanMap.mat",
            *result.intermediate_dat_paths.values(), *result.digital_event_paths, *result.analog_event_paths,
            *([result.lfp_path] if result.lfp_path else []), *result.state_score_paths]
