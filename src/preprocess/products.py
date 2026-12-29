"""Local work takes precedence over read-only source products for analysis."""
from pathlib import Path

import numpy as np


def existing_product(local: Path | None, source: Path | None, name: str, *, overwrite=False) -> Path | None:
    """Return one candidate. The consuming reader must validate it before reuse."""
    if overwrite:
        return None
    for folder in (local, source):
        if folder is None:
            continue
        path = folder / name
        if path.exists():
            if not path.is_file():
                raise ValueError(f"Expected a file at {path}")
            return path
    return None


def sorting_input(settings):
    """Resolve an existing DAT and its companion files as one recording."""
    import json

    from .channel_layout import assert_channel_map_geometry, load_channel_layout
    from .io import load_xml_metadata, validate_mat_output
    from .metafile import PreprocessResult
    from .wildx_np import load_output_metadata

    name = settings.basename
    local = settings.local_output_dir
    source = settings.preprocess_source_path or settings.basepath_path
    if local is None or not name:
        raise ValueError("Select a session before sorting.")
    dat = existing_product(local, source, f"{name}.dat")
    if dat is None:
        raise FileNotFoundError(f"No {name}.dat in Local work or Basepath. Select Preprocess to create it.")
    root = dat.parent
    session_path = root / f"{name}.session.mat"
    merge_path = root / f"{name}.MergePoints.events.mat"
    xml = load_xml_metadata(dat.with_suffix(".xml"))
    session = validate_mat_output(session_path, "session")["session"]
    extra = session["extracellular"]
    merge = validate_mat_output(merge_path, "MergePoints")["MergePoints"]
    bounds = np.atleast_2d(merge["timestamps_samples"])
    rate = float(extra["sr"])
    channels = int(extra["nChannels"])
    samples = int(extra["nSamples"])
    if (str(session["general"]["name"]) != name or extra.get("segmentedOnly")
            or channels != xml.n_channels or channels <= 0 or rate != xml.sr or not rate > 0
            or np.dtype(extra.get("precision", "int16")) != np.dtype("<i2")
            or samples <= 0 or dat.stat().st_size != 2 * samples * channels
            or bounds.shape[1] != 2 or not len(bounds) or bounds[0, 0] != 0 or bounds[-1, 1] != samples
            or not np.array_equal(bounds, bounds.astype(np.int64))
            or not np.all(bounds[:, 1] > bounds[:, 0]) or not np.array_equal(bounds[1:, 0], bounds[:-1, 1])):
        raise ValueError(f"Inconsistent DAT, XML, session or MergePoints: {dat}")
    layout = load_channel_layout(root / "chanMap.mat", channels)
    selected = settings.resolved_chanmap_path()
    if selected and selected.is_file() and selected.resolve() != (root / "chanMap.mat").resolve():
        assert_channel_map_geometry(layout, load_channel_layout(selected, channels), context="Sorting DAT")
    paths = []
    if extra.get("recordingSegments"):
        rows = json.loads(extra["recordingSegments"])["segments"]
        paths = [Path(row["path"]) for row in rows]
        if not np.array_equal(bounds, [[row["start"], row["stop"]] for row in rows]):
            raise ValueError("Saved segment order disagrees with MergePoints.")
    np_info = load_output_metadata(dat)
    if np_info:
        paths = [Path(row["sourceFile"]) for row in np.atleast_1d(merge["sourceEpochs"]).reshape(-1)]
        if np_info["num_channels"] != channels or np_info["sampling_frequency"] != rate:
            raise ValueError("The saved WILD-X AP layout disagrees with the session.")
    if settings.subsession_order and not settings.multi_day_enabled and source is not None:
        from .io import discover_subsessions

        selected_paths = discover_subsessions(
            source, True, None, [], subsession_order=settings.subsession_order,
            subsession_exclusions=settings.subsession_exclusions,
            subsession_order_is_default=settings.subsession_order_is_default,
        )
        if not paths or len(selected_paths) != len(paths) or any(
            actual.resolve() != saved.resolve() and not (actual.is_dir() and saved.resolve().is_relative_to(actual.resolve()))
            for actual, saved in zip(selected_paths, paths)
        ):
            raise ValueError("The selected recordings or order differ from the existing DAT.")
    bad = set(int(ch) for ch in np.atleast_1d(session.get("channelTags", {}).get("Bad", {}).get("channels", [])).reshape(-1))
    bad = {ch - 1 for ch in bad} | set(settings.preprocess.reject_channels)
    if not bad.issubset(range(channels)):
        raise ValueError("Bad channel outside the selected DAT.")
    return PreprocessResult(
        basepath=source or root, basename=name, local_output_dir=local, dat_path=dat, lfp_path=None,
        session_mat_path=session_path, mergepoints_mat_path=merge_path, analog_event_paths=[],
        digital_event_paths=[], intermediate_dat_paths={}, n_channels=channels, sr=rate, sr_lfp=None,
        bad_channels_0based=sorted(bad), bad_channels_1based=[ch + 1 for ch in sorted(bad)],
        subsession_paths=paths, subsession_sample_counts=(bounds[:, 1] - bounds[:, 0]).astype(int).tolist(),
        recording_format="wildx_np" if np_info else None,
        gain_to_uV=np_info["ap_gain_to_uV"] if np_info else None, offset_to_uV=0. if np_info else None,
    )


def sorting_input_identity(result) -> str:
    from hashlib import sha256

    from src.execution.controller import _file_metadata_identity
    from .transfer import file_evidence

    dat = result.dat_path
    files = [dat, result.session_mat_path, result.mergepoints_mat_path, dat.with_suffix(".xml"),
             dat.parent / "chanMap.mat", dat.parent / "wildx_np_metadata.json"]
    keys = [_file_metadata_identity(p) for p in files]
    keys.append(file_evidence(dat)["sample_sha256"])
    return sha256("|".join(keys).encode()).hexdigest()


def saved_session_products(settings) -> list[Path] | None:
    """Reuse an intact session bundle only after verifying its timeline and map."""
    from .channel_layout import assert_channel_map_geometry, load_channel_layout
    from .io import validate_mat_output
    from .mergepoints import prepare_behavior_timeline
    from .segments import read_segments
    from .recording import _validate_existing_binary_size

    p = settings.preprocess
    output, source, name = settings.local_output_dir, settings.preprocess_source_path, settings.basename
    session = existing_product(output, source, f"{name}.session.mat", overwrite=p.overwrite)
    if session is None:
        return None
    root = session.parent
    merge, chanmap = root / f"{name}.MergePoints.events.mat", root / "chanMap.mat"
    if not merge.is_file() or not chanmap.is_file():
        return None
    extra = validate_mat_output(session, "session")["session"]["extracellular"]
    if not extra.get("recordingSegments"):
        return None  # The NP paths also check the acquisition receipts.
    info = read_segments(root)
    if not settings.subsession_order:
        return None
    selected = prepare_behavior_timeline(
        source, output, name, order=settings.subsession_order,
        exclusions=settings.subsession_exclusions, natural=settings.subsession_order_is_default,
    )
    if selected != merge.resolve():
        return None
    layout = load_channel_layout(chanmap, info["channels"])
    selected_map = settings.resolved_chanmap_path()
    if selected_map is not None and selected_map.is_file():
        assert_channel_map_geometry(
            layout, load_channel_layout(selected_map, info["channels"]), context="Existing session",
        )
    if not set(p.reject_channels).issubset(info["bad_channels"]):
        return None
    files = [session, merge, chanmap]
    if p.digital_inputs:
        digital = existing_product(output, source, "digitalIn.events.mat")
        if digital is None or digital.parent != root:
            return None
        validate_mat_output(digital, "digitalIn", load_payload=False)
        files.append(digital)
        if (root / "digitalin.dat").is_file():
            files.append(root / "digitalin.dat")
        elif any((Path(row["path"]).parent / "digitalin.dat").is_file() for row in info["segments"]):
            return None
    if p.analog_inputs:
        analog = root / f"{name}.analogInput.behavior.mat"
        pulses = root / f"{name}.pulses.events.mat"
        adc = root / "analogin.dat"
        if not all(path.is_file() for path in (analog, pulses, adc)):
            return None
        if any(Path(row["path"]).name == "continuous.dat" for row in info["segments"]):
            # Open Ephys needs the ADC reader's signed decoding and camera checks.
            return None
        validate_mat_output(analog, "analogInp", load_payload=False)
        if validate_mat_output(pulses, "pulses")["pulses"].get("cameraSyncOnly", False):
            return None
        files.extend((analog, pulses, adc))
    if p.make_lfp or p.state_score:
        lfp = existing_product(output, source, f"{name}.lfp")
        if lfp is None or lfp.parent != root or float(extra["srLfp"]) != p.lfp_fs:
            return None
        _validate_existing_binary_size(
            path=lfp, dtype="int16", num_channels=info["channels"], label="lfp",
            expected_frames=round(extra["nSamples"] * p.lfp_fs / info["rate"]), frame_tolerance=1,
        )
        files.append(lfp)
    if p.state_score:
        from .state_scoring import _check_state_ancestors, _expected_state_score_outputs

        emg, sleep_lfp, states, episodes, required = _expected_state_score_outputs(
            basepath=root, basename=name, save_lfp_mat=p.state_save_lfp_mat,
        )
        _check_state_ancestors(p, emg, sleep_lfp, required)
        if not all(path.is_file() and path.stat().st_size for path in required):
            return None
        for path, key in ((emg, "EMGFromLFP"), (states, "SleepState"), (episodes, "SleepStateEpisodes"),
                          (sleep_lfp, "SleepScoreLFP")):
            if path in required:
                validate_mat_output(path, key, load_payload=False)
        files.extend(required)
    return files


def matches_saved_dat(result, *, require_sorting=False):
    """Bind a transferred or previously generated DAT to its producer's evidence."""
    import yaml
    from .transfer import file_digest, file_evidence, stored_dat_digests

    root = result.dat_path.parent
    record = root / "preprocess_run.yaml"
    if not record.is_file():
        return False
    saved = yaml.safe_load(record.read_text(encoding="utf-8")) or {}
    stages = saved.get("stages", {})
    stage = stages.get("preprocess", {})
    outputs = (stage.get("result") or stage).get("outputs", {})
    proof = outputs.get("output_inventory", {}).get("metadata", {}).get("dat_evidence") or {}
    evidence = proof.get("output")
    inputs = proof.get("inputs")
    if not evidence or not inputs or not result.subsession_paths:
        return False
    try:
        current = {str(Path(p).resolve(strict=True)): file_evidence(Path(p)) for p in result.subsession_paths}
        if inputs != current:
            return False
        actual = file_evidence(result.dat_path)
        if saved.get("relocated_to_storage"):
            digest = stored_dat_digests(root).get(result.dat_path.name)
            if (not digest or evidence.get("sample_sha256") != actual["sample_sha256"]
                    or file_digest(result.dat_path) != digest):
                return False
        elif evidence != actual:
            return False
    except OSError:
        return False
    if require_sorting:
        sorted_stage = stages.get("sorting", {})
        sort_outputs = (sorted_stage.get("result") or sorted_stage).get("outputs", {})
        pre = sort_outputs.get("preprocess_result") or {}
        if not pre.get("dat_path") or Path(pre["dat_path"]).name != result.dat_path.name:
            return False
        if pre.get("bad_channels_0based") != result.bad_channels_0based:
            return False
        if pre.get("subsession_sample_counts") != result.subsession_sample_counts:
            return False
        # A new preprocessing pass invalidates an older sorting result.
        if not sorted_stage.get("result") or not stage.get("result"):
            return False
        run_id = stage.get("spec", {}).get("run_id")
        if not run_id or sorted_stage.get("spec", {}).get("run_id") != run_id:
            return False
    return True


def verify_phy_reference(config, prepared: Path, expected: str | None, *, reused=False) -> None:
    """Match every selected Phy target to one known binary before pairing stages."""
    from src.phy_metadata import resolve_phy_dat_path
    from src.postprocess.pipeline import _resolve_postprocess_targets
    from .transfer import file_digest

    targets = _resolve_postprocess_targets(config)
    if not targets:
        return
    reference = resolve_phy_dat_path(config.sorting_phy_folder) if config.sorting_phy_folder else None
    if not expected or reference is None or any(resolve_phy_dat_path(t) != reference for t in targets):
        raise ValueError("Existing Phy results must refer to one verified DAT. Check the recording order.")
    # Fresh preprocessing already froze the Phy digest at submission. For
    # reuse, matches_saved_dat verified the full Storage DAT instead.
    if reused and reference == prepared.resolve():
        return
    if file_digest(reference if reused else prepared) != expected:
        raise ValueError("The prepared DAT does not match the original Phy input. Check the recording order.")


def stored_preprocess(settings, *, pair_existing_sorting=False):
    """Only a compatible, transferred preprocessing result may stand in for a requested Run."""
    from src.execution.controller import _file_sha256
    from src.execution.session import _prior_stage_fingerprints, stage_fingerprints
    from .transfer import file_digest, stored_dat_digests
    import json

    source, local, name = settings.preprocess_source_path, settings.local_output_dir, settings.basename
    p = settings.preprocess
    if (p.overwrite or not p.save_concatenated_dat or settings.multi_day_enabled or source is None
            or local is None or (local / f"{name}.dat").exists() or not (source / f"{name}.dat").is_file()):
        return None
    record = source / "preprocess_run.yaml"
    digests = stored_dat_digests(source)
    if not record.is_file() or f"{name}.dat" not in digests:
        return None
    expected = stage_fingerprints({
        "settings": json.loads(settings.to_json()),
        "artifact_sha256": {"xml": _file_sha256(settings.resolved_xml_path()),
                            "chanmap": _file_sha256(settings.resolved_chanmap_path())},
    })
    if (_prior_stage_fingerprints(source) or {}).get("preprocess") != expected["preprocess"]:
        return None
    result = sorting_input(settings)
    if not matches_saved_dat(result):
        return None
    if p.save_raw:
        raw = source / f"{name}_raw.dat"
        if not raw.is_file() or raw.name not in digests or file_digest(raw) != digests[raw.name]:
            return None
    if pair_existing_sorting:
        verify_phy_reference(settings.to_postprocess_config(), result.dat_path, digests[result.dat_path.name], reused=True)
        settings.postprocess.dat_path = str(result.dat_path.resolve())
    return result
