"""Phy PC features and spike amplitudes from the analyzer's stored waveforms.

SpikeInterface 0.103.2 computes both by reading every spike from the recording
again (``ComputePrincipalComponents.run_for_all_spikes`` and the
``spike_amplitudes`` node pipeline), although with ``random_spikes`` method
"all" the ``waveforms`` extension already holds every spike's snippet. These
helpers recover the raw sample values from that snippet and apply exactly the
operations SpikeInterface applies to the recording, so the results are the
same while the recording is read only for the few spikes whose snippet was not
stored (spikes at the recording edges). If an assumption does not hold, they
fall back to the SpikeInterface computation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from spikeinterface.core.template_tools import (
    get_template_extremum_channel,
    get_template_extremum_channel_peak_shift,
)
from spikeinterface.postprocessing.spike_amplitudes import ComputeSpikeAmplitudes

_BLOCK_BYTES = 256 * 1024**2


class StoredWaveformsUnavailable(RuntimeError):
    """The stored waveforms cannot reproduce the SpikeInterface result."""


def _stored_waveforms(analyzer):
    """Return (waveforms, nbefore, nafter, spikes) when every spike's snippet is stored."""
    if analyzer.get_num_segments() != 1:
        raise StoredWaveformsUnavailable("only single-segment recordings are supported")
    if not (analyzer.has_extension("waveforms") and analyzer.has_extension("random_spikes")):
        raise StoredWaveformsUnavailable("analyzer has no stored waveforms")
    spikes = analyzer.sorting.to_spike_vector()
    selected = np.asarray(analyzer.get_extension("random_spikes").get_data())
    if selected.shape != (spikes.size,) or not np.array_equal(selected, np.arange(spikes.size)):
        raise StoredWaveformsUnavailable("waveforms are not stored for every spike")
    ext = analyzer.get_extension("waveforms")
    waveforms = ext.data["waveforms"]
    if waveforms.shape[0] != spikes.size or waveforms.shape[1] != ext.nbefore + ext.nafter:
        raise StoredWaveformsUnavailable("stored waveform layout differs from the spike vector")
    return waveforms, ext.nbefore, ext.nafter, spikes


def _unit_channel_table(analyzer, n_slots):
    """Per unit: (channel index per waveform slot, padded with -1; number of slots used)."""
    sparsity = analyzer.sparsity
    table = -np.ones((len(analyzer.unit_ids), n_slots), dtype=np.int64)
    counts = np.zeros(len(analyzer.unit_ids), dtype=np.int64)
    for unit_index, unit_id in enumerate(analyzer.unit_ids):
        chans = (np.arange(analyzer.get_num_channels()) if sparsity is None
                 else np.asarray(sparsity.unit_id_to_channel_indices[unit_id]))
        if chans.size > n_slots:
            raise StoredWaveformsUnavailable("sparsity has more channels than the stored waveforms")
        table[unit_index, :chans.size] = chans
        counts[unit_index] = chans.size
    return table, counts


def _raw_from_scaled(values, channels, analyzer):
    """Recover raw recording values from stored snippets and check the round trip.

    ``channels`` gives the recording channel index of each value (broadcastable;
    -1 marks padding). Stored values were made by ``get_traces(return_in_uV=True)``
    as ``float32(raw) * float32(gain) + float32(offset)``.
    """
    recording = analyzer.recording
    if not analyzer.return_in_uV or not recording.has_scaleable_traces():
        if recording.get_dtype().kind == "f":
            raise StoredWaveformsUnavailable("float recordings are not supported")
        raw = np.asarray(values, dtype=np.float64)
        if not np.array_equal(raw, np.rint(raw)):
            raise StoredWaveformsUnavailable("stored waveforms are not raw integer samples")
        return raw
    gains = np.append(recording.get_channel_gains().astype("float32", copy=False), np.float32(1))
    offsets = np.append(recording.get_channel_offsets().astype("float32", copy=False), np.float32(0))
    g, o = gains[channels], offsets[channels]
    raw = np.rint((values.astype(np.float64) - o) / g)
    if not np.array_equal(raw.astype(np.float32) * g + o, values):
        raise StoredWaveformsUnavailable("stored waveforms do not round-trip to raw samples")
    return raw


def _block_ranges(n_spikes, bytes_per_spike):
    step = max(1, _BLOCK_BYTES // max(1, bytes_per_spike))
    return [(start, min(n_spikes, start + step)) for start in range(0, n_spikes, step)]


def write_phy_pc_features(analyzer, output_folder: Path, job_kwargs: dict | None = None,
                          sparsity=None) -> None:
    """Write Phy ``pc_features.npy`` and ``pc_feature_ind.npy`` as ``export_to_phy`` does.

    Matches ``ComputePrincipalComponents.run_for_all_spikes`` for SpikeInterface
    0.103.2: each spike's raw (unscaled) snippet on its unit's sparse channels is
    projected with the fitted PCA model, and spikes whose window leaves the
    recording stay zero. Raw snippets are recovered from the stored waveforms;
    the recording is read only for spikes on the stored-waveform border.
    Falls back to ``run_for_all_spikes`` if the stored waveforms cannot be used.
    """
    output_folder = Path(output_folder)
    job_kwargs = dict(job_kwargs or {})
    if not analyzer.has_extension("principal_components"):
        # export_to_phy's own default when no PCA was computed.
        analyzer.compute("principal_components", n_components=5, mode="by_channel_local", **job_kwargs)
    pca_ext = analyzer.get_extension("principal_components")
    mode = pca_ext.params["mode"]
    if mode not in ("by_channel_local", "by_channel_global"):
        raise ValueError(f"Phy PC features need a by-channel PCA mode, not {mode!r}")
    file_path = output_folder / "pc_features.npy"
    try:
        _write_pc_features_from_waveforms(analyzer, pca_ext, file_path)
    except StoredWaveformsUnavailable as exc:
        print(f"[postprocess] PC features from the recording ({exc})", flush=True)
        if file_path.exists():
            file_path.unlink()
        pca_ext.run_for_all_spikes(file_path, **job_kwargs)

    used_sparsity = analyzer.sparsity if analyzer.is_sparse() else sparsity
    unit_ids = [u for u in analyzer.unit_ids if len(analyzer.sorting.get_unit_spike_train(u)) > 0]
    if used_sparsity is None:
        channel_inds = {u: np.arange(analyzer.get_num_channels()) for u in unit_ids}
    else:
        channel_inds = used_sparsity.unit_id_to_channel_indices
    max_channels = max(len(channel_inds[u]) for u in unit_ids)
    pc_feature_ind = -np.ones((len(unit_ids), max_channels), dtype="int64")
    for unit_index, unit_id in enumerate(unit_ids):
        pc_feature_ind[unit_index, :len(channel_inds[unit_id])] = channel_inds[unit_id]
    np.save(output_folder / "pc_feature_ind.npy", pc_feature_ind)


def _write_pc_features_from_waveforms(analyzer, pca_ext, file_path):
    waveforms, nbefore, nafter, spikes = _stored_waveforms(analyzer)
    n_spikes, n_samples, n_slots = waveforms.shape
    table, counts = _unit_channel_table(analyzer, n_slots)
    max_channels = int(counts.max()) if counts.size else 0
    n_components = pca_ext.params["n_components"]
    model = pca_ext.get_pca_model()
    shared = pca_ext.params["mode"] == "by_channel_global"
    models = None if shared else model

    seg_size = analyzer.recording.get_num_samples(segment_index=0)
    sample = spikes["sample_index"].astype(np.int64)
    # run_for_all_spikes projects these spikes; the waveform extension stored these.
    projected = (sample - nbefore >= 0) & (sample + nafter <= seg_size)
    stored = (sample >= nbefore) & (sample < seg_size - nafter)

    out = np.lib.format.open_memmap(file_path, mode="w+", dtype="float32",
                                    shape=(n_spikes, n_components, max_channels))
    channel_ids = analyzer.channel_ids
    for start, stop in _block_ranges(n_spikes, n_samples * n_slots * waveforms.dtype.itemsize):
        units = spikes["unit_index"][start:stop]
        chans = table[units][:, :max_channels]  # (n, slots)
        block = np.asarray(waveforms[start:stop, :, :max_channels])
        raw = np.zeros(block.shape, dtype=np.float64)
        keep = stored[start:stop]
        raw[keep] = _raw_from_scaled(block[keep], chans[keep][:, None, :], analyzer)
        for i in np.flatnonzero(projected[start:stop] & ~keep):
            used = chans[i][chans[i] >= 0]
            s = int(sample[start + i])
            traces = analyzer.recording.get_traces(start_frame=s - nbefore, end_frame=s + nafter,
                                                   channel_ids=channel_ids[used])
            raw[i, :, :used.size] = traces
        rows_ok = projected[start:stop]
        result = np.zeros((stop - start, n_components, max_channels), dtype=np.float32)
        for slot in range(max_channels):
            slot_chans = chans[:, slot]
            valid = (slot_chans >= 0) & rows_ok
            # One shared model in global mode; otherwise one model per channel.
            groups = [None] if shared else np.unique(slot_chans[valid])
            for chan in groups:
                rows = np.flatnonzero(valid if chan is None else (slot_chans == chan) & rows_ok)
                if rows.size == 0:
                    continue
                try:
                    pca = model if chan is None else models[chan]
                    result[rows, :, slot] = pca.transform(raw[rows, :, slot])
                except Exception:
                    # run_for_all_spikes leaves zeros where a channel model cannot transform.
                    pass
        out[start:stop] = result
    out.flush()
    del out


class _WaveformSpikeAmplitudes(ComputeSpikeAmplitudes):
    """``spike_amplitudes`` read from the stored waveforms instead of the recording."""

    def _run(self, verbose=False, **job_kwargs):
        try:
            amplitudes = _amplitudes_from_waveforms(self.sorting_analyzer, self.params["peak_sign"])
        except StoredWaveformsUnavailable as exc:
            print(f"[postprocess] spike amplitudes from the recording ({exc})", flush=True)
            return super()._run(verbose=verbose, **job_kwargs)
        self.run_info["pipeline_amplitude_implementation"] = "stored_waveforms_v1"
        self.data["amplitudes"] = amplitudes


def _amplitudes_from_waveforms(analyzer, peak_sign):
    """Match SpikeAmplitudeNode: the raw sample at the template peak on the extremum channel."""
    waveforms, nbefore, nafter, spikes = _stored_waveforms(analyzer)
    n_spikes, n_samples, n_slots = waveforms.shape
    table, _ = _unit_channel_table(analyzer, n_slots)
    recording = analyzer.recording
    extremum = get_template_extremum_channel(analyzer, peak_sign=peak_sign, outputs="index")
    shifts = get_template_extremum_channel_peak_shift(analyzer, peak_sign=peak_sign)
    unit_chan = np.array([extremum[u] for u in analyzer.unit_ids], dtype=np.int64)
    unit_shift = np.array([shifts[u] for u in analyzer.unit_ids], dtype=np.int64)
    unit_slot = np.empty(len(analyzer.unit_ids), dtype=np.int64)
    for unit_index, chan in enumerate(unit_chan):
        slots = np.flatnonzero(table[unit_index] == chan)
        if slots.size != 1:
            raise StoredWaveformsUnavailable("extremum channel is outside a unit's sparse channels")
        unit_slot[unit_index] = slots[0]
    if np.any(nbefore + unit_shift < 0) or np.any(nbefore + unit_shift >= n_samples):
        raise StoredWaveformsUnavailable("template peak lies outside the waveform window")

    seg_size = recording.get_num_samples(segment_index=0)
    sample = spikes["sample_index"].astype(np.int64)
    units = spikes["unit_index"]
    stored = (sample >= nbefore) & (sample < seg_size - nafter)
    peak = sample + unit_shift[units]
    if np.any(peak[~stored] < 0) or np.any(peak[~stored] >= seg_size):
        raise StoredWaveformsUnavailable("an edge spike's peak lies outside the recording")

    raw = np.zeros(n_spikes, dtype=np.float64)
    rows = np.flatnonzero(stored)
    rows_per_block = max(1, _BLOCK_BYTES // (n_samples * n_slots * waveforms.dtype.itemsize))
    for first in range(0, rows.size, rows_per_block):
        r = rows[first:first + rows_per_block]
        u = units[r]
        lo, hi = int(r[0]), int(r[-1]) + 1
        block = np.asarray(waveforms[lo:hi])  # contiguous read, then pick each spike's value
        values = block[r - lo, nbefore + unit_shift[u], unit_slot[u]]
        raw[r] = _raw_from_scaled(values, unit_chan[u], analyzer)
    for i in np.flatnonzero(~stored):
        p = int(peak[i])
        raw[i] = recording.get_traces(start_frame=p, end_frame=p + 1,
                                      channel_ids=[analyzer.channel_ids[unit_chan[units[i]]]])[0, 0]

    # Same operations and dtypes as SpikeAmplitudeNode.compute (including its use of
    # the channel gains as offsets in SpikeInterface 0.103.2).
    dtype = recording.get_dtype()
    amplitudes = raw.astype(dtype)
    if analyzer.return_in_uV and recording.has_scaleable_traces():
        gains = recording.get_channel_gains()
        amplitudes = amplitudes.astype("float32", copy=True)
        amplitudes *= gains[unit_chan[units]]
        amplitudes += gains[unit_chan[units]]
    return amplitudes


def compute_spike_amplitudes(analyzer, *, job_kwargs: dict):
    """Compute the standard ``spike_amplitudes`` extension from stored waveforms."""
    if analyzer.has_extension("spike_amplitudes"):
        analyzer.delete_extension("spike_amplitudes")
    for dependency in ComputeSpikeAmplitudes.depend_on:
        if not analyzer.has_extension(dependency):
            raise RuntimeError(f"spike amplitudes require the {dependency} extension")
    extension = _WaveformSpikeAmplitudes(analyzer)
    extension.set_params()
    extension.run(**job_kwargs)
    analyzer.extensions[extension.extension_name] = extension
    return extension
