"""Build the final stage's waveforms from an earlier stage's stored waveforms.

The final (post-split) analyzer extracts every spike's waveform again, a full
pass over the recording, although the curation stage already stored a waveform
for every spike. A stored sample is the recording at that frame and channel,
whatever unit it was stored under, so each final spike's waveform can be copied
from an earlier spike at the same frame on every channel that spike stored.
Only channels no earlier spike at that frame covered are read from the
recording, in one forward pass. The result is the array SpikeInterface's
``ComputeWaveforms`` would write; any unmet assumption falls back to it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from spikeinterface.core.analyzer_extension_core import ComputeWaveforms

from .unit_split import _read_waveform_requests

_BLOCK_BYTES = 256 * 1024**2


@dataclass(frozen=True)
class StoredWaveformSource:
    """Where an earlier stage's every-spike waveforms live, and how to index them."""

    path: Path
    samples: np.ndarray  # sorted spike frames, one per stored row
    units: np.ndarray  # unit index per stored row
    unit_channel_slot: np.ndarray  # (n_units, n_channels): slot of a channel in a unit's rows, or -1
    nbefore: int
    nafter: int
    dtype: str
    return_in_uV: bool
    num_samples: int
    channel_ids: tuple


def stored_waveform_source(analyzer) -> StoredWaveformSource | None:
    """Describe ``analyzer``'s stored waveforms if they cover every spike on disk.

    Returns None (use SpikeInterface) for in-memory analyzers, sampled spikes,
    multi-segment recordings or a missing waveform file.
    """
    if getattr(analyzer, "format", None) != "binary_folder" or analyzer.get_num_segments() != 1:
        return None
    if not (analyzer.has_extension("waveforms") and analyzer.has_extension("random_spikes")):
        return None
    spikes = analyzer.sorting.to_spike_vector()
    selected = np.asarray(analyzer.get_extension("random_spikes").get_data())
    if selected.shape != (spikes.size,) or not np.array_equal(selected, np.arange(spikes.size)):
        return None
    ext = analyzer.get_extension("waveforms")
    path = Path(analyzer.folder) / "extensions" / "waveforms" / "waveforms.npy"
    if not path.is_file():
        return None
    stored = np.load(path, mmap_mode="r")
    if stored.shape[:2] != (spikes.size, ext.nbefore + ext.nafter):
        return None
    n_channels = analyzer.get_num_channels()
    slot = -np.ones((len(analyzer.unit_ids), n_channels), dtype=np.int32)
    for unit_index, unit_id in enumerate(analyzer.unit_ids):
        chans = (np.arange(n_channels) if analyzer.sparsity is None
                 else np.asarray(analyzer.sparsity.unit_id_to_channel_indices[unit_id]))
        if chans.size > stored.shape[2]:
            return None
        slot[unit_index, chans] = np.arange(chans.size)
    return StoredWaveformSource(
        path=path, samples=spikes["sample_index"].astype(np.int64), units=spikes["unit_index"].copy(),
        unit_channel_slot=slot, nbefore=int(ext.nbefore), nafter=int(ext.nafter),
        dtype=np.dtype(ext.params["dtype"]).str, return_in_uV=bool(analyzer.return_in_uV),
        num_samples=int(analyzer.get_num_samples(segment_index=0)),
        channel_ids=tuple(analyzer.channel_ids),
    )


class _ReusedWaveforms(ComputeWaveforms):
    """``waveforms`` filled from a ``StoredWaveformSource`` instead of the recording."""

    source: StoredWaveformSource | None = None
    memory_bytes: int = 8 * 1024**3

    def _run(self, verbose=False, **job_kwargs):
        reason = _incompatibility(self, self.source)
        if reason is not None:
            print(f"[postprocess] waveforms from the recording ({reason})", flush=True)
            return super()._run(verbose=verbose, **job_kwargs)
        self.data.clear()
        copied, read = _fill_from_source(self, self.source, self.memory_bytes)
        self.run_info["pipeline_waveform_implementation"] = "reused_stage_waveforms_v1"
        self.run_info["pipeline_waveform_spikes_read"] = int(read)
        print(f"[postprocess] waveforms: {copied} spike-channels copied from the curation stage, "
              f"{read} spikes read from the recording", flush=True)


def _incompatibility(ext, source):
    analyzer = ext.sorting_analyzer
    if source is None:
        return "no stored waveforms"
    if ext.format not in ("binary_folder", "memory") or analyzer.get_num_segments() != 1:
        return "unsupported analyzer format"
    if (ext.nbefore, ext.nafter) != (source.nbefore, source.nafter):
        return "waveform window differs"
    if np.dtype(ext.params["dtype"]).str != source.dtype or bool(analyzer.return_in_uV) != source.return_in_uV:
        return "waveform dtype or scaling differs"
    if (tuple(analyzer.channel_ids) != source.channel_ids
            or analyzer.get_num_samples(segment_index=0) != source.num_samples):
        return "recording differs"
    spikes = analyzer.sorting.to_spike_vector()
    selected = np.asarray(analyzer.get_extension("random_spikes").get_data())
    if selected.shape != (spikes.size,) or not np.array_equal(selected, np.arange(spikes.size)):
        return "random spikes do not cover every spike"
    return None


def _fill_from_source(ext, source, memory_bytes):
    analyzer = ext.sorting_analyzer
    spikes = analyzer.sorting.to_spike_vector()
    n_spikes, ns = spikes.size, ext.nbefore + ext.nafter
    n_channels = analyzer.get_num_channels()
    if analyzer.sparsity is None:
        table = np.tile(np.arange(n_channels), (len(analyzer.unit_ids), 1))
    else:
        mask = analyzer.sparsity.mask
        width = int(mask.sum(axis=1).max()) if mask.size else 0
        table = -np.ones((len(analyzer.unit_ids), width), dtype=np.int64)
        for unit_index in range(len(analyzer.unit_ids)):
            chans = np.flatnonzero(mask[unit_index])  # ComputeWaveforms' channel order
            table[unit_index, :chans.size] = chans
    width = table.shape[1]
    shape = (int(n_spikes), int(ns), int(width))
    dtype = np.dtype(ext.params["dtype"])
    if ext.format == "binary_folder":
        file_path = ext._get_binary_extension_folder() / "waveforms.npy"
        out = np.lib.format.open_memmap(file_path, mode="w+", dtype=dtype, shape=shape)
    else:
        out = np.zeros(shape, dtype=dtype)

    stored_src = np.load(source.path, mmap_mode="r")
    sample = spikes["sample_index"].astype(np.int64)
    units = spikes["unit_index"]
    # ComputeWaveforms extracts these spikes; the rest stay zero.
    in_range = (sample >= ext.nbefore) & (sample < source.num_samples - ext.nafter)
    lo_all = np.searchsorted(source.samples, sample, side="left")
    hi_all = np.searchsorted(source.samples, sample, side="right")

    missing_rows = []
    copied = 0
    step = max(1, _BLOCK_BYTES // max(1, ns * max(width, stored_src.shape[2]) * dtype.itemsize))
    for start in range(0, n_spikes, step):
        stop = min(n_spikes, start + step)
        rows = np.arange(start, stop)
        need = table[units[rows]]  # (n, width) channel per slot, -1 = padding
        need[~in_range[rows]] = -1
        todo = need >= 0
        block = np.zeros((rows.size, ns, width), dtype=dtype)
        lo, hi = lo_all[rows], hi_all[rows]
        if np.any(hi > lo):
            r0, r1 = int(lo[hi > lo].min()), int(hi[hi > lo].max())
            src_block = np.asarray(stored_src[r0:r1])  # sequential: both vectors are frame sorted
            for k in range(int((hi - lo).max())):
                cand = lo + k
                has = (cand < hi)[:, None] & todo
                if not has.any():
                    break
                src_rows = np.where(cand < hi, cand, lo)
                src_slot = source.unit_channel_slot[source.units[np.minimum(src_rows, source.units.size - 1)][:, None],
                                                    np.maximum(need, 0)]
                take = has & (src_slot >= 0)
                i, j = np.nonzero(take)
                if i.size:
                    block[i, :, j] = src_block[src_rows[i] - r0, :, src_slot[i, j]]
                    todo[i, j] = False
                    copied += i.size
        out[start:stop] = block
        missing_rows.append(rows[np.any(todo, axis=1)])
    del stored_src

    missing = np.concatenate(missing_rows) if missing_rows else np.zeros(0, dtype=np.int64)
    read = int(missing.size)
    if read:
        # Read each such spike's full channel set; recording samples equal any copied ones.
        groups, group, used = [], [], 0
        for unit_index in np.unique(units[missing]):
            rows = missing[units[missing] == unit_index]
            n_bytes = rows.size * ns * width * 4
            if group and used + n_bytes > memory_bytes:
                groups.append(group)
                group, used = [], 0
            group.append((unit_index, rows))
            used += n_bytes
        if group:
            groups.append(group)
        for group in groups:
            requests = []
            for unit_index, rows in group:
                chans = table[unit_index][table[unit_index] >= 0]
                requests.append((sample[rows], chans))
            waveforms = _read_waveform_requests(analyzer.recording, requests, ext.nbefore, ext.nafter,
                                                max_chunk_samples=65536,
                                                return_in_uV=bool(analyzer.return_in_uV))
            for (unit_index, rows), wf in zip(group, waveforms):
                out[rows, :, :wf.shape[2]] = wf.astype(dtype, copy=False)
            del waveforms
    if isinstance(out, np.memmap):
        out.flush()
    ext.data["waveforms"] = out
    return copied, read


def compute_waveforms(analyzer, *, source: StoredWaveformSource | None, job_kwargs: dict,
                      memory_bytes: int = 8 * 1024**3):
    """Compute the standard ``waveforms`` extension, reusing ``source`` when possible."""
    if analyzer.has_extension("waveforms"):
        analyzer.delete_extension("waveforms")
    extension = _ReusedWaveforms(analyzer)
    extension.source = source
    extension.memory_bytes = memory_bytes
    extension.set_params()
    extension.run(**job_kwargs)
    analyzer.extensions[extension.extension_name] = extension
    return extension
