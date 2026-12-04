import time

import numpy as np
import scipy.linalg
import spikeinterface as si
from sklearn.preprocessing import StandardScaler
from scipy.stats import chi2
from joblib import Parallel, delayed, effective_n_jobs
from threadpoolctl import threadpool_limits


def _read_waveform_requests(rec, requests, nb, na, *, max_chunk_samples=65536, log=None,
                            return_in_uV=True):
    """Read many spike sets' waveforms in one forward pass over the recording.

    Parameters
    ----------
    rec : BaseRecording
        Recording to read with ``get_traces(..., return_in_uV=True)``.
    requests : sequence of (array_like, array_like)
        ``(frames, channel_indices)`` per request; channel indices are positions in
        ``rec.get_channel_ids()`` and set the output channel order.
    nb, na : int
        Samples before and after each spike frame.
    max_chunk_samples : int, default 65536
        Maximum contiguous recording read, or one waveform if that is longer.
    log : callable, optional
        Called with a short progress message about every 10% of spikes.
    return_in_uV : bool, default True
        Passed to ``get_traces``; False returns raw sample values as float32.

    Returns
    -------
    list of np.ndarray
        One float32 array of shape ``(len(frames), nb + na, len(channel_indices))``
        per request, in request spike order. Spikes whose window leaves the
        recording, or that fall in a chunk the recording fails to read, stay zero.

    Notes
    -----
    All requested spikes are sorted by frame and read in contiguous chunks that
    cover every channel any request needs, so a spinning disk sees one forward
    scan instead of a random read per spike.
    """
    ns = nb + na
    outputs = [np.zeros((np.size(f), ns, len(c)), dtype=np.float32) for f, c in requests]
    if not requests:
        return outputs
    union = np.unique(np.concatenate([np.asarray(c, dtype=np.int64).reshape(-1) for _, c in requests]))
    if union.size == 0:
        return outputs
    local = [np.searchsorted(union, np.asarray(c, dtype=np.int64)) for _, c in requests]
    frames = np.concatenate([np.asarray(f, dtype=np.int64).reshape(-1) for f, _ in requests])
    req = np.concatenate([np.full(np.size(f), i, dtype=np.int64) for i, (f, _) in enumerate(requests)])
    row = np.concatenate([np.arange(np.size(f), dtype=np.int64) for f, _ in requests])
    valid = (frames - nb >= 0) & (frames + na <= rec.get_total_samples())
    order = np.flatnonzero(valid)[np.argsort(frames[valid], kind="stable")]
    frames, req, row = frames[order], req[order], row[order]
    ch_ids_rec = rec.get_channel_ids()
    union_ids = [ch_ids_rec[i] for i in union]
    limit = max(ns, int(max_chunk_samples))
    window = np.arange(ns)

    n = frames.size
    next_report = 0.1
    t0 = time.monotonic()
    first = 0
    while first < n:
        start = int(frames[first]) - nb
        # Every spike whose window ends within start + limit joins this read.
        stop = max(first + 1, int(np.searchsorted(frames, start + limit - na, side="right")))
        end = int(frames[stop - 1]) + na
        try:
            chunk = rec.get_traces(start_frame=start, end_frame=end,
                                   channel_ids=union_ids, return_in_uV=return_in_uV)
        except Exception:
            chunk = None
        if chunk is not None:
            offsets = frames[first:stop] - nb - start
            in_chunk = offsets + ns <= chunk.shape[0]
            r_chunk, rows, offsets = req[first:stop][in_chunk], row[first:stop][in_chunk], offsets[in_chunk]
            for r in np.unique(r_chunk):
                m = r_chunk == r
                idx = offsets[m][:, None] + window
                outputs[r][rows[m]] = chunk[idx[:, :, None], local[r][None, None, :]]
        # Drop the previous read before allocating the next chunk.
        del chunk
        first = stop
        if log is not None and first >= next_report * n:
            log(f"read {first}/{n} spikes ({100 * first / n:.0f}%), {time.monotonic() - t0:.0f} s")
            next_report = np.floor(10 * first / n) / 10 + 0.1
    return outputs


def _ptp_amplitudes(waveforms, best_ch):
    if waveforms.size == 0:
        return np.asarray([], dtype=np.float32)
    return np.ptp(waveforms[:, :, best_ch], axis=1)


def _mad_amplitude_mask(clean_amp, cand_amp, mad_scale):
    clean_amp = np.asarray(clean_amp, dtype=np.float32)
    cand_amp = np.asarray(cand_amp, dtype=np.float32)
    if clean_amp.size == 0 or cand_amp.size == 0:
        return np.zeros(cand_amp.shape, dtype=bool)
    median_amp = float(np.median(clean_amp))
    mad_amp = float(np.median(np.abs(clean_amp - median_amp)))
    tol = max(float(mad_scale) * mad_amp, 1e-6)
    return np.abs(cand_amp - median_amp) <= tol


def autosplit_outliers_pca(
    analyzer,
    # ---- Distance Gate Parameters (Main) ----
    contamination: float = 0.05,
    threshold_mode: str = "empirical",
    random_state: int = 42,
    min_clean_frac: float = 0.50,
    relax_factor: float = 0.5,
    # ---- Waveform similarity (Rescue) ----
    use_waveform_gate: bool = True,
    wf_threshold: float = 0.9,
    wf_template_max: int | None = 1000,
    wf_n_chans: int = 10,
    wf_center: str = "demean",
    amp_mad_scale: float = 3.0,
    # ---- Output Control ----
    squeeze_all_outlier_to_new: bool = True,
    min_spikes: int = 10,
    return_details: bool = False,
    verbose: bool = True,
    # ---- Parallelism ----
    n_jobs: int = -1,
    *,
    max_workers: int = 4,
    waveform_batch_size: int = 256,
    waveform_chunk_samples: int = 65536,
    waveform_memory_bytes: int = 8 * 1024**3,
):
    """
    Split per-unit outliers using PCA features and Mahalanobis distance with an optional waveform rescue gate.
    Returns a new Sorting object with 0-indexed integer IDs.

    Parameters
    ----------
    analyzer : SortingAnalyzer
        SpikeInterface SortingAnalyzer object with 'principal_components' extension computed.
    contamination : float, default 0.05
        The estimated fraction of outliers in each unit. Determines the distance threshold.
    threshold_mode : str, default "empirical"
        Method to calculate the distance threshold:
        - "empirical": Uses the (1 - contamination) quantile of the calculated distances.
        - "adaptive_chi2": Uses Chi-squared theory with data-driven scale correction based on median distance.
    random_state : int, default 42
        Seed for the random number generator used in waveform subsampling.
    min_clean_frac : float, default 0.50
        The minimum fraction of spikes that must remain in the "clean" cluster.
        If the threshold would remove more than this, the threshold is relaxed.
    relax_factor : float, default 0.5
        Factor used to reduce the contamination rate when relaxing the threshold.
    use_waveform_gate : bool, default True
        If True, spikes flagged as outliers by PCA distance are checked against the unit's
        average template. If they are sufficiently similar, they are "rescued" (not split).
    wf_threshold : float, default 0.9
        Cosine similarity threshold for rescuing spikes. Values closer to 1.0 are stricter.
    wf_template_max : int | None, default 1000
        Maximum number of clean spikes to use for computing the reference template.
        Clean spikes are randomly sampled up to this number for efficiency.
        If None, all clean spikes are used (may be slow for large units).
    wf_n_chans : int, default 20
        Number of best channels (based on PTP) to use for the waveform gate.
    wf_center : str, default "demean"
        Waveform centering method ("demean" or None).
    amp_mad_scale : float, default 3.0
        Candidate spikes are rescued only if their best-channel PTP amplitude lies within
        `median(clean_amp) +/- amp_mad_scale * MAD(clean_amp)`.

    squeeze_all_outlier_to_new : bool, default True
        If True, the outliers are moved to a new unit. If False, they are effectively discarded from the sorting.
    min_spikes : int, default 50
        Minimum number of spikes required to create a new outlier unit.
        If the number of outliers is less than this threshold, they are discarded instead of being assigned a new ID.
    return_details : bool, default False
        If True, returns a dictionary containing action details for each original unit.
    verbose : bool, default True
        If True, prints progress and split information to the console.
    n_jobs : int, default -1
        Requested parallel jobs for unit processing. -1 requests all available CPUs.
        Uses thread-based parallelism (safe for SpikeInterface recordings).
    max_workers : int, default 4
        Upper bound on simultaneous distance-gate unit jobs, whose dense PCA arrays can
        be large. Each job uses one BLAS thread; this limit affects scheduling, not split
        criteria.
    waveform_batch_size : int, default 256
        Maximum candidate waveforms evaluated together by the rescue gate.
    waveform_chunk_samples : int, default 65536
        Maximum contiguous recording read, or one waveform if that is longer.
    waveform_memory_bytes : int, default 8 GiB
        Budget for the rescue gate's waveforms. The gate reads the waveforms of every
        unit in one forward pass over the recording; units are split into more passes
        only when their waveforms together exceed this budget. A single unit larger
        than the budget gets its own pass.

    Returns
    -------
    sorting_out : si.NumpySorting
        A new sorting object with split units.
    details : dict, optional
        Only returned if return_details is True. Maps original UIDs to split information.
    """

    for name, value in (("max_workers", max_workers),
                        ("waveform_batch_size", waveform_batch_size),
                        ("waveform_chunk_samples", waveform_chunk_samples),
                        ("waveform_memory_bytes", waveform_memory_bytes)):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    rng = np.random.default_rng(random_state)

    # ==========================================================================
    #  1. Preparation
    # ==========================================================================
    sorting = analyzer.sorting
    fs = sorting.get_sampling_frequency()

    if not analyzer.has_extension("principal_components"):
        raise RuntimeError("Missing 'principal_components' extension.")
    
    pc_ext = analyzer.get_extension("principal_components")
    
    # Waveform rescue prep
    recording = getattr(analyzer, "recording", None)
    templates = None
    uid_to_uindex = None
    analyzer_ms_before = None
    analyzer_ms_after = None

    if use_waveform_gate:
        if recording is None: raise RuntimeError("Analyzer needs recording for waveform gate.")
        if not analyzer.has_extension("templates"):
            analyzer.compute("templates", operators=["average"])
        
        ext_tmpl = analyzer.get_extension("templates")
        try: templates = ext_tmpl.get_data(operator="average")
        except: templates = ext_tmpl.get_data()
        
        # Get ms_before/after from analyzer's waveform extension
        if analyzer.has_extension("waveforms"):
            wf_ext = analyzer.get_extension("waveforms")
            # Get parameters from extension's params attribute
            if hasattr(wf_ext, 'params'):
                analyzer_ms_before = wf_ext.params.get('ms_before', 1.0)
                analyzer_ms_after = wf_ext.params.get('ms_after', 2.0)
            else:
                # Fallback: use default values
                analyzer_ms_before = 1.0
                analyzer_ms_after = 2.0
        else:
            # Fallback to default SpikeInterface values
            analyzer_ms_before = 1.0
            analyzer_ms_after = 2.0
        
        unit_ids_order = sorting.get_unit_ids()
        uid_to_uindex = {uid: i for i, uid in enumerate(unit_ids_order)}

    # ==========================================================================
    #  2. Helper Functions
    # ==========================================================================
    def _compute_stable_dist(features):
        scaler = StandardScaler()
        try:
            X_scaled = scaler.fit_transform(features)
        except ValueError:
            return None

        cov = np.cov(X_scaled, rowvar=False)
        cov += np.eye(cov.shape[0]) * 1e-6

        mu = np.mean(X_scaled, axis=0)
        diff = X_scaled - mu  # (n_spikes, n_dims)

        try:
            # Cholesky: ~3x faster than SVD for positive-definite Î£.
            # dÂ² = ||Lâ»Â¹(x-Î¼)||Â²  avoids forming Î£â»Â¹ explicitly.
            L, lower = scipy.linalg.cho_factor(cov, lower=True, check_finite=False)
            z = scipy.linalg.solve_triangular(L, diff.T, lower=True, check_finite=False)  # (n_dims, n_spikes)
            d2 = np.einsum('ij,ij->j', z, z)  # sum of squares per spike
        except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
            # Fallback: diagonal approximation
            diag_var = np.clip(np.diag(cov), 1e-8, None)
            d2 = np.sum((diff ** 2) / diag_var, axis=1)

        return np.sqrt(d2)

    def _cosine_scores(W, tmpl_win, c_mode):
        X = W.reshape(W.shape[0], -1)
        t = tmpl_win.reshape(-1)
        if c_mode == "demean":
            X = X - X.mean(axis=1, keepdims=True)
            t = t - t.mean()
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        tn = t / (np.linalg.norm(t) + 1e-12)
        return (Xn @ tn)

    # ==========================================================================
    #  3. Per-unit distance gate (PCA only; parallelizable)
    # ==========================================================================
    if use_waveform_gate:
        nb = int(round(analyzer_ms_before * fs / 1000.0))
        na = int(round(analyzer_ms_after * fs / 1000.0))
        n_samp = recording.get_num_samples(segment_index=0)

    def _gate_unit(uid, rng_seed):
        """Return ("done", result) or ("gated", uid, frames, out_mask, rescue_plan, log)."""
        rng_u = np.random.default_rng(rng_seed)
        log_lines = []

        # --- Load spike train first (cheap) ---
        try:
            spike_frames = sorting.get_unit_spike_train(unit_id=uid)
        except Exception:
            log_lines.append(f"unit {uid}: spike_train load error")
            return "done", (uid, None, None, {"action": "error_load_spike_train", "clean_new_id": None}, log_lines)

        n_total = int(spike_frames.size)

        # --- Early drop (small original units) ---
        if n_total < min_spikes:
            log_lines.append(
                f"unit {uid} (orig): discarded ({n_total} spikes) [below min_spikes={min_spikes}]"
            )
            return "done", (uid, None, None, {"clean_new_id": None, "action": "discard_small", "n_total": n_total}, log_lines)

        # --- Load PCA ---
        try:
            if hasattr(pc_ext, "get_projections_one_unit"):
                pca_data = pc_ext.get_projections_one_unit(unit_id=uid)
            else:
                pca_data = pc_ext.get_data(unit_id=uid)
        except Exception:
            pca_data = None

        if pca_data is None:
            log_lines.append(f"unit {uid} (orig): keep all ({n_total} spikes) [no-pca]")
            return "done", (uid, spike_frames, None, {"action": "passthrough_no_pca", "n_total": n_total}, log_lines)

        features_flat = pca_data.reshape(n_total, -1)
        n_dims = features_flat.shape[1]

        # --- A. Distance Gate ---
        d_dist = _compute_stable_dist(features_flat)
        if d_dist is None:
            return "done", (uid, spike_frames, None, {"action": "error_math"}, log_lines)

        if threshold_mode == "empirical":
            thr_val = np.quantile(d_dist, 1.0 - contamination)
        elif threshold_mode == "adaptive_chi2":
            theo_thr_sq = chi2.ppf(1.0 - contamination, df=n_dims)
            d2 = d_dist ** 2
            median_d2 = np.median(d2)
            expected_median = chi2.median(df=n_dims)
            scale_factor = median_d2 / expected_median
            thr_val = np.sqrt(theo_thr_sq * scale_factor)
        else:
            raise ValueError(f"Unknown threshold_mode: {threshold_mode}")

        out_mask = d_dist > thr_val

        # Safety Relax
        n_out = out_mask.sum()
        if (n_total - n_out) / n_total < min_clean_frac:
            c_relax = max(1e-4, contamination * relax_factor)
            if threshold_mode == "adaptive_chi2":
                theo_thr_sq = chi2.ppf(1.0 - c_relax, df=n_dims)
                d2 = d_dist ** 2
                median_d2 = np.median(d2)
                expected_median = chi2.median(df=n_dims)
                scale_factor = median_d2 / expected_median
                thr_val = np.sqrt(theo_thr_sq * scale_factor)
            else:
                thr_val = np.quantile(d_dist, 1.0 - c_relax)
            out_mask = d_dist > thr_val

        # --- B. Plan the waveform rescue; waveforms are read later for all units at once ---
        plan = None
        if use_waveform_gate and recording is not None:
            cand_idx = np.flatnonzero(out_mask)
            clean_idx = np.flatnonzero(~out_mask)

            if cand_idx.size > 0 and clean_idx.size > 0:
                if templates is not None and uid in uid_to_uindex:
                    tmpl_full = templates[uid_to_uindex[uid]]
                    ptp = np.ptp(tmpl_full, axis=0)
                else:
                    ptp = np.ones(recording.get_num_channels())
                ch_inds = np.argsort(ptp)[-wf_n_chans:][::-1] if wf_n_chans < ptp.size else np.arange(ptp.size)

                if wf_template_max and clean_idx.size > wf_template_max:
                    tmpl_pick = rng_u.choice(clean_idx, size=int(wf_template_max), replace=False)
                else:
                    tmpl_pick = clean_idx

                valid_tmpl = (spike_frames[tmpl_pick] - nb >= 0) & (spike_frames[tmpl_pick] + na <= n_samp)
                tmpl_pick = tmpl_pick[valid_tmpl]

                if tmpl_pick.size > 10:
                    valid_cand = (spike_frames[cand_idx] - nb >= 0) & (spike_frames[cand_idx] + na <= n_samp)
                    plan = (ch_inds, tmpl_pick, cand_idx[valid_cand])

        return "gated", (uid, spike_frames, out_mask, plan, log_lines)

    def _rescue(spike_frames, out_mask, plan, W_tmpl, W_cand_all):
        """Clear outlier flags for candidates that match the unit's clean template."""
        _, _, c_valid_idx = plan
        valid_clean = np.any(W_tmpl != 0, axis=(1, 2))
        W_clean = W_tmpl[valid_clean]
        if W_clean.shape[0] <= 10:
            return

        clean_template = np.mean(W_clean, axis=0)
        best_ch = int(np.argmax(np.ptp(clean_template, axis=0)))
        clean_amp = _ptp_amplitudes(W_clean, best_ch)

        for first in range(0, c_valid_idx.size, waveform_batch_size):
            batch_indices = c_valid_idx[first:first + waveform_batch_size]
            W_cand = W_cand_all[first:first + waveform_batch_size]
            valid_wf = np.any(W_cand != 0, axis=(1, 2))
            W_valid = W_cand[valid_wf]
            c_valid = batch_indices[valid_wf]

            if c_valid.size > 0:
                s_cand = _cosine_scores(W_valid, clean_template, wf_center)
                cand_amp = _ptp_amplitudes(W_valid, best_ch)
                amp_ok = _mad_amplitude_mask(clean_amp, cand_amp, amp_mad_scale)
                rescued_mask = (s_cand >= wf_threshold) & amp_ok
                out_mask[c_valid[rescued_mask]] = False

    def _finish(uid, spike_frames, out_mask, log_lines):
        # --- C. Build results ---
        cln_fr = spike_frames[~out_mask]
        nz_fr = spike_frames[out_mask]
        outlier_fr = nz_fr if (nz_fr.size >= min_spikes and squeeze_all_outlier_to_new) else None

        if nz_fr.size == 0:
            log_lines.append(f"unit {uid} (orig): keep all ({spike_frames.size} spikes)")
        elif outlier_fr is not None:
            log_lines.append(
                f"unit {uid} (orig): keep {cln_fr.size} clean | split {nz_fr.size} outliers"
            )
        else:
            log_lines.append(
                f"unit {uid} (orig): keep {cln_fr.size} clean | discard {nz_fr.size} outliers"
            )

        detail = {"n_clean": int(cln_fr.size), "n_outlier": int(nz_fr.size)}
        return uid, cln_fr if cln_fr.size > 0 else None, outlier_fr, detail, log_lines

    # ==========================================================================
    #  4. Run: distance gate in parallel threads, then the rescue's waveforms
    #     for many units in one forward pass over the recording
    # ==========================================================================
    orig_unit_ids = sorting.get_unit_ids()
    seeds = rng.integers(0, 2**31, size=len(orig_unit_ids)).tolist()
    workers = min(effective_n_jobs(n_jobs), max_workers, max(1, len(orig_unit_ids)))
    if verbose:
        print(f"[autosplit] {len(orig_unit_ids)} units; workers={workers} "
              f"(requested={n_jobs}, cap={max_workers}); waveform_batch_size={waveform_batch_size}",
              flush=True)
    with threadpool_limits(limits=1, user_api="blas"):
        gated = Parallel(n_jobs=workers, prefer="threads")(
            delayed(_gate_unit)(uid, seed)
            for uid, seed in zip(orig_unit_ids, seeds)
        )

    results = [None] * len(gated)
    pending = []  # (position, rescue bytes) for units with a rescue plan
    for pos, (kind, payload) in enumerate(gated):
        if kind == "done":
            results[pos] = payload
            continue
        uid, spike_frames, out_mask, plan, log_lines = payload
        if plan is None:
            results[pos] = _finish(uid, spike_frames, out_mask, log_lines)
        else:
            ch_inds, tmpl_pick, c_valid_idx = plan
            n_bytes = (tmpl_pick.size + c_valid_idx.size) * (nb + na) * len(ch_inds) * 4
            pending.append((pos, n_bytes))

    # Group units so each group's waveforms fit in waveform_memory_bytes; one pass per group.
    groups = []
    group, group_bytes = [], 0
    for pos, n_bytes in pending:
        if group and group_bytes + n_bytes > waveform_memory_bytes:
            groups.append(group)
            group, group_bytes = [], 0
        group.append(pos)
        group_bytes += n_bytes
    if group:
        groups.append(group)

    if verbose and pending:
        n_tmpl = sum(gated[pos][1][3][1].size for pos, _ in pending)
        n_cand = sum(gated[pos][1][3][2].size for pos, _ in pending)
        print(f"[autosplit] waveform gate: {len(pending)} units, {n_tmpl} template + {n_cand} candidate "
              f"spikes, {sum(b for _, b in pending) / 1024**3:.2f} GiB in {len(groups)} read pass(es)",
              flush=True)

    for g, group in enumerate(groups, start=1):
        requests = []
        for pos in group:
            uid, spike_frames, out_mask, (ch_inds, tmpl_pick, c_valid_idx), _ = gated[pos][1]
            requests.append((spike_frames[tmpl_pick], ch_inds))
            requests.append((spike_frames[c_valid_idx], ch_inds))
        label = f"[autosplit] pass {g}/{len(groups)}"
        waveforms = _read_waveform_requests(
            recording, requests, nb, na, max_chunk_samples=waveform_chunk_samples,
            log=(lambda msg, label=label: print(f"{label}: {msg}", flush=True)) if verbose else None,
        )
        del requests
        for k, pos in enumerate(group):
            uid, spike_frames, out_mask, plan, log_lines = gated[pos][1]
            _rescue(spike_frames, out_mask, plan, waveforms[2 * k], waveforms[2 * k + 1])
            waveforms[2 * k] = waveforms[2 * k + 1] = None
            results[pos] = _finish(uid, spike_frames, out_mask, log_lines)
        del waveforms
    del gated

    # ==========================================================================
    #  5. Reconstruct output in original unit order
    # ==========================================================================
    final_spike_trains = []
    details = {}

    for uid, cln_fr, nz_fr, detail, log_lines in results:
        if verbose:
            for line in log_lines:
                print(line)

        assigned_clean_id = None
        assigned_split_id = None

        if cln_fr is not None:
            assigned_clean_id = len(final_spike_trains)
            final_spike_trains.append(cln_fr)

        if nz_fr is not None:
            assigned_split_id = len(final_spike_trains)
            final_spike_trains.append(nz_fr)

        detail["clean_new_id"] = assigned_clean_id
        detail["split_new_id"] = assigned_split_id
        details[uid] = detail

    # ==========================================================================
    #  6. Construct Output Sorting
    # ==========================================================================
    spikes_list = []
    labels_list = []

    contiguous_id = 0
    for times in final_spike_trains:
        if times.size > 0:
            spikes_list.append(times)
            labels_list.append(np.full(times.size, contiguous_id, dtype=np.int64))
            contiguous_id += 1

    if spikes_list:
        times_concat = np.concatenate(spikes_list)
        labels_concat = np.concatenate(labels_list)
        order = np.argsort(times_concat)
        sorting_out = si.NumpySorting.from_samples_and_labels(
            times_concat[order], labels_concat[order], fs
        )
    else:
        sorting_out = si.NumpySorting.from_samples_and_labels(
            np.array([], dtype=np.int64), np.array([], dtype=np.int64), fs
        )

    if verbose:
        print(f"\n[Summary] Output: {contiguous_id} units (0 to {contiguous_id - 1})")

    return (sorting_out, details) if return_details else sorting_out
