from types import SimpleNamespace

import numpy as np
import pytest
import spikeinterface as si

import src.postprocess.fast_features as fast
import src.postprocess.pipeline as pipeline
from src.postprocess.principal_components import compute_principal_components


def make_analyzer(tmp_path, *, gain=0.30517578125, offset=0.0, method="all"):
    rng = np.random.default_rng(7)
    fs, n_samples, n_channels = 20000.0, 40000, 8
    traces = rng.normal(0, 30, (n_samples, n_channels))
    frames = {}
    wave = -np.hanning(24) * 600
    for unit, chans in enumerate([[0, 1, 2], [3, 4], [5, 6, 7]]):
        f = np.sort(rng.choice(np.arange(60, n_samples - 60), size=150, replace=False))
        if unit == 0:
            # Border spikes: before the stored window, the last fully projected
            # sample, and past the end of the projected range.
            f = np.sort(np.r_[f, 12, n_samples - 40, n_samples - 5])
        frames[unit] = f
        for s in f:
            lo, hi = max(0, s - 12), min(n_samples, s + 12)
            traces[lo:hi, chans] += wave[lo - (s - 12):hi - (s - 12), None] * (1 + 0.1 * unit)
    recording = si.NumpyRecording(np.round(traces / gain).astype("int16"), fs)
    recording.set_channel_gains(np.full(n_channels, gain))
    recording.set_channel_offsets(np.full(n_channels, offset))
    recording.set_channel_locations(np.column_stack((np.arange(n_channels) * 25.0, np.zeros(n_channels))))
    sorting = si.NumpySorting.from_unit_dict(frames, fs)
    analyzer = si.create_sorting_analyzer(sorting, recording, format="binary_folder",
                                          folder=tmp_path / "analyzer", sparse=True,
                                          method="radius", radius_um=30)
    if method == "all":
        analyzer.compute("random_spikes", method="all")
    else:
        analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=40, seed=0)
    analyzer.compute({"waveforms": {"ms_before": 1.0, "ms_after": 2.0}, "templates": {}},
                     n_jobs=1, progress_bar=False)
    return analyzer


@pytest.mark.parametrize("offset", [0.0, -4.5])
def test_amplitudes_from_waveforms_match_spikeinterface(tmp_path, offset):
    analyzer = make_analyzer(tmp_path, offset=offset)
    expected = analyzer.compute("spike_amplitudes", n_jobs=1, progress_bar=False).get_data().copy()
    ext = fast.compute_spike_amplitudes(analyzer, job_kwargs={"n_jobs": 1, "progress_bar": False})
    assert ext.run_info["pipeline_amplitude_implementation"] == "stored_waveforms_v1"
    actual = analyzer.get_extension("spike_amplitudes").get_data()
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("mode", ["by_channel_global", "by_channel_local"])
def test_phy_pc_features_match_run_for_all_spikes(tmp_path, mode, capsys):
    analyzer = make_analyzer(tmp_path)
    jobs = {"n_jobs": 1, "progress_bar": False}
    ext = compute_principal_components(analyzer, n_components=3, mode=mode, job_kwargs=jobs)
    expected_file = tmp_path / "expected.npy"
    ext.run_for_all_spikes(expected_file, **jobs)
    out = tmp_path / "phy"
    out.mkdir()
    fast.write_phy_pc_features(analyzer, out)
    assert "from the recording" not in capsys.readouterr().out
    expected, actual = np.load(expected_file), np.load(out / "pc_features.npy")
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    sparsity = analyzer.sparsity.unit_id_to_channel_indices
    ind = np.load(out / "pc_feature_ind.npy")
    for row, unit in zip(ind, analyzer.unit_ids):
        np.testing.assert_array_equal(row[row >= 0], sparsity[unit])


def test_subsampled_waveforms_fall_back_to_spikeinterface(tmp_path, capsys):
    analyzer = make_analyzer(tmp_path, method="uniform")
    jobs = {"n_jobs": 1, "progress_bar": False}
    ext = compute_principal_components(analyzer, n_components=3, mode="by_channel_global", job_kwargs=jobs)
    expected_file = tmp_path / "expected.npy"
    ext.run_for_all_spikes(expected_file, **jobs)
    out = tmp_path / "phy"
    out.mkdir()
    fast.write_phy_pc_features(analyzer, out)
    np.testing.assert_array_equal(np.load(out / "pc_features.npy"), np.load(expected_file))
    expected_amps = analyzer.compute("spike_amplitudes", **jobs).get_data().copy()
    fast.compute_spike_amplitudes(analyzer, job_kwargs=jobs)
    np.testing.assert_array_equal(analyzer.get_extension("spike_amplitudes").get_data(), expected_amps)
    assert "from the recording (waveforms are not stored for every spike)" in capsys.readouterr().out


@pytest.mark.parametrize("metrics, delete_cache, needed", [
    (["firing_rate", "snr"], True, False),
    (["firing_rate", "drift"], True, True),
    (["firing_rate"], False, True),
])
def test_spike_locations_only_when_used(metrics, delete_cache, needed):
    config = SimpleNamespace(metric_names=metrics, delete_analyzer_cache=delete_cache)
    assert pipeline._spike_locations_needed(config) is needed
