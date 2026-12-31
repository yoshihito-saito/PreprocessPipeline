from types import SimpleNamespace

import numpy as np
import pytest
import spikeinterface as si

import src.postprocess.pipeline as pipeline
import src.postprocess.waveform_reuse as reuse

FS, N_SAMPLES, N_CHANNELS = 20000.0, 30000, 10


# Main channel of each curation-stage unit; units 1 and 2 share one, like a real merge.
UNIT_CHANNEL = {0: 2, 1: 6, 2: 6, 3: 8}


def make_recording(gain=0.195, offset=-3.0):
    rng = np.random.default_rng(11)
    traces = rng.normal(0, 40, (N_SAMPLES, N_CHANNELS))
    wave = -np.hanning(20) * 800
    for unit, frames in main_and_final_sortings()[0].items():
        for s in frames:
            lo, hi = max(0, s - 10), min(N_SAMPLES, s + 10)
            traces[lo:hi, UNIT_CHANNEL[unit]] += wave[lo - (s - 10):hi - (s - 10)]
    recording = si.NumpyRecording(np.round(traces / gain).astype("int16"), FS)
    recording.set_channel_gains(np.full(N_CHANNELS, gain))
    recording.set_channel_offsets(np.full(N_CHANNELS, offset))
    recording.set_channel_locations(np.column_stack((np.arange(N_CHANNELS) * 20.0, np.zeros(N_CHANNELS))))
    return recording


def main_and_final_sortings():
    rng = np.random.default_rng(3)
    main = {}
    for unit in range(4):
        main[unit] = np.sort(rng.choice(np.arange(5, N_SAMPLES - 5), size=120, replace=False))
    # Border spikes (not stored) and one frame shared by two units.
    main[0] = np.unique(np.r_[main[0], 3, N_SAMPLES - 40, N_SAMPLES - 2, 15000])
    main[2] = np.unique(np.r_[main[2], 15000])
    final = {
        0: main[0][::2],  # split: clean part
        1: main[0][1::2],  # split: outliers
        2: np.unique(np.r_[main[1], main[2]]),  # merged units
        3: main[3][10:-10],  # trimmed unit
    }
    return main, final


def build(recording, units, folder, radius_um, method="all"):
    sorting = si.NumpySorting.from_unit_dict(units, FS)
    analyzer = si.create_sorting_analyzer(sorting, recording, format="binary_folder", folder=folder,
                                          sparse=True, method="radius", radius_um=radius_um)
    analyzer.compute("random_spikes", method=method, **({} if method == "all" else {"max_spikes_per_unit": 20}))
    return analyzer


@pytest.mark.parametrize("final_radius", [30.0, 70.0])
def test_reused_waveforms_match_extraction(tmp_path, final_radius):
    recording = make_recording()
    main_units, final_units = main_and_final_sortings()
    main = build(recording, main_units, tmp_path / "main", radius_um=30.0)
    main.compute("waveforms", n_jobs=1, progress_bar=False)
    source = reuse.stored_waveform_source(main)
    assert source is not None

    expected = build(recording, final_units, tmp_path / "expected", final_radius)
    expected.compute("waveforms", n_jobs=1, progress_bar=False)
    actual = build(recording, final_units, tmp_path / "actual", final_radius)
    ext = reuse.compute_waveforms(actual, source=source, job_kwargs={"n_jobs": 1})

    assert ext.run_info["pipeline_waveform_implementation"] == "reused_stage_waveforms_v1"
    want = expected.get_extension("waveforms").data["waveforms"]
    got = actual.get_extension("waveforms").data["waveforms"]
    assert got.dtype == want.dtype and got.shape == want.shape
    np.testing.assert_array_equal(got, want)
    # A wider final sparsity needs channels the curation stage never stored.
    assert (ext.run_info["pipeline_waveform_spikes_read"] > 0) == (final_radius > 30.0)

    reloaded = si.load_sorting_analyzer(tmp_path / "actual")
    np.testing.assert_array_equal(reloaded.get_extension("waveforms").get_data(), want)
    for analyzer in (expected, actual):
        analyzer.compute("templates")
    np.testing.assert_array_equal(actual.get_extension("templates").get_data(),
                                  expected.get_extension("templates").get_data())


def test_unusable_sources_fall_back_to_extraction(tmp_path, capsys):
    recording = make_recording()
    main_units, final_units = main_and_final_sortings()
    sampled = build(recording, main_units, tmp_path / "sampled", 30.0, method="uniform")
    sampled.compute("waveforms", n_jobs=1, progress_bar=False)
    assert reuse.stored_waveform_source(sampled) is None

    main = build(recording, main_units, tmp_path / "main", 30.0)
    main.compute("waveforms", ms_before=0.5, n_jobs=1, progress_bar=False)
    source = reuse.stored_waveform_source(main)
    expected = build(recording, final_units, tmp_path / "expected", 30.0)
    expected.compute("waveforms", n_jobs=1, progress_bar=False)
    actual = build(recording, final_units, tmp_path / "actual", 30.0)
    ext = reuse.compute_waveforms(actual, source=source, job_kwargs={"n_jobs": 1, "progress_bar": False})
    assert "pipeline_waveform_implementation" not in ext.run_info
    assert "waveform window differs" in capsys.readouterr().out
    np.testing.assert_array_equal(actual.get_extension("waveforms").data["waveforms"],
                                  expected.get_extension("waveforms").data["waveforms"])


def test_final_features_use_the_waveform_source(monkeypatch):
    calls = []
    analyzer = SimpleNamespace(compute=lambda what, **kwargs: calls.append(("compute", what, kwargs)))
    monkeypatch.setattr(pipeline, "compute_waveforms",
                        lambda analyzer, **kwargs: calls.append(("waveforms", kwargs["source"])))
    monkeypatch.setattr(pipeline, "compute_spike_amplitudes", lambda analyzer, **kwargs: None)
    monkeypatch.setattr(pipeline, "compute_principal_components", lambda analyzer, **kwargs: None)
    source = object()
    pipeline._compute_final_features(analyzer, n_components=3, pc_mode="by_channel_global",
                                     job_kwargs={"n_jobs": 2}, include_locations=False,
                                     waveform_source=source)
    assert calls[0] == ("compute", "random_spikes", {"method": "all"})
    assert calls[1] == ("waveforms", source)
    assert calls[2][0] == "compute" and "waveforms" not in calls[2][1] and "random_spikes" not in calls[2][1]
    assert {"templates", "noise_levels"} <= calls[2][1].keys() and calls[2][2] == {"n_jobs": 2}
