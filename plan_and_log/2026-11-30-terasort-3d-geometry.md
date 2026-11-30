# TeraSort with 3-D and double-sided channel maps

## Goal and scope
Let `sorter: terasort` sort chanMaps with `zcoords`/`sidecoords` (double-sided shanks) instead of rejecting nonzero Z, using TeraSort's 3-D geometry work ([TeraSort PR #2](https://github.com/ayalab1/TeraSort/pull/2), stacked on PR #1). Planar maps must keep their pinned manifests so earlier bounded runs still resume. Builds on PR #39 (`codex/terasort-backend`) refreshed to current main.

## Steps
1. Merge current `main` into the PR #39 branch (clean) and re-copy `sorter/TeraSort` from TeraSort `feature/3d-geometry-pp`.
2. `terasort_runner`: build `z_um`, `face` and a `neighborhood` block from the effective chanMap for the active binary columns; keep the planar manifest unchanged.
3. Bounded-only `same_face_min_channels` / `same_face_radius_um` YAML keys, validated and pinned in the manifest.
4. `mode: kilosort4`: pass physical `xc`/`yc` with `zc`/`face` so TeraSort runs its XYZ-patched Kilosort4.
5. Preflight: TeraSort's own neighborhood preview (width, same-face target) and an `nt` versus 2 ms check. Postprocess writes `channel_positions_3d.npy`.
6. Tests, full suite against the pre-change merge, and an end-to-end GPU run through `execute_sorting_job`.

## Decisions
- `z_um` is added only when an active `zcoords` value is nonzero. `face` comes from `sidecoords` for such maps, or when active channels carry more than one label, so a single-face planar map stays planar. Maps with Z but no `sidecoords` use XYZ distance without the same-face extension.
- Same-face defaults (10 contacts, 150 um) match TeraSort. The keys are ignored for planar maps rather than rejected, so one YAML serves both kinds of session.
- Preflight imports `terasort.session_geometry` from the selected source folder (0.17 s, no torch/CUDA import), so the preview uses TeraSort's rule instead of a copy.
- The Phy display shift for overlapping groups leaves unfolded (x + z, y) positions alone: they are unique per shank on the 256-channel double-sided map.

## Completion
- Re-copied TeraSort `6751402` (`feature/3d-geometry-pp`); the previous copy matched `734e145` byte for byte before replacement. `6751402` also keeps Kilosort4's final merge to templates whose energy-weighted XYZ centers lie within 10 um; it leaves both validation recordings below unchanged.
- Tests: `tests/cli/test_terasort_runner.py` (flat-manifest identity for planar, all-zero-Z and single-face maps; 3-D manifest with shuffled rows and repeated shank numbers across probes; config validation; both modes' sorter inputs; neighborhood preview; preflight) and a `channel_positions_3d.npy` check in `test_chanmap3d_postprocess.py`. On the real 256-channel map the preview matches `terasort session-manifest`: 225 active, width 26, 187 reaching ten same-face sites.
- Full suite (`-m "not integration"`): 4 failures, the same 4 as the pre-change merge commit (three GUI `ChanMapCanvas.summary` tests and one high-amplitude interval test); 10 more tests pass.
- End-to-end on Linux (RTX 4080 SUPER, TeraSort `.venv`), synthetic 90 s, 20 kHz, 256-column preprocessed recording with 225 active contacts, 24 units including six same-XY opposite-face pairs:
  - The pipeline-built manifest is identical to the hand-built one used for TeraSort's validation.
  - Bounded (`nt` 41): 99.66% recall (75 missed), 24 clusters, all six pairs separated, 21 s; same score as the standalone run.
  - `mode: kilosort4` (native `nblocks=1`): first run gave 67 clusters and 13,368 unmatched spikes. Kilosort's reader imports `get_drift_matrix` by name, so it kept a planar kernel against the XYZ `iKxx`; fixed in TeraSort `76021d1`. After the fix: 99.89% recall (25 missed), 24 clusters, all six pairs separated, 12 s. The unfolded 2-D map gives 98.1% and 27 clusters.
- Not covered: real double-sided recordings, drift correction on a recording that drifts, the cuBLAS backend with 3-D geometry, postprocess on TeraSort 3-D output, GUI interaction, and interrupted-run resume. No push.
