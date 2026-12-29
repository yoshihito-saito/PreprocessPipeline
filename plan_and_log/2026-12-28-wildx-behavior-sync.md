# WILDX camera triggers, tracking and IMU on neural time

**Design and evaluation plan, 2026-12-28.** Base `main` at `ac3aa01`. The Viewer integration target is `feature/lfp-viewer` at `ae34da1`. This plan proposes implementation and evaluation. No change to acquisition, analysis software, recordings or saved outputs is part of this planning step.

## Outcome and scope

A user selects a session in **Behavior**. Tracking and inertial measurements (IMU) can run separately. Tracking from WILDX, Intan and Open Ephys (OE) should share the same clock definition in Python, MATLAB and the Viewer. An existing, verifiably synchronized product should load without requiring the original video, reapplying offsets or rerunning tracking. Preserve the current explicit video-only workflow.

- Use one channel-indexed `digitalIn.events.mat` for WILDX triggers and existing digital consumers. Preserve analog camera pulses in their current format. Keep GPIO export independent of camera selection, tracking and IMU availability.
- Keep camera correspondence inside Behavior. No additional camera step, tab or permanent synchronization file. Preserve the original capture logs, timestamps, video, coordinates and curation.
- Keep Bpod and protocol interpretation in NeuroAnalysis. Defer classic WILD import, cross-animal alignment, new sorting formats, mixed waveform concatenation, AP/LFP alignment and state scoring changes. Use NeuroLogger as a reference for IMU calculations.
- Treat native sensor cadence, frame rate and electrophysiology rate separately. Their common coordinate is seconds on the selected concatenated neural sample grid. Never stretch waveforms, align animals by neural activity or force IMU to camera rate.

**Readiness.** Implement wired regression checks and clock mapping first. Release Tracking only after a supported WILDX path produces identifiable frame times and existing readers agree. IMU can be qualified separately. The Viewer change belongs on the combined tree after its source is present.

**Vocabulary.** AP denotes the sampled neural signal used for spike timing. GPIO denotes recorded digital triggers. TTL denotes the electrical camera pulses. A mapped time describes a correspondence to AP samples. Its accuracy at the physical exposure or sensor conversion is a separate claim.

## Where the current code constrains the design

| Boundary | Existing behavior and design consequence |
|---|---|
| [Acquisition](../src/preprocess/wildx_np.py), [catalog](../src/preprocess/io.py), [MergePoints](../src/preprocess/mergepoints.py) | The NP reader checks NP1 receipts. Mixed NP and other raw inputs are rejected. A behavior-only adapter needs a verified saved AP layout for NP2. It cannot turn the NP1 reader into a general NP2 importer. |
| [Export](../src/preprocess/events.py), [pipeline](../src/preprocess/pipeline.py), [preflight](../src/preprocess/gui/preflight.py) | Existing digital events come from waveform edges. NP sensor export is gated. A separate calibrated trigger reader can supply event times without enabling generic analog decoding or reconstructing a binary signal. |
| [Tracking](../src/preprocess/behavior.py) | Discovery can pick a generic CSV. The TTL path pairs by row, can truncate counts or spread frames over the TTL span, and filters short intervals. A GPIO CSV is never a tracking candidate. A plausible count alone cannot prove the correct frame correspondence. |
| [Execution](../src/execution/session.py), [transfer](../src/preprocess/transfer.py) | Digital output is already recognized during preprocessing. Preserve provenance across resume, replacement and cleanup. Behavior export currently targets the selected basepath, which can differ from the Ephys working directory. |
| Viewer branch | [Digital event lanes at ae34da1](https://github.com/yoshihito-saito/PreprocessPipeline/blob/ae34da129b079a6534409beac62fc92c74629f02/src/preprocess/gui/lfp_recording.py#L951-L964) use `ints`. TTL artifact processing can request falling edges. Neither consumer may infer missing widths. |

## Implementation sequence

| Milestone | Concrete handoff |
|---|---|
| 1. Clock reader | A read-only mapping with explicit validity and recoverable source rows. |
| 2. Digital export | A camera-independent GPIO MAT usable by digital consumers. |
| 3. Tracking | One correspondence used for discovery, preview and Behavior export. |
| 4. IMU | An independent reader, calibrated channels and optional orientation. |
| 5. Publication and compatibility | Verified reuse, safe replacement and reader checks for each enabled path. |

Apply the step 5 safeguards to each writer before enabling it. Steps 3 and 4 both depend on the clock reader. Only the digital tracking path depends on step 2.

### 1. Establish the session and clock correspondence

Read the selected order once. Reuse the acquisition catalog and `MergePoints.timestamps_samples` for ordered, zero-based, half-open destination intervals. Check saved rates, row counts, source sample ranges and probe identities against the actual AP export or an explicit sorting-to-source map. Use the same layout as spikes. Check `MergePoints.sourceEpochs` when available against `wildx_np_metadata.json` sources and skip excluded segments. For a behavior-only NP2 import require a reviewed source-to-AP segment table with these same identities, rates and ranges. Reject conflicting evidence. Folder names, start clicks and the time of the last spike cannot establish the grid.

Propose one GUI-independent reader in `src/preprocess/wildx_sync.py`. Inspect the preserved USB QC code at `36d86ac` via `git show 36d86ac:src/preprocess/wildx_sync.py`. Reuse its stream checks and bounded timestamp scanning where applicable. Its original entry point assumes one continuous merged USB recording, one applied AP model, shared host identity and supplied video/IMU. Keep those assumptions local to that profile. Do not import its CLI, require all modalities, or apply USB clock-query rules to SD by default.

For each selected recording, bind capture ID, source files, format and producer version, USB/SD, probe identity, reference probe, saved row zero, rate basis, clock IDs, valid intervals and reset boundaries. Verify linked GPIO sessions against explicit receipts. Resolve out-of-folder GPIO by unique recording and host evidence or an explicit selected source with the same checks. Never match by directory order. Resolve one capture-level video once across its constituent segments with explicit frame ranges. Preserve trigger IDs across continued captures and avoid counting a linked log twice. Use separate mapping pieces across gaps and restarts. Check units and time zones at input. Handle documented rollovers explicitly and split or reject unexplained clock reversals. Record ambiguous or missing correspondences and the reason.

1. Prefer a qualified direct sample mapping when documented. Otherwise join calibrated GPIO times and AP row timestamps on the same evidenced clock and host epoch. For reference-probe timestamps apply a documented probe offset once, only when required. Keep the reference and sign in the result.
2. `np_start_relative_seconds` measures time since the qualified NP start reference. Establish its relation to the first saved AP row and the recording rate before converting it. Verify the reference status, timestamp basis, drift evidence and bounds. Device RTC, arbitrary PC wall time and a monotonic PC anchor are distinct. Do not subtract two origins or apply a second drift correction to calibrated rows.
3. Invert a monotone AP time map only between supported neighboring observations. For fractional saved row `r` within an unresampled piece beginning at source row `r0`, use `session_s = destination_start_s + (r - r0) / fs_hz`. Use the actual row map for trimmed, gapped or resampled pieces. Never add a segment offset to global seconds again. Leave unsupported times unmapped. Mark nominal-rate assumptions separately from measured rate estimates. A missing drift estimate is unknown.
4. Preserve raw times, units, event IDs, input quality, conversion chain, uncertainty where available and exclusion reasons. Flag uncertain boundary membership. An event exactly at an interval stop cannot belong to that interval. Do not extrapolate silently. A historical extrapolation policy requires explicit selection and row flags. Refuse neural export where an origin is missing. Other supported streams can proceed independently.

### 2. Produce digital events once and share them

In `events.py`, reuse the existing 16-cell MAT layout and atomic writer. Separate cell assembly from waveform-edge extraction. Add an input route for timestamped point triggers. Keep existing OE and Intan edge logic and the `<basename>.pulses.events.mat` ADC route intact. Enable only qualified WILDX digital export in preflight and execution. Skip packed word construction and the corresponding [disk reservation](../src/preprocess/disk_space.py). Keep NP analog, artifact and state scoring gates unchanged. Expose the same operation internally for existing sessions without repeating Ephys or sorting.

| Field | Contract for WILDX |
|---|---|
| File and root | `digitalIn.events.mat`, MATLAB variable `digitalIn`, one canonical session product. No synthesized `digitalin.dat`. |
| `timestampsOn` | For documented trigger line `k` in 0–15 use MATLAB cell `k+1`, GUI TTL`k`. Store finite, ordered **session seconds** in N×1 float64 cells of a 1×16 array. Preserve distinct IDs at equal times. Report unsupported line IDs without aliasing or clipping. |
| `timestampsOff`, `ints`, `dur`, `intsPeriods` | For point-only lines use the existing empty cell shapes (0×1, 2×0, 1×0, 0×2). Preserve measured intervals on other lines. Never supply fabricated offset events. |
| `processinginfo` | Add a versioned, per-recording line map with trigger semantics, source event and sequence IDs, clock and sample mapping, valid ranges, original statuses, exclusions and a mapping from each stored onset to its source. Preserve unmapped events in the audit. |

Verify camera channel identity from the configured signal role. Never assume GPIO 0 is universally the camera. Keep camera-specific filtering out of the digital product. Distinguish local and global files by declared clock and verified session identity before path preference, reject a conflicting local or stale candidate, and bind each onset to its recording even when the same line is reused. Use `[start, stop)` in both candidate discovery and actual reads, including the last global-to-local slice. Resolve conflicts before replacing any existing product. A future mixed session requires an already verified shared layout and unambiguous line ownership.

Do not send onset-only IDs through the bit-edge pairing and row flipping in `_build_digital_in_struct`. Mark `offStateKnown` per line and recording. For `_save_digital_plot` and the Viewer, draw intervals for measured pulses and tick marks for point triggers. Resolve the source recording for each line. Disable offset-dependent artifact processing for onset-only inputs with a clear reason. Do not silently select camera triggers for artifact removal. Integrate the Viewer change once its branch is available. Recheck affected GUI and pipeline callers after concurrent work lands.

### 3. Use one frame correspondence in preview, export and reload

Keep `gui/app.py`, `gui/config_model.py` and `gui/preflight.py` thin. Preserve `Timing source`, explicit line selection, calibration and overwrite defaults. Place Tracking and IMU under Behavior with separate enable controls. For existing configurations retain Tracking behavior and default new IMU work to off. Show detected recording, line, time basis, counts and actionable exclusions in the existing summary. No scan of entire waveform files during Browse. Bind background results to the selected session and discard late results after a selection change.

- In `behavior.py`, use the same resolution and matching code for discovery, `inspect_dlc_ttl_sync` and `process_dlc_behavior`. Check tracking schema, video identity and original frame IDs. Exclude GPIO/IMU CSVs from generic matches. Support compatible DLC CSV/H5 and KinoMorph `keypoints.csv` with source metadata when available. Honor sparse source indices. Bind by recording and video ID. Align landmarks by exact name across recordings, preserving a verified primary point. Ambiguous aliases, duplicate names, changed frame order or unsupported multi-animal/3D schemas require explicit resolution. Reject conflicting column layouts.
- For each recording, first bind frame IDs to explicit exposure or trigger IDs if available. Otherwise require a documented wiring, cadence and endpoint convention. Use an order-preserving one-to-one match with explicit unmatched rows. Keep the existing validated wired behavior when its assumptions hold. Equal counts can hide one missed pulse and one extra pulse. With two plausible assignments, keep only unambiguous portions and report the gap. If the phase is ambiguous for the rest of the recording, withhold those rows. Never slide later frames to close a hole.
- At 40 Hz the present 1% short-interval rule can discard a valid 24 ms interval. The reviewed 40 Hz GPIO example accepts 24/25/26 ms and has one extra terminal event. Treat these as a specific observed profile. Separate median cadence for candidate discovery from duplicate classification. Check gaps across the entire train before any count-based decision. Compare each event to the last accepted one where a repeat rule is documented. Use the source clock resolution and acquisition convention for duplicate checks. Never apply that terminal deletion to every capture. Preserve all trigger IDs before matching. Replace unsupported truncation and full-span interpolation with explicit exclusions. Keep coordinate interpolation separate from clock estimation.
- Use one timestamp vector for all landmarks. Apply calibration per source and preserve the mask, original frame and row correspondence through ordering. Compute speed from successive valid positions in cm divided by elapsed neural seconds. Propose acceleration as change in speed divided by elapsed seconds (cm/s²). The current writer stores a speed difference. Version this correction and compare it separately from sync. Do not rewrite historical results. Reset derivatives and interpolation at transitions, missing support or nonpositive time steps.
- Write `<basename>.animal.behavior.mat` with root `behavior`. Preserve `timestamps`, `position.x/y`, existing named keypoint fields, `speed`, `acceleration`, `sr`, epochs, notes and `processinginfo.varargin` including `synchronized_to_ephys`. Keep channel names, array orientation and primary point compatible. Standard rows use finite increasing mapped times. Preserve missing coordinates as missing. No fabricated task trials. Keep existing video-only time explicitly unsynchronized.
- Add synchronization metadata under `processinginfo`. Preserve the existing NeuroAnalysis `behavior.automaze` extension where present. Maintain a single authoritative all-frame table with video ID, recording ID, original index and native time, trigger ID, mapped seconds or missing, qualification, exclusion reason and interpolation/extrapolation flags. Map each standard row to the original row with an explicit zero-based index. Keep unmatched events traceable in the digital product. Never add unequal-length arrays to `position`.

### 4. Connect IMU independently

Isolate sensor conversion in `src/preprocess/wildx_imu.py` and reuse the step 1 time map. Allow IMU-only sessions with no video, GPIO, Bpod or keypoints. Bind valid native samples and their counters, segment, units, axis order and time basis to the same AP layout. Handle accelerometer/gyroscope and magnetometer availability separately. Prefer producer-qualified per-sample evidence where available. Treat a derived grid, native measurements and held repeated values as different inputs. Check masks, gap tables and sequence resets before interpolation. Repeated numeric values alone do not identify duplicates.

- Check `imu_native_samples.jsonl`, `imu_samples.timestamps.calibrated.csv` and calibration receipts for eligible USB inputs. For SD use the version-specific sensor export with its validity, segment and phase evidence where present. A 1,250 Hz compatibility grid does not establish a 1,250 Hz sensor rate. Do not silently synthesize missing measurements or adopt a universal rate. Preserve unsupported recordings and report exactly which clock link or sensor is missing.
- Convert producer-declared units once to m/s², rad/s and µT. For example, the WILDX grid stores magnetic counts in steps of 300 nT. The WILD conversion is axis-dependent. Reuse [NeuroLogger calibration](https://github.com/ayalab1/Neurologger/blob/042feb308f1e3fc598e49616b4433d787cd3c77b/Code/wild_preprocess/analog/imu_preprocess.py) and [orientation estimation](https://github.com/ayalab1/Neurologger/blob/042feb308f1e3fc598e49616b4433d787cd3c77b/Code/wild_preprocess/analog/imu_fusion.py) only at a compatible physical-unit interface. Do not run the legacy 64-channel reader on WILDX. Decide the supported optional package interface before adding a dependency. Avoid absolute imports from a developer checkout. Preserve calibrated axes if fusion is unavailable.
- Optional orientation requires supported, regularly sampled segments, known axis conventions and valid nine-axis inputs. Restart the filter and record warm-up exclusions at each gap. Keep sensor-derived motion distinct from tracking speed and verify rotation convention before interpreting it. Camera-motion correlation is diagnostic only.
- Use the proposed `<basename>.IMU.timeseries.mat`, root `IMU`, increasing neural `timestamps` as N×1 float64 seconds and N×C `data`, names, physical units, source indices, per-channel validity and processing details. Preserve measured timing independently of the camera. For irregular measurements do not claim a fixed rate. Confirm the chosen fields with NeuroScope2. No generic IMU loader in the inspected neuro_py version is assumed.

### 5. Reuse, safety and compatibility

Keep the selected behavior basepath as the explicit export location for tracking and IMU. Show the resolved target before writing, especially on a shared folder. Use a separate local basepath for evaluation. Read verified Ephys outputs from the corresponding working folder or session without creating conflicting digital copies. Stage newly generated digital events in the selected local output and use the existing verified transfer path when requested. For NP-only behavior, resolve an explicit AP layout and the GPIO input lazily. Prefer a uniquely verified session output and require agreement with any competing local copy. A valid prior mapping can be reused without loading the full DAT. An IMU-only request cannot trigger camera preparation.

- Validate product identity from recording order, source row ranges, reference clock, rate, settings, video/stream ID, trigger mapping and schema. A synchronized product that matches is read-only on load. Changed epoch order or replaced inputs invalidate dependent results. A legacy file without adequate evidence remains viewable with unknown status. Never reinterpret Unix seconds or video time as neural seconds. Do not automatically remap an existing neural product with a legacy video-time adapter.
- Keep one canonical file per output type. Refuse ambiguous duplicate candidates, foreign output or unverified replacements. Previews never publish.
- Use [io.atomic_write_path](../src/preprocess/io.py) with schema validation and preserve long field names. The current `atomic_savemat` v5 path lacks the long-field option used by Behavior. Preserve known field names, check collisions after MATLAB sanitization and store long or path-like capture labels as values in parallel name/ratio arrays. Maintain legacy ratio metadata when representable. Encode missing optional values explicitly, using a documented empty value for absent FPS. Estimate per-variable size first. Use v7.3 only after the selected readers have passed readback, otherwise stop before writing an oversized file.
- Validate ownership and recheck destination identity immediately before publish. On cancel, error, storage exhaustion or concurrent replacement, preserve prior outputs and report any incomplete set. Tie derived products to the digital source revision, so a partial run cannot silently combine mismatched generations.
- Preserve the existing execution inventory and transfer protections. Behavior and IMU remain outside generic Ephys cleanup. No new recursive scans of raw storage, extension-wide takeover of MAT files or additional deletion permission. Do not stage unrelated concurrent changes. Do not require WILDX libraries in the existing wired workflow.

## Evaluation plan

This is a proposal for later authorized validation. Record baseline and candidate revisions, loader versions, input identities, AP/channel layout, selected order, gap policy, clock evidence and GUI settings before comparison. Use separate local output folders and read-only source recordings. Reuse saved references where they match. Do not compare counts from different captures, probes, frame subsets or clock policies.

### Decision measures

1. **Correct correspondence.** For each recording and stream, compare the expected source frame or sensor ID, trigger ID where applicable, AP sample coordinate and session seconds. Count wrong, missing, extra, duplicated, reordered and cross-boundary assignments separately. For known mappings require exact source identity and sample placement. Compute expected fractional positions independently from the declared mapping. Confirm errors in samples and ms without rounding the stored times. Any invented correspondence, double correction or false synchronized status blocks that path.
2. **Coverage.** Reconcile all input frames, all raw triggers per line and all source sensor rows, including rejected ones. Classify rows as directly mapped, mapped by a declared model, estimated outside observations, ambiguous, unsupported or invalid. Report matched/total and eligible/total with exclusion reasons. Report held values separately. Require every eligible case in an exact fixture and zero assignments to its known unsupported rows. Refusing all rows cannot pass. For prior recordings explain every newly lost or added row before adoption.
3. **Timing evidence.** On the same matched IDs report signed error, median and 95th percentile absolute error, maximum error and early/middle/late drift, including bounds where supplied. Record exposure hardware evidence separately from clock-model consistency. A low fit residual, a valid clock flag, movement correlation or matching counts cannot establish physical synchronization. With no independent common pulses or measured exposure IDs, report accuracy as unmeasured. Set application-specific tolerances only against agreed evidence.
4. **Compatibility and cost.** Compare values, shapes, dtypes, IDs, channel units and missingness after reload. Preserve prior wired results on clean cases. List intended changes such as correcting boundary derivatives separately. Record elapsed time, bytes read and peak memory for the same operation and input. An optional modality must not force waveform processing, video decoding or IMU loading for other paths.

### Minimum cases, in order

| Stage | Input or perturbation | Expected observation and stop condition |
|---|---|---|
| Layout | Two recordings with nonzero source starts, interrupted prefix, excluded attempt, reordered selection, gap, reset and events at start, just before stop and exactly at stop | Hand-compute the accepted row map. Every event is assigned once or explicitly unmatched. Reordering changes only declared offsets and invalidates stale exports. |
| Clock | Known offset and rate, probe offset already applied, missing origin, mismatched host, wrong session, reversed timestamps and incomplete coverage | Match the known transform exactly once. Exclude unsupported ranges, flag assumptions and reject wrong references. Never infer a start from a filename. |
| Digital | First and last supported line, point-only triggers, true ON/OFF, vacant lines and a foreign MAT | Check all 16 cells and empties in Python and MATLAB, plotted ticks, offset rejection and no foreign replacement. Compare wired digital and ADC arrays to baseline. |
| Frame integrity | 40 Hz with 24/25/26 ms intervals, a spurious trigger at 1 ms between 0 and 25 ms, an extra terminal trigger, interior missing pulse plus extra tail, and a large mismatch | Preserve every legitimate ID. Keep excluded IDs and reasons. Do not lose the 25 ms event after rejecting the 1 ms repeat. Withhold ambiguous pairs even at equal counts. No whole-span time spreading. |
| Tracking | One video across two segments, sparse frame IDs, missing first landmark, shuffled landmark order, separate calibration, nontracking CSV, long capture names and unset FPS fallback | Preview, saved and reopened records match. No shifted points, lost IDs, repeated video, silent field collisions or derivatives across boundaries. Use a known position series with irregular time steps to check units. |
| IMU | Stationary gravity, a known single-axis rotation, held versus identical fresh values, missing magnetometer, invalid interval, counter restart and no video | Verify scale, handedness and sample identities. Compare orientation after accounting for quaternion sign. Reset filter state. Keep valid axes, mark unavailable fusion and exclude gap-spanning updates. |
| Reuse and failure | Existing valid, video-only, wrong-clock or stale results, changed order, interrupted export, competing writer, insufficient space and a repeated run | No double offset, spurious sync, source writes or silent mixing. Failed publication preserves the previous readable file. An unchanged reload leaves files untouched. |
| Consumers | Run the exact production readers below on the saved result with and without optional streams | Readback must agree with the producer. A parse success without correct times, units and row IDs is insufficient. |

### Recording evidence and remaining confirmation

These are development examples selected from prior inspections. They are not independent confirmation data. Use the named capture within each day. Do not generalize from one logger, transport or software version.

| Case | Decision it can support |
|---|---|
| Existing Intan digital recording and an OE analog recording such as RM018 Day 33 | Verify wired parity on unchanged settings. The previous Day 33 Bpod ADC anchors alone are not a camera reference. Require the actual camera channel, video and tracking source before scoring. An Intan reference remains to be selected. |
| RM032 Day 16 USB BlockGoal | Previously observed 160,994 frames and GPIO events in the camera comparison. Reconcile identities and cadence, including acquisition and host evidence. Use the old USB result only with the same inputs. |
| RM032 Day 16 SD Social Foraging | Missing AP origin is a negative control. Preserve available diagnostics. Never advertise neural synchronization from a software start. |
| RM034 Day 28 SD Social Foraging | Check nominal-rate labeling and available sensors. Drift was not measured. Assess camera only if an independent frame correspondence exists. |
| RM032 Day 21 | Compare the reviewed 40 Hz profile and saved clock revision. The prior tracking export retained 180,511 frame records with 180,226 standard rows including 1,946 extrapolations. Account separately for the 285 leading rows outside support. Do not treat these counts as targets under a different policy. |
| RM032 Day 48 | Check a nested GPIO folder, duplicated candidates and absent fine timing support. Finding one log alone does not qualify the AP clock. |
| Later, untouched WILDX USB and SD captures | Freeze rules before selecting confirmation inputs. Include NP1 and NP2 where supported. Verify the exact producing build and firmware evidence. Require independent timing measurements for any physical accuracy claim. |

Report each session, transport, channel and failure independently. Show both overall fractions and per-recording results. Do not let a long clean recording mask a failed short one. Leave missing formats or uncertain coverage pending and limit support to profiles that pass.

### Readback and release decisions

- With the pinned [neuro_py loader](https://github.com/ryanharvey1/neuro_py/blob/3a46a79501c493638b1c047c9b92f8a664c8e806/neuro_py/io/loading.py#L2091), compare `load_animal_behavior(basepath)` time, coordinates, speed, acceleration and epoch labels against the saved reference. Read nested metadata independently. Use the specific digital reader for `digitalIn`. Generic `load_events` expects a different interval contract.
- Check the bundled [ProcessCellMetrics](../external/CellExplorer/ProcessCellMetrics.m) time/speed inputs and [NeuroScope2](../external/CellExplorer/NeuroScope2.m) time-series loading with a non-square sample matrix. Exercise the existing NeuroAnalysis tracking reader and ensure its legacy video-clock conversion is not applied twice. Native IMU and Bpod readers are outside this change.
- **Adopt by supported path** only after the known-answer, wired regression, negative, safety and reader checks pass and the affected recording comparisons are accounted for. **Reject** any silent source reassignment, fabricated timing, unsupported success, corrupted output or existing-reader regression. **Hold** an unmeasured precision claim or unsupported capture profile. Keep the previous wired path available while isolating an incomplete adapter. No destructive migration of prior results.

## Design review and handoff

Neon (Gemini 4 Neon, high) contributed a read-only review of the main-tree implementation and evaluation cases. The coordinator checked the Viewer source separately at `ae34da1`. Decisions incorporated here include adjacent-trigger cascade protection, half-open boundaries, capture-to-segment identity, point-only plots, offset guards, named landmarks, safe MAT serialization and stale-result checks.

Three decisions narrow the initial implementation. A monotone relative timestamp alone cannot establish the saved AP origin. No universal debounce or missing-pulse threshold is selected from these examples. A missing magnetometer keeps the usable axes and marks nine-axis orientation unavailable. A six-axis estimator would require its own method and validation decision.

**Reference implementations.** Consult the pinned WILDX Console sources for [GPIO clocks](https://github.com/zifangzhao/WILDX_console/blob/f4d46c3e5bbcd12120b5b6492ae3e7fb38181851/USB512_interface/USB512_interface/NpGpioTimeCorrection.cs#L225-L265), [native IMU](https://github.com/zifangzhao/WILDX_console/blob/f4d46c3e5bbcd12120b5b6492ae3e7fb38181851/USB512_interface/USB512_interface/NpImuTimeCorrection.cs) and [sensor grid scaling](https://github.com/zifangzhao/WILDX_console/blob/f4d46c3e5bbcd12120b5b6492ae3e7fb38181851/USB512_interface/USB512_interface/NpImuGridWriter.cs#L78-L109). Use NeuroAnalysis `src/automaze/{camera,behavior,timing}.py` and its documented RM032 correspondence as compatibility references. These sources describe particular revisions. Identify the actual producer of each recording before interpreting its fields.

**Checks at planning time.** Reviewed the base, branch differences, source contracts, saved evidence and proposed document. No production or test files were changed. No experiments, GUI runs, hardware timing measurements, external-library readbacks or new access to recording files were performed for this plan. The evaluation matrix is future work. Begin with the segment and clock contract, then complete one wired and one eligible WILDX path through reader verification before broadening device coverage.

## Initial implementation pass (superseded below for timing and IMU)

Use the isolated worktree advanced by fast-forward to the reviewed Viewer revision ae34da1. The concurrent progress and artifact changes are outside this pass. Implement the five milestones above in one compatible worktree. Restrict evaluation to static checks and independent Astra review until the owner selects the validation data. No synthetic or recording-based validation in this pass.

### Local implementation on the Viewer baseline

The Behavior panel offers **Tracking** and **WILDX IMU** independently. IMU is off by default. A tracking export and an IMU export are separate publications. No extra synchronization tab or permanent camera file is required. The selected behavior basepath receives `<basename>.animal.behavior.mat` and `<basename>.IMU.timeseries.mat`. Ephys stages `digitalIn.events.mat` locally. Tracking reuses an identified digital product or prepares the same product from the source when needed. The existing explicit **Video time** option leaves the recording unsynchronized.

1. For neural timing, start with a saved `<basename>.MergePoints.events.mat`. For WILDX, `sourceEpochs` must match the source segment, capture, AP file, retained zero-based half-open source and destination sample ranges and actual sampling rate. Verify `wildx_np_metadata.json` when present. A raw AP file and its settings alone do not establish a sorted session origin. NP2 behavior requires a separately identified row layout. This change adds no NP2 raw sorter.
2. Use the calibrated GPIO CSV and its producer report beside the identified capture. USB uses a continuous, applied, reference-probe AP row clock with the same host epoch. Invert stored timestamps within support. The SD path requires a qualified start reference, identified probe offset, clock evidence and nominal rate. Unsupported or discontinuous sources are withheld. Drift estimation and physical accuracy remain separate. No timing accuracy has been measured in this pass.
3. **Load behavior from basepath** displays an existing MAT without reopening videos, tracking or GPIO. An unqualified legacy view carries no timing assurance. To prepare another export for the same basepath, select overwrite and reload sources. Verify the camera GPIO, the first exposure and the terminal convention for each recording. If a video or GPIO log spans segments, provide explicit `cameraFrameRange` or `gpioEventRange` pairs in the reviewed `MergePoints.sourceEpochs` rows. For a shared video with an extra final trigger, include `cameraFrameCount` on every participating row. Each pair is zero-based, includes the first index and excludes the stop. GPIO indices refer to the all-channel calibrated log before line filtering. An ordinal association is an operator assertion. Equal counts and cadence do not prove exposure identity.
4. The reviewed 40 Hz WILDX profile accepts 24, 25 and 26 ms increments. Only 0 or 1 ms repeats are classified as close repeats relative to the last retained trigger. A single extra final pulse requires explicit selection. A missing interior trigger, ambiguous assignment or unsupported train stops export. Camera-specific exclusions do not edit the digital event list. Channel 0 maps to MATLAB cell 1. Point events have no fabricated falling edge or duration.
5. The standard tracking rows have finite increasing times. `behavior.processinginfo.synchronization` retains source frame and trigger correspondence, the zero-based standard-row map and input and processing fingerprints. Missing clock support remains visible in the audit. No interpolation across frame or epoch gaps. Speed is in cm/s. Acceleration is a time derivative in cm/s² under schema 1. Recording intervals do not populate task trials. A pre-existing NeuroAnalysis `automaze` extension prevents replacement.
6. IMU uses either identified, clock-mapped sensor samples or an explicitly phase-qualified NSG1 slot grid with validity, segment and gap receipts. Units are m/s², rad/s and µT. No per-session median bias or gravity calibration is inferred from movement. `heldKnown` distinguishes unknown magnetic freshness from a new observation. The optional orientation route imports `wild_preprocess.analog.imu_fusion` from NeuroLogger if installed or its Code directory is available on the Python path. Only supported fresh nine-axis runs qualify. Missing evidence leaves orientation unavailable. No forced regular sampling or sensor substitution is applied.
7. Treat results as pending validation. Check reader compatibility and sample correspondence on the owner's selected recordings before adoption. Keep the original files, including all manually curated results. File publication is atomic per MAT file. A partially completed multi-product request can still leave a valid earlier product, so review the export log for each requested output.

### Review record and limits

Reviewed the implementation diff, including the four new Python modules, then requested a separate static review by GPT-6.2 Astra. The findings changed the following decisions.

- A standalone AP input does not identify a session. Match the saved source rows and normalize device IDs from USB paths before comparing with the 24-digit hexadecimal identity in the start receipt. The independent SD fine-clock route uses qualified NP-relative times, with no USB absolute timestamp file requirement. See [USB recording evidence](https://github.com/zifangzhao/WILDX_console/blob/f4d46c3e5bbcd12120b5b6492ae3e7fb38181851/USB512_interface/USB512_interface/NpAcquisitionAnchor.cs#L333) and [SD timing evidence](https://github.com/zifangzhao/WILDX_console/blob/f4d46c3e5bbcd12120b5b6492ae3e7fb38181851/USB512_interface/USB512_interface/NpFirstSyncSdUtc.cs#L83-L103).
- Require explicit WILDX line selection and first-trigger confirmation. For a shared USB capture check the capture clock once per binding and map each selected range against the corresponding AP segment. Exclude an explicitly identified final pulse only at the actual end of its video. For a shared video, the terminal convention requires the original `cameraFrameCount` in the source rows. The last selected range alone cannot identify that end. The source range fields are optional inputs for externally reviewed layouts. This implementation does not infer ranges from sorted names or provide a GUI range editor. An SD capture split across separate origins without per-segment timing evidence is unsupported.
- Verify standard digital onsets against the recorded event IDs and times. Check the local destination when returning pipeline outputs. Recheck input identity during run adoption. Reuse of unmodified large binaries relies on file identity, size and modification metadata, with content checks on clock reports and specific producer receipts.
- Distinguish display from data reuse. Only matching processing requests can reuse existing tracking as a result. Skip unsupported orientation and retain measured axes when independent magnetic updates are unknown. Interpret cumulative transport counter changes as boundaries.

The independent follow-up identified two shared recording edge cases. A shared USB log in a `BLE-*` subdirectory must identify either that owner or the capture in its acquisition receipt. For a qualified start, match the recorded origin digest. Omitting the last recording does not move the video endpoint to an earlier selection. The implementation now compares the end of a selected range with the explicit full video frame count.

**Checks completed on the local change.** After the diff review, Astra rechecked the reported source cases, including the final BLE owner and excluded video tail examples. No unresolved finding from those cases remains in the static review. `git diff --check` reported no tracked whitespace errors. The patches were applied with whitespace errors rejected, including additions. One Python AST parse of the 14 changed modules succeeded without loading the application. No test suite, temporary recording, synthetic fixture, GUI run, MAT round trip, external reader or recording comparison was run. Data selection and all runtime judgments remain pending.

## Automating the recording timeline, clock replay and IMU processing

Goal: make the approved Day 21 and Day 48 diagnostics reproducible through the Behavior path without a sorter or edits to shared data.

1. Share MergePoints construction and resolve retained AP rows for original and merged WILDX recordings, preserving selected order.
2. Reuse qualified clocks first. Replay the producer's SD clock evidence in local scratch where necessary, with source binding, support and explicit edge labels.
3. Derive regular 100 Hz IMU input from actual observations, carry gap and hold information forward and use the NeuroLogger orientation routine where available.
4. Connect the Behavior workflow and verify on both approved recording days, writing only local results. Compare source IDs, times, gaps and reader outputs with the earlier diagnostics.

### Current procedure

Open Behavior on the raw day, select the recordings and a local work folder, then select **WILDX GPIO**, **Tracking**, or **WILDX IMU** as needed. Select **Estimate orientation (9 axes)** for optional fusion. Neural-time tracking prepares digital inputs automatically. Loading tracking can create missing MergePoints locally. Video-only tracking remains independent. The GUI directs tracking and IMU products for shared inputs to local output and disallows a DLC batch script on those inputs. Existing local basepaths keep the previous export destination. Keep original inputs read-only.

- Ephys and Behavior use the same half-open sample accumulator. A missing timeline can be built without a sorter. Match verified AP row counts, channel layout and acquisition order against the selection. Use the actual merged column count and the paired rows recorded in `dat_merge.json` when the acquisition settings describe individual probe files. Preserve existing reviewed ranges. Conflicting orders require an explicit resolution. This does not enable NP2 sorting or change AsterSort.
- For a qualified start-relative reference or USB calibrated AP rows, keep the existing route. For an SD recording lacking that reference, match the calibrated GPIO report and CSV, recording start, first sample timestamps, recording settings, merge receipt where present, recorded clock, sector 6, fine source status and archived BLE exchange journals. Accept a bound, qualified fit or replay the WILDX Console mapper in local temporary storage. Verify device, session, token, host, counter domain, source epoch, rate and generation. Use the midpoint of the feasible rate interval and intersect the causal bounds on the intercept. Flag times beyond the exchange span but inside AP coverage in `timeExtrapolated`. Preserve unsupported rows in the audit only. Clock-fit precision does not measure physical exposure latency.
- On Windows, replay requires the seven pinned WILDX Console sources at b573278 and Visual Studio Roslyn. Set `WILDX_CONSOLE_ROOT` and optionally `WILDX_CSC` when these are outside the sibling checkout and standard compiler paths. The private build increases the exchange limit from 256 to 1,024 and leaves the producer checkout and archives untouched. No executable is loaded from a recording.
- For NSG1, check the phase bounds, slot ledger and flags. The producer's whole-window flag tests the last retained slot. Independently require each slot's full phase and jitter bounds inside the retained AP interval. Keep the original flag and exclusion counts. Split valid accelerometer/gyroscope and magnetometer spans separately. Reconstruct between fresh updates within each run, apply a 501-tap Kaiser low-pass at 2/25, and discard any output whose filter would cross a gap or edge. The 100 Hz timestamps remain on the original slot phase. Source rows point to the slot at or immediately before the filter center, with `halfSlot` marking a fractional center. Use the timestamps across gaps. The native CSV path retains its native cadence.
- Orientation uses the installed NeuroLogger `wild_preprocess` package or the verified standalone module from a sibling Neurologger checkout or `NEUROLOGGER_ROOT`. Initialize once per uninterrupted nine-axis interval. Leave the initialization row unavailable. Missing orientation never substitutes a sensor or implies a calibrated heading.

### RM032 verification on the approved days

Used the preprocess environment with one numerical thread per IMU job. The shared sources were read-only. Products went to a separate local verification directory. Called `prepare_behavior_timeline` on the raw day, compared the three retained sample counts and total merged DAT length, then repeated the boundary check with the confirmed order. Used `prepare_gpio(save=True, require_local=True)` and reopened the MAT. Replayed the separate BLE folder after tightening the folder match. All 187,659 Day 48 event times across lines stayed identical.

For camera line 0, used 40 Hz, the first-trigger convention and one extra terminal event. Day 21 used `process_dlc_behavior` on Head from keypoints with 6.046566154577167 pixels/cm, read the saved MAT back, and compared all source event IDs, validity and supported edge flags with the existing NeuroAnalysis recording-wide behavior. All matched. Median and maximum absolute time differences were 0.127 and 0.643 microseconds (rounded up). Day 48 used 187,376 frame ordinals from MP4 metadata and the same frame matcher, without coordinate export.

| Measurement | Day 21 | Day 48 |
| --- | ---: | ---: |
| Pre-sleep / task / post-sleep AP rows | 153541836 / 90182450 / 216084069 | 171093503 / 94623538 / 146288025 |
| Total AP rows at 20 kHz | 459808355 | 412005066 |
| Clock exchanges / fitted microseconds per AP row | 536 / 49.998715793 | 436 / 49.998778128 |
| Frames / mapped / extrapolated subset / unavailable | 180511 / 180226 / 1946 / 285 | 187376 / 187376 / 98 / 0 |
| Excluded close repeats / terminal triggers | 31 / 1 | 20 / 1 |
| IMU slots excluded at AP edges, by recording | 1 / 0 / 1 | 1 / 0 / 0 |
| Missing scheduled slots, all in task | 0 | 84 in 10 gaps, longest 32.8 ms |
| 100 Hz rows across all three recordings | 2298982 | 2059775 |
| Qualified orientation rows after restart correction | 2298542 | 2059590 |

The initial whole-window requirement stopped the first sleep export. Inspection of WILDX Console `NpImuGridWriter.cs` showed that the whole-window test also depends on the terminal slot. The per-slot rule above retained independently bounded observations. Ran `export_imu(fusion=True)` on both complete days. Reopened both MATs and checked source flags, sample positions, monotonic timestamps, validity masks, gap margins, and normalized orientations. The largest timestamp reconstruction difference was below 4e-12 seconds. This is numerical consistency only.

Self-review found a second restart immediately after some gaps. Checked every restart against the saved sensor rows. Day 21 and both Day 48 sleep intervals were unaffected. Reconstructed Day 48 task inputs from raw slots and matched the saved times, filtered axes and row IDs exactly. Recomputed orientation from the first affected interval to the task end. Six initialization losses were recovered (472830 to 472836 valid orientations out of 472907 task rows). The full MAT round trips preceded this correction. The targeted recheck used memory and local summaries. The old verification MATs are not final exports and their IMU fingerprint is superseded.

Reviewed the incremental diff and checked whitespace including new patch additions. No new independent review, GUI interaction, other sessions, wired-format runs, physical latency measurement, magnetometer calibration or absolute orientation validation in this pass.

## Behavior processing controls and saved signal views

Goal: make selected operations explicit and expose time alignment and sensor coverage in the existing Behavior workspace.

1. Rename processing controls, preserve explicit GPIO-only selection, and show the automatic GPIO dependency for synchronized WILDX tracking.
2. Reuse the saved MAT contracts and background reader for IMU and Synchronization. Avoid reading raw recordings or running analysis when a view opens.
3. Keep unavailable times separate from extrapolated times, show sensor gaps without connecting the traces across them, and invalidate the views on session changes or publication.
4. Check the GUI against local verification products and inspect the incremental diff. The saved IMU outputs are for display checks only.

### Implemented display and local verification

- **Processing steps** and **Run selected steps** now show the processing choices in one column. The GPIO prerequisite follows WILDX neural-time tracking without changing the saved manual preference. Tracking-specific options collapse when tracking is off.
- Use **Behavior → IMU** to select a recording, a 2–300 s window and a neural start time. **Go to gap** centers the display on a recorded source gap. Blank traces mark unavailable samples, including filter margins. The red line marks the raw gap. The orientation curves are the stored WXYZ quaternion components.
- **Behavior → Synchronization** shows occupied neural time bins and a separate count by saved frame order, or by all GPIO events when no frame correspondence exists. Extrapolations are a subset of mapped rows. The clock statistic is the fitted AP sample period relative to nominal in parts per million. It does not estimate absolute latency.
- Both tabs share the selected recording and read saved MAT files in a background worker. Changing the session or finishing a run clears cached signals. No data format changes, new recording outputs or reprocessing are needed for display.
- Offscreen Qt at 1536 × 940 loaded the existing local RM032 verification folders. Checked automatic GPIO activation and restoration, selection across panels, session reset and opening the first of 10 Day 48 gaps (84 missing source slots). Day 21 displayed 178280 frames inside clock support, 1946 extrapolated and 285 unmapped. The initial Day 48 view lost the GPIO edge count after drawing the IMU lane. After correcting it, the displayed counts matched the stored event flags (187560 in support, 99 extrapolated, 0 unmapped). Day 48 has no saved frame correspondence. These counts cover all GPIO lines, before camera trigger selection.
- The IMU screenshots use the pre-restart-correction verification MATs documented above. No new fusion, clock replay, server access, complete processing run or independent review was performed in this GUI pass. The incremental diff and whitespace checks passed.

## Automatic tracking input

1. Remove the external tracking launcher and its saved setting. Ignore the retired key in older configurations.
2. On entering Behavior or confirming a recording, find supported DLC and KinoMorph results in the background. Keep passive loading read-only and prevent stale selections from replacing the current preview.
3. Reuse existing calibration and clock selection. Preserve the saved behavior preview, recording order and explicit overwrite decision.
4. Check the focused GUI path and review the diff.

### Automatic tracking implementation and check

Removed the script field, file picker, process launch, manual load button and obsolete configuration key. Existing configurations are filtered by the current dataclass fields. With Process tracking enabled, entering Behavior or confirming a new selection starts a background read. Saved behavior opens first unless overwrite is selected. The source label identifies finalized KinoMorph keypoints or DLC and lists paths on hover. Recording, timing and selection changes invalidate obsolete reads. Camera input discovery follows calibration for neural timing. Passive discovery does not create MergePoints, start clock replay or write analysis results.

The offscreen Behavior window opened RM032 Day 21 read-only with a separate local work path and no load click. It selected the task keypoints.csv, found the video, populated 11 points including Head, and enabled automatic GPIO. No session output folder was created. The subsequent guard compares file identities, source frame ranges and recording order before applying calibration or cleanup to a rediscovered input. This guard was reviewed in the diff only. No real DLC run, new analysis, external script, broad test suite or independent review in this pass. The scoped source search and whitespace check passed.

## Camera synchronization controls

1. Separate neural-time activation from camera input selection while preserving the saved timing format and explicit user choices.
2. Determine the initial timebase during background discovery. A missing or ambiguous trigger must not change an identified neural session to video time.
3. Share input matching across discovery, preview and processing. Preserve the WILDX exposure and terminal-trigger safeguards.
4. Check the focused GUI change and review the incremental diff.

### Camera control implementation and verification

Replaced the mixed timing selector with **Sync to neural time** and **Camera input**. The initial GUI choice uses the confirmed recording list or recording and event files. A video-only folder without neural evidence defaults to frame / FPS timing. Incomplete discovery keeps synchronization enabled. The existing selection strings are used for saving settings and processing. First-frame confirmation and removal of a documented extra terminal trigger remain explicit recording-specific decisions.

Calibration lists matches using the same repeat and cadence checks as the frame matcher. Accept a unique input per recording automatically. For ambiguous results offer only matching channels shared by the selected recordings. A missing match or unresolved choice blocks neural synchronization.

Offscreen Qt with read-only RM032 Day 21 and the previously saved local MergePoints and GPIO products found GPIO 0 and 1. Only GPIO 0 matched the camera. Checked that the GUI displayed automatic selection and kept first-frame and terminal-trigger confirmation clear. Manual switch-off hid Camera input, released the automatic GPIO step and collected video timing. The first screenshot clipped the input number. After widening the selector the same display check showed the complete label. Reviewed the incremental diff and whitespace. No new exports, replay, wired session, ambiguous-channel or video-only folder run in this pass.

## Behavior controls and camera timing

Goal: make the camera timebase and tracking parameters visible without a second GPIO switch. Keep calibration in the center and retain the existing signal matching and protection of recordings.

1. Consolidate Tracking and IMU controls, display the selected video's dimensions, FPS and calibrated scale, and keep processing defaults unchanged.
2. Use the existing automatic event path for neural tracking. Keep standalone WILDX event creation with digital inputs in Ephys.
3. Show camera status and route recording-specific confirmation to Synchronization. Never infer trigger alignment from counts alone.
4. Review the incremental diff and open the updated Behavior GUI with read-only input and a separate local work directory.

### GUI changes and display check

Removed the separate GPIO switch from Behavior. Neural camera timing uses the existing digital event path. Ephys Inputs retains full-run digital export and the standalone WILDX action. Show a camera selector only for a choice, and move signal counts, first-frame confirmation and the conditional extra-trigger decision to Synchronization. Automatic video dimensions and FPS appear on hover. The fallback FPS field appears only for missing metadata. The calibrated scale follows the recording tab. The matching rules and processing defaults are unchanged.

Reviewed the scoped diff and whitespace. Direct pythonw startup exited before showing the window. Launching through the preprocess conda environment opened the Windows Behavior GUI on read-only RM032 Day 21 with a separate local workspace. The displayed KinoMorph file selected Head, reported 1200 × 1200 at 40 fps, and showed neural sync enabled with no camera selector, FPS editor or redundant GPIO checkbox before calibration. The scale remained uncalibrated. No calibration, export, server writes, post-calibration interaction tests or new independent review in this display pass.

## Tracking area selection before synchronization

Goal: edit the source trajectory independently of neural timing and carry the same exclusions into the saved behavior rows. Keep the Intan and IMU paths unchanged.

1. Reuse the tracking reader and point selection for an editor on the source frame IDs and pixel coordinates. Support keep polygons, rectangular exclusions, reset and apply per recording.
2. Keep edits on tab and timing changes, protect against changed inputs, and keep saved trajectories read-only.
3. Bind the exclusions to each recording and its source frames. Project them through the existing row mapping on export, preserving the existing MAT fields and interpolation boundaries.
4. Review the incremental diff and perform one focused local check without writing to shared data.

### Implementation and display check

The Tracking tab now edits original pixel positions per recording and point. Keep the entire video frame selectable, including the margins outside the observed trajectory. Apply previews the cleaned track on video time. Changing the clock, calibrating or reviewing synchronization does not recreate the editors. The saved view has no editing controls. Check camera signals and Run selected steps own clock preparation. Export validates sources, records excluded frame IDs per recording, and projects the mask onto the retained output rows before optional interpolation. Area drawings are local to the open session.

Reviewed the incremental diff and whitespace. Initial startup encountered a retired cleanup button reference. After removing it, some test clicks fell beyond the trajectory plot and the incomplete polygon guard prevented export selection. Extended the display to the video bounds and exposed incomplete selections. With the owner's additional check approved, repeated the offscreen interaction on RM032 Day 21, reading the server only, without calibration. KinoMorph Head had 180,511 source rows, with 1,299 unavailable or low confidence. A four-corner example excluded 1,514 rows, then a rectangle brought the excluded total to 9,372. After Apply, changing tabs and turning neural timing off and back on, all 9,372 source IDs were identical. These regions were temporary GUI examples. No synchronization, MAT export, server writes or Intan changes. Projection after synchronization was reviewed in source only.

## Tracking video background and distance calibration

Goal: show the arena behind raw keypoints and set the physical scale in the same Tracking tab, with no changes to synchronization or output formats.

1. Show the loaded video frame immediately and sample a small set of source frames in the background for a median image. Retain a single frame or the plain trajectory when sampling is unavailable.
2. Move two-point distance measurement into each recording's editor, keeping scale, source coordinates and area history independent.
3. Update tab routing and usage guidance. Check the scoped diff and inspect a read-only GUI example without exporting results.

### Background and scale implementation and check

Tracking now contains the original pixel-space editor, a Background toggle and Set scale. The scale draft temporarily hides the trajectory, and Apply scale stores the distance for the current recording. Input frames are sampled in a background reader and kept in memory only. Saved MAT-only views remain read-only trajectory plots. IMU and Synchronization navigation uses the tab widgets instead of their old numeric positions.

Reviewed the scoped diff and whitespace. The first offscreen Day 21 view fell back to the first frame because OpenCV was absent. Switched median sampling to the existing ImageIO/FFmpeg dependencies. The repeated read-only view displayed a 1200 × 1200 median and the three tabs. A 736 px demonstration line with a placeholder 100 cm produced 7.36 px/cm while retaining the four-corner area, one exclusion box and 9,372 excluded rows. Neither the distance nor the areas represent a real calibration or curation decision. No synchronization, analysis export or server writes. Multiple recordings, IMU and synchronization routing were inspected in source only.

## Local keypoint discovery

Goal: prefer existing local tracking results without moving the source videos or event files.

1. Mirror each source folder under the session's local working directory and prefer a supported result there before examining the recording folder.
2. Recognize filtered DLC exports with or without DLC in the name, retain ambiguity safeguards, and share the selection across the editor, synchronization and export.
3. Show the chosen source in the GUI, document the folder layout, review the diff and check the focused discovery path.

The requested footer revision accompanies the Tracking changes. Keep Load settings in the top menu, move Copy to storage to the left, and show transferred bytes and verification status to its right. Reuse existing transfer events and preserve all confirmation, verification and cleanup checks. Do not copy to the server for a UI check.

Signal Viewer Colors: keep one palette selector. Separate the shared default from the currently displayed selection, preserve partition overrides, and use the same default for waveform and bitmap rendering.

### Local tracking and viewer checks, 2026-12-29

- Discovery now looks under Local work/<basename>/<relative recording folder> first. Video and event lookups retain the source recording folder. The GUI shows the selected result and its location. The local preprocess environment needed the declared PyTables dependency for H5, installed at 3.11.1.
- Read-only RM032 Day 21 check with local temporary copies of KinoMorph output. Tracking selected the local filtered H5, Head and the source 1200 x 1200, 40 Hz video. The first H5 fixture had 180,510 frames. Reading the CSV with a multi-row pandas header had already consumed frame 0 with missing coordinates as an index header before writing H5. Parsing header and data separately preserved the row. Local filtered CSV and regenerated H5 matched all 180,511 source frame IDs (0 through 180,510). This checks the conversion and readers using the same source, not a separate DLC run.
- Only the top Settings menu loads settings. Copy to storage sits left of the progress bar. Checked the layout and reviewed the transfer code. No real copy, synchronization, export or server write was performed.
- Colors uses all > All channels for the shared palette in the current viewer. Other modes show only their targets with effective palette names. Match all appears in an individually changed selector. Resizing the menu fixes clipping on mode changes. In the Day 21 offscreen GUI with Probe 1 active, all 3 probes, 10 groups and 10 shanks were listed in the corresponding modes. After changing the shared palette, Probe 2 retained its own color and Match all restored the shared value. No restart persistence was added.
- Inspected the scoped diff and checked whitespace. No broad suite was run.

## One-click Behavior processing, 2026-12-29

The installed preprocess-gui now follows this editable checkout. A camera check could finish without running either selected step. The session contained only MergePoints and the UI presented a video preview next to an idle Ephys monitor.

1. Keep timing decisions in Tracking, reserve Synchronization for saved timing quality and remove probe metadata dependencies from Behavior.
2. Resolve trigger matching during Run with explicit timing evidence, record the applied rule and preserve ambiguous cases for review.
3. Execute selected steps independently, report each result on the right and display published results immediately. Keep the recording read-only and never start sorting.
4. Review the incremental diff and check the normal Behavior workflow in isolation.

### Implementation and verification

- Camera setup is a property of the capture, independent of the neural recorder. The lab rule requires a unique match, uninterrupted frame IDs and valid pulse cadence. It excludes one terminal surplus. When an isolated first WILDX 40 Hz edge breaks cadence and its removal alone restores the full train, it excludes that edge instead. A regular train cannot distinguish a lost and renumbered video frame from a stop pulse. Use Field / unknown in that situation and check the capture log. Each recording stores the decision source, chosen signal and original retained and excluded event indices. Export rechecks the selected cues and source stamps.
- Run handles timing questions inline. The Behavior progress panel reports Timeline, Tracking and IMU independently. The IMU can complete after a tracking failure, but a failed shared timeline prevents dependent outputs. Synchronization shows only saved coverage and timing quality. Behavior avoids the probe preview when collecting settings. The usual editable preprocess environment points at this worktree. No change to the sorter or the original data.
- Local Qt verification with the shared RM032 Day 21 source read-only. Fixed a retired button reference on startup. The initial harness set the Basepath text without confirming selection, and a delayed focus change reset tracking. The IMU still completed independently with nine-axis orientation, 2,298,982 rows at 100 Hz across three recordings and no missing slots. The corrected harness confirmed the three AP recordings before pressing Run. Using Head, 6.046566154577167 px/cm and lab timing, one Run published the camera results and reused the validated IMU. Read all four MAT products back through the GUI. The 180,511 source frames included 178,280 in support, 1,946 extrapolated and 285 unmapped. Excluded 31 repeats and one final trigger. Fixed progress contrast and saved trajectory orientation, then checked the same flow with the existing IMU and a fresh local tracking output. No additional full-day fusion run.
- Synthetic GUI and timing checks covered a leading WILDX pulse, a terminal pulse on WILDX and wired digital/analog signals, regular matching, irregular wired cadence, an interior gap with equal counts, multiple inputs and field confirmation or cancellation. Checked the scoped diff and whitespace. No independent hardware timing measurement, new real wired or field recording, broad suite, or new independent review.

## Original recordings and local results, 2026-12-29

1. Restore the operator's local working root across normal launches without restoring a recording, and keep explicit configuration and Ephys recovery intact.
2. Preserve Basepath as the source. Prefer matching products under Local work/<basename>, retain source fallback and publish Behavior products locally. Explain the difference between choosing a source and resuming a Run.
3. Make timing warnings visible for new and reopened results. Preserve the existing block on ambiguous alignment.
4. Inspect the incremental change and check the installed GUI with isolated local output and read-only inputs.

### Outcome

- Basepath retains the recording, while Behavior reads matching Local work results first and publishes there. The local root chosen through Browse or text entry is stored in the user's PreprocessPipeline settings directory, independent of launcher name. Resume local session remains available for Ephys and explains how to open a Behavior-only session. Explicit configuration and conflict checks are preserved.
- On new or reopened tracking, the Progress panel reports excluded unassignable frames, included extrapolations, discarded repeats and start or end decisions. No change to the MAT schema, time estimates or sorting.
- Reviewed the scoped diff. Loaded the installed GUI with the user-local working root and opened the existing Day 21 verification product under a separate local root using the original Basepath. Verified that time, position X/Y and speed each have 180,226 entries. All standard timestamps match mapped source rows exactly. The three local MAT files (MergePoints, digitalIn, behavior) confirm that frame IDs 0 through 284 precede the task AP interval, while frame 285 starts 0.94 ms after its boundary. The final frame, 180510, is present. A single later GPIO pulse was discarded. The saved trajectory includes 1,946 extrapolated timestamps. Inspected the warning display and revised its saved-view caption. No processing, server write, or transfer. Ephys recovery and other platforms were not run.

## WILD-X IMU computation and navigation, 2026-12-29

1. Match NeuroLogger's pinned orientation calculation, sensor units, sample rate, gap initialization and magnetic disturbance handling. Accelerate the sequential per-sample loop without shortening the signal.
2. Reuse Signal Viewer drawing and navigation for time-aligned sensor rows. Preserve sensor colors, units, gap navigation and the existing MAT interface. Identify IMU (WILD-X) in the GUI.
3. Review the scoped diff. Measure processing costs and compare finite masks and sign-independent orientation errors to the reference within the approved scope. Check navigation and focus handling.

### Outcome

- The installed editable GUI resolves this worktree. IMU (WILD-X) uses the same Qt envelope drawing, time axis, gesture handling, PNG output and keyboard bindings as Signal Viewer. Keep the XYZ and WXYZ colors, neural session time, native point samples, missing-data breaks, gap navigation, internal step key and MAT schema. Each waveform is independently centered and scaled for display. The cursor reads saved values.
- For the recognized NeuroLogger source, initialize every eligible run with its own AhrsFilter and compile the remaining 12-state updates with Numba. The first sample of each run remains missing in the output. Other installed implementations use their reference function. First use may incur a compilation delay.
- Reviewed the scoped changes. A two-sample local calculation in the preprocess environment compiled the accelerated loop and gave zero difference from NeuroLogger in all four quaternion components after one update. No GUI run, long-recording equivalence check or timing benchmark in this pass. No shared recording access or transfer.

## Behavior source labels, 2026-12-29

1. Label the selected keypoints or saved trajectory by its actual source and keep the existing Local work priority.
2. Identify each loaded file for the displayed IMU and synchronization recording, including mixed sources and full paths on hover. Clarify the WILD-X digital event format.
3. Inspect the scoped diff and check the changed view without processing recordings or writing to storage.

## WILD-X merged AP preview, 2026-12-29

1. Use the Behavior AP layout checks for Signal Viewer and the recording order dialog. Day 21 mixes USB merge status files with an SD merge receipt. The NP1 reader requires a different probe manifest.
2. Check port order, sample counts, rates and per-port selections across the visible epochs. Display the supplied channel map as a session layout and identify unconfirmed hardware settings. Keep NP1 preprocessing and sorting contracts separate.
3. Review the diff and open the Day 21 preview with read-only source access. Do not run preprocessing, sorting, synchronization or transfer.

### Outcome for source labels and AP preview

- Tracking reports Local or Storage for the selected keypoint file or the displayed trajectory MAT. IMU and Synchronization report locations for loaded products per recording. Hover text identifies the paths. Lookup priority, writes and transfer are unchanged. The digital input tooltip describes direct GPIO onset export.
- Reused the AP grid checks in MergePoints. The preview accepts merged AP rows with checked USB or SD evidence, chronological order, consistent port selections and known serials. The session chanMap supplies display coordinates. Warn when device confirmation is missing. Full Ephys preprocessing and sorting remain outside this NP2 preview.
- Scoped diff reviewed. One offscreen GUI check in the installed preprocess environment opened RM032 Day 21 with storage read-only. Presleep, task and postsleep loaded in order at 20 kHz with 153541836, 90182450 and 216084069 rows, 1152 channels and 1152 contacts. The initial waveform painted and the GPIO-only action appeared. The SD task settings were unconfirmed. No export, processing, transfer, CellExplorer execution or runtime check of mixed location labels.
- The existing Day 21 AsterSort receipts point to Linux working paths and use timestamped probe folders. The checked local session lacks the Ephys session MAT and channel map required by the importer. No import logic or archived results were changed.

## Importing archived AsterSort results into CellExplorer, 2026-12-29

1. Search Local work before Storage for run receipts. Support direct probe selection, including timestamped archived runs. Keep the Phy workflow separate.
2. Resolve relocated outputs and original segments against explicit receipts, column geometry, order, sizes, timestamps and curation evidence. Never rewrite the run or infer a calibration.
3. Prepare missing session metadata locally from the verified source segments and channel map, preserving existing outputs. Keep the MATLAB handoff within the format limit without staging a DAT.
4. Review scoped changes and verify within the permitted test scope. Distinguish selection, metadata validation and actual CellExplorer execution.

### Outcome

- The CellExplorer dialog lists named runs in Local work and Storage and resolves timestamped probe exports. A moved archive must retain its configured run, original relative segment layout, retained recording and review evidence. Time checks allow exact microsecond truncation only on the moved route. Missing native sorter versions are recorded as unreported.
- For a verified merged NP2 preview, prepare missing session metadata under Local work with exclusive publication. Use recorded calibration when available. For consistent NP2013 selections and signed 12-bit WILD-X counts, offer the SpikeGLX nominal conversion (3.02734375 µV/count) for explicit confirmation or replacement. The basis and any missing device confirmations are recorded. Existing prepared sessions retain their scales. Large private MATLAB transfers split at unit boundaries.
- Day 21 was inspected only for files and metadata. Presleep and postsleep identify NP2013 hardware. The SD task shares the requested selections but lacks independent hardware confirmation. No calibration was applied to those data. No server writes, waveform extraction, archive import or MATLAB execution for Day 21.
- Reviewed the scoped changes. The existing test_single_segment_gui_import first encountered a 271-character temporary path, then exposed a Windows native path comparison issue. Kept native paths intact and reran the same case with permission. It passed in 4.78 s with two missing Intan header warnings for the test fixture. The single-segment test does not exercise moved archives, NP2 session creation, multi-part handoffs or MATLAB.

## Automatic WILD-X voltage conversion, 2026-12-29

1. Preserve explicit AsterSort calibration and the NP1 gain-based conversion. Apply a supported NP2 nominal scale automatically for matching signed counts.
2. Reuse one confirmed model reference within a session, retaining the unconfirmed status of other intervals. Check for incompatible settings and record the conversion basis.
3. Keep manual entry for unknown scales. Review only the changes and retain the owner's restriction on Day 21 and runtime checks.

### Outcome

- New merged AP sessions use the recorded AsterSort conversion if supplied. Otherwise one supported NP2 identity in the selected session can establish the common nominal scale. The signed count encoding must match across recordings. The GUI keeps the existing per-port IMRO and serial checks, reports missing device confirmation and asks for a scale only when it cannot establish one.
- The local session stores the gain, offset, basis and nominal reference recording. Existing sessions and the NP1 gain calculations are unchanged. Reviewed the scoped changes and checked the model mapping and nominal constants against the SpikeGLX source. No additional runtime tests, Day 21 processing, server writes or changes to saved results.

## Run selection and digital events, 2026-12-29

1. Remove the standalone GPIO GUI action while preserving Behavior's automatic GPIO path. Check the role of the AP signal switch in each acquisition route.
2. Separate shared session and event requirements from spike processing, LFP preparation, state scoring and LFP analysis. Keep existing source checks, output protection and explicit selection of expensive processing.
3. Review the scoped UI and dispatch changes and document execution boundaries. Use no server writes or real recording runs.

### Outcome

- Replaced the GPIO-only control and Run menu with Session & Events, Spike sorting, LFP and State scoring, and LFP Analysis. The Spike sorting stage pair selects preprocess through sorting, an existing result for postprocessing, or the full sequence. Behavior retains its independent controls.
- A spike preprocessing Run prepares its session and selected inputs in the same pass. Digital and analog inputs are independent. TTL artifact processing also requests its needed signal. A single-session local job can prepare metadata, input events and LFP products without writing a spike DAT or replacing an existing spike Run. Merged WILD-X NP2 uses the verified AP geometry and onset-only GPIO writer. Its LF generation and spike sorting remain unavailable.
- Detector selection reuses a saved LF signal when available. If combined with a spike Run the GUI starts detection after successful completion, with the same session, channel roles and options. Keep the GUI open. Standalone preparation retains existing files. A later concatenated spike Run may need a different local root under existing output protection.
- The initial offscreen check found horizontal overflow. The retry exposed a window wider than the virtual screen. With the owner's approval inspected the pane minimum widths (642, 451 and 285 px on the offscreen platform) and allowed the panes to scroll together when necessary. The same named check, `tests/gui/test_gui_config_model.py::test_execution_controls_are_nested_under_ephys`, passed (1 passed). Reviewed the scoped changes and whitespace. No acquisition data, detector, sorting, server write or transfer run.
- The proposed common policy for reusing compatible Local and Storage products, explicit skips, warnings and local-only replacement across all file types remains a separate design decision. No blanket overwrite or automatic adoption of older products was introduced.

## Independent spike stages and file reuse, 2026-12-29

1. Make Preprocess, Sorting and Postprocess independently selectable. Require the intended existing sorting result when skipping Sorting and validate its matched input.
2. Reuse compatible local products first, then compatible original-session products. Keep explicit skips and require existing dependencies when a producer is skipped.
3. Confirm replacement of selected local outputs before submission. Keep Storage and existing curation read-only during analysis.
4. Review the scoped changes and exercise stage choices, reuse, overwrite protection and the GUI with temporary local files only.

### Outcome

- The owner retained automatic Postprocess lookup. Explicit Phy paths take priority, followed by Local work and Basepath. The shared Run panel selects the three spike stages independently. An existing DAT and compatible companions are mandatory for Sorting without Preprocess. Sorting rechecks the selected input when the worker starts.
- Ephys contains Sorting, LFP & State and LFP Analysis. Sorting has a separate segmented switch for Preprocess, Postprocess and Curation. XML and channel map is shared under Resume local session. Amplifier files defaults to Save processed raw DAT with the extra concatenated raw copy off. Explicit configuration files retain their choices.
- Reuse checks cover session bundles, spike files and prior Run evidence, detector outputs, tracking and IMU. Each reader retains its format-specific validation. Existing products lacking sufficient evidence can still require review or a fresh local output. The GUI confirms local replacement, preserves unselected products and relabels a temporary Phy input during analysis. Copy to storage is unchanged. It still scans the session and cannot replace existing tracking or IMU MAT files selectively.
- Verified the scoped diff, all eight spike selections, creation and dependency checks for seven nonempty local Run plans, DAT lookup, missing/changed DAT rejection, transfer evidence, local Phy scoring with unchanged source contents and mtimes, and confirmation and cancellation of local overwrite. Used temporary files only. The GUI test initially assumed Preprocess was taller than Postprocess. After moving XML controls, checked page visibility, required height and stable Run placement instead. The named offscreen test `tests/gui/test_gui_config_model.py::test_execution_controls_are_nested_under_ephys` passed. Inspected the rendered hierarchy and DAT defaults with Segoe UI.
- No real recordings, live Storage writes or transfers, sorter jobs or Slurm submissions. No full signal analysis or independent review in this change.

## Selective Copy to storage, 2026-12-29

1. Track the latest local analysis output changes separately from prior session products.
2. Preview new, replacement, unchanged and protected items. Limit publication to the confirmed set and protect recording inputs independently of overwrite.
3. Reuse staged verification and rollback, keep unselected files and prevent cleanup of unrelated data.
4. Verify Behavior-only transfer, overwrite modes, original files, links, interrupted publication and the GUI with temporary local data only.

### Outcome

- Copy to storage now records the latest local product changes for the selected recording. Behavior proposes only changed tracking and IMU files. Earlier results remain available through explicit manual selection. The review lists new, replaceable, identical, skipped and protected items. Overwrite is separate from local analysis and requires confirmation of replacements.
- The GUI rechecks the selected files before publication. Existing acquisition binaries, XML, channel maps, directories, linked items and unrecognized or annotated Behavior files are protected. Partial transfers retain the local session. No storage mirroring or deletion of unrelated results.
- Temporary local checks covered new IMU only with overwrite off, changed tracking only with overwrite on, repeat copy, changed paths after preview, preservation of other files and timestamps, and recovery after interrupting the second publication. The offscreen GUI confirmed the selection, replacement warning and progress completion. A local hard link and a directory junction were protected.
- Fifteen focused regression cases passed. Windows denied symbolic link creation during setup of one more case (WinError 1314), including a separate non-admin attempt. That case remains unverified. The scoped diff check passed. No shared server access, real data transfers or independent review for this change.

## Release 0.2.0

1. Review the integrated changes against main, including output reuse, recording safety and synchronization.
2. Resolve actionable release blockers, align the package and GUI versions and inspect the release diff.
3. Push the reviewed branch, check the pull request on Linux and Windows and merge into main when clear.
4. Publish the GitHub source release from the merged revision and verify the published tag.

### Pre-release review and verification

- An independent source review and focused follow-up identified ambiguous WILD-X reuse, unsafe replacement of editable outputs, late selection of unrelated changes, weak binary and Phy identities, missing sleep-score prerequisites and moved archive handling. Updated these paths. The final two findings involved a Storage reuse shortcut and forwarding an old digest into a new Run receipt. Both were corrected and checked with temporary files after the follow-up.
- Local checks covered equivalent MergePoints with different dates, invalid AP bounds, current local GPIO versus older Storage events, protection of session and detector edits, selection at Run completion, and subsequent changes inside a sorting directory. They also covered changed inputs of identical size, a DAT edit outside the sampled blocks, reversed recording bytes, changed spike assignments and labels, unverified metrics, missing sleep-score ancestors, timestamp precision and moved Zarr reference resolution.
- A local Storage simulation rejected a reversed Phy input for automatic and explicit DAT selection and pinned the matching file. Copying the Run record alone preserved the previous binary without assigning its digest to the new analysis. Full binary verification can add read time when reusing large recordings.
- The package, importable version and GUI title use 0.2.0. Checked the staged diff. No real recordings, shared storage, MATLAB sessions, GPU sorting or full local suite were used for release verification. Windows symbolic link creation remains unverified locally. See the pull request for CI results.

### Merged WILD-X NP2 LFP and sleep scoring

1. Reuse the verified original segment order and inspect which source signals can represent low frequencies.
2. Connect local LFP production and state scoring to the existing session workflow. Preserve segment boundaries and reject incompatible or unverified inputs.
3. Fix the first PR check failures in interval-only plotting and two test setups for the current pipeline and stage interfaces.
4. Review the new path independently, check its output contract, and publish only after the PR checks pass.

### NP2 integration outcome

- NP2 reads original full-band AP counts. NP1 reads the dedicated LF stream at its recorded rate. Both use the existing forward-backward 450 Hz Butterworth filter and polyphase resampling, defaulting to 1,250 Hz. The cutoff matches Neurocode's default, but its sinc filter has a different response. Filter each source separately, reflecting at its ends, and derive sample positions from cumulative input rows. A missing or independent LF clock does not authorize AP overlays.
- The independent review identified per-segment rounding, a risk of attaching the wrong timing sidecar, and premature publication of session metadata. Updated the cumulative grid, session and waveform identity checks, paired transfer selection and local staging with restoration of previous files. Session refresh is deferred when coupled to NP2 LFP generation.
- Temporary waveform and boundary checks only. Three full-band 20 kHz epochs produced 7,501 samples at 1,250 Hz, with edges 0, 2501, 5001, 7501. At 800 counts amplitude the interior 20 and 125 Hz errors stayed below one count. A 3 kHz sinusoid rounded to zero in the interior. Three dedicated LF epochs at 20000/12 Hz produced 11,253 samples with edges 0, 3751, 7503, 11253 and a 50 Hz correlation lag of zero samples in each interior. Separate constant levels remained isolated. These checks do not measure hardware timing or exclude filter transients at edges.
- The first CI run found a missing onset key for interval-only plots and two test setups relying on obsolete interfaces. Kept the original assertions and updated the pipeline hook and upstream attempt setup. No manual GUI runs, actual sleep scoring, live storage transfers or additional local test suite for this extension. See PR #48 for remote results.
- The second CI run isolated a channel map selection regression on both platforms. Use explicit choices first and prefer the original recording map over a cached template for automatic selection. Start both XML and channel map pickers in the parent of Basepath, consistent with the multi-day picker. These changes share the next PR checks.
- Removed the inline missing-role text and the range, sleep state and metadata controls from LFP Analysis. Channel assignments are validated on Run. Detection uses the full recording with the existing All-state default and uses saved sleep or EMG information only on compatible clocks. No additional local GUI test was requested.
- The user then requested a focused channel selection check. A 1918 by 1032 offscreen window left a 265 px settings viewport and most assignment buttons below the fold. Move Channel Tags ahead of the detectors, arrange roles in two columns and initially collapse the XML controls in LFP Analysis only.
- Replaced the seven assignment buttons with zero-based numeric fields. The empty panel displays the same disabled fields before a recording is loaded. An offscreen check with a temporary 16-channel recording confirmed selection of channel 12, direct entry of Ripple 12, Sharp wave 9 and Theta 0, clearing and reassignment, rejection of channel 16 and a conflicting noise channel, and zero vertical scroll at the reference window size. The first harness had to be corrected for a row generator and an inactive offscreen window. The earlier button check was stopped at its discard confirmation after capturing the selected role. Invalid edits block detection and export with an inline message.

### Processed DAT option and unsaved channel tags

1. Clarify the processed concatenation label and validation text.
2. Use the effective recording source for preview invalidation. Keep confirmation and verification for a real change of source.
3. Close without prompting for temporary analysis roles. Preserve confirmation for unsaved edits to a matching session.
4. Check closing and the unchecked option with unsaved channel tags on a temporary local recording. Do not run processing or use shared recordings.

- A single offscreen GUI check used a temporary 384-channel WILD-X AP recording at 20 kHz without a session MAT file. Ripple channel 12 survived switching tabs and clearing Save processed concatenated DAT. The same viewer stayed ready and Session and LFP preparation passed the preview and source checks. The check stopped at the calibration request before processing. Closing succeeded with no dialogs.
- No shared recordings were accessed. The change applies to the editable local installation on its next launch.

### Windows session ownership after interrupted LFP preparation

1. Match the old local workers to the terminated session owner and check for ongoing writes.
2. Check Windows process liveness on the same handle as creation time, keeping unknown owners protected.
3. Verify the retained owner and a live worker before stopping only the authorized orphan workers. Preserve all files and do not restart analysis.

- The Windows backend checks the process handle with a zero-timeout wait and keeps the creation time for short-lived workers. Unknown ownership still blocks another run.
- A read-only check while handles were retained identified the previous owner as exited, a worker as running and the local session claim as inactive. All 12 matching orphan workers were then stopped, with zero remaining. No files were removed and no analysis was run. The cause of the original GUI hang remains unverified.

### Local processing progress and viewer responsiveness

1. Report actual LFP block completion and named sleep scoring phases, including reuse. Preserve filter parameters, sampling grids and publication checks.
2. Show selected steps, elapsed time, LFP volume and estimates in Progress. Keep existing spike Run monitoring and detector cancellation.
3. Allow waveform navigation without enabling competing writers or changing the selection during preparation. Inspect the interrupted GUI path.
4. Use isolated temporary data to check progress, viewer input and recovery on success and failure. Leave all real recordings and local outputs untouched.

- LFP writes now use the pinned SpikeInterface chunk worker and count flushed samples in output order. The preallocated file size cannot indicate completion. Windows interactive preparation uses a thread pool so its LFP workers cannot outlive the GUI. Persistent workers retain their configured execution engine. Sleep scoring reports four phases, and detector block progress is displayed on the right.
- Replaced the dismissible processing dialog with GUI event handling while the worker owns the session. Dismissing the old dialog early could block the GUI on the worker result. The original hang has no confirmed cause.
- The sandbox denied a temporary channel-map publish. The approved offscreen check then passed in a Windows temporary folder with two synthetic 384-channel AP epochs at 20 kHz. The LFP contained 12,502 frames at 1,250 Hz. During writing, Right advanced 0.125 s with the Run control disabled. Success and an incompatible rate both restored controls and released the session. Failure preserved the completed file. Corrected the progress background and verified the multiline layout with the observed status values.
- The environment warned about mixed OpenMP runtimes. No real recordings, full sleep scoring, detector jobs, persistent Runs or shared storage were exercised. The small check does not establish large-session performance.

### Editable installation and distribution check (2026-12-29)

1. Use the project's dependency declarations in both installers, preserve the platform stacks and provide an update path for an activated environment.
2. Resolve the detector dependency from traceable Git sources, check their installation receipts and verify the distributed GUI files without installing a package.

- Conda now supplies the Behavior dependencies explicitly, keeps unrelated packages on update and delegates editable project installation to the same uv path as the standalone setup. The active-environment command is `python scripts/setup_uv.py --active`. It selects the current Python 3.11 interpreter without creating a virtual environment or requesting Torch. Both full setups include LFP Analysis. The published v0.2.0 tag predates this change.
- Checked the [neuro_py project metadata](https://github.com/ryanharvey1/neuro_py/blob/3a46a79501c493638b1c047c9b92f8a664c8e806/pyproject.toml) and detector entry points at the revision used by the event writer. That revision declares 0.2.0 and requests nelpy from an unpinned Git URL. Both installers now apply the same [nelpy revision](https://github.com/nelpy/nelpy/blob/80aa63d218801880259d1220be8e5e41f2d9a854/pyproject.toml) recorded in the local installation via a [uv override](https://docs.astral.sh/uv/pip/compile/#overriding-dependency-versions). Removed the old 0.0.2 requirements from the Linux snapshot and uv input. No project uv.lock or conda-lock file was present. The installed local neuro_py ZIP has no commit receipt. Its equivalence remains unknown and the new check rejects such archives.
- Preserved the progress module and staged only `src/preprocess/gui/task_progress.py` (Git blob `ef46393817e980bb1f85599d6a6c87ec53ae859e`). Include the new `requirements.lfp-overrides.txt` and `scripts/check_install.py` with the setup changes when preparing a release. The checkout still supplies sorter, configuration and external tools.
- One offline setup test run passed all 17 cases in 9.08 s. The temporary wheel built from the working copies of Git-listed sources included the tracked modules, GUI SVGs, clock bridge and three console entry points. Installation commands and Git receipts were tested with substitutes. No environment creation, dependency resolution, installation, GUI launch, recording access or detector execution. Clean Windows/Linux setup and the complete post-install import check remain unverified. The earlier OpenMP warning is outside this change.

### 0.3.0 installation verification

- Installed the development version in an isolated Windows Python 3.11 environment with the official uv CPU setup. All 200 packages passed the dependency check. The wheel included all 79 tracked application files and three console scripts. Verified both detector commits, GUI and writer imports, and the visible main window title and progress widget on Qt's offscreen platform.
- The original Windows Conda channel could not resolve the FAISS and Neo pins. Use the same releases from PyPI with SpikeInterface. Pin quantities to 0.16.4 because 0.17 replaced the specified NumPy with 2.4.6, preventing Numba and Kilosort imports. The corrected Windows Conda specification passed a solver dry run. For Conda environments use pip check and import checks because Conda Qt distributions can omit WHEEL metadata.
- In a separate temporary Windows Conda environment, installed the v0.2.0 application as a regular wheel with the source adjustments above and restored NumPy 1.26.4 before measuring the baseline. Confirmed the old Kilosort import. The active-environment update switched to the editable 0.3.0 checkout, added 21 packages and changed only the application among existing versions. Torch 2.9.1+cpu, torchvision and the numerical stack retained their installation records. Dependency, provenance and offscreen GUI checks passed. No real recordings or GPU sorting were used.
