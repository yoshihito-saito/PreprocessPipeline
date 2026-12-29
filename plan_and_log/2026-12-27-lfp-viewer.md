# LFP channel viewer

## Recheck of source identity and Postprocess binary validation

1. Trace the review cases through acquisition confirmation, preview and Run preflight.
2. Bind the accepted order to its source identities and check the actual Postprocess binary before launch.
3. Reconcile artifact group identities and keep Trace peaks within their own rows.
4. Exercise the reported failure and recovery paths with synthetic recordings and a mocked launcher.

- Postprocess preflight verifies that the resolved binary has at least one complete frame at its configured dtype, channel count and byte offset. The launch check also verifies that the binary and its format did not change during confirmation. The synthetic 6-channel test rejected the reviewed 12,001-byte DAT and reached only the mock launcher for the 12,000-byte DAT. Restoring the valid output via Resume also used the expected binary.
- The order dialog records the eligible acquisition file identities, including Open Ephys structure metadata and its selected continuous DAT. Confirmation checks the chosen identities and the processed folder's source reference. The preview and Run bind the resolved source, order and exclusions, and execution rechecks the binding after warnings. In the Qt test, switching a manifest from source A to B during the dialog rejected confirmation. Reopening selected B and read sample value 22. A further switch after preview was rejected before launch and cleared the stale display.
- Probe artifact groups must match the physical probe ID. Shank groups are checked against the full processing channel order, now recorded in the event metadata writer. Unverifiable groups appear as Unknown and leave the waveforms unmasked. A synthetic ID-swap case and a valid exclusion passed. Synthetic single-channel peaks remained inside their own Trace rows, including peaks larger than the display scale.
- The Colors popup reserves enough height for its three rows in every mode. A Qt screenshot confirmed the visible `per shank` values. The synthetic geometry order matched the displayed shanks and a real Qt double-click in blank Geometry reset zoom and cleared the channel crop while preserving the time window.
- Run preflight and first-paint optional saved-event loading now execute on background workers. A synthetic saved event was attached after waveform rendering and checked again against current metadata. Automatic LFP result scans and explicit operations still include synchronous filesystem access. The timing of the updated workflow on shared storage, WILD-NP, and concatenated-DAT omission was not rerun. Reused evidence covers the previously reviewed WILD-NP and Resume branches and stop safety. All new launch observations were mocked, and no original data or live jobs were touched.

## Day 39 directory search, waveform controls, and artifact scope

1. Preserve the independently reviewed worktree and trace the ordinary Day 39 order lookup within a directory, file and time budget.
2. Reuse acquisition resolution, leave generated Phy caches outside acquisition discovery and carry consistent preview validation through Browse, configuration and Resume.
3. Match the reference waveform palette, background and display scale, then bind artifact overlays to recorded channels while keeping dedicated event rows.
4. Check Qt interaction and mock Run/stop boundaries, record the measured conditions and review the follow-up diff independently of the preserved version.

- The reviewed version entered `Kilosort*/.phy/phy/apps` during its acquisition-marker check and reached the 26-directory budget before finding any epochs. Acquisition walks now exclude `.phy` caches, and known ordinary acquisition evidence takes precedence over recursive marker checks when determining whether a folder is raw. Browse also passes the accepted source/output resolution to the first preview so it does not repeat that lookup.
- On the authorized `RM018_day39_260620`, the corrected path showed the three expected Open Ephys epochs after 132.7 ms. The approved folder and selection fields appeared 43.7 ms after confirmation. The first default two-second waveform painted at 1,181.7 ms, including 634.7 ms to read 40,000 presleep frames at 200 saved columns and select 19 visible ephys channels. The process enforced acquisition and metadata budgets. Extra enumeration attempts were refused and no saved event rows were available in that run, so it cannot estimate production event loading. In a synthetic check, an injected 150 ms sidecar delay moved metadata construction from 28 to 177 ms. The reported unrestricted ten-second wait was not reproduced under the read limits.
- The viewer uses a uniform dark wave surface and the 26 PyNeuroScope palette choices with the reference color stops. The window scale uses each visible channel's sampled median and 98th-percentile absolute deviation. Up and Down select one neighboring visible channel, with linked probe selection. Display envelopes retain signed extrema, and signal reads keep a bounded intermediate array.
- Newly produced artifact MAT files can carry the exact processing channel IDs and group IDs. When the event timeline and channel mapping agree, probe and shank masks are confined to those channels and have corresponding lower event rows. Old artifacts without a verifiable mapping, mismatched groups, and assignments spanning distinct physical probes or shanks appear in an Unknown row without masking other traces. The follow-up writes no artifact files to existing recordings.
- Configuration restoration now enters the same preview gate as Browse. A verified processed output can allow Postprocess when the display preview is unavailable, while unverified input cannot start Run. Resume identifies its output before preparing the preview. The follow-up moves order and Resume resolution away from GUI entry, uses the source format for WILD-NP controls, clears the loading label after preview, preserves the 150 ms debounce and stops timers on close. Some existing file watches, explicit preflight/stop validation and saved-LFP timeline checks still touch the filesystem by design or in remaining compatibility paths.
- The isolated Qt check exercised one-channel keys, all palette choices, the dark surface, robust scale, repeated shank IDs on two probes, excluded channels, half-open event boundaries, and unknown scope. It also exercised configuration failure, valid recovery, a mocked processed-only option and timer shutdown. The separate mocked controller check established that a stale target cannot be stopped, the valid target can, and Run is gated while loading and after failure. Ordinary Browse cancellation and stale-result behavior were rechecked in the synthetic GUI. No analysis, sorting, real stop, original screenshot or recording write occurred. The new processed-source WILD-NP branch was checked in source, without a fresh WILD-NP runtime run.

## Follow-up on Browse latency, embedded navigation, and Run targeting

1. Preserve the independently reviewed revision and measure it against a separate candidate with identical synthetic inputs.
2. Recheck Run and Force stop binding, then move filesystem work away from UI entry and paint paths.
3. Reuse the confirmed sources for first preview and compare direct, bounded DAT reads and embedded controls with the local PyNeuroScope implementation.
4. Measure actual waveform paints, exercise cancellation and failure with mock controllers, and record the remaining integration risks.

The previous worktree diff and untracked background helper were copied to a read-only comparison snapshot before implementation. The candidate was built and run separately. The six target files were copied back only after verifying that every corresponding worktree file still matched the reviewed snapshot.

| Windows offscreen stage | Reviewed → follow-up, local | Reviewed → follow-up, injected latency |
| --- | ---: | ---: |
| Folder confirmation to visible order dialog | 92.1 → 33.4 ms | 352.8 → 304.0 ms |
| Update order to applied fields | 27.3 → 40.5 ms | 71.7 → 81.4 ms |
| Update order to first real waveform paint | 381.1 → 190.3 ms | 1,477.9 → 617.0 ms |
| Move to next window to waveform paint | 49.0 → 24.1 ms | 95.2 → 22.6 ms |

Single observations per condition on the same synthetic 32-channel, 20 kHz recording layout, with 12 epochs and 24 auxiliary directories. Injected latency was 1.5 ms per scoped stat and directory visit. Scope confirmations through first paint and the next window used 111 → 37 directory visits. Only the displayed 40,000 frames and the following 5,000-frame window were read from DAT. These timings are local and synthetic. Native shared-drive wall time and the original hung GUI are unverified.

Reviewed the older GUI at `ac3aa01`, which applies the selected folder and refreshes metadata without opening a subsession dialog or reading a waveform. The local MIT-licensed PyNeuroScope at `336c8b8` inspects source sizes, seeks to a time window, uses `numpy.fromfile`, and caches its bulk-drawn trace layer. The follow-up adopts bounded reads, top window controls and two time axes, an epoch overview, and compatible navigation shortcuts. The integrated channel, event and artifact models remain in PreprocessPipeline. Directly embedding PyNeuroScope would require packaging its widget and dependencies, including PyQtGraph, and bridging its window-level interactions to the PreprocessPipeline model. No new dependency or cross-project change was made. The source comparison is distinct from the end-to-end timing, which compared two PreprocessPipeline revisions.

### Independent-review follow-up

1. A new selection detaches the old monitor binding. Force stop and Cancel Stage verify the current output and run identity around confirmation. Legacy Force stop captures the process and binds it to the selection that started it. Mocked tests confirmed no stop for A while B was pending, no stop if the selection changed during confirmation, and a stop request for B once it was valid.
2. The recording verification state is independent of metadata auto-fill. Run is blocked while the current selection is loading or failed. The mocked Run boundary was reached after readiness. Native execution and a same-Basepath Open Ephys ADC remap were not exercised.
3. Browse starts locally and resolves the source and discovers epochs within one worker operation. The first DAT preview uses its confirmed selection. Intan preview retains width and clock checks while skipping the processing catalog for unused auxiliary channels. Saved LFP construction, signal file identities, and ordinary map parsing are prepared off-thread, and the monitor can reuse the verified output path. Qt's own directory navigation, fallback map metadata, explicit operation-time validation, and core sidecar reads can still access the filesystem.
4. A window cache commits the new key with matching data after success. Unexpected failures invalidate the data and announce the error. Screenshot capture is held while a new waveform is loading. This was inspected in source in addition to the simulated read-failure check.
5. Probe and recording information clear on selection change. Resuming an unchanged edited path restarts a pending refresh when needed. Ordinary cancellation, discard refusal, reselection and read-failure recovery passed in the isolated GUI.
6. A three-worker daemon queue bounds in-flight reads. Queued obsolete work is canceled; close stops refresh timers. An OS read already blocked in the filesystem can outlive the selection.
7. Malformed processed-session YAML is caught at the selection-dialog boundary and reported before committing a new selection.
8. Epoch summaries use the first relative directory component, which distinguishes Open Ephys capture folders instead of repeating `experiment1`.

The source diff and the synthetic screen cover the embedded GUI, background reads, processed-folder metadata, saved-LFP lookup and waveform rendering. RM018 Day 39 was not opened because no exact local source path was available from the inspected records. Re-review should concentrate on Run and Force stop binding, deferred source validation against the confirmed preview list, WILD-NP/Resume/saved-LFP, cache errors and shutdown. No live stop, analysis, sorting or original-data writes were performed.

## Basepath confirmation responsiveness

Goal: Keep folder and subsession selection responsive and show the confirmed path and epochs immediately.

1. Trace Browse, source discovery, the order dialog, and preview against the recorded Architecture Map coverage and current source.
2. Reuse discovery within the confirmation dialog and keep acquisition checks off the GUI thread.
3. Commit the selection and its summary together, and apply preview results only to the current settings.
4. Exercise the Browse flow and delayed or failed reads with isolated Qt data, then inspect the diff.

### Result

- The single-Basepath dialog now shares one discovery result across order and inclusion edits. Directory listings serve both ordinary DAT discovery and recursive WILD-NP format detection. Fresh recording discovery still verifies the accepted order before the viewer loads. Run and AsterSort import retain their source checks.
- The path and selected epochs appear on confirmation. Canceling the folder picker or epoch editor, or refusing to discard channel assignments, retains the previous selection. Background reads prepare the recording and visible signal window. The GUI checks the requested settings and window before applying results. The preview no longer waits for the Run preflight that populated an undisplayed summary.
- PyNeuroScope's local viewer uses a point budget tied to display width, bulk trace geometry and a cached trace layer. This viewer uses the same rendering principles with Qt polylines and retains its min/max envelope, Trace and Bitmap modes. For an unchanged unfiltered view, a repaint checks file identities without rereading samples or rebuilding the layer.
- The focused Windows offscreen check passed with temporary two-channel data. A 250 ms injected discovery delay yielded 34 Qt timer ticks across the 453 ms Browse and confirmation interaction. The dialog performed one discovery, and a fixture with 64 auxiliary directories avoided 128 negative DAT existence probes while retaining nested format detection. The same check drove both cancellations and the discard prompt, verified order and exclusion against the loaded files and settings, switched recordings while an older load was blocked, and recovered after an injected read failure. Waveform navigation also remained responsive during a blocked read. For 24 synthetic traces at 1,200 bins, the local drawing microbenchmark measured 41.6 ms for per-point drawing and 26.6 ms for bulk Qt polylines, using the median of three draws.
- Reviewed current Qt call sites and the existing Architecture Map evidence recorded below. This worktree has no `.archmap` directory. The affected GUI process was not identifiable from the read-only process query. Shared-drive wall time, the reported live hang, and runtime Multi-day, Resume, saved LFP and AsterSort workflows remain unverified. No analysis or sorting was run.

Let users inspect saved LFP traces and existing events, identify channels on a linked probe map and assign channel roles for CellExplorer. Keep detection, preprocessing and recorded inputs unchanged.

1. Reuse the signal display conventions, LFP reader, channel geometry and anatomical labels.
2. Link time navigation, event intervals, artifacts and channel selection in a dedicated window.
3. Load and save channel tags with explicit numbering and source protection.
4. Check the viewer interaction, inspect the scoped diff and record limitations.

## Implementation and check

- The top bar opens an existing LFP in a separate window. The binary signal uses the session MAT sample rate and channel count and is mapped read-only. The trace and bitmap share a bounded window and use the same channel IDs as the probe map.
- The viewer displays readable interval and peak event files, state and epoch intervals, and adjacent anatomical labels. The source LFP, original session MAT, XML and channel map are left intact. Artifact overlap filters event navigation only.
- CellExplorer tags use one-based channel IDs in the separate copy. The viewer keeps source Bad and disconnected channels protected. It changes the encoded channel tag fields in compatible little-endian Level 5 MAT files and copies the other encoded fields and variables verbatim. Publishing requires a new name on a filesystem that supports hard links.
- One offscreen Qt interaction check on synthesized data found an incorrect QToolTip import, which was corrected. The single retry reached the screenshot and completed the GUI interaction, artifact overlap, MAT copy and reload assertions. Its final temporary cleanup failed because the script still held the Windows LFP mapping. The close handler now releases that mapping. No additional run was made.
- The offscreen screenshot shows the layout, traces and overlays, but the Qt offscreen platform rendered text as missing glyphs. Native rendering, real recordings and opening the copy in MATLAB or CellExplorer remain unverified.

## Independent review corrections

- Screenshots require PNG and an unused output name. The writer creates the output exclusively.
- Session Bad, XML skip flags, channels outside nonempty XML spike groups, active chanMap disconnected contacts and manual Bad are distinct. The viewer validates XML and map IDs against the LFP columns, replaces map-derived exclusions and labels on map changes and blocks save after an invalid or changed input. An alternate map uses the stored session regions unless it is the adjacent map associated with the CSV.
- Copies keep manual Bad provenance and the map layout identifier separately, so reopening does not turn prior map exclusions into manual Bad. Import verifies session name, channel metadata and available layout provenance. Assignments with conflicting roles cannot be published, and existing incompatible roles can be explicitly removed from protected channels. Empty optional roles and their metadata are removed after a confirmation.
- Event peaks remain attached to their corresponding interval rows through sorting. Mismatched peak counts are reported and both point and interval anchors are retained. MergePoints is excluded from detection lanes. The controls identify when checked lanes do not fit and prioritize the selected lane. Paired probe contacts use separate Z colors only for distinct depths.
- Unsupported declared LFP precision and malformed known tag payloads are rejected. The independent static recheck confirmed that the reported findings were resolved.
- Reopening a Viewer copy now requires the matching saved map state, including an explicit no-map state, and exact agreement between the copied Bad list and the union of current protected and saved manual channels. This prevents stale exclusions from being lost on import.

## Standalone viewer verification

- Architecture Map scanned 15 relevant files, covering 766 functions and 1,083 links. It skipped no files and reported no positional-argument warnings. The task owner separately inspected the Qt signal wiring in source.
- The user-authorized Windows offscreen run used Segoe UI, entered through the MainWindow LFP Viewer button, and exited successfully. It used a 16-channel synthetic LFP at 1,250 Hz and a reversed chanMap row order. It exercised linked selection, Ripple and Theta assignments on GUI channel 2 saved as CellExplorer channel 3, SWR navigation to 3.4 s with a TTL overlap, hide/show, trace/bitmap, separate session save/reopen, and window close and temporary-directory cleanup while a Python window reference remained alive. It produced readable screenshots.
- The original session MAT stayed byte-identical. The copy retained custom complex and logical metadata and a top-level array. The SciPy verification read with `mat_dtype=True` issued a ComplexWarning, and the ordinary read confirmed the custom value remained `1j`.
- Real recordings, native display, and direct MATLAB or CellExplorer opening remain unverified. No broad tests were run.

## Integrated Signal Viewer workspace

1. Put session settings and run access on the left, signals in the center and the probe and log in the right column.
2. Open the selected Basepath automatically and read the visible DAT window with the verified acquisition order, sample rate and ephys columns.
3. Load recorded geometry from chanMap.mat, preserve exclusion sources, and add LFP Analysis target selection to the GUI configuration.
4. Review Qt wiring, metadata handoffs and channel numbering, then exercise the integrated viewer and the reported failure conditions.

### Decisions

- The main window now uses the three-column layout and a neutral dark palette with one blue control accent. The previous standalone window and Open LFP button are superseded. Behavior replaces the center and hides the probe. Switching back retains the signal and edits. The log stays on the right.
- Prefer raw DAT epochs in the configured order and use the matching session DAT when there are no raw epochs. An existing matching LFP/session pair remains a fallback. Read-only signal windows do not hold idle file locks. Skip time-based overlays when raw epoch order cannot be verified.
- Normal Ephys uses a loaded chanMap rather than the manual geometry editor. WILD-NP retains its recorded layout. XML supplies acquisition metadata and exclusions. Verify Open Ephys source columns before translating a mask. Require a final-coordinate map when a source map would make the pipeline reinterpret XML exclusions.
- The left LFP Analysis choices are GUI-only setup for sharp-wave ripples, slow waves and dentate spikes. They survive config round trips and stay out of execution snapshots. Existing events can be inspected. Detection is not implemented.
- Keep Bad changes within their session. A recording without matching session metadata can use Pipeline Bad, but its analysis tags are temporary. For compatible sessions, publish only an explicitly requested new CellExplorer copy. Prevent edits with stale metadata and block conflicting output changes when assignments are unsaved.

### Evidence and limits

- Sol implemented and corrected the GUI. The coordinator checked the diff. Astra independently rechecked the affected paths after corrections. Architecture Map scanned 17 relevant source files, 823 functions and 1,193 links without skipped files or argument-count warnings. Qt signal connections also received source inspection.
- The integrated Windows offscreen check used a 16-channel 20 kHz temporary recording with two epochs. A sample slice across their boundary matched the DAT files exactly. The Ripple choice survived a configuration round trip. Trace and Bitmap displayed at 1440 × 880 and 1280 × 768 without left-pane horizontal scrolling. Behavior round-trip retained time, selection and edits.
- Additional approved checks passed. Discarding a Bad edit before changing Basepath left channel 3 active in the next recording. Canceling Load XML retained the current mask. Declining an external XML update disabled stale edits. Mixing viewer and sidebar Bad edits retained unsaved status.
- The Open Ephys example used raw values [101, 9000, 202, 303], with the second column as ADC. The viewer read [101, 202, 303]. With all three XML spike channels present, preparation excluded none before manual selection. Display channel 2 mapped to source column 3 and only final channel 2 was excluded in the prepared map. The temporary files were released after closing.
- The synthetic Intan-style epochs had no RHD header, so the check relied on XML and file sizes. No real recording, full pipeline, multi-day preview, MATLAB/CellExplorer integration, broad test suite or remote CI run was performed for this phase.

## Signal appearance and display filtering

1. Add scrollable channel groups with clear selection, while keeping the physical probe view and tag editor available.
2. Add the coordinated trace/contact palette and reduce competing text colors.
3. Apply an optional display-only bandpass to padded epoch slices before display reduction.
4. Inspect the scoped source changes and hand off the desktop interaction check.

- The main GUI, waveform panel, channel inspector and log use neutral dark surfaces. The trace and contact palette defaults to summer. It can be applied across all channels or restarted per group, region or probe with optional palette overrides. Bitmap keeps the signed amplitude color scale. Text is neutral and selections, Bad channels and tags use distinct outlines or markers.
- The mapped default is Geometry. It uses recorded XY with a common aspect scale, preserves within-probe shank spacing, and separates coincident depth faces visually while exposing their original coordinates. The Groups tab provides scrollable numbered columns, including a fallback when geometry is unavailable. Tags are collapsed by default. Probe and crop views change display eligibility only. Show all clears the probe, crop and hide filters.
- Bandpass defaults to off. When enabled it validates cutoffs against the actual sampling rate and filters each padded epoch slice with a third-order zero-phase Butterworth SOS before trace or bitmap reduction. Padding is bounded, shortened by the epoch boundaries, and reduced safely for short epochs. A one-sample epoch cannot be filtered. This does not change the source, saved assignments, event times or pipeline settings.
- No application or automated check was run by the implementation owner for this stage. The task owner will check the integrated GUI and review the changes.

### Epoch and probe interaction review corrections

- Single merged DAT and LFP files use matching MergePoints to bound display filtering. The Viewer checks consecutive half-open intervals, file duration, and acquisition sample indices if present. LFP boundaries move to the first display sample at or after each epoch start. A missing sidecar leaves a single-file preview as one epoch. An invalid or changed sidecar, or an unverified AP/LF time alignment for independently recorded LF, leaves the signal unfiltered with an explicit message. Direct raw epoch files keep their native boundaries.
- Geometry picks the nearest contact before applying crop or hide eligibility. Number labels and the rectangle picker share the same eligibility rules. Small layouts expand to the available viewport while keeping the XY scale common and suppressing overlapping labels.
- No application or automated check was run by the implementation owner for these corrections.

### Integrated display verification

- The first screen check exposed a mismatch between the visible probe and the palette editor. In per-probe mode the editor now follows a single displayed probe. Returning to all probes restores the full choice and keeps the assigned colors.
- The coordinator repeated the same Windows Qt offscreen interaction after that fix. A merged synthetic 16-channel, 20 kHz DAT had two epochs, two probes and nonuniform contact spacing. The coordinate spacing ratio was preserved. Clicking channel 2, switching to probe 1, dragging over channels 2-5, cropping, ignoring a grey contact, restoring all channels and selecting channel 12 in Groups worked. The GUI kept the time window, event and tags. The DAT and session MAT bytes were unchanged and the temporary folder was released on close.
- Trace and Bitmap were captured at 1440 x 880 and 1280 x 768 respectively. The display rejected a cutoff at Nyquist. The 100-250 Hz view preserved a 150 Hz burst. The channel containing only a DC step at the saved epoch boundary had a peak residual of 1.26e-13 ADC counts in the displayed envelope.
- The coordinator checked the diff and Qt wiring. Architecture Map scanned 17 files, 852 functions and 1,227 links without skipped files or call warnings. Astra independently rechecked the boundary, hidden-contact and palette corrections in source. No real recording, high-density probe, standalone LFP, full suite or pipeline run was used for this display check.

## Compact signal workspace and settings tabs

1. Separate Ephys, LFP Analysis and Behavior tabs by widget identity. Put the existing tag editor in LFP Analysis and keep execution settings in Ephys.
2. Consolidate session, display, anatomy and color actions. Keep the active waveform and probe visible while changing workflow controls.
3. Align the waveform controls around the signal and keep mouse-only range zoom and channel cropping.
4. Adapt the affected GUI contract assertions and review the scoped source.

- The main tabs are Ephys, LFP Analysis and Behavior. The active recording is shared between Ephys and LFP Analysis. LFP Analysis hosts the active tag editor and the existing setup-only detection choices.
- Slurm resources are in the stage's Ephys page. The backend selector is shared, and the Log area contains the reusable progress and stop controls. Run opens only the scope menu in Ephys. Session Actions contains resume, config and anatomy operations; multi-day fields are shown when a multi-day session is configured.
- View, Scale and Spacing are above the signal, and Start, Duration and cursor Time are below it. Display & Events holds navigation, filter, hide/restore and screenshot controls. Color controls open from the map.
- The crop button was retired. A waveform drag changes time and/or channel ranges. A geometry drag crops to the enclosed contacts and Ctrl-drag can add eligible contacts. A double-click restores the previous waveform view or clears the geometry crop. These state changes affect the display and prune out-of-view channel selections.
- Existing GUI assertions were migrated to the new execution and session locations. No runtime verification was run by the implementation owner for this stage.

### Compact workspace verification

- After the diff review, the implementation owner fixed repeated drag zoom, invalidated the saved event index on changes to event filtering and preserved the tag selection on double-click. Astra independently rechecked these three corrections in source. Architecture Map covered 17 files, 869 functions and 1,261 links with no skipped files or call warnings.
- The coordinator used a single Windows Qt offscreen session with a synthetic two-probe, 16-channel DAT. The Ephys and LFP tabs shared one viewer. The postprocess resources and common backend were accessible. The Ephys run menu offered all three scopes. No job was submitted.
- Dragging from rows 2 through 7 zoomed from 2 s to about 0.39 s and increased spacing from 32 to 96 px. After a second zoom, double-click restored the initial time, all 16 channels and 32 px spacing. Geometry drag showed channels 2-5, Ctrl-drag added 6 and 7. Both double-click paths preserved the selection of 2 and 3. The unsaved Ripple assignment on 2 survived a Behavior round trip. The DAT and session MAT bytes were unchanged on exit.
- Captures used 1440 x 880 and 1280 x 768. The event-condition correction was checked in source only. The updated test module, real recordings, high-density maps, the processing pipeline and Slurm execution were not run for this change.


## Manual curation and stage progress

Clarify the single-result Phy action and batch CellExplorer registration. Show selected-run stage and step progress in the right pane using recorded state and existing log tails.

1. Separate the two curation inputs and actions, preserving folder resolution and registration.
2. Replace the progress disclosure with Progress and Log tabs, keeping job and stop controls.
3. Use selected attempts for status and timing; parse preprocessing step starts incrementally from stdout.
4. Inspect the scoped diff and hand off the widget names and verification scenarios.


### Manual curation and stage progress implementation

- Manual Curation has a Phy section with one optional result override and a CellExplorer section with checked-result registration, a registered count and folder paths on hover. The existing selection order, source/_spi grouping, path resolution and MATLAB batch invocation are kept.
- The inspector defaults to Progress and retains Log and Force stop. Stage states and elapsed times come from the selected attempts. Recorded output adoption is labeled Reused. A running stage without a measured fraction uses an indeterminate bar; preprocessing counts the starts of subsequent steps as evidence of earlier completion. The bar reaches 100% on stage completion.
- The selected preprocessing attempt's existing stdout tail provides the current step and the observed history in Details, alongside selected job IDs. Retry and run changes clear the step state. Reconnection uses the same bounded initial log window, so older step lines beyond that window are unavailable until a new step is observed.
- The implementation owner reviewed the scoped diff and did not launch the GUI or run tests. The coordinator owns GUI and independent review. Existing GUI test assertions remain applicable.

### Manual curation and progress review corrections

- The first screen check exposed poor contrast on the Progress page. The corrected dark background and readable step and timing labels were verified in the same Qt offscreen interaction. Only a completed adopted result now displays Reused.
- The original automatic preference for a matching _spi folder could override the explicit CellExplorer selection. The reviewed implementation now resolves only the registered result or its sorter_output. Select the _spi result explicitly to process that version. The Phy launch path and MATLAB processing are unchanged.
- Changing the recording clears stale registrations. Before launch the GUI checks references in params.py and session markers, rejects identified foreign sessions and requests confirmation for uncertain external references. These are path and metadata checks, not proof of source identity.
- The coordinator checked the diff, GUI wiring and Architecture Map dependencies. Astra rechecked the session guard, explicit result selection and reuse state in source. In the Windows offscreen interaction, the chooser registered the two original results with an alternative _spi present. Both selected paths reached the MATLAB argument list. Simulated run state and a split stdout line showed step 13/17 with 12 completed steps, then 100 percent on completion and indeterminate Sorting progress. Details and Log were accessible. Captures used 1440 x 880 and 1280 x 768.
- The final nested-session guard was reviewed statically only. No real recording, Phy or MATLAB launch, actual job submission, full test suite or CI run was used for this change.


## Probe geometry fit and navigation

Fit every probe in the available Geometry viewport while preserving each probe's XY proportions and channel identities.

1. Project the contact geometry into the viewport with one common XY scale and independent probe columns.
2. Add pointer-anchored wheel zoom, right/middle drag pan and a Fit action. Refit on probe changes and at the default zoom. Keep the center and zoom during viewport resize while zoomed or panned.
3. Size and label dense contacts using screen spacing. Offer a channel picker for coincident positions and protect out-of-view contacts from clicks.
4. Reuse the resulting positions for region selection and for revealing the waveform-selected channel.


### Probe geometry implementation

- Geometry is a viewport-sized canvas, fitted on initial display, probe changes and resize at the default view. While zoomed or panned, resize preserves the zoom and the physical center relative to the nearest probe. The three-axis metadata is unchanged; each probe preserves its XY proportions at a shared scale, with separate columns and screen-only offsets and shapes for paired faces.
- Fit restores the current probe overview. Wheel zoom anchors on the pointer and right or middle drag pans. Left-drag crops channels, Ctrl-drag extends the crop and double-click releases it. Clicking a waveform contact pans Geometry if the contact is outside the view.
- Geometry uses one shared marker diameter from the lower end of the positive screen-space nearest-neighbor distances, bounded to radii of 1.4 to 4.5 pixels. Circle and diamond markers share that size, and labels appear only where they fit. Dense sites require zoom or a separate channel choice in Groups. Clicking truly coincident sites opens a channel picker after the double-click interval; the separate marker shapes and positions of different-Z pairs are preserved. Hidden and cropped channels remain unavailable for click selection.
- The implementation owner inspected the scoped source diff. No GUI, test or recording was opened by the implementation owner. The coordinator owns verification.

### Geometry verification and metadata investigation

- The coordinator inspected the diff, Qt connections and the Architecture Map call graph. Independent review identified resize-driven zoom resets and coincident sites. Both corrections and the subsequent header clipping fix were reviewed in source.
- A Windows Qt offscreen check on the authorized recording showed all 192 contacts across three probes inside the map at 1830 x 1030 and 1280 x 768. It verified a cursor-anchored zoom, right-drag pan, selection while zoomed, and Fit without dropping the selection. The initial check exposed a clipped probe heading. The same interaction after fixing the heading retained the probe title and zoom. No overlapping-site menu, tag export, processing pipeline or full test suite was run.
- The input sizes, preprocessing manifest, MergePoints samples and final epoch time agree. A local MATLAB R2024b edit control reproduced the observed sample count and duration rounding when a number was assigned directly to String and parsed back. This supports a metadata precision issue. The historic editing operation was not observed. The saved absolute epoch paths also differ from the leaf names used for event alignment. No storage data, metadata validation or tag-save behavior was changed.

### Consistent marker size and narrower channel inspector

- All channels in the Geometry view use a shared marker radius at the current zoom. The first display check showed that external outlines still made Bad contacts look larger. Both marker shapes now use the same limits and draw tag and Bad borders inside the marker. Selection keeps a separate outer ring. The initial right column changed from 360 to 288 px, leaving the splitter adjustable.
- The coordinator reviewed the diff and dependency graph. Astra independently checked the marker and width changes. A Windows offscreen check with the authorized three-probe recording showed all 192 positions within the frame. At 1440 x 880 and 1280 x 768 the right column measured 288 px and the signal column measured 785 and 625 px respectively. The common radius was 1.4 px at fit and 4.5 px at about 6.2x zoom. Pan, channel selection and Fit worked. No recording or session was written.

### Channel number typography

- Both Geometry and Groups use one normal-weight 11 logical pixel font for the contact numbers. Geometry measures hit boxes with the same font used to draw the labels. The coordinator checked the diff and Architecture Map call sites. Astra independently checked the drawing and selection logic. The offscreen check on the authorized recording retained the same channel selection between Geometry at 6.2x and Groups, and all displayed geometry label boxes had the same height. No session writes.


## CellExplorer session editor numeric precision

Preserve session values, numeric types and shapes when editable MATLAB controls are opened and accepted without changes. Show enough digits for editing without changing the precision of the stored recording metadata.

1. Trace numeric values from the session and subsection dialogs into editable controls and back into the struct.
2. Share exact display formatting and retain the original value when the control text is unchanged.
3. Apply the formatter and readback to recording metadata, coordinates and matching dialog fields while retaining blank and validation behavior.
4. Inspect the scoped diff and hand off the affected controls and verification cases.


### CellExplorer session editor precision implementation

- Main session duration and extracellular numeric fields now display round-trip decimal text and keep the original value, class and shape when accepted without edits. Numeric duration edits return numbers, and unchanged duration text and empty input keep their prior representation.
- The same edit-control handling covers channel coordinates and spacing, Epoch start/stop, Behavior frame rate, Time Series numeric fields, numeric animal metadata and analysis-tag dialogs. Numeric table cells, identifiers and display-only table formatting were not changed.
- Integer display and edits of integer literals avoid double conversion. Full reloads and numeric imports refresh the displayed text and its original-value snapshot together. Existing evaluators remain within their previous editing paths.
- The implementation owner reviewed the source diff and preserved CRLF. The coordinator owns MATLAB verification. No MATLAB or recording was opened by the implementation owner.


### Session editor review corrections

- Preserve the original spike-sorting channel vector on an unchanged dialog save. Accept edited vectors as numeric literals.
- Retain the original scalar text-to-number behavior outside the duration field. Plot coordinates using local double columns while preserving the stored coordinate class and shape.
- Parse plain large integer edits, including a trailing zero fractional part, directly into 64-bit values in numeric dialogs and the affected Time Series, Epoch, Behavior and numeric analysis-tag table callbacks. Show an error rather than storing a rounded large value when exact parsing is unavailable. Unrelated ID and channel-list tables retain their previous editing paths.
- Reviewed in source only by the implementation owner. CRLF was preserved.

### Session editor verification

- The coordinator reviewed the MATLAB diff and direct callers. The independent reviewer rechecked the four corrections above and found no remaining blocker in the reported cases. Architecture Map does not expose MATLAB call edges here.
- In an isolated MATLAB batch using synthetic data and the unchanged source copy, the actual editor accepted Epoch, Analysis, Behavior, Time Series and Spike Sorting dialogs. Saving the returned session and reading the MAT file preserved the original sample count, numeric duration, rates, gains, coordinate types and shapes, spacing, epoch times, tracking rate, numeric tag and channel vector. Explicit changes to sample count, duration, channel selection and a Time Series count above 2^53 survived the next save and reload.
- The first harness setup stopped before loading the editor. A blocked nested timer in the synthetic check was replaced with a figure listener. The completed run passed all assertions and exited successfully. A temporary cleanup hook warned after the graphics root was gone at batch shutdown.
- Plot sizing and legacy scalar text conversion were reviewed in source. No real sessions were opened or repaired. Viewer validation and existing files are unchanged.


## LFP event detection

Run SWR, Delta waves, Dentate spikes and Theta cycles from the active session in LFP Analysis, using validated saved LFP and selected channel roles.

1. Inspect the available neuro_py APIs, saved LFP metadata, event boundaries and viewer event contracts.
2. Implement isolated, cancellable detection and CellExplorer event publication without editing the source session.
3. Connect target configuration, explicit analysis intervals, progress and saved-result display to the existing GUI.
4. Inspect the scoped diff and hand off synthetic verification scenarios, format and implementation limits.


### LFP event detection implementation

- LFP Analysis selects independent SWR, Delta, Dentate and Theta targets, recording seconds and optional sleep/EMG context. Detection uses the current zero-based channel tags. Existing SlowWave and DentateSpike tags remain usable; Dentate also requires a separate DentateMolecular assignment. Data paths and roles are snapshotted at launch.
- The worker uses the pinned neuro_py revision, detached from the GUI. It reads only selected saved LFP channels in bounded overlapping windows. MergePoints or the derived LF sample-grid sidecar verifies boundaries when available. Explicit saved LFP preview is used when DAT and LFP time or channel correspondence cannot be established.
- Each successful detector publishes a separate CellExplorer event file in a new local work folder. Its provenance records the settings and both channel number conventions. A later run cannot replace previous files. Cancel stops the worker and retains completed files. Saved results add or replace the detected lane for that target in the viewer; reopening validates the run manifest.
- SWR uses a required sharp-wave partner and only a deliberately tagged optional noise channel. Delta does not use spikes. Dentate uses the jointly detected hilus and molecular events, with optional saved EMG. Its LFP-only adapter uses missing values in isolated scratch metadata solely to bypass upstream mandatory EMG loading. Theta uses the pinned cycle feature API with peak-to-peak intervals and trough anchors.
- Diff reviewed in source. The implementation owner did not run detection, examine recordings or launch the GUI. The coordinator owns runtime verification.


### Local session event publication and first review corrections

- The requested output is now one canonical event file per type in the selected Local working directory's session folder. A resumed path qualifies only inside that Local root. Source/raw, unverified sessions, hard-linked destinations and reparse points are refused. The old per-run directories, manifest and folder picker are retired.
- Existing files require a default-No confirmation that explicitly identifies the covered seconds and complete replacement, including manual edits and zero-event output. The worker compares the confirmed file identity and publishes only complete MAT files. Each output embeds source identity, timing, channels, detector settings and revisions.
- The fixed Refresh local events action loads the current folder only. Lanes tied to unchanged files do not duplicate on refresh. Switching Local working directories invalidates a forced LFP preview and its attached detections. Saved LFP uses its adjacent channel metadata.
- Explicit state selection overrides default Delta NREM gating. The output records the Delta detector's actual usable intervals clipped to the analysis core and selected state. Theta, Dentate and SWR retain their respective upstream loader fields.
- Source diff reviewed. No runtime execution by the implementation owner.


## Automatic LFP results and epoch overview

Keep detector lanes current for the active verified recording, switch analysis display without discarding either preview's assignments, and provide an overview for navigating recording epochs.

1. Separate the primary DAT preview from the compatible saved-LFP analysis preview and keep unsaved assignments attached to their source.
2. Watch expected event files and coalesce changes. Load matching local results automatically and replace the existing lane per type.
3. Add a clickable recording overview with named epochs and a current-window highlight.
4. Review the scoped changes and hand off GUI verification.


### Automatic results and preview implementation

- A debounced Qt watcher tracks known result filenames and their containing directories, including atomic replacement. The display prefers the matching local file for each event type and refreshes one lane per type. Generated results require source provenance. Legacy results need a verified same-session relationship.
- LFP Analysis keeps real DAT preview when its verified acquisition order, frame boundaries and channel layout match saved LFP. Relocated MergePoints folder names are compared by unique epoch names across path conventions. When unmatched, LFP Analysis uses a separate saved-LFP viewer. Switching tabs retains each viewer's assignments, including Bad, without transferring them across data sources.
- Session epochs appears above the signal with named ranges, a view marker and click-to-center navigation. Recording, Anatomy and Settings replace the Session Actions popup. Resume local session is directly available.
- Cancel closes the worker-specific control pipe. The child stops between analysis blocks and before publication, unwinds file locks and keeps completed writes. Previous requests that end at EOF still load.
- Prior coordinator verification ran the four detectors on an authorized 120-second interval and observed 95 SWR, 65 Delta, 5 Dentate and 492 Theta events, with local reload, peak navigation and unchanged source size and modification time. No execution or recording access was performed by the implementation owner for the new interface.

### Recording alignment and verification

- DAT timing uses the acquisition frame counts and sample rate. Only accept the legacy six-significant-digit sample count for session tags when name, width, rate, epoch order and the full MergePoints grid agree independently. Keep LFP assignments separate when the session file differs. Changes to the DAT MergePoints file identity invalidate event alignment until reload.
- The independent source review identified tag ownership, initial SWR selection and stale epoch order. Rechecked the fixes against the scoped diffs. Updated the existing Resume placement expectations. Architecture Map covered 19 related files with no scan warnings. Reviewed Qt connections and worker messages directly. No broad suite was run.
- RM018 Day 39 opened read-only with 192 displayed channels and three source epochs totaling 412,930,907 frames at 20 kHz. The original session reported 412,931,000. The final GUI restored all 11 protected Bad channels, selected SWR and kept tag controls available. An epoch-bar click centered the requested time. Three local results loaded on open and the fourth appeared on file arrival. All four lanes matched the stored intervals and peaks once each. Session top-level file sizes and modification times were unchanged.
- Reused the 120-second detector results for the final GUI check. This verifies the display workflow, not detection accuracy. Network loading was slow. Other acquisition formats, interruption, overwriting existing results and full-session detection were not exercised in this check. Changes preserving file identity, size and timestamps can evade detection.

## LFP Analysis controls and channel identification

Goal: Make multi-day access, channel numbering, and detector setup easier to discover in the integrated window.

1. Expose multi-day selection and order from the session controls, and clarify the brain-region CSV actions.
2. Keep the physical probe view intact and provide a complete, consistently sized channel-number view.
3. Show assignments for every role, then place detection execution below channel assignment.
4. Save and restore one verified CellExplorer tag copy in the local session folder.
5. Review the scoped source diff for session, selection, and output handling.

- Added the visible Multi-day menu beside Resume and renamed the brain-region CSV menu. Geometry draws all contact labels when they fit without overlap and has a complete Channel numbers tab for denser views.
- Channel Tags shows the current 0-based assignments beside each role. The requested SWR configuration remains one Ripple and one Sharp wave channel, with one optional Ripple noise channel. Kept the existing event contract and detector worker.
- Detection validates assignments and confirms replacement before publishing the isolated local tag copy. Reopening LFP Analysis checks the copy against the current source and layout before restoring it. The pipeline keeps explicit manual Bad settings separate from additional analysis Bad tags loaded automatically.
- Implementation verification was limited to source and diff inspection. GUI behavior, MAT round trips, and runtime verification remain with the coordinator.

### Follow-up: Multi-day selection and exclusions

1. Put the Multi-day field below Basepath and use the existing order table immediately after Browse.
2. Keep whole-session and individual epoch selections in the same table, then apply the order and selection together.
3. Keep explicit manual exclusions in Ephys and verify their channel coordinates before applying them to a separate saved-LFP display.

- Browse opens the shared order dialog before applying any changes. Whole-session and per-epoch checks stay associated with the source epoch paths when sessions move. An empty selection is rejected. Input XML and chanMap follow the first included session when that reference changes.
- Channel Tags has no Bad assignment row. Existing session-copy Bad fields still undergo integrity checks. Live manual exclusions come from Ephys and are mapped onto a separate LFP only when the recording and channel layout match.
- Source and diff inspection only. No application, detector, or recording was run during implementation.

### Follow-up: Basepath selection and output names

1. Put whole-session selection first and show the count of included sessions and epochs.
2. Keep inactive candidates available for later selection and generate output names from included sessions.
3. Clear resumed paths only when a different input selection or mode is accepted.

- The first checklist column controls each whole Basepath, and the applied summary counts included days and epochs. Unchecked candidates remain in the saved list for reuse and source/output safety checks.
- Automatic output names follow the included order. Changing the selected input or returning to a single Basepath clears an earlier Resume binding only after acceptance.
- Verification was limited to source and scoped diff inspection.

### Follow-up: Single-Basepath confirmation and acquisition selection

1. Open the same order and inclusion editor after choosing a Basepath or when revisiting the current selection.
2. Keep full candidate order separate from explicit exclusions and validate both against actual discovery before applying.
3. Propagate the selected timeline through preview, metadata, preflight, Run snapshots, and compatibility checks.
4. Keep unverified whole-recording LFP and event results outside a reordered or filtered acquisition preview.

### Follow-up: Order epochs within each day

1. Keep whole-day moves and make epoch rank editable within its own day.
2. Preserve day and epoch selections across dialog edits, saved settings, and recovery.
3. Publish the selected order in the staging manifest and pass the verified staged order to the worker and direct GUI pipeline.

- Single-Basepath Browse and the Recording menu share the inclusion and numeric order dialog. Only confirmed changes update settings. The pipeline validates the full candidate list before applying explicit exclusions; the preview requires matching MergePoints before using saved LFP timing.
- Multi-day preserves full candidate order for reopening the editor and publishes only the chosen epochs. The worker and direct pipeline validate a complete staged path order. Both retain existing link/output safety checks.
- Preprocess reuse distinguishes explicit single-session order and exclusions. Persistent Multi-day runs from before the staged-order contract do not qualify by the old fingerprint. Legacy Multi-day reuse checks the source order against the staged and produced manifests; source identities that depend on mutable staged links are insufficient.
- Scoped static inspection only. The existing Qt order assertion now targets the new Order column. The application, tests, and scientific recordings were not run during implementation.

### Coordinator verification of channel assignments and recording order

- Ran one SWR pair on RM018 Day 39 in the GUI using the same 120 seconds as before. Channels 86 and 107 yielded 95 events with identical intervals and peaks. Confirmed local tag copy readback and restoration on reopening. The selected contact scrolled into view, and Run detection stayed visible. After removal of the Bad control, the recording retained all 11 protected channels.
- Selected Day 39 with Browse, moved postsleep to the front and unchecked presleep. The DAT preview contained the expected 187,009,991 and 67,511,418 frames in that order. In Multi-day, selected Days 37 through 39, moved Day 39 first, omitted Day 37 and one epoch of Day 38, and moved postsleep first within Day 39. The settings received five selected epochs in the requested order. These are temporary UI examples. No recording was changed.
- Captured the final dialogs with one Day order cell to the left of each Basepath and cancelled both. Reviewed the scoped diff and 24 related modules with Architecture Map. Independent source review rechecked prior ordering, Resume, and reuse issues. The implementation records the accepted natural input list, checks prior selection when reusing work, and uses the staged source for resumed multi-day processing.
- The processing and reuse paths were reviewed in source. No new multi-day staging, sorting, overwrite, full test suite, or other acquisition format run was performed for this change.

### Integrate AsterSort and segmented preprocessing

Goal: Bring the reviewed AsterSort import and segmented preprocessing branch into the LFP Viewer branch.

1. Merge the integration commit and resolve conflicts against both implementations.
2. Preserve acquisition selection, direct and persistent Runs, output safety, and recording and sorting controls.
3. Check the staged merge statically and leave it pending for independent verification.

- Resolved conflicts in GUI settings and launch paths, the preprocessing configuration and pipeline, and execution compatibility. Both direct and persistent execution retain segment-mode guards and the verified acquisition order.
- Preserved exact Phy result selection, native AsterSort handoff, and channel-region map provenance. Before native import, the GUI checks the prepared session's original source paths against the current selection and order.
- Retained the incoming regression tests. Static inspection only. GUI, MATLAB, and data execution are pending coordinator verification.

### Preserve LFP results across native AsterSort publication

1. Record the original session identity and LFP-relevant contents in the native publication handoff.
2. Accept the predecessor session for LFP events and automatic tags only when the recorded contents still match.
3. Prevent simultaneous LFP detection and CellExplorer publication for the same session.

- Native publication carries the immediate predecessor MAT identity, and MATLAB verifies the original file before publishing. The viewer rechecks the published metadata before it accepts the predecessor for events or automatic tags.
- Existing event and tag files are left intact. Detection still checks physical input stamps, and tag copy integrity checks remain in force.
- Conflicting starts are blocked when the input or output session folder is shared. Source and diff inspection only.

### AsterSort merge verification

- Resolved conflicts between the LFP Viewer and AsterSort branches. Verified the staged diff against both parents. The GUI compares the selected source files in order using filesystem identity and preserves the exact registered Phy result.
- The initial merged tree passed the existing test_single_segment_gui_import with temporary synthetic data. It exercised GUI settings, LFP creation without a concatenated DAT, and the Python handoff of 205 spikes. The synthetic input had no RHD header, so acquisition checks warned twice and relied on file sizes.
- Independent review identified invalidation of LFP results after session publication and concurrent writes. The corrections verify the immediate predecessor against LFP-related metadata and use per-session locks shared by GUI instances under the same OS account on one computer. The existing CellExplorer claims are retained. Independent follow-up found no remaining blocking issue in the reviewed paths.
- The corrected paths received source and diff review, including a dependency scan of 30 related modules. No runtime rerun after those changes, MATLAB publication round trip, concurrent GUI launch, or real recording import was performed for this merge. Cross-computer mutual exclusion is not guaranteed by the GUI locks.

### Signal identity and segmented Resume follow-up

1. Bind viewer reuse and Run to the displayed files, and retain unsaved assignments on invalidation.
2. Validate segmented-only Resume and preview its original inputs in recorded order.
3. Read and validate saved event results in the background, and apply only to the active viewer.
4. Check Astra's four reproductions with isolated Qt, synthetic files and mocked process launch and stop.

- A renewed selection reuses the waveform only while its input identities still match. Replaced inputs require a fresh waveform paint before Run. Selection invalidation preserves unsaved assignments until the user returns to the original inputs or discards them.
- Segmented-only Resume checks the saved segment and MergePoints contracts against the projected original DAT files, frames and columns. Saved-event discovery, timeline verification and MAT parsing run off the Ephys GUI thread.
- Windows Qt offscreen with synthetic input passed all four cases, including the same-size DAT replacement, cancel and recovery, missing or invalid segmented inputs, and a blocked Ripple read during a selection switch. The real preflight ran with process launch and stop mocked. `git diff --check` passed. Real recordings, network timings and real job reattachment were outside the check.

### Anatomical map identity and zoomed traces

1. Compare RM018 Day39 XML, chanMap, session, anatomical CSV and the acquisition column layout read-only.
2. Share the resolved viewer anatomy with the editor, and expose the waveform selection scope on Geometry.
3. Preserve unclipped Trace amplitudes at high zoom and distinguish trace overflow from the neighboring channels' signals and masks.
4. Compare isolated Qt renders and check a nonmonotonic channel permutation, cropping and probe switching.

- RM018 Day39 metadata agree for all 64 Probe 2 channels, including raw column identity, XML group order, CellExplorer IDs, coordinates and anatomical labels. The reported 16 displayed channels are the center shank in physical top-to-bottom order. The editor now takes its labels from the active verified recording, and the probe panel shows how many channels are in the waveform selection.
- The indicated raw 2-second Probe 1 span contains no int16 endpoint samples. Trace now keeps linear amplitude and draws overflow behind in-row traces, while artifact shading stays on its assigned row. Bitmap color normalization is unchanged.
- Windows Qt offscreen verified permuted MAT/XML/DAT orders, both displays, selection, cropping, probe switching, editor input and rejection of changed coordinate/group contracts. Synthetic renders at Scale 4.770 and Spacing 3.1386× preserve large peaks and normal Scale 1 displays normally. No real images were saved.

### Anatomical CSV destination and trace discontinuities

1. Bind anatomical CSV reads and writes to the original recording and destination channel order.
2. Preserve edits on rejected writes and save intentional blank assignments across reopening.
3. Keep high-gain traces inside independently sized rows and break traces at acquisition and mask boundaries.
4. Check Astra's five cases with isolated Qt and synthetic inputs.

- Positional CSV saving now joins by physical channel and uses the verified destination row order. A companion receipt binds the CSV to the source recording, geometry, order and contents. Logical rejection occurs before publishing either file and leaves the editor open. Explicit clears survive reopening.
- Trace uses linear amplitudes and gives only affected rows more height. Scoped masks hide their own plotted samples. The envelope and trace split at acquisition joins, and nonfinite bins do not connect their neighbors.
- The five review cases passed in Windows Qt offscreen with synthetic data. The two retained DAT epochs remained visibly separate even with downsampling, and the ch3 peak remained in its own row at Scale 4.770 and Spacing 3.1386×. `git diff --check` passed. Real-session evidence was reused.

- Follow-up validation rejects an initial anatomical CSV write into a separate acquisition folder or an existing recording of unverified origin. An empty dedicated output and a verified output of the same recording both reopen with the edited channel intact.
- A short trace viewport now shifts the baseline to leave room for a one-sided peak at the requested gain. If both extremes cannot fit at that gain, the row applies one indicated linear fit. The 1230×550 synthetic Qt case retained the −240 peak at Scale 4.770 and Spacing 3.1386×, with row and mask separation. No real recordings were reopened.

### Masked Trace gain and keyboard navigation

1. Exclude scoped masked samples from Trace statistics, envelope bins, and layout while retaining visible edge samples.
2. Separate manual gain from row spacing and keep the live vertical scroll anchor through asynchronous redraws.
3. Route arrows to the selected event lane and verify the source of the Day39 Unknown label.
4. Compare isolated Qt screenshots and exercise the actual navigation shortcuts.

- Trace masks now define the samples used for each affected channel's baseline, normalization, downsampled extrema and height. Boundaries split only that channel's bins. Fully masked rows stay empty, and a positive fit below 1% is shown explicitly.
- Scale shortcuts change gain without moving rows or the scroll anchor. Spacing accepts values below one. Clickable event lanes use the established event anchors, skip duplicate timestamps, and preserve the live top channel through time changes and reads.
- Isolated Windows Qt produced pixel-identical masked traces with and without hidden ±32000 samples. Actual keys verified gain, spacing, event chronology and scrolling during a delayed read. Read-only Day39 metadata contained Artifact high intervals but no saved channel-to-group identity fields; the Viewer therefore displays the artifact scope as Unknown.

- The recheck exposed a layout gain captured on each new time window. Trace now uses fixed row spacing and a centered baseline, with no automatic amplitude fit. Amber arrows mark clipped directions outside the waveform area.
- In Windows Qt offscreen, the waveform layer was pixel-identical immediately after Ctrl+I, after ordinary and SWR time round trips, and after a forced reread at Spacing 1 and 0.5. The isolated spike retained its requested gain, marked clipping inside its own channel, and did not create a flat edge when the signal stayed out of bounds. Masked extremes produced no clipping arrows.

- The user then chose overlapping traces at the requested gain. Trace now clips only at the outer signal rectangle, with fixed channel centers and no row clipping arrows. The mask and acquisition-boundary splits are unchanged.
- In a 192-channel Windows Qt offscreen fixture at Scale 4.770, Spacing 0.3857× and duration 0.211106 s, the isolated peak crossed rows at its intended gain and color. The target mask and saved join stayed disconnected, other channels remained visible, and time and SWR round trips returned the same waveform layer. Scale 1 was also checked. Artifact persistence was reviewed for a proposal only.

### Artifact binding and left-side workflow

1. Extend new artifact MAT saves with the processing channel, DAT column, and hardware group mapping. Load it conservatively in the Viewer.
2. Put execution, resources, Run, and the two curation actions in the scrollable Ephys pages.
3. Reuse explicit config loading and restore only common parameters on ordinary startup from a separate user-local file.
4. Verify synthetic MAT round trips, Qt controls and settings lifecycle with external launches mocked.

- New Artifact High and TTL outputs keep their existing MAT payload and add versioned display binding with two zero-based column/channel identities and hardware IDs as stored by the effective chanMap. The Viewer reads both formats, refreshes changed files in the background, and masks only verified channels. Acquisition layouts are checked before linking raw binary columns.
- The Ephys panel scrolls through settings, execution backend, Slurm resources, Run and Manual Curation. Phy launches after choosing a folder and CellExplorer launches after a checked multi-result selection is confirmed with Run.
- Explicit settings and Resume take precedence. Normal exit atomically stores common preferences separately in user-local app data. Recording, output, channel and result identities are omitted.
- Isolated Windows Qt at 1280 × 680 and 1920 × 1032 checked tab layout, routing, cancellation and preferences. Synthetic MAT and LFP verified legacy Unknown, nonmonotonic mappings, repeated shanks, an excluded channel, applicable masks, replacement and deletion. Programs and jobs were mocked. No repository Architecture Map was present.

### Settings and artifact review follow-up

1. Restrict reusable defaults and clear recording-bound widgets when the selected recording changes.
2. Validate config payloads and bind explicit moved outputs before replacing the active selection.
3. Resolve the selected Phy result, report CellExplorer input errors, and clear the old Run display on empty settings.
4. Match artifact replacements by file identity and verify the eight reported cases in isolated Qt.

- Last settings retain common sorter assets under the project sorter directory. Recording-specific sorter paths and channel/TTL/overwrite selections are cleared when leaving that recording. Explicit config output is checked against source metadata and then pinned like Resume.
- Config parsing rejects invalid value shapes before viewer discard. Selected Phy results use their own params.py or direct sorter_output, invalid CellExplorer settings surface a dialog, and empty settings clear the Run reference.
- Artifact refresh includes filesystem identity and detects same-size, same-mtime replacement in the existing background reader.
- Run fills the Ephys sidebar width. The normal Browse saves only the parent of a confirmed recording with a usable preview. Parent availability is probed outside the Qt thread with a bounded wait and the history is never used to select a recording at startup.
- Isolated Windows Qt verified the eight review cases and the menu, cancellation, and Browse history. A synthetic DAT exercised the real order dialog and a renamed output displayed its own DAT. The targeted Phy test passed. External launch, actual datasets and shared-drive behavior were outside the checks.

### Offline source reference and compact Ephys sidebar

1. Compare recorded source references before testing source availability.
2. Remove the Ephys form width constraints that hide the full Run button in a narrow sidebar.
3. Verify moved outputs, the actual Run guard and the DAT-loaded layout with synthetic inputs.

- Pinned output checks compare written source references before testing access. An offline but conflicting manifest reference is rejected during settings load and before Run, while a legacy session MAT without a source receipt remains usable when it matches. The same consistency check protects the single-session Resume Run path.
- Reduced the Ephys form minimum width and outer horizontal margins. Run keeps the viewport width and standard tool-button typography. Execution backend, Slurm resources and Manual Curation have outlined groups with higher-contrast titles.
- Synthetic Windows Qt used the actual input checks and mocked final launch. It verified rejection with unsaved assignments retained, recovery after restoring the reference, same-name legacy Resume, both Ephys tabs without horizontal scrolling at 1024 × 600 and 1280 × 680, menu selection and Esc.

### Live Run progress from existing attempt facts and logs

1. Reconcile the displayed Run with selected attempt facts and retain the existing mutation guards.
2. Tail bounded attempt log chunks off the GUI thread and parse complete artifact progress updates.
3. Distinguish completed stages, preprocessing steps, and artifact work. Show timing only when supported by saved facts or the progress frame.
4. Verify the reported snapshot and transitions with synthetic attempt files and isolated Qt.

- The monitor reads selected attempt facts when the controller snapshot is stale. It uses the existing state reducer and derives display-only running labels when a queued backend observation predates the verified worker start. No worker or detection code changed.
- Bounded stdout and stderr reads run on the background queue. The selected Run and attempt scope the step and detector progress. The status panel separates completed steps, artifact work, per-stage timings in Step details, and elapsed time for the Run.
- Isolated Windows Qt reproduced queued state followed by step 11/17 and a scan update from 1200 to 1224 of 20051. It also verified partial frames, missing ETA, stage transitions, stale read rejection, cancellation and other outcomes, and a 222 px progress viewport at 1024 x 600. Three focused GUI tests passed. Live jobs and shared-drive timing were outside the check.

### Run monitor follow-up on late state and log delivery

1. Read the canonical Attempt ledger for display and operation eligibility.
2. Consume appended log data in order with bounded reads, distinguishing new files from replacements.
3. Clear stale estimates when scanning ends or log data is incomplete.
4. Verify the five review reproductions, temporary read recovery, and selection changes in isolated Qt.

- The display and stop eligibility now read the existing Attempt ledger instead of depending on controller snapshot publication. A temporary unreadable ledger clears the display and locks action buttons until the next successful read.
- Progress reads consume contiguous append increments within the byte budget and mark uncertainty until caught up. The first stdout read preserves earlier stderr progress. The detector completion line suppresses ETA independently of the final tqdm frame.
- Qt keeps the full appended chunk within its existing log history bound and marks any skipped prefix when attaching to a long history. A synthetic missing-spec interval recovered into Attempt 2 without rewriting state.json. The focused tests and all five review reproductions passed, including stop dispatch with a mock.

### Retry handoff display and operation guards

1. Treat a superseded stage awaiting its next Attempt as a transition.
2. Clear superseded telemetry and gate Run, Force stop, and transfer at their entry points.
3. Verify the publication gap and recovery with isolated Qt and mocked external operations.

- The GUI now excludes a superseded Attempt from telemetry and rechecks the ledger at Run, stop, and transfer boundaries. If supersession lands during a log read, the background reader drops the old chunks.
- Isolated 1024 x 600 Qt reproduced the controller publication order, covering the missing directory, missing spec, replacement Job, terminal restore, and delayed log delivery. Run, stop, and transfer used mocks. The focused persistent monitor cancellation and session-switch test passed. Live Local or Slurm executions were outside scope.

### Bind Run actions to displayed Attempts

1. Compare the output owner and displayed Run, Attempt, and Job identities at action entry.
2. Reuse that identity after confirmation and refresh the monitor on a mismatch.
3. Check delayed and in-dialog transitions plus recovery in isolated Qt.

- The action guard compares the existing monitor view to the output owner and current ledger, then keeps that identity through confirmation. Progress redraws alone do not change the approval target. Force stop identifies the displayed Job and rejects a stale click before opening confirmation.
- Isolated Qt used real preflight and synthetic Attempt records for all three actions. Each stale click and each replaced confirmation request was rejected, and each fresh approval reached its dispatch mock once. The session-switch regression test passed. The controller and live execution were outside scope.

### Force stop while a stage is awaiting its Job ID

1. Derive the live stop targets and waiting Attempts from the displayed ledger.
2. Keep those targets in the existing confirmation guard and distinguish downstream stages that have yet to start.
3. Verify the Sorting retry and downstream case with isolated Qt and a mocked stop dispatch.

- Force stop now derives its Job list from potentially live Attempts. An eligible Attempt awaiting its Job ID blocks the confirmation, while an unstarted downstream Attempt waiting on prerequisites does not. The existing pre-dispatch comparison also checks this stop scope.
- Isolated 1024 x 600 Qt confirmed that spec-only and started-only Sorting retries sent no stop request. After Job 222 appeared, it was the sole Job in the confirmation and dispatch reached only the mock once. A second scenario published a replacement during the dialog, rejected its stale approval, and resumed safely after Job 223 appeared. The controller and live execution were outside scope.

### Channel map regressions in [PR #47](https://github.com/yoshihito-saito/PreprocessPipeline/pull/47)

Both CI platforms passed 132 pipeline checks and failed the same four channel map tests. Three tests called removed GUI methods or controls. The fourth used staging labels without actual subepoch paths. Updated those checks to verify the published order, XML and manual exclusions, explicit template creation, preference for source geometry and the active session guard on persistent submission. No production code or CI selectors changed.

The first local check hit a long sandbox path for two temporary MAT files. The same four checks passed in a shorter Windows temporary directory with the offscreen Qt platform, using python -m pytest -p no:cacheprovider tests/preprocess/test_chanmap_preservation.py -k "multiday_staging or gui_" with a dedicated temporary base. The scoped diff passed whitespace checks.
