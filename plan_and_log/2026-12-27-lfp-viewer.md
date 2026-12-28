# LFP channel viewer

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
