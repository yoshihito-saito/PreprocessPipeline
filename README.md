# PreprocessPipeline

A GUI for electrophysiology preprocessing, Kilosort spike sorting, and
postprocessing, with Phy and CellExplorer-compatible outputs and behavior tracking
calibration, synchronization, and export. Supports Intan,
Open Ephys, merged WILD recordings, single-day and multi-day sessions, and
local or Slurm execution on Linux and Windows.

![Electrophysiology and behavior workflows, linked by exported synchronization events](docs/pipeline-overview.svg)

## Installation

### New installation

Use Git and Python to run setup on Windows or Linux. Choose Conda/Miniforge or
[uv](https://docs.astral.sh/uv/getting-started/installation/) (0.10.5 or later).
The Conda manifests supply uv inside the target environment. GPU sorting requires
a compatible GPU and CUDA driver. MATLAB sorters require MATLAB. The GUI needs a
desktop or remote display and system Qt libraries.

These instructions apply to the 0.3.0 development checkout. The published
`v0.2.0` tag predates this setup. Until the changes reach the default branch,
use the development branch below.

```bash
git clone --branch yoshihito-saito/preprocess-0.3.0 https://github.com/yoshihito-saito/PreprocessPipeline.git
cd PreprocessPipeline
```

**Conda** (Windows or Linux)

```bash
python scripts/setup_env.py
conda activate preprocess
preprocess-gui
```

Windows selects a Torch backend automatically. For CPU use
`python scripts/setup_env.py --torch-channel cpu`. The Linux Conda snapshot
uses CUDA 13.0 wheels. For CPU on Linux use the uv command below.
Conda setup updates a same-named environment if present. To keep it separate,
pass `--env-name preprocess-dev` and activate that name instead.

**uv** (Windows or Linux)

```bash
python scripts/setup_uv.py
source .venv/bin/activate
preprocess-gui
```

In Windows PowerShell replace the activation line with `.\.venv\Scripts\Activate.ps1`.
Use `python scripts/setup_uv.py --torch-backend cpu` for CPU. The default is
`cu130`. This creates or updates the checkout's Python 3.11 `.venv`.

Both setups install the Python 3.11 project in editable mode with LFP Analysis,
check dependencies and launchers, and verify the checkout's Kilosort4 source.
Keep the checkout, including `sorter/` and `config/`, available. A standalone
wheel does not contain the sorter or external MATLAB tools. Windows Conda
users who launch Phy also need a compatible `phy` executable on PATH.

### Updating an existing PC

Close the GUI after saving work and finishing running jobs. In the checkout
used by the target environment, activate it and check the paths first.
For uv use the activation command above in place of `conda activate`.

```bash
conda activate preprocess
git status --short --branch
python -I -c "import sys, src; print(sys.executable, src.__file__)"
```

Stop if the paths or upstream branch are unexpected. Preserve local edits and
untracked files before integrating changes. Only on a clean branch tracking
the intended remote revision, run `git pull --ff-only`. Skip the pull if the
changes are already in your checkout. Record `git rev-parse HEAD` and the
working tree status alongside the installed version.

- **Code only, already editable** — restart `preprocess-gui`. There is no install step.
- **Dependencies, entry points, or first update from the old setup** — run
  the following from the desired checkout with Git and uv on PATH. This refreshes
  the active environment's editable project and detector sources, resolves required
  dependencies and runs the installation checks. It leaves the Torch backend alone.

```bash
python scripts/setup_uv.py --active
preprocess-gui
```

For a non-editable installation the old `src` can be under `site-packages`.
Confirm the intended checkout before switching. For changes to the platform
manifest, Torch backend or the full uv requirements, rerun the corresponding
full setup with the same environment name or backend. Avoid `--force-recreate`
on a working environment.

To repeat verification without installing anything, run the following after
activation. Check the reported interpreter, checkout and two Git revisions.
This imports the GUI and detector functions without launching a window.
Conda Qt packages can lack wheel metadata. Use the active interpreter's pip
for Conda, or replace the first line with `uv pip check --python python` for uv.

```bash
python -I -m pip check
python -I scripts/check_install.py
```

## Basic use

### Single-day session

1. Choose the original recording folder on storage as **Basepath**.
2. Set **Local work** to the parent of local sessions. The GUI adds the session
   name automatically and remembers the local parent for the next launch.
3. Review **XML and channel map** under **Resume local session**. Open
   **Ephys > Sorting** for Preprocess, Postprocess and Curation. Open Phy
   and Run CellExplorer are in Curation.
4. Set LFP generation and sleep scoring under **LFP & State**. Configure detectors
   and channel roles under **LFP Analysis**.
5. In the shared **Run** panel, select the work and click **Process selected**.

Watch **Progress** on the right while navigating the signal. Local session preparation
locks the input settings until the writer finishes. LFP progress counts flushed output
samples. The ETA covers the LFP write only. Sleep scoring reports its current phase,
and LFP Analysis reports detector blocks. A completed write still needs validation
before the local results are ready.

### Subsession order

After choosing a Basepath, review its recordings in the order dialog. Clear **Use** to exclude
a recording, or edit its **Order** to move it. **Update order** applies the selection. Reopen it
from **Recording → Check basepath order**. The chosen order and exclusions are saved with the
settings. LFP Analysis requires a saved LFP whose epoch identities and timings match the
selected acquisition when the default order or inclusion changes.

### Multi-day session

Click **Browse…** on the **Multi-day** row below Basepath and select at least two Basepath folders.
Use **Shift** to select a range. In the next dialog, clear **Use session** beside any Basepath
you want to exclude. **Use epoch** adjusts individual epochs. Edit **Day order** or use the
move buttons to move a whole day. Edit **Epoch order** to move one epoch within that day.
At least one epoch is required when you click **Apply**. The automatic
output name uses the included sessions in order. Edit **Output name** to use a custom name.
Click the Multi-day field to reopen the list or choose **Use single session**. You can also select
a single folder using **Basepath → Browse…**. Review the channel map and settings before running.

### Run options

The top-level choices start unchecked. Select any combination on one recording.

- **Session & Events** prepares the local session, channel map and MergePoints.
  Leave **Digital** and **Analog** clear for metadata only. Select either input to
  prepare its available DAT and event files. Open Ephys can use recorded TTL events.
  WILD-X reads GPIO into `digitalIn.events.mat` directly. Use Behavior for its IMU.
- Select **Preprocess**, **Sorting** and **Postprocess** independently. There
  is no parent checkbox. Preprocess alone prepares the spike signal and stops.
  Enabling Sorting without Preprocess requires a matching existing DAT, session,
  XML, channel map and MergePoints. An absent or inconsistent input blocks the
  run. The selected DAT and metadata are checked again in the worker.
- In **Ephys > Sorting > Preprocess > Amplifier files**, **Save processed concatenated DAT**
  is on by default and writes `<basename>.dat` with the selected signal options.
  **Save concatenated raw DAT** is off by default. Enable it to also save
  `<basename>_raw.dat` before filtering and referencing. Both use the selected epoch order.
- With Sorting off, Postprocess accepts a specific Phy result or uses the
  existing search order, Local work followed by Basepath. With Sorting on,
  Postprocess uses the result of this Run. Selecting Preprocess and Postprocess
  without Sorting requires the original Phy DAT. The worker compares the full
  prepared DAT with its original digest before using the existing spike times.
  Keep the original DAT separate from a local overwrite. Reuse of postprocessing
  requires matching Run evidence for the analysis settings and sorting inputs.
- **Filter and reference spike signals** controls waveform processing. TTL
  artifact removal requests digital input automatically.
- **LFP and State scoring** uses the options under **LFP & State**. State scoring
  prepares a missing local LFP. For merged WILD-X NP2, select **Make LFP**
  and/or **Run state scoring** under **LFP & State**, then check **LFP and
  State scoring** under **Run**. Keep **Analog** off. NP1 uses its recorded
  LF stream and requires separate AP/LF alignment evidence for state scoring.
- **LFP Analysis** uses a compatible saved LFP or requests one. Select
  the detectors and assign channels first.
  If combined with a spike Run, keep the GUI open on this recording until
  detection starts. A failed or cancelled Run does not start detection.

Compatible saved results are preferred in Local work and then on Storage.
Changing selection, recording order, channel layout or analysis settings can
make a saved result incompatible. If a required producer is skipped, supply a
compatible input or enable that step. **Overwrite local results** asks for
confirmation and recomputes selected steps in Local work. Sorting uses a new
run folder. The GUI uses a local working copy for low-rate Phy labels so the
input curation stays intact. **Copy to storage** is a separate operation.

Spike preprocessing includes the necessary session preparation and any selected
inputs and LFP work. Without spike preprocessing, session and LF preparation runs
locally on one original Basepath. This path skips
spike DAT creation. Use a separate Local work root to switch from a segmented
session to a new concatenated spike Run. Multi-day runs use the spike workflow.
Behavior keeps its own **Run selected steps** button.

Save and restore settings with **Save config** and **Load config**.
**Open config** edits a session-local copy of the sorter configuration.

### Channels and external sorting

GUI and configuration channel indices are **0-based**. CellExplorer channel
values saved to MATLAB files are **1-based**.

Preprocessing retains the full binary channel columns; `zero_bad=True` zeroes
bad channels. Analysis excludes bad channels while preserving original channel
IDs. Review the channel map and exclusions before running.

New native Kilosort and postprocessed Phy exports include shank/probe metadata
when the channel map or attached probe defines it. Phy's `sh` labels are
0-based and distinguish shanks across probes; they need not match XML group
numbers. Without shank metadata, Phy retains its default `sh 0` labels.

For external sorting, select its folder and the matching **Postprocess recording**.
The recording's channel columns, sample order, and time origin must match the
sorting. Enable `apply_preprocess` for raw inputs that need filtering/reference.

### Original segments and AsterSort

1. Choose the raw session and a separate, fresh local output root. Check the
   segment order and channel map.
2. Choose **Session & Events** and optionally **LFP and State scoring**,
   then **Process selected**. Leave all three spike stages off.
   Event and timing sidecars may still include DAT files. The source files must
   remain accessible and unchanged. The session's `extracellular.recordingSegments`
   JSON records absolute paths, zero-based half-open samples, raw frame widths,
   source columns in session order and per-channel microvolt gains and offsets.
3. Run and save AsterSort independently against the same ordered original inputs.
   Open **Run CellExplorer**. The table lists runs with a `sorting_run.toml`
   directly under the session. Local work takes priority over a same-named
   Storage run. Select a run for all probes or use **Add folder** for an
   individual export with `native_sorting.toml`. Choose labels (Good by
   default, optionally MUA or Unclassified) and press **Run**.
   The acquisition selection and order must match. Keep all receipts and any
   `curation_recordings` alongside the export. No Phy or Postprocess pass is needed.

This route supports headerless little-endian int16 segments from one session.
For merged WILD-X NP2 AP recordings the viewer can prepare a missing local
session, MergePoints and channel map during import. This uses the original AP
segments and the selected session map, without concatenating or copying the DAT.
Keep the verified preview open. **Session & Events** can also prepare this
metadata ahead of import. Merged NP2 recordings use the original full-band
`neuropixels_ap.dat` for LFP and sleep scoring. The default 1,250 Hz LFP uses a
fifth-order 450 Hz Butterworth low-pass in both directions, then polyphase
resampling. Filtering stays inside each recording and the output grid follows
merged AP sample zero. The first output row in an epoch is the first sample
on or after its start. Boundary waveforms can be affected by edge padding.
The separate NP1 path reads the recorded LF rate and resamples to the same
default. Neither path changes the acquisition files. Use an external sorter
for merged NP2 AP.
Other acquisitions require a prepared session. Existing analysis results are
protected. Choose a separate output folder for a new analysis.

A relocated run must retain its named run directory, configuration, probe
exports, preprocessing receipt, referenced DAT and curation records. Original
session-relative paths, order, sizes, saved precision of modification times and
electrode layouts must agree. Manual phase bindings remain tied to the original
references. Archived timestamps may be truncated to whole microseconds.
Large MATLAB transfers are split between complete units in a private folder.

For new WILD-X NP2 sessions an explicit AsterSort voltage calibration takes
priority. Otherwise the importer uses one identified probe reference in the
selected session. For signed `2048 - raw12` counts with compatible
[NP2003](https://github.com/billkarsh/SpikeGLX/blob/master/Src-imro/IMROTbl_T2003.h)
or [NP2013](https://github.com/billkarsh/SpikeGLX/blob/master/Src-imro/IMROTbl_T2013.h)
family settings, the automatic nominal scale is 0.62 × 10⁶ / (2048 × 100) =
3.02734375 µV/count. The same probes are assumed to remain in place. The
preview checks the port layout, electrode selections and any available serial
numbers. Each AP stream must have a compatible stored encoding. Missing device
confirmation remains visible in the log and session. The reference recording
and conversion basis are saved in `session.extracellular.voltageCalibrationSource`.
Unknown scales require manual entry. Conflicting calibrations or identities
stop import. Existing sessions keep their stored conversion. NP1 preprocessing
continues to use the applied AP and LF gains separately.

AsterSort import supplies aligned spikes and waveforms directly to
`ProcessCellMetrics` for waveform and autocorrelogram metrics. `spikes.UID` is
session-wide. `asterSortExport` and `cluID` identify each source unit, `ids` are
one-based export rows and `ts` are zero-based aligned samples. Waveforms use up
to 600 evenly spaced complete windows per unit, with the bundled 4 ms window
and 500-8000 Hz band (sampling rate above 16 kHz). Events near boundaries stay
in the spike train. If no complete window exists, the adapter reflects within
each source segment and marks `waveformPadded=1`. Treat those waveforms as
edge estimates. No monosynaptic connectivity analysis is run on this route.

For combined exports, the adapter maps each aligned spike's zero-based
`spike_detection_channels.npy` column through the session layout and probe map.
`asterSortDetectionColumns` retains these template peaks. `asterSortProbeID`
and `asterSortProbeEvidence` describe their shared probe or the single-probe
export scope. The waveform peak and its XML electrode group (`shankID`) are
estimates within that scope. Import stops if a selected unit spans probes or
lacks the evidence needed to resolve a combined export. Full waveforms stay
available for inspection. When peak candidates are restricted, the adapter
omits CellExplorer's unrestricted spatial fits for the batch.

Current GUI region labels take precedence over the local anatomical CSV,
including an explicitly cleared map. Coordinates must match the processed
channel map and session. The import stages both results and a session copy,
then replaces the session last. Use a filesystem supporting atomic rename.
For native AsterSort publication, existing LFP detections and automatic tag copies
remain usable when the recording files and LFP-related session metadata still match.
CellExplorer and LFP detection cannot run concurrently for the same session.

Keep the completed run's `sorting_run.toml`, effective map and retained
recording receipts together. If a run was interrupted, select a completed
probe explicitly. Recover interrupted curation saves in AsterSort first.
Unclassified includes `unsorted` and blank groups. `asterSortLabel` retains
the saved text. Disconnected channels and session Bad channels cannot be peaks.

For edits on a single retained DAT or Zarr stream, `asterSortOriginalSegment`
records the one-based acquisition containing each original row.
`asterSortCrossedBoundary` flags centers shifted into another acquisition.
These events retain their aligned timestamps and never contribute waveforms.
Import stops if every center for a selected unit crossed a boundary.
The private MAT v5 transfer uses a conservative 2 GiB per-structure limit.
If the estimate reaches that limit, select fewer probes or labels and use
a fresh output session. The adapter does not split or truncate spike trains.

### Behavior

Select **Behavior** and choose the original recording under **Basepath**.
For each product, the GUI checks `Local work/<basename>` first and falls
back to the source session if the file is missing. Timing checks still reject
conflicting event files. The original videos and acquisition logs stay on storage.
No spike Run record is required. With **Tracking** enabled, the
GUI automatically reads available tracking results and video previews in the
background. No tracking script runs. The source label identifies DLC or KinoMorph.
Hover over the label for the paths, video dimensions and frame rates. Saved `<basename>.animal.behavior.mat`
trajectories open for viewing first. Enable **Overwrite existing results** to
load the original tracking for reprocessing. Opening the tab does not write results.

Tracking results may stay beside the video or live in **Local work**. For each
recording, mirror the video's folder relative to Basepath under the local session
folder. For example, for `Basepath/Task/video.mp4`, put `keypoints.csv` or a DLC
result such as `filtered.h5` in `Local work/<basename>/Task/`. For a video directly
in Basepath, use `Local work/<basename>/`. Keep the full relative path for nested
recordings. Video previews, timestamps and recording-specific events still use
the original recording. Local tracking takes precedence per recording, falling
back to the original folder when there is no supported local result.

Within a folder, discovery prefers filtered DLC (including `filtered.csv`,
`filtered.h5` and `*_filtered.*`), then named DLC H5/CSV, then the final KinoMorph
`keypoints.csv` and compatible generic tracking files. Video-only discovery
prefers `keypoints.csv` within each location. Equally ranked
candidates or multiple videos require disambiguation. Export a single animal's 2D
points with explicit frame IDs before loading. Raw KinoMorph and bounding-box files
are excluded.

Under **Tracking**, the GUI keeps a valid selection and otherwise defaults
to **Head** when it is common to all loaded recordings. If absent, choose a point
manually. The center **Tracking** tab opens the source positions in pixels
before calibration or synchronization. Select the recording and point to edit.
**Background** toggles the video behind the trajectory. The first frame appears
while the GUI samples up to nine frames from that recording for a grayscale
median. If sampling fails the first frame stays visible. Without video the
trajectory can still be edited. Backgrounds are display-only.

- **Keep area** adds polygon corners in click order. Use at least three corners.
  The boundary is kept. **Exclude area** removes points inside each dragged rectangle.
- **Undo** removes the last corner or rectangle. **Reset** clears this recording's
  areas for the selected point. Edits stay in memory across tab and clock changes.
- **Apply** previews cleanup and optional gap filling on video time. **Edit areas**
  restores the editable view. **Run selected steps** uses the current complete
  areas for the selected point, even if the preview is closed. Rejected frames
  are masked across all landmarks before optional interpolation. Saved trajectories
  open read-only. Area drawings are not restored after reopening the session.

Use **Set scale** in **Tracking** for each recording. Click two endpoints on the
background, enter the known distance in cm and choose **Apply scale**. This updates
**Spatial scale** and the axis labels while preserving the original pixel positions
and areas. **Cancel** discards the draft. **Reset scale** clears only that recording's
scale. **Fill gaps up to** is in seconds and defaults to off.
The final export uses the chosen clock, so gap filling can differ from the preview.
Recording boundaries and discontinuous frame IDs split interpolation runs.

**Sync camera to neural time** starts enabled for neural recordings. Under
**Tracking → Camera setup**, select **Lab · 1 trigger/frame** only for a known
one-pulse-per-frame acquisition. The same rule applies to WILDX, Intan and
Open Ephys. A unique, regular train with continuous source frame IDs uses the
first valid pulse for the first frame. One extra pulse is assigned to the end
by the lab convention. A single isolated WILDX startup pulse is excluded
instead when removing it restores the complete 40 Hz train. Counts alone
cannot locate a dropped video frame. Use **Field / unknown** if unsure.

**Run selected steps** prepares the timeline, resolves camera inputs and
processes Tracking and IMU independently. A timing question appears inline
during the run for field data, ambiguous inputs or a suspect first interval.
Choose **Continue** to proceed immediately or **Skip Tracking** to leave the
camera unresolved. Missing frame IDs and broken cadence block automatic
alignment. With a valid timeline IMU can finish even if Tracking cannot.
Check **Progress** for each step. **Synchronization** shows saved coverage,
extrapolation and gaps on the neural time axis.

WILD-X camera sync prepares and reuses digital events automatically.
Select **Session & Events** and **Digital** to export events even when
**Filter and reference spike signals** is off. WILD-X records GPIO onsets in
`digitalIn.events.mat` without creating a synthetic `digitalin.dat`.

**Run selected steps** writes positions in cm and speed in cm/s to
`<basename>.animal.behavior.mat` under `Local work/<basename>`.
For neural timing, standard timestamps and coordinates contain mapped rows
only. The original frame IDs, mapping flags and exclusions stay in the same
MAT file. Progress reports unmapped rows excluded from analysis and retained
clock extrapolations separately. Use **Copy to storage** to transfer results.
`processinginfo.varargin.synchronized_to_ephys` records whether the
camera was aligned to neural time. When manual exclusions are present,
`processinginfo.synchronization.recordings[].excludedFrameIndex` lists original
zero-based frame IDs within each recording. The existing `cleanMask` stays aligned
with output rows after dropping frames without a supported neural timestamp.

For video-only recordings with no neural or event files, the GUI initially clears
**Sync camera to neural time**. You can also turn it off manually. This reads videos
and keypoint tracking CSV/H5 files directly
in the basepath or its immediate subfolders, skipping folders without videos.
Electrophysiology preprocessing is not required in this mode. Video timestamps
use tracking frame indices divided by video FPS. The GUI requests a fallback
FPS only when video metadata is unavailable. Missing tracking rows remain missing.
Multiple videos are concatenated in folder-name order, with no speed calculation
across video boundaries. This timebase does not preserve recording gaps or
establish neural synchronization. The export records video paths, frame indices,
FPS and offsets.

## Local and Slurm runs

For Slurm, set CPU and memory for each Stage. Sorting requests one GPU when
required. Submission needs Slurm client commands; input/output paths and required
sorter installations must be accessible from the compute node.

Closing the GUI does not cancel a persistent Run. **Force stop** requests
cancellation of active Stages in the current Run. Keep logs and Run metadata under:

```text
<local-working-directory>/.pipeline/<run-id>/
```

## Resume and save outputs

Use **Browse local session to resume** and select the processed session directory
itself. The GUI restores saved settings; browsing does not submit a job.
With `overwrite=False`, compatible completed outputs are reused. Review settings
before restarting; incompatible outputs require an explicit overwrite.

Open **Copy to storage** and click **Review files…**. The local session keeps
`.preprocess-copy.json` to identify the latest GUI operation. A Behavior run
selects only tracking and IMU products it actually saved. Ephys results and
original recordings are left in place. The record stays in Local work.

- **New** adds a missing result. **Unchanged** skips identical files. With
  **Overwrite copied files** off, different existing files show **Skip**.
- **Replace** requires overwrite, an eligible analysis product and a second
  confirmation listing the storage files. Annotated or unrecognized Behavior
  files, existing binaries, acquisition metadata, session MAT files, LFP
  detections and sorting directories remain protected. This keeps manual
  edits on Storage intact. The GUI never deletes files unique to Storage.
- **Choose other results manually** lists recognized older products without
  selecting them. This is also the initial behavior for sessions without a
  local change record. **Copy basename.dat** allows review of a new processed
  DAT. Analysis overwrite and transfer overwrite are independent.
- **Browse save dir** changes only the destination. Existing files outside
  the verified original session cannot be replaced. Changes since review
  stop the copy. After an interruption, inspect the reported staging path.
- Local deletion is off by default. Keep it off for partial transfers.
  **Delete local after verified copy** requires a complete, verified working
  session and rejects a partial selection. No unselected backup is retired.

Keep processing outputs separate from every recording day. On rebuild, verified
sorter and Phy results are preserved before writing replacements. For an explicit
analyzer cache, automatic cleanup applies only to a fresh private attempt folder.
The existing cache root stays in place.

Main session outputs include:

- `<basename>.dat`, optional `.lfp`, and `.session.mat`.
- Event and optional state-scoring MAT files.
- `preprocess_run.yaml` and `preprocess.log`.
- `Kilosort_<timestamp>/` sorting results.

## Documentation

- [Parameter reference](docs/parameters.md): configuration keys, defaults, and units.
- [CLI guide](docs/cli.md): direct runs, multi-day sessions, external sorting, and Local/Slurm Runs.

## Tests

See [tests/README.md](tests/README.md) for test groups and execution commands.
GitHub Actions runs selected basic regressions on Linux and Windows.

### LFP event detection

Both [setup paths](#installation) include the optional `lfp` extra. The Signal
Viewer and LFP generation work without the event detectors. For an existing
environment follow [Updating an existing PC](#updating-an-existing-pc).

The [project extra](pyproject.toml) selects [neuro_py 0.2.0 at the supported commit](https://github.com/ryanharvey1/neuro_py/tree/3a46a79501c493638b1c047c9b92f8a664c8e806).
The shared [uv override](requirements.lfp-overrides.txt) fixes its floating nelpy
Git dependency. Installing `.[lfp]` with plain pip skips this override. Setup
replaces the old `0.0.2` requirement and local ZIP builds even if a ZIP reports
`0.2.0`. Verification requires both Git installation receipts. The Conda manifests
and `requirements.uv.txt` describe the platform stacks. These commands use
`uv pip` and do not consume a local `uv.lock`.

Open **LFP Analysis** for a single Basepath, choose detector targets, assign channels, then select
**LFP Analysis** in **Run** and click **Process selected**. In **Channel Tags**, type one zero-based channel number
per role. Use the IDs on the signal or probe. Press Enter or Tab to apply and clear a field to
remove the assignment. The fields are visible before loading and enabled with a recording. SWR uses one
Ripple channel and one Sharp wave channel, with one optional Ripple noise channel.
Detection covers the entire saved LFP. LFP Analysis keeps the DAT
preview when the saved LFP clock and channel layout match it. Otherwise it automatically opens
the matching saved LFP. Each preview keeps its own unsaved channel assignments. Without a
matching `session.mat`, temporary channels are cleared on exit without a prompt. Click the
**Session epochs** bar above the signal to center the display at a time in the recording.
Delta uses the existing SlowWave role. Dentate detection uses Dentate hilus
(the existing DentateSpike role) and the separate Dentate molecular role. When the clocks match, delta detection
uses available NREM and EMG data and dentate detection uses available EMG.
Independent LF recordings use the waveform alone.

Each run automatically saves the channel assignments as a separate
`<basename>.lfp-viewer.session.mat` in the Local work session folder. A matching automatic
copy loads on opening LFP Analysis. Use **Tag files** for manual import and export.
The original session metadata stays unchanged. Detections save one CellExplorer event file
per type in the same local folder. Replacing an existing event file requires explicit confirmation.
A successful rerun replaces the entire selected result, even if no events are detected.
Failed detection leaves the prior file in place. Matching local events load automatically when
opening a session and when a result is saved or changed on disk. The detector metadata records the
source LFP, input identity, intervals, channel numbers, parameters and library revision.

Use **Resume local session…** to restore a spike Run or saved run settings.
For Behavior results, choose the original Basepath and the local parent directly. The **Brain regions** menu loads
and edits CSV channel labels. **Recording** handles epoch order and signal reload, and
**Settings** handles configuration files. Set manual Bad channels in **XML and channel map**. Loading channel
tags restores the analysis roles while keeping the current spike exclusions.
Dentate detections are unclassified and use the `dentateSpikes` event name. For neuro_py's
`load_dentate_spikes`, specify `dentate_spike_type=["dentateSpikes"]`.
The worker filters and detects within verified recording segments and uses overlapping bounded
analysis windows for long segments. Thresholds are estimated within those windows.
