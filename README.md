# PreprocessPipeline

A GUI for electrophysiology preprocessing, Kilosort spike sorting, and
postprocessing, with Phy and CellExplorer-compatible outputs and behavior tracking
calibration, synchronization, and export. Supports Intan,
Open Ephys, merged WILD recordings, single-day and multi-day sessions, and
local or Slurm execution on Linux and Windows.

![Electrophysiology and behavior workflows, linked by exported synchronization events](docs/pipeline-overview.svg)

## Installation

Requires Git and [uv](https://docs.astral.sh/uv/getting-started/installation/)
or Conda/Miniforge. GPU sorting requires a compatible GPU and CUDA driver;
MATLAB-based sorters also require MATLAB. The GUI needs a desktop or remote
display connection and system Qt libraries.

```bash
git clone https://github.com/yoshihito-saito/PreprocessPipeline.git
cd PreprocessPipeline
```

### uv

```bash
python scripts/setup_uv.py
source .venv/bin/activate
preprocess-gui
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
For a CPU environment, use `python scripts/setup_uv.py --torch-backend cpu`.
Setup creates a Python 3.11 `.venv`; rerunning it updates the existing environment.
Use the activated environment to launch the GUI.

### Conda

```bash
python scripts/setup_env.py
conda activate preprocess
preprocess-gui
```

Rerunning setup updates an existing environment. Setup uses the customized
Kilosort4 source in `sorter/Kilosort4`; keep the repository checkout available.

## Basic use

### Single-day session

1. Click **Browse basepath** and select the raw recording directory.
2. Click **Browse local** and choose a **Local working dir** for processed outputs.
3. Under **Ephys > Preprocess**, review the channel map, exclusions, filtering,
   reference, LFP, events, and Sorting settings.
4. Configure unit processing under **Ephys > Postprocess**.
5. Under **Ephys > Run**, select **Local** or **Slurm**, set Stage resources,
   and start the Run.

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

- **Run all:** preprocess, sort when enabled, and postprocess.
- **Preprocess only:** preprocess and also sort when `run_sorter` is enabled.
- **Postprocess only:** process an existing Kilosort/Phy result.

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
   segment order and channel map. Under **Inputs** clear **Save concatenated
   electrophysiology DAT** (default on, JSON key `preprocess.save_concatenated_dat`).
   Clear **save raw dat** and **Run sorter**. Leave **Make LFP** on for LFP.
   Signal preprocessing can be turned off when artifact removal is off.
2. Run **Preprocess only**. In this mode **Run all** also stops after preprocessing.
   Event and timing sidecars may still include DAT files. The source files must
   remain accessible and unchanged. The session's `extracellular.recordingSegments`
   JSON records absolute paths, zero-based half-open samples, raw frame widths,
   source columns in session order and per-channel microvolt gains and offsets.
3. Run and save AsterSort independently against the same ordered original inputs.
   In **Select results…**, add the run or individual `probe_<ID>` or `all` exports.
   Choose labels (Good by default, optionally MUA or Unclassified), **Register
   checked**, then **Run CellExplorer**. The current acquisition selection and
   order must match the prepared session. Keep the original run receipts and any
   `curation_recordings` alongside the export. No Phy or Postprocess pass is needed.

This route supports headerless little-endian int16 segments from one session.
WILDX NP and multi-day staging require the existing DAT workflow. AsterSort
imports require a consistent input layout across segments and a session prepared
with the segment metadata above. If source paths, clocks or curation evidence
disagree, restore the matching originals. Use a separate processed copy if
CellExplorer results already exist.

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

Select the **Behavior** tab before browsing a recording folder to skip ephys
discovery and channel-map loading. **Timing source** defaults to **Auto detect**,
which synchronizes tracking to recorded Digital/Analog camera events and uses
MergePoints offsets for local recording epochs. **Load behavior from basepath**
loads tracking and video previews while preserving the selected timing source.
Export camera events first; if automatic selection is ambiguous, choose the
recorded input explicitly. Missing or ambiguous synchronization inputs stop
synchronized export without falling back to video time.

Select a bodypart and calibrate the video before previewing or exporting positions
in centimeters and speed in centimeters per second. **Export Behavior** saves
`<basename>.animal.behavior.mat` directly in the selected basepath. Enable
**Overwrite existing Behavior output** to replace an existing file there.
`processinginfo.varargin.synchronized_to_ephys` records `true` for event-based
timing and `false` for explicit video timing. Changing the default does not
recompute an existing behavior file.

For behavior-only recordings, explicitly select **Video time (frame / FPS)** before
loading behavior. This reads videos and keypoint tracking CSV/H5 files directly
in the basepath or its immediate subfolders, skipping folders without videos.
Electrophysiology preprocessing is not required in this mode. Video timestamps
use tracking frame indices divided by video FPS; the configured fallback FPS is
used when video metadata is unavailable. Missing tracking rows remain missing.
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

Use **Copy outputs to storage** for final storage. **Browse save dir** changes
only the copy destination. Enable **Overwrite copied files** to update known
session products. An existing DAT can be replaced only when its content matches
the digest recorded by a previous transfer. An identical older binary can stay
in place. Generated figures are updated individually. Repeated transfers reuse
matching sorting files and stop on conflicts with edits such as manual curation.
Existing epoch folders, session XML and unrelated files are preserved.

Local deletion is off by default. **Delete local after verified copy** checks the
working session and verifies the transfer. When **Copy basename.dat** is off,
the working DAT can still be removed if its creation record and original inputs
match. For files over 192 KiB this check uses file identity, size, modification
time and three 64 KiB samples. It cannot detect every edit outside the samples.
Older DATs without this evidence must match the raw concatenation byte for byte.
Unverified backups and relocated sessions are retained. If transfer stops, inspect
the reported recovery and storage paths before retrying.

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

Install the optional detector dependencies in the existing preprocessing environment with
`python -m pip install -e ".[lfp]"`. This pins neuro_py to the supported revision;
neuro_py installs nelpy from its upstream Git repository. The Signal Viewer can be used without this extra.

Open **LFP Analysis** for a single Basepath, choose detector targets, assign channels, and click
**Run detection**. Select a contact in the signal, **Geometry**, or **Channel numbers**, then
click a role. Click that role again with the same channel selected to clear it. SWR uses one
Ripple channel and one Sharp wave channel, with one optional Ripple noise channel.
Leave the range blank for the entire saved LFP. LFP Analysis keeps the DAT
preview when the saved LFP clock and channel layout match it. Otherwise it automatically opens
the matching saved LFP. Each preview keeps its own unsaved channel assignments. Click the
**Session epochs** bar above the signal to center the display at a time in the recording.
Delta uses the existing SlowWave role. Dentate detection uses Dentate hilus
(the existing DentateSpike role) and the separate Dentate molecular role. Select **All** states
and clear **Use saved sleep / EMG** for LFP-only analysis.

Each run automatically saves the channel assignments as a separate
`<basename>.lfp-viewer.session.mat` in the Local work session folder. A matching automatic
copy loads on opening LFP Analysis. Use **Tag files** for manual import and export.
The original session metadata stays unchanged. Detections save one CellExplorer event file
per type in the same local folder. Replacing an existing event file requires explicit confirmation.
A successful rerun replaces the entire selected result, even for a partial range or zero events.
Failed detection leaves the prior file in place. Matching local events load automatically when
opening a session and when a result is saved or changed on disk. The detector metadata records the
source LFP, input identity, intervals, channel numbers, parameters and library revision.

Use **Resume local session…** for a previous local output. The **Brain regions** menu loads
and edits CSV channel labels. **Recording** handles epoch order and signal reload, and
**Settings** handles configuration files. Set manual Bad channels in **Ephys**. Loading channel
tags restores the analysis roles while keeping the current Ephys exclusions.
Dentate detections are unclassified and use the `dentateSpikes` event name. For neuro_py's
`load_dentate_spikes`, specify `dentate_spike_type=["dentateSpikes"]`.
The worker filters and detects within verified recording segments and uses overlapping bounded
analysis windows for long segments. Thresholds are estimated within those windows.
