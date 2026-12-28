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

The Linux Conda definition and the uv requirements pin Phy 2.1.1.dev0 to commit
`807cf1825c16a3d95cb591091c291bad6803e81d`, with phylib 2.7.0 and PyOpenGL
3.1.10. Save and close Phy before rerunning setup. Launch the pipeline GUI from
the resulting `preprocess` Conda environment or uv `.venv` so **Launch Phy** uses
that environment's executable. Custom Phy plugins must support this build.

## Basic use

### Single-day session

1. Click **Browse basepath** and select the raw recording directory.
2. Click **Browse local** and choose a **Local working dir** for processed outputs.
3. Under **Ephys > Preprocess**, review the channel map, exclusions, filtering,
   reference, LFP, events, and Sorting settings.
4. Configure unit processing under **Ephys > Postprocess**.
5. Under **Ephys > Run**, select **Local** or **Slurm**, set Stage resources,
   and start the Run.

### Multi-day session

Use **Browse for multi-days**, select day directories in processing order,
choose the subepochs to include, and enter a unique **Multi-day name**.
Review the common channel map and settings, then start from **Ephys > Run**.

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
