# 3-D probe geometry and same-face neighborhoods

TeraSort can sort probes whose contacts have a physical depth coordinate,
including double-sided shanks with contacts on both faces. These probes use
full XYZ distance throughout the bounded session sorter. A template keeps the
ordinary 75 um neighborhood across both faces. When a template has fewer than
ten contacts on its peak face, it also takes same-face contacts from the same
shank, up to 150 um away. The peak contact counts toward ten, and contacts
already selected are never dropped.

Flat probes are unchanged. A manifest with no `z_um`, or with all-zero `z_um`,
and no `face` labels produces byte-identical seeds, shards and Phy arrays
(see [verification](#verification)).

## Manifest

Add `z_um` and integer `face` labels to `geometry`. Optionally, add a
`neighborhood` block:

```json
"geometry": {
  "x_um": [...], "y_um": [...], "z_um": [...],
  "shank": [...], "face": [...]
},
"neighborhood": {"same_face_min_channels": 10, "same_face_radius_um": 150}
```

You can also read the geometry from a Kilosort chanMap MAT file. Do not
combine this with explicit arrays:

```json
"geometry": {"chanmap_mat": "chanMap3d.mat"}
```

The MAT reader uses these fields:

- `chanMap0ind`, or a 1-based `chanMap`, places each row. Shuffled rows give
  the same geometry.
- `xcoords`, `ycoords` and the optional `zcoords` give positions in um.
- Each unique (`probe_ids`, `kcoords`) pair becomes one physical shank group.
- `sidecoords` becomes the `face` labels.
- Contacts with `connected == 0` join `bad_channels`.

To write a complete manifest from recordings and a chanMap MAT:

```bash
terasort session-manifest --recording rec.dat --chanmap chanMap3d.mat --sample-rate 30000 --gain 0.195 --output session.json
```

The command prints the active-channel neighborhood summary. For the
256-channel map used during development, it reports 225 active contacts,
width 26 and 187 contacts that reach ten same-face sites. Then run
`terasort session-sort --manifest session.json --output-root ...` as usual.

The neighborhood settings default to 10 contacts and 150 um when face labels
are present. Set `same_face_min_channels` to 0 to turn the extension off.
Z, faces and these settings are part of the pinned source record, so a run or
seed bank cannot be resumed against different geometry.

The dashboard's Neuroscope XML shortcut has no depth information. Use a
manifest for 3-D probes.

### Binary-column (PreprocessPipeline) manifests

When a probe entry also has `n_channels_dat` and `channel_map`, geometry row
`i` describes binary column `channel_map[i]`. Give `z_um` and `face` per
geometry row, in the same order as `x_um`; `bad_channels` keeps indexing
rows. Neighborhoods, template channel rows and Phy channel indices are
geometry rows. `channel_map.npy` maps them back to binary columns, and
`template_neighborhoods.tsv` also lists `anchor_binary_channel` and
`binary_channel_ids`. The rule is independent of the waveform length, so it
applies unchanged with `--nt 41` at 20 kHz or the default 61 at 30 kHz.

## Neighborhood rule

The rule is versioned as `xyz75_same_face_min_extension_v1` and implemented in
`session_geometry.ChannelNeighborhoods`. For an anchor contact:

1. Eligible contacts are on the same probe/shank group and are not excluded
   bad contacts.
2. The base neighborhood is every eligible contact within 75 um in XYZ, on
   either face. Contacts are ordered by distance, then channel number. On
   depth-aware probes the base is not capped at 16 contacts.
3. A shank is double-sided if its contacts carry two or more face labels. On
   such a shank, the rule counts base contacts on the anchor's face,
   including the anchor. If the count is below `same_face_min_channels`, the
   rule adds same-face eligible contacts within `same_face_radius_um` until
   the target is met or no eligible contacts remain.
4. How extras are ranked:
   - **Before a waveform exists:** nearest first, then channel number. This
     applies to candidate neighborhoods, calibration snippets, novelty
     proposals and waveform caches.
   - **For a learned template:** measured waveform energy first, then
     distance, then channel number. Seed rebuilding uses each Kilosort4
     unit's unwhitened full-probe template. That template is a six-temporal-PC
     reconstruction, so per-contact energy equals energy across those six PCs.
     Dense `.npy` seeds and KS1 templates use their own full-probe estimates.

On the development probe, channel 54 has 6 same-face and 9 opposite-face
contacts within 75 um. It gains channels 51 and 57 (90 um), 48 (120 um) and
49 (exactly 150 um), for 19 contacts. Channel 9, which shares channel 54's XY
position 30 um away on the other face, already has 11 same-face contacts and
keeps all of them, for 17 contacts.

The template bank width is the largest row for the probe and bad-contact
policy: 26 on that probe. The width is limited to 32 because the CUDA matcher
uses one warp lane per contact. If a configuration needs more than 32
contacts, it fails with an error rather than truncating rows.

## Where XYZ is used

| Stage | Behavior on depth-aware probes |
| --- | --- |
| Template proposals | Same shank, within 48 um in XYZ (peak competition) |
| Calibration detection | KD-tree peak neighborhoods in XYZ |
| Seed rebuild, calibration fallback, dense seeds | Same-face rule above |
| Novelty proposals and enrollment | Anchor table, nearest same-face extras |
| Template linking (duplicates) | Same shank, within 32 um in XYZ |
| Spatial/temporal recovery fields | 48/32 um in XYZ; geometry hash includes Z |
| Cross-day, temporal and motion links | XYZ distances. Motion links shift along Y only and snap contacts by XYZ distance, following the KS1 drift model. |
| Phy PC features | Every selected contact, up to 32 instead of 16 |
| Kilosort4 seed preview, and `terasort sort` with `zc` in the probe | 3-D Kilosort4 (next section) |
| Bounded KS1 calibration | `zcoords`/`sidecoords` in its chanMap; needs a checkout whose `whiteningLocal`/`shift_matrix` take Z; saves 3-D positions |

Some stages keep their existing grouping. The per-shank median reference and
filtering still group by physical shank, with both faces together. The
session route has no spatial whitening.

## 3-D Kilosort4

TeraSort's bounded sorter learns its starting units from a short Kilosort4
preview. Kilosort4 assumes a flat probe. On an unfolded `(x + z, y)` map it
merged two synthetic units that share XY on opposite faces, and the twin's
spikes were then absorbed by its partner's template. Feeding it each face
separately did not help either: from one face alone the twins differ only in
amplitude, so the rebuilt seed became a copy of the partner.

`terasort.kilosort_xyz` therefore patches Kilosort 4.1.7 for the duration of
one run whenever the probe carries `zc` (and optionally `face`), which seed
learning now does for depth-aware probes:

| Kilosort4 step | Planar behavior | With XYZ |
| --- | --- | --- |
| Local whitening | 32 nearest channels in XY | 32 nearest in XYZ |
| Universal detection templates | rectangular x/y grid per shank | every active contact plus the midpoint of each same-face pair closer than max(`dmin`, `dminx`) |
| Template channels and weights, peak competition | XY nearest channels and templates | XYZ nearest channels (`nearest_chans`) and templates (`nearest_templates`) |
| Template-learning snippets | peak within +/-4 channel indices, isolation within +/-6 | peak among the nearest 9 same-shank contacts, isolation among the nearest 13 |
| Clustering regions | x columns by k-means, y bins | the same per face; regions never mix faces, features still use XYZ-nearest channels on both faces |
| Learned-template extraction channels | XY nearest | XYZ nearest |
| Drift interpolation (full KS4 route) | XY kernel | Y shift, XYZ kernel |
| Final cluster merge | template correlation and a refractory cross-correlogram | the same, and the two templates' energy-weighted XYZ centers must lie within 10 um |

Each replaced function is checked against the installed 4.1.7 source before
substitution and restored afterwards; a changed Kilosort refuses to run with
3-D geometry. The drift matrix is also replaced in `kilosort.io`, which
imports it by name for its reader: the reader's kernel must match the XYZ
kernel behind `iKxx`, or the interpolation is not the identity at zero drift. Spike-position estimates and Kilosort's saved
`channel_positions.npy` keep the unfolded view, and `channel_positions_3d.npy`
is written beside them. Kilosort's `bad_channels`/`shank_idx` subsetting is
rejected for 3-D probes; pass only the channels to sort. The seed report
records `ks4_geometry`, so seeds learned with a different rule are not reused.

The full whole-recording route (`terasort sort --probe-json`) uses the same
patch when the probe JSON includes `zc` and `face`.

## Outputs

These files are written only for depth-aware or face-labelled probes:

- **Phy folder:**
  - `channel_positions.npy` uses the unfolded `(x + z, y)` view, matching a
    2-D map built with that convention. `spike_positions.npy` uses the same
    view.
  - `channel_positions_3d.npy` and `spike_positions_3d.npy` hold physical XYZ
    in um.
  - `channel_faces.npy` holds the face labels.
  - `template_neighborhoods.tsv` lists each template's anchor, face, channel
    IDs and channel faces. It also lists its total, same-face and
    opposite-face counts, the target, whether the target was reached and how
    many same-face sites were eligible. That shows which units ran out of
    sites.
  - `cluster_same_face_channels.tsv` is a Phy cluster column with the lowest
    count among a cluster's linked templates.
- **`calibration/<day>.json` and the seed `report.json`:** the neighborhood
  rule and a summary. The calibration JSON also has per-template counts.
- **Shards:** the `channel_face` dataset. `channel_positions_um` is XYZ.
- **`run.json`:** `config.channel_neighborhoods` records the rule per probe.

To have Phy pick a template's nearby channels by physical distance, use
`scripts/phy_plugins/physical_neighbors.py`. Phy draws the unfolded layout but
by default ranks nearby channels by 2-D distance. Copy the plugin to
`~/.phy/plugins` and add `PhysicalNeighbors` to `c.TemplateGUI.plugins` in
`~/.phy/phy_config.py`. The probe drawing is unchanged.

## Walkthrough: inspect one cluster

This example inspects cluster 5 from the synthetic validation run, a face-1
unit on shank 0:

```python
import csv
import numpy as np

rows = list(csv.DictReader(open("template_neighborhoods.tsv"), delimiter="\t"))
row = next(r for r in rows if r["cluster_id"] == "5")
ids = np.array(row["channel_ids"].split(","), int)
xyz = np.load("channel_positions_3d.npy")
faces = np.load("channel_faces.npy")
anchor = int(row["anchor_channel"])
for channel, d in zip(ids, np.linalg.norm(xyz[ids] - xyz[anchor], axis=1)):
    side = "same" if faces[channel] == faces[anchor] else "opposite"
    print(f"{channel:4d}  face {faces[channel]}  {side:8s}  {d:6.1f} um")
```

Run it from the Phy folder. The first lines of output:

```
  11  face 1  same         0.0 um
  27  face 1  same        23.8 um
  28  face 1  same        23.8 um
  10  face 1  same        30.0 um
  12  face 1  same        30.0 um
  52  face 0  opposite    30.0 um
  ...
```

The row reports 20 channels, 14 on the same face, a target of 10 that was
reached, and 25 eligible same-face sites. To preview a neighborhood before
sorting:

```python
from terasort.session_manifest import load_session
from terasort.session_geometry import ChannelNeighborhoods

probe = load_session("session.json").probes[0]
hoods = ChannelNeighborhoods(probe, excluded_channels=probe.bad_channels)
print(hoods.table[54][hoods.table[54] >= 0])
print(hoods.summarize(hoods.table[[54]]))
```

## Verification

The synthetic recordings come from `scripts/validate_3d_geometry.py`: 90 s on
a 256-channel, 6-shank double-sided map (225 active contacts), 24 units,
22,027 spikes, one same-XY twin pair on opposite faces of every shank. Runs
are on an RTX 4080 SUPER (sorts) and RTX 5060 (flat identity).

| Run | Recall | Sorted spikes not in ground truth | Clusters | Twin pairs separated | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3-D Kilosort4 seeds, 30 kHz, `nt` 61 | 99.93% (16 missed) | 3 | 24 | 6 / 6 | 20 s |
| 3-D Kilosort4 seeds, 20 kHz, `nt` 41, pipeline-style manifest | 99.66% (75 missed) | 0 | 24 | 6 / 6 | 39 s |
| Unfolded Kilosort4 seeds, 30 kHz, `nt` 61 | 98.6% (303 missed) | 3 | 24 | 6 / 6 | 44 s |
| Unfolded Kilosort4 seeds, 20 kHz, `nt` 41, pipeline-style manifest | 99.4% (141 missed) | 47 | 24 | 5 / 6 | 23 s |
| Unmodified `codex/preprocess-bounded-nt`, unfolded 2-D map, 20 kHz | 99.4% (134 missed) | 47 | 24 | 5 / 6 | — |

- **Seed preview:** on the unfolded map Kilosort4 put both units of the
  shank-4 twin pair into one cluster. At 30 kHz novelty enrolled the missing
  twin at 48 s; at 20 kHz it never did, and 454 of its spikes went to its
  partner. With 3-D Kilosort4 the preview gave 24 clusters and 24 seeds for
  24 units, each twin in its own cluster.
- **Matcher:** once the missing twin had a correct template, it received
  essentially all its spikes (171 of 172 after enrollment) with contact
  scoring on, so the dense matcher did not need a face-specific change.
- **Faces fed to Kilosort4 separately** (an experiment, not shipped): every
  unit got a cluster, but each face produced its own copy (49 clusters), and
  the twin's seed was rebuilt as a copy of its partner, because one face alone
  sees the twins only as amplitude-scaled versions of each other.
- **Exports:** unfolded positions match XYZ; at 20 kHz `templates.npy` is
  24 x 41 x 225 with 26-contact PC features and binary IDs in
  `template_neighborhoods.tsv`. phylib loads the export, and the Phy plugin
  changes the nearby-channel set for 16 of 25 templates.
- **Flat identity** against unmodified `codex/preprocess-bounded-nt`: Z
  omitted and Z = 0 both give identical `seeds.npz` and Phy arrays at `nt` 61
  (full-width manifest) and `nt` 41 (pipeline-style manifest), including the
  Kilosort4 preview.
- **Tests:** `tests/test_session_geometry.py` and `tests/test_kilosort_xyz.py`.
  They cover:
  - channels 9 and 54 being 30 um apart at the same XY, and channel 54's
    exact 19-contact row
  - 187 of 225 active contacts reaching ten same-face sites
  - the 150 um boundary, energy ranking with its tie-breaks, exclusions and
    shuffled MAT rows
  - binary-column manifests at `nt` 41 and 61, and export files
  - the Kilosort4 source guards and restoration on errors
  - XYZ whitening and extraction neighbors, and face-local detection centers
  - exact agreement with Kilosort's snippet extraction on a straight column
  - face-separated clustering regions, XYZ drift weights and the probe split
  - the reader's drift matrix being the identity at zero shift

  The real-probe test reads the MAT named by `TERASORT_TEST_CHANMAP3D` and is
  skipped if that file is missing. The full suite shows the same 9 Linux
  failures as `codex/preprocess-bounded-nt`.
- **Installer:** `scripts/install-linux.sh` completes on a clean copy after
  the NVRTC pin fix.

- **Full Kilosort4 route with drift correction** (`terasort sort`, native
  defaults including `nblocks=1`, run through PreprocessPipeline on the 20 kHz
  pipeline-style recording): 99.89% recall (25 missed), 24 clusters and all
  six opposite-face pairs separated. Before the `kilosort.io` drift-matrix fix
  this route gave 67 clusters and 13,368 unmatched spikes (3,749 more than
  2 ms from any true spike), even though the estimated drift was 0.1 um. With
  `nblocks=0` it already gave 24 clusters. The unfolded 2-D map gives 98.1%
  recall and 27 clusters with drift correction. The synthetic recording has
  no drift, so this checks the zero-drift identity, not drift correction.

- **Merge location check:** on an external 18 s synthetic double-sided
  recording (98 contacts, six periodic units, so every pair of spike trains
  shows a perfect refractory gap), Kilosort4's final merge joined two same-face
  units one contact (30 um) apart, leaving five seeds. With the check, those
  templates' centers are 35 um apart and stay separate: six clusters, every
  spike assigned correctly. On the 20 and 30 kHz recordings above every
  Kilosort4 merge joins centers at most 4.8 um apart, so their seeds and
  results are unchanged.

These are synthetic checks from one random seed per configuration. Real
double-sided recordings, and other neighborhood settings, still need
evaluation.

## Limitations

- Novelty-enrolled units and the calibration fallback rank same-face extras by
  distance, not energy. Their snippets are captured on anchor neighborhoods
  before a template exists, and template channels stay fixed for exact restart.
- The 3-D Kilosort4 patch is pinned to Kilosort 4.1.7. Its drift correction
  has run only on a recording without drift; correction of real motion on a
  double-sided probe is untested.
- The bounded-KS1 3-D path is unit-tested but has not been run end to end
  with MATLAB. Its existing source-hash guards still apply to the KS1
  checkout.
- Motion links remain limited to single-shank probes.
