# High-amplitude artifact detection

## Goal and scope

Reduce redundant bandpass work when detecting artifacts across noncontiguous good channels. Preserve the detector, random windows, channel and time mappings, numerical results and saved outputs. Keep the stopped RM018 Day42 run, its inputs and the GUI untouched. No sorting or full-session run.

## Steps

1. Freeze the clean preprocessing sources at ae34da1 and a small read-only sample with the Day42 layout.
2. Count filter requests on the existing path, including one full scan window. Trace how the excluded channels split those requests.
3. Keep good channels together for detection if the measurements confirm repeated filtering. Retain the full layout for event metadata and output.
4. Compare independently computed thresholds, ordered triggers, masks, saved events and corrected data exactly. Record matched timings, hashes, reproduction steps and limits.

## Measurement-driven revision

The original detector requested all 180 filtered channels six times for the same 20,040-frame window. Deferring the split reduced this to one. A first comparison also exposed integer zero offsets where the original merge promoted them to floating point. Keep that promotion. With this correction, the scan took 3.46 s vs 3.99 s but the whole detector took 280.03 s vs 277.00 s. Threshold estimation occupied 276.57 s and submitted 334 separate batches. Evaluate one ordered stream of the same 8,000 threshold requests. Leave the chronological scan and merging unchanged.

## Result

Keep both changes. For fresh high-amplitude detection with excluded columns and no TTL correction, assign groups on the original full layout, filter and reference the selected channels together, then put the bypassed columns back. This preserves the group gap for a completely excluded shank. Keep the existing preprocessing route for TTL, saved events and unsplit data. Threshold estimation now consumes joblib results in their original order from one worker pool submission. No changes to scan batching, boundary handling, thresholds, seeds or output schema.

Measured on local copies in the preprocess environment (Python 3.11.14, SpikeInterface 0.103.2, joblib 1.4.2). Both versions used 24 processes, one thread per numerical library, 500 one-second windows per group, seed 0, 10 sigma, 1 s chunks with 1 ms overlap on each side and merged ±2 ms linear replacement. The 500–8000 Hz filter and local median reference (20–1000 µm) were evaluated on demand. Timings are wall seconds.

| Phase | Original | Revised | Original / revised |
| --- | ---: | ---: | ---: |
| Threshold estimation including pool startup, once | 273.014 | 193.058 | 1.41 |
| Complete excerpt scan and merge, 13 chunks, once | 3.986 | 3.412 | 1.17 |
| Detector call, once | 276.999 | 196.469 | 1.41 |
| Repeated scan workers only, mean per 24 tasks | 5.109 | 4.050 | 1.26 |

The single detector timing runs from detector entry through trigger return, split at the first scan submission. Input opening, graph construction, counting probes, saving and interpolation are outside this timing. Separately measured graph construction took 0.027 / 0.020 s (0.668 / 0.339 s with local input checks and opening). Those sequential setup samples include cache effects. No full-session speedup is inferred. The short excerpt overweights the 8,000-window fixed cost and does not reproduce shared-storage traffic.

The scan control reused the first 12 complete real windows twice per batch, with each version's own verified thresholds. Excluded one warm-up batch per version (10.664 / 4.105 s, including shared-pool launch on the first). Interleaved four measured batches per version, 96 tasks each, in ABBA BAAB order. Original range 4.977–5.215 s, sample SD 0.109 s, 4.70 tasks/s. Revised range 3.970–4.146 s, sample SD 0.072 s, 5.93 tasks/s. Worker outputs matched in every batch. This is repeated load only, with no extra event or recording coverage.

## Exact comparisons

Run `run-20261228T215834Z-abf5bb5e`, recorded clean revision `ae34da129b079a6534409beac62fc92c74629f02`. All relevant preprocessing sources matched that revision at capture. No Architecture Map was present. Read four bounded Open Ephys ranges from the three epochs, using zero-based half-open frame indices. Presleep [179940000,180004880), task [0,60000) and [73732075,73792075), postsleep [0,60000). Total 244,880 frames at 20 kHz, 12.244 s out of 20,050.8067 s, 200 acquisition columns, 192 electrode channels, 180 active, 16 groups. The two original joins flank one artificial cut. Sample coordinates below are relative to this excerpt.

| Start | End exclusive | Saved midpoint in samples | Group | Context |
| ---: | ---: | ---: | ---: | --- |
| 64838 | 64919 | 64878.5 | 6 | Original epoch join |
| 124838 | 124919 | 124878.5 | 16 | Artificial cut |
| 236871 | 236952 | 236911.5 | 16 | Within postsleep |

Exact equality for all 8,000 sampled starts, 16 independently estimated thresholds, ordered triggers and merged intervals, all 21 decoded MAT fields (including times, durations, groups and physical column mappings), all 2,592 marked channel-samples and the entire mask. Ten chunks were empty. All expanded scan inputs in µV, gains, offsets, channel IDs and the 192-column int16 corrected samples matched byte for byte. Correction was materialized separately from each version's saved triggers, including a check of bypassed and zeroed channels. No tolerance or MAT file creation date comparison. No independent peak amplitude field exists. One interior window triggered 6 → 1 bandpass calls and the first window per group triggered 18 → 16 in total.

Supplementary deterministic synthetic controls used the same channel map with one worker and two windows per group for the boundary case, one for the zero case. All comparisons matched for 15 triggers merging to four events (both recording ends and two chunk crossings), and separately for zero events. These do not add to the real coverage.

## Reproduction and receipts

The local evidence directory is `%APPDATA%\orca\chat-scratch\9aa7161bfbaecdad1e5c2a3f6e966e6e\day42-highamp`. Keep excerpts local. For independent reproduction, copy its Python helpers, `run.ps1`, `baseline`, `ordered` and `excerpts` into a fresh scratch directory. In the repo with the same unchanged recording and interval modules, invoke that copy of `run.ps1` once per action in order, `count`, `baseline`, `ordered`, `edge`, `empty`, `verify`, `batches`, `evidence`. The harness runs the frozen stage 9–11 bodies with the isolated Open Ephys loader and records the ordered task inputs. The baseline used the original module before editing. Replay explicitly loads the saved modules. The retained `excerpts/inputs.json` identifies byte ranges and hashes. `extract.py` is only needed to repopulate an absent excerpts directory from the recorded sources.

SHA-256 identities in the local evidence set

- `SHA256SUMS.txt` (219 files) `a1aa349231780fb3b1450f3a166d1ae53229aed0c1fe396229f1e6bd8b565a19`
- `real-verified.json` `b810b857f2df35f803873f5c12e664dd9b7fa2549fb9c036c4915313d8c03783`
- Matching `thresholds.json` `f70cfebf4386c5306c18c489eeb2cbb97fe9219305b5704a63e24c1ea0eff0f7`
- Matching `intervals.json` `dfde845637da2641ca1104aacf21c82c5a986fabf4c1ef63412d13c063fd57d5`
- Matching `mask.npy` `4b42cc786a5a24b79d6c762fc11f9381bdff78a818e69535d2b6b4db9c5eb840`

Scoped diff review and whitespace check completed. `test_highamp_filters_once_across_excluded_columns` passed with a shorter unique temporary path after a Windows path-length failure. The synthetic input has no RHD header, as warned. This focused test preceded the final scheduling change, which was exercised by the exact real and synthetic comparisons. The two tested source files match the working tree by SHA-256. No full suite, live GUI, production restart, sorting, full-session validation or independent reviewer.

## Independent review follow-up

The review confirmed the excerpt comparison and identified higher single-window peak memory without a reference. Restrict joint filtering to references that request all good channels and layouts with multiple good-column runs. Compare the original, reviewed and corrected paths on a synthetic 192-column window. Reuse the earlier Day42 evidence only if the branch choice and downstream implementation remain unchanged.

Only the good-column bookkeeping and branch condition changed in `pipeline.py`. Determine gaps from positions in the recording, preserving channel IDs in physical column order. Without a reference, filtering now uses the original separate runs. Only local or global referencing across multiple runs takes the joint path for new detections without TTL correction. The Day42 layout still selects joint filtering (local, 180 good columns in six runs, no TTL or event reuse). The downstream pipeline body, detector and recording code match the reviewed copies. The earlier Day42 measurements and independent review apply to that path. No actual recording, excerpt, production job or GUI was accessed for this follow-up.

| Reference | Original peak MiB | Reviewed peak MiB | Corrected peak MiB | Corrected filter widths |
| --- | ---: | ---: | ---: | --- |
| None | 10.895 | 14.823 | 10.894 | 16, 1, 7, 20, 128, 8 |
| Local | 16.161 | 14.823 | 14.822 | 180 once, originally 180 six times |

These are medians of three warmed tracemalloc peaks for one 4,040-frame request in a synthetic 4,240-frame int16 recording (192 columns, same 12 exclusions, 20 kHz). This measures Python-tracked allocation peaks, not total resident memory or parallel job memory. Detection used one worker, one 50 ms estimation window per group, 100 ms scan chunks and pulses at both ends and across a chunk boundary. Within each mode the three versions matched exactly for window values, edge reads, dtypes, gains, offsets, IDs, groups, thresholds, triggers (8 without reference, 7 local), decoded event fields and corrected 192-column data. Also checked the route predicate for disabled aliases, global reference, nonsequential IDs, edge-only exclusions, all or no exclusions and TTL. Global reference was a route check only.

For reproduction use `reference-memory/check.py` under the local evidence directory, from the repo with the preprocess environment active and the repo on PYTHONPATH. Preserve the sibling `baseline` and `ordered` source directories. The first synthetic check hit a missing variable in the check's standalone predicate context. After supplying it the full check passed. Scoped diff review and whitespace check completed.

| SHA-256 target | Digest |
| --- | --- |
| Reviewed pipeline | `5ffa483a07194927569aaf819b7be0bd2b833c61c821a424fbf8a75b4b6c70a8` |
| Corrected pipeline | `22cee1da055a6caf169deeda30db958c49cd8ab107384d15ff11cd4daf57210c` |
| Unchanged artifact_removal.py | `c6c29f0bc72ab9cd4383f8fbe5d95899d9edd787abefc86e54fd192cb50da7d1` |
| Unchanged recording.py | `6804500fd6efa4cc68f7bfc1bd7eb7b6110cb9f4ee23cc91674fd30579759a9d` |
| reference-memory/check.py | `a488abee0e58273a14ae521c38ca11159c9111962cdd625f7beafda1e7fb0b9a` |
| reference-memory/results.json | `0ff6b3aa2af60d70d36395bf22f165f7f89f55369ffcc801fff317402004fe0e` |
