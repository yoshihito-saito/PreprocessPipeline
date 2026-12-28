# XML and channel map synchronization

Keep the Ephys preview and working channel map consistent when an XML file or an external map is loaded, replaced, or reloaded. Preserve source metadata, per-contact geometry and manual exclusions.

1. Validate the XML and map against channel IDs before combining exclusions.
2. Recompute the preview from the current inputs and keep the three sources of exclusions separate.
3. Reject incompatible selections in preflight and before publishing working metadata.
4. Exercise the load order, exclusion changes, conflicts, recovery and file boundaries with a temporary E-1 example.

## Results

- The Ephys preview, preflight, worker and working-map preparation use the same ID and geometry checks for supplied maps. XML skips and spike-group omissions, disconnected contacts and manual entries are merged by zero-based ID. Row order does not determine identity.
- Loading files changes the display only. Preprocessing applies the combined mask in the working chanMap.mat. Use a separate input file if the original mask must be preserved. A connected flag already cleared in a selected map stays cleared when the XML changes.
- Checked the offscreen Qt window and temporary working MAT with an E-1 example. Both load orders, file replacement, manual entries, permuted rows, 30 and 42 micrometre face spacing, settings restore, external changes and overwrite handling passed. Input XML and MAT bytes were unchanged.
- The first mismatch check exposed a cleared error display. After correction, count mismatch, duplicate and missing XML IDs, duplicate map IDs and short Z arrays all cleared the preview, failed preflight and protected the previous file. Loading a valid pair restored the preview.
- This check used temporary metadata only. No acquisition run, network storage transfer or full suite was run. Matching IDs alone cannot verify physical wiring.
