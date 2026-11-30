"""Scoped XYZ (double-sided probe) geometry for Kilosort 4.1.7.

Kilosort4 assumes a planar probe: whitening neighborhoods, the universal
template grid, nearest channels, template-learning peaks, clustering regions,
template extraction channels and drift interpolation all use (x, y). This
context replaces exactly those pieces while a 3-D probe is sorted:

* whitening, template extraction channels and template weights use XYZ
  distance;
* universal detection templates sit at every active contact and at the
  midpoint of each qualifying same-face contact pair (closer than
  max(dmin, dminx)), instead of a rectangular x/y grid;
* template-learning snippets find peaks among the nearest 9 contacts on the
  same shank and check isolation among the nearest 13 (Kilosort's +/-4 and
  +/-6 channel-index windows, made physical);
* clustering regions never mix faces: each face is clustered in its own
  region family, while every region's features still use the XYZ-nearest
  channels on both faces;
* drift is still estimated along Y, but interpolation between contacts uses
  full XYZ distance (as in the 3-D Kilosort 1 drift model).

Every replaced function is checked against the installed Kilosort 4.1.7
source before substitution, and the originals are restored on exit. The
Kilosort probe keeps the unfolded (x + z, y) view for anything not replaced
(spike-position estimates, saved channel positions).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect

import numpy as np

RULE = "kilosort4_xyz_contacts_midpoints_face_regions_located_merges_v2"
# Kilosort's final merge joins two clusters when their templates correlate
# and their cross-correlogram shows a refractory dip. Clusters of one neuron
# share a location; two templates whose energy-weighted XYZ centers differ by
# more than this are kept apart even if those tests pass.
MERGE_MAX_CENTER_DISTANCE_UM = 10.0
EXPECTED_SOURCE_SHA256 = {
    "preprocessing.whitening_local": "368e7fe4d283c51ee2ccc9d8badb4835e49cd07af39c5146c9d19a1178b37d9d",
    "preprocessing.get_drift_matrix": "566e23d30b29d18292a9e0042cf434dcd9527aea6598c9de0cfd3a5d54722a3b",
    "datashift.run": "db1d6469f804021d6b4c2df8f99ca8c71e2b05de773ad2bcdb7c9b65332e1b30",
    "spikedetect.run": "b75f6e421a3adc6898dbd2b50bf00646dcf38dfba65fa405ef9e2054b819e889",
    "spikedetect.extract_snippets": "55b9bdc0a423c93842bf815f9eb83abc38050cf9000d48e65853157ec4e18847",
    "clustering_qr.xy_up": "80de4644eb5940134ad326fbe2ff5d3076bd9468153707bd4690d0805fa5fbde",
    "clustering_qr.xy_templates": "7a20dbde50eb34539dce519f0abfb98ab7c0b5e9b2ae206f85ef25573b2abf95",
    "clustering_qr.x_centers": "157141dfd7aefddc38925d90dc7c3cffeeb2da7684e5e1048bb2b5793994e761",
    "template_matching.prepare_extract": "afa8c389ab625851c08c277bc95494e0b609c8a9905ded06e66872847e5c9761",
    "template_matching.merging_function": "2d15fe4c78c97def13e2a2f0e0b562362edda9e8e64ee70809496b947e2c996a",
}
PEAK_CONTACTS = 9
ISOLATION_CONTACTS = 13
_GEOMETRY = None


class Geometry:
    """Physical contact positions aligned with the Kilosort probe rows."""

    def __init__(self, x, y, z, shank, face=None):
        x, y, z = (np.asarray(v, np.float64).ravel() for v in (x, y, z))
        shank = np.asarray(shank).ravel()
        if (not len(x) or y.shape != x.shape or z.shape != x.shape or shank.shape != x.shape
                or not np.isfinite(np.column_stack((x, y, z))).all()):
            raise ValueError("Kilosort XYZ geometry needs finite x/y/z and a shank per channel")
        if face is not None:
            face = np.asarray(face).ravel()
            if face.shape != x.shape:
                raise ValueError("One face label per Kilosort channel required")
            labels = face
        else:
            # Without face labels, each distinct depth plane is its own face.
            labels = np.round(z, 3)
        _, self.face = np.unique(labels, return_inverse=True)
        _, self.shank = np.unique(shank, return_inverse=True)
        self.positions = np.column_stack((x, y, z))
        self.unfolded_x = x + z
        # Region coordinate: faces are placed far apart so Kilosort's
        # x-region search never groups contacts from different faces.
        span = float(np.ptp(x)) + 1000.
        self.region_x = x + span * self.face
        self.span = span

    @property
    def n(self):
        return len(self.positions)

    def aligned(self, xc, yc, dtype=None):
        """Physical XYZ for Kilosort's (unfolded) channel arrays."""
        xc, yc = np.asarray(xc), np.asarray(yc)
        if (xc.shape != (self.n,) or not np.allclose(xc, self.unfolded_x, atol=1e-3)
                or not np.allclose(yc, self.positions[:, 1], atol=1e-3)):
            raise ValueError("Kilosort channel arrays no longer match the XYZ probe; "
                             "channel subsetting is not supported with 3-D geometry")
        return self.positions.astype(dtype or xc.dtype, copy=True)

    def nearest(self, count):
        """Same-shank XYZ nearest contacts per channel, self first, padded with -1."""
        table = np.full((self.n, count), -1, np.int64)
        for channel in range(self.n):
            members = np.flatnonzero(self.shank == self.shank[channel])
            distance = np.sum((self.positions[members] - self.positions[channel]) ** 2, axis=1)
            order = members[np.lexsort((members, distance))][:count]
            table[channel, :len(order)] = order
        return table

    def detection_centers(self, qualifying_distance):
        """Active contacts plus midpoints of close same-face contact pairs."""
        centers = [self.positions]
        groups = [np.arange(self.n)]
        for shank in np.unique(self.shank):
            for face in np.unique(self.face):
                members = np.flatnonzero((self.shank == shank) & (self.face == face))
                if len(members) < 2:
                    continue
                p = self.positions[members]
                distance = np.sqrt(np.sum((p[:, None] - p[None]) ** 2, axis=2))
                left, right = np.nonzero(np.triu(distance <= qualifying_distance + 1e-6, 1))
                if len(left):
                    centers.append((p[left] + p[right]) / 2)
                    groups.append(members[left])
        centers = np.concatenate(centers)
        owner = np.concatenate(groups)
        _, unique = np.unique(np.round(centers, 3), axis=0, return_index=True)
        unique = np.sort(unique)
        return centers[unique], owner[unique]


def _source_sha(function):
    return hashlib.sha256(inspect.getsource(function).encode()).hexdigest()


def _active():
    if _GEOMETRY is None:
        raise RuntimeError("Kilosort XYZ geometry is not active")
    return _GEOMETRY


def whitening_local(CC, xc, yc, nrange=32, device=None):
    """Kilosort's local whitening with nearest channels by XYZ distance."""
    import torch
    from kilosort.preprocessing import whitening_from_covariance
    device = torch.device("cuda") if device is None else device
    positions = _active().aligned(xc, yc, np.float64)
    Nchan = CC.shape[0]
    Wrot = torch.zeros((Nchan, Nchan), device=device)
    for j in range(Nchan):
        ds = np.sum((positions - positions[j]) ** 2, axis=1)
        ix = np.argsort(ds)[:nrange]
        wrot = whitening_from_covariance(CC[np.ix_(ix, ix)])
        Wrot[j, ix] = wrot[0]
    return Wrot


def prepare_extract(xc, yc, U, nC, position_limit, device=None):
    """Learned-template channel sets by XYZ distance."""
    import torch
    device = torch.device("cuda") if device is None else device
    positions = _active().aligned(xc, yc, np.float64)
    ds = np.sum((positions[None, :, :] - positions[:, None, :]) ** 2, axis=2)
    iCC = np.argsort(ds, 0)[:nC]
    iCC = torch.from_numpy(iCC).to(device)
    iCC_mask = np.sort(ds, 0)[:nC]
    iCC_mask = iCC_mask < position_limit ** 2
    iCC_mask = torch.from_numpy(iCC_mask).to(device)
    iU = torch.argmax((U ** 2).sum(1), -1)
    Ucc = U[torch.arange(U.shape[0]), :, iCC[:, iU]]
    return iCC, iCC_mask, iU, Ucc


def detection_centers(ops, device):
    """Replacement for the universal-template grid and its nearest channels."""
    import torch
    from kilosort import spikedetect
    geometry = _active()
    ops = spikedetect.template_centers(ops)  # keeps Kilosort's dmin/dminx bookkeeping
    geometry.aligned(ops["xc"], ops["yc"])
    centers, owner = geometry.detection_centers(max(float(ops["dmin"]), float(ops["dminx"])))
    nC = ops["settings"]["nearest_chans"]
    nC2 = ops["settings"]["nearest_templates"]
    ds = np.sum((geometry.positions[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    iC = np.argsort(ds, 0)[:nC]
    ds = np.sort(ds, 0)[:nC]
    igood = ds[0, :] <= ops["max_channel_distance"] ** 2
    iC, ds, centers, owner = iC[:, igood], ds[:, igood], centers[igood], owner[igood]
    between = np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    iC2 = np.argsort(between, 0)[:nC2]
    ys = centers[:, 1]
    xs = centers[:, 0] + centers[:, 2]  # unfolded view for any unreplaced consumer
    ops["ycup"], ops["xcup"] = ys, xs
    ops["zcup"] = centers[:, 2]
    ops["xyz_region_xcup"] = centers[:, 0] + geometry.span * geometry.face[owner]
    return (ys, xs, torch.from_numpy(iC).to(device), ds,
            torch.from_numpy(iC2).to(device), ops)


def extract_snippets(X, nt, twav_min, Th_single_ch, loc_range=[4, 5],
                     long_range=[6, 30], device=None):
    """Template-learning snippets with peak/isolation over nearest contacts."""
    import torch
    from torch.nn.functional import avg_pool1d, max_pool1d
    device = X.device if device is None else device
    geometry = _active()
    if X.shape[0] != geometry.n:
        raise ValueError("Snippet batch does not match the XYZ probe")
    peak = torch.from_numpy(geometry.nearest(2 * loc_range[0] + 1)).to(X.device)
    isolation = torch.from_numpy(geometry.nearest(2 * long_range[0] + 1)).to(X.device)
    Xabs = X.abs()
    temporal = max_pool1d(Xabs.unsqueeze(0), 2 * loc_range[1] + 1, stride=1,
                          padding=loc_range[1])[0]
    # Padding slots point at a -inf row (max) or a zero row (sum).
    temporal = torch.cat((temporal, torch.full_like(temporal[:1], -float("inf"))))
    Xmax = torch.empty_like(Xabs)
    for first in range(0, geometry.n, 32):
        rows = peak[first:first + 32]
        Xmax[first:first + 32] = temporal[torch.where(rows < 0, geometry.n, rows)].amax(1)
    ispeak = torch.logical_and(Xmax == Xabs, Xabs > Th_single_ch).float()
    window = 2 * long_range[1] + 1
    counts = torch.round(avg_pool1d(ispeak.unsqueeze(0), window, stride=1,
                                    padding=long_range[1], count_include_pad=True)[0] * window)
    counts = torch.cat((counts, torch.zeros_like(counts[:1])))
    ispeak_sum = torch.empty_like(ispeak)
    for first in range(0, geometry.n, 32):
        rows = isolation[first:first + 32]
        ispeak_sum[first:first + 32] = counts[torch.where(rows < 0, geometry.n, rows)].sum(1)
    is_peak_iso = (ispeak_sum == 1) * (ispeak == 1)
    is_peak_iso[:, :nt] = 0
    is_peak_iso[:, -nt:] = 0
    xy = is_peak_iso.nonzero()
    clips = X[xy[:, :1], xy[:, 1:2] - twav_min + torch.arange(nt, device=X.device)]
    return clips


def xy_up(ops):
    import torch
    xy = np.vstack((ops["xyz_region_xcup"], ops["ycup"]))
    return torch.from_numpy(xy), ops["iC"]


def xy_templates(ops):
    import torch
    geometry = _active()
    iU = ops["iU"].cpu().numpy()
    iC = ops["iCC"][:, ops["iU"]]
    xy = np.vstack((geometry.region_x[iU].astype(np.float32), ops["yc"][iU]))
    return torch.from_numpy(xy), iC


def _xyz_positions(xc, yc):
    """Drift interpolation coordinates: Y shifts, XYZ distances."""
    return _active().aligned(xc, yc)


def _template_center(W, positions):
    energy = (W.float() ** 2).sum(-1).cpu().numpy().astype(np.float64)
    return energy @ positions / max(float(energy.sum()), 1e-12)


def _merge_allowed(Wa, Wb, ops, kept, merged):
    """Merge only templates centered at the same place (energy-weighted XYZ)."""
    import logging
    positions = _active().aligned(ops["xc"], ops["yc"])
    distance = float(np.linalg.norm(_template_center(Wa, positions) - _template_center(Wb, positions)))
    allowed = distance <= MERGE_MAX_CENTER_DISTANCE_UM
    logging.getLogger("kilosort.template_matching").info(
        "XYZ merge check: clusters %d <- %d centers %.1f um apart: %s",
        int(kept), int(merged), distance, "merge" if allowed else "kept apart")
    return allowed


def _generated(module, name, old, new, label):
    """Compile a minimally edited copy of a guarded function in its module."""
    source = inspect.getsource(getattr(module, name))
    if source.count(old) != 1:
        raise RuntimeError(f"Unrecognized Kilosort {label} body")
    namespace = {}
    exec(compile(source.replace(old, new), f"<Kilosort 4.1.7 {label} with XYZ geometry>", "exec"),
         module.__dict__, namespace)
    return namespace[name]


@contextmanager
def kilosort_xyz(x, y, z, shank, face=None):
    """Sort one 3-D probe with Kilosort 4.1.7; restores Kilosort on exit."""
    global _GEOMETRY
    import kilosort
    from kilosort import (clustering_qr, datashift, io, postprocessing, preprocessing,
                          spikedetect, template_matching)
    if kilosort.__version__ != "4.1.7":
        raise RuntimeError("The XYZ Kilosort patch is pinned to Kilosort 4.1.7")
    modules = dict(preprocessing=preprocessing, datashift=datashift, spikedetect=spikedetect,
                   clustering_qr=clustering_qr, template_matching=template_matching)
    for key, expected in EXPECTED_SOURCE_SHA256.items():
        module, name = key.split(".")
        if _source_sha(getattr(modules[module], name)) != expected:
            raise RuntimeError(f"Kilosort {key} source changed; refusing the XYZ substitution")
    # kilosort.io binds get_drift_matrix at import; its reader must use the
    # same XYZ kernel as datashift's iKxx, or zero drift is not the identity.
    if io.get_drift_matrix is not preprocessing.get_drift_matrix:
        raise RuntimeError("kilosort.io.get_drift_matrix is not Kilosort's own; refusing the XYZ substitution")
    if _GEOMETRY is not None:
        raise RuntimeError("Nested Kilosort XYZ geometry contexts are not supported")
    geometry = Geometry(x, y, z, shank, face)
    original_x_centers = clustering_qr.x_centers

    def x_centers(ops):
        return original_x_centers({**ops, "xc": geometry.region_x.astype(np.float32)})

    drift_matrix = _generated(
        preprocessing, "get_drift_matrix",
        "    xp = np.vstack((ops['probe']['xc'],ops['probe']['yc'])).T\n",
        "    xp = _terasort_xyz_positions(ops['probe']['xc'], ops['probe']['yc'])\n",
        "drift matrix")
    replacements = [
        (preprocessing, "whitening_local", whitening_local),
        (preprocessing, "get_drift_matrix", drift_matrix),
        (io, "get_drift_matrix", drift_matrix),
        (datashift, "run", _generated(
            datashift, "run",
            "    xp = np.vstack((ops['xc'],ops['yc'])).T\n",
            "    xp = _terasort_xyz_positions(ops['xc'], ops['yc'])\n", "drift estimate")),
        (spikedetect, "run", _detection_run(spikedetect)),
        (spikedetect, "extract_snippets", extract_snippets),
        (clustering_qr, "xy_up", xy_up),
        (clustering_qr, "xy_templates", xy_templates),
        (postprocessing, "xy_templates", xy_templates),
        (clustering_qr, "x_centers", x_centers),
        (template_matching, "prepare_extract", prepare_extract),
        (template_matching, "merging_function", _generated(
            template_matching, "merging_function",
            "            if is_ccg:\n                is_merged[jj] = 1\n",
            "            if is_ccg and not _terasort_xyz_merge_allowed(Ww[kk], Ww[jj], ops, kk, jj):\n"
            "                is_ccg = 0\n"
            "            if is_ccg:\n                is_merged[jj] = 1\n",
            "cluster merge")),
    ]
    helpers = [(preprocessing, "_terasort_xyz_positions", _xyz_positions),
               (template_matching, "_terasort_xyz_merge_allowed", _merge_allowed),
               (datashift, "_terasort_xyz_positions", _xyz_positions),
               (spikedetect, "_terasort_xyz_centers", detection_centers)]
    saved = [(module, name, getattr(module, name)) for module, name, _ in replacements]
    _GEOMETRY = geometry
    try:
        for module, name, value in helpers + replacements:
            setattr(module, name, value)
        yield dict(rule=RULE, channels=geometry.n, faces=int(geometry.face.max()) + 1)
    finally:
        for module, name, value in saved:
            setattr(module, name, value)
        for module, name, _ in helpers:
            if hasattr(module, name):
                delattr(module, name)
        _GEOMETRY = None


def _detection_run(spikedetect):
    """spikedetect.run with XYZ universal-template centers and neighbors."""
    source = inspect.getsource(spikedetect.run)
    start = source.index("    ops = template_centers(ops)\n")
    stop_marker = "    iC2, _ = nearest_chans(ys, ys, xs, xs, nC2, device=device)\n"
    stop = source.index(stop_marker) + len(stop_marker)
    block = source[start:stop]
    for required in ("ops['ycup'], ops['xcup'] = ys, xs\n", "igood = ds[0,:] <= ops['max_channel_distance']**2"):
        if required not in block:
            raise RuntimeError("Unrecognized Kilosort spike detection body")
    replacement = (
        "    ys, xs, iC, ds, iC2, ops = _terasort_xyz_centers(ops, device)\n"
        "    logger.info(f'Number of universal templates: {ys.size}')\n"
        "    xc, yc = ops['xc'], ops['yc']\n"
        "    nC = ops['settings']['nearest_chans']\n")
    namespace = {}
    exec(compile(source[:start] + replacement + source[stop:],
                 "<Kilosort 4.1.7 spike detection with XYZ geometry>", "exec"),
         spikedetect.__dict__, namespace)
    return namespace["run"]
