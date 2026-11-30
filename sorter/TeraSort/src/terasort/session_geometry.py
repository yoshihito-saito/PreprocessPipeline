"""Physical XYZ contact geometry and same-face channel neighborhoods.

Flat probes keep their historical behavior exactly: no Z (or an all-zero Z)
and no face labels select the legacy two-dimensional geometry and the
75 um / 16-contact neighborhoods from ``geometry_channel_map``.

Depth-aware probes (nonzero Z or explicit face labels) use full Euclidean XYZ
distance everywhere ``probe.geometry`` is consumed. Their local template and
candidate neighborhoods keep every eligible contact within 75 um on either
face. On a double-sided shank -- a probe/physical-shank group whose contacts
carry two or more face labels -- a neighborhood with fewer than
``same_face_min_channels`` contacts on the peak face, counting the peak, is
extended with same-face contacts from that shank up to
``same_face_radius_um``. Contacts already selected are always kept.

Before a waveform exists, extra contacts are the nearest eligible ones. Once
a template exists, extras are ranked by measured waveform energy, then by
distance, then by recording-channel number.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .candidates.waveforms import geometry_channel_map

RULE_VERSION = "xyz75_same_face_min_extension_v1"
NEIGHBOR_RADIUS_UM = 75.
FLAT_WIDTH = 16
# The CUDA matcher assigns one warp lane per local template contact.
MAX_LOCAL_WIDTH = 32
DEFAULT_SAME_FACE_MIN_CHANNELS = 10
DEFAULT_SAME_FACE_RADIUS_UM = 150.
# Contacts placed exactly on a radius (e.g. 150 um straight along the shank)
# stay inside it despite floating-point rounding of the XYZ norm.
_RADIUS_TOLERANCE_UM = 1e-6


def probe_faces(probe):
    face = getattr(probe, "face", None)
    return None if face is None else np.asarray(face)


def is_depth_aware(probe):
    """True when XYZ or face labels change neighborhoods; flat otherwise."""
    return np.asarray(probe.geometry).shape[1] == 3 or probe_faces(probe) is not None


def same_face_policy(probe):
    """Return (minimum same-face contacts, search radius) or None."""
    faces = probe_faces(probe)
    minimum = int(getattr(probe, "same_face_min_channels", 0) or 0)
    if faces is None or minimum <= 0:
        return None
    return minimum, float(getattr(probe, "same_face_radius_um", DEFAULT_SAME_FACE_RADIUS_UM))


def unfolded_geometry(geometry):
    """Phy/KS4 2-D view: (x + z, y). Flat geometry is returned unchanged."""
    geometry = np.asarray(geometry)
    if geometry.ndim != 2 or geometry.shape[1] not in (2, 3):
        raise ValueError("Geometry must be (channels, 2) or (channels, 3)")
    if geometry.shape[1] == 2:
        return geometry
    return np.column_stack((geometry[:, 0] + geometry[:, 2], geometry[:, 1]))


def double_sided_shanks(shank, faces):
    shank, faces = np.asarray(shank), np.asarray(faces)
    return {int(group) for group in np.unique(shank)
            if len(np.unique(faces[shank == group])) >= 2}


class ChannelNeighborhoods:
    """Anchor-level local contact table plus per-template contact rows.

    ``table`` is used before a waveform exists (candidate neighborhoods,
    calibration snippets, novelty proposals and waveform caches).
    ``unit_row(anchor, energy)`` ranks same-face extras for a learned
    template. Both share one width, so template banks and session tables stay
    interchangeable for a probe and bad-contact policy.
    """

    def __init__(self, probe, *, excluded_channels=(), radius_um=NEIGHBOR_RADIUS_UM,
                 flat_width=FLAT_WIDTH):
        positions = np.asarray(probe.geometry, np.float64)
        groups = np.asarray(probe.shank)
        excluded = np.asarray(excluded_channels)
        if (positions.ndim != 2 or positions.shape[1] not in (2, 3) or not len(positions)
                or not np.isfinite(positions).all() or groups.shape != (len(positions),)
                or not np.isfinite(radius_um) or radius_um < 0):
            raise ValueError("Finite 2-D/3-D geometry, shank IDs and radius required")
        if (excluded.ndim != 1 or (excluded.size and excluded.dtype.kind not in "iu")
                or np.any(excluded < 0) or np.any(excluded >= len(positions))):
            raise ValueError("Excluded channels must be recording-channel indices")
        self.positions = positions
        self.groups = groups
        self.radius_um = float(radius_um)
        self.allowed = np.ones(len(positions), bool)
        self.allowed[excluded.astype(np.int64)] = False
        self.depth_aware = is_depth_aware(probe)
        self.faces = probe_faces(probe)
        self.policy = same_face_policy(probe) if self.depth_aware else None
        if self.faces is not None and self.faces.shape != (len(positions),):
            raise ValueError("One face label per recording channel required")
        self.double_sided = (double_sided_shanks(groups, self.faces)
                             if self.policy is not None else set())
        if not self.depth_aware:
            self.table = geometry_channel_map(positions, groups, radius_um, flat_width,
                                              excluded_channels=excluded)
        else:
            rows = [self._select(channel) for channel in range(len(positions))]
            width = max(map(len, rows))
            if width > MAX_LOCAL_WIDTH:
                raise ValueError(
                    f"3-D neighborhoods need {width} contacts; the CUDA matcher supports "
                    f"{MAX_LOCAL_WIDTH}. Lower same_face_min_channels or same_face_radius_um.")
            self.table = np.full((len(positions), width), -1, np.int32)
            for channel, row in enumerate(rows):
                self.table[channel, :len(row)] = row
        self.table.flags.writeable = False

    @property
    def width(self):
        return self.table.shape[1]

    def _select(self, anchor, energy=None):
        anchor = int(anchor)
        if not self.allowed[anchor]:
            # Flagged anchors keep slot zero for bank-coordinate compatibility.
            return np.asarray([anchor], np.int64)
        distance = np.linalg.norm(self.positions - self.positions[anchor], axis=1)
        eligible = self.allowed & (self.groups == self.groups[anchor])
        base = np.flatnonzero(eligible & (distance <= self.radius_um + _RADIUS_TOLERANCE_UM))
        base = base[base != anchor]
        base = base[np.lexsort((base, distance[base]))]
        row = np.r_[anchor, base].astype(np.int64)
        if self.policy is None or int(self.groups[anchor]) not in self.double_sided:
            return row
        minimum, same_radius = self.policy
        face = self.faces[anchor]
        missing = minimum - int(np.count_nonzero(self.faces[row] == face))
        if missing <= 0:
            return row
        extra = np.flatnonzero(eligible & (self.faces == face)
                               & (distance <= same_radius + _RADIUS_TOLERANCE_UM))
        extra = extra[~np.isin(extra, row)]
        if energy is None:
            order = np.lexsort((extra, distance[extra]))
        else:
            order = np.lexsort((extra, distance[extra], -np.asarray(energy, np.float64)[extra]))
        return np.r_[row, extra[order][:missing]].astype(np.int64)

    def unit_row(self, anchor, energy=None):
        """Contacts for one learned template; energy is per recording channel."""
        if energy is None or self.policy is None:
            return self.table[int(anchor)].copy()
        energy = np.asarray(energy, np.float64)
        if energy.shape != (len(self.positions),) or not np.isfinite(energy).all():
            raise ValueError("Template energy must be finite, one value per recording channel")
        row = self._select(anchor, energy)
        result = np.full(self.width, -1, np.int32)
        result[:len(row)] = row
        return result

    def summarize(self, channel_rows):
        """Per-template channel and same-face counts for inspection/export."""
        rows = np.asarray(channel_rows)
        result = []
        for row in rows:
            valid = row[row >= 0].astype(np.int64)
            anchor = int(valid[0])
            item = dict(anchor=anchor, n_channels=int(len(valid)),
                        shank=int(self.groups[anchor]))
            if self.faces is not None:
                face = self.faces[anchor]
                same = int(np.count_nonzero(self.faces[valid] == face))
                item.update(face=int(face), same_face_channels=same,
                            opposite_face_channels=int(len(valid) - same))
                if self.policy is not None:
                    minimum, same_radius = self.policy
                    distance = np.linalg.norm(self.positions - self.positions[anchor], axis=1)
                    available = int(np.count_nonzero(
                        self.allowed & (self.groups == self.groups[anchor])
                        & (self.faces == face)
                        & (distance <= same_radius + _RADIUS_TOLERANCE_UM)))
                    item.update(double_sided=int(self.groups[anchor]) in self.double_sided,
                                same_face_target=minimum, reached_target=same >= minimum,
                                same_face_available=available)
            result.append(item)
        return result

    def describe(self):
        description = dict(algorithm=RULE_VERSION if self.depth_aware else "legacy_xy75_nearest16",
                           radius_um=self.radius_um, width=int(self.width),
                           distance="xyz" if self.positions.shape[1] == 3 else "xy")
        if self.policy is not None:
            description.update(same_face_min_channels=self.policy[0],
                               same_face_radius_um=self.policy[1],
                               double_sided_shanks=sorted(self.double_sided))
        return description


def session_channel_map(probe, *, excluded_channels=(), radius_um=NEIGHBOR_RADIUS_UM,
                        width=FLAT_WIDTH):
    return ChannelNeighborhoods(probe, excluded_channels=excluded_channels,
                                radius_um=radius_um, flat_width=width).table


def neighborhood_summary_counts(items):
    """Compact distribution of per-template same-face results."""
    if not items or "same_face_target" not in items[0]:
        return None
    reached = sum(bool(item["reached_target"]) for item in items if item["double_sided"])
    double = sum(bool(item["double_sided"]) for item in items)
    short = sum(1 for item in items if item["double_sided"] and not item["reached_target"])
    return dict(templates=len(items), double_sided_templates=double,
                reached_same_face_target=reached, below_target_no_eligible_sites=short,
                max_channels=max(item["n_channels"] for item in items))


def probe_from_record(record):
    """Light probe view from a run.json source record (export and views)."""
    geometry = np.asarray(record["geometry"], np.float64)
    neighborhood = record.get("neighborhood", {})
    face = record.get("face")
    return SimpleNamespace(
        probe_id=record.get("probe_id"), geometry=geometry,
        shank=np.asarray(record["shank"]), n_channels=len(geometry),
        bad_channels=tuple(record.get("bad_channels", ())),
        face=None if face is None else np.asarray(face, np.int64),
        same_face_min_channels=int(neighborhood.get("same_face_min_channels", 0)),
        same_face_radius_um=float(neighborhood.get("same_face_radius_um",
                                                   DEFAULT_SAME_FACE_RADIUS_UM)))


def load_chanmap_geometry(path):
    """Read a Kilosort-style chanMap MAT file into recording-channel order.

    Uses ``chanMap0ind`` (or 1-based ``chanMap``) to place each row; shuffled
    rows give identical geometry. Optional ``zcoords`` adds depth, optional
    ``sidecoords`` labels faces, ``kcoords`` and ``probe_ids`` define physical
    shank groups, and ``connected == 0`` marks contacts as bad.
    """
    from scipy.io import loadmat
    raw = loadmat(str(path), squeeze_me=True)

    def column(name):
        if name not in raw:
            return None
        value = np.atleast_1d(np.asarray(raw[name], dtype=np.float64)).ravel()
        return value

    x, y = column("xcoords"), column("ycoords")
    if x is None or y is None:
        raise ValueError("chanMap MAT requires xcoords and ycoords")
    n = len(x)
    if "chanMap0ind" in raw:
        index = column("chanMap0ind")
    elif "chanMap" in raw:
        index = column("chanMap") - 1
    else:
        index = np.arange(n, dtype=np.float64)
    optional = {name: column(name) for name in
                ("zcoords", "kcoords", "probe_ids", "sidecoords", "connected")}
    for name, value in [("chanMap", index), ("ycoords", y), *optional.items()]:
        if value is not None and value.shape != (n,):
            raise ValueError(f"chanMap MAT field {name} must have one value per row")
    if (not np.isfinite(index).all() or np.any(index != np.round(index))
            or not np.array_equal(np.sort(index.astype(np.int64)), np.arange(n))):
        raise ValueError("chanMap must describe every recording channel exactly once")
    index = index.astype(np.int64)
    for name, value in [("xcoords", x), ("ycoords", y), *optional.items()]:
        if value is not None and not np.isfinite(value).all():
            raise ValueError(f"chanMap MAT field {name} must be finite")

    def ordered(value, dtype=np.float64):
        result = np.empty(n, dtype)
        result[index] = value
        return result

    shank_key = ordered(optional["kcoords"]) if optional["kcoords"] is not None else np.ones(n)
    probe_key = ordered(optional["probe_ids"]) if optional["probe_ids"] is not None else np.ones(n)
    shank = np.empty(n, np.int64)
    ids = {}
    for channel in range(n):
        key = (float(probe_key[channel]), float(shank_key[channel]))
        shank[channel] = ids.setdefault(key, len(ids))
    face = None
    if optional["sidecoords"] is not None:
        sides = ordered(optional["sidecoords"])
        if np.any(sides != np.round(sides)):
            raise ValueError("sidecoords must be integer face labels")
        face = sides.astype(np.int64)
    z = ordered(optional["zcoords"]) if optional["zcoords"] is not None else None
    connected = (ordered(optional["connected"]) if optional["connected"] is not None
                 else np.ones(n))
    return dict(x_um=ordered(x), y_um=ordered(y), z_um=z, shank=shank, face=face,
                bad_channels=np.flatnonzero(connected <= 1e-6).astype(int).tolist())


def build_chanmap_manifest(recordings, chanmap, destination, *, sample_rate_hz,
                           gain_uv_per_count, probe_id="probeA", session_id="session",
                           day_id="day1", same_face_min_channels=None,
                           same_face_radius_um=None):
    """Write a session manifest with explicit XYZ geometry from a chanMap MAT."""
    import json
    from pathlib import Path
    geometry = load_chanmap_geometry(chanmap)
    n = len(geometry["x_um"])
    segments, first = [], 0
    for name in recordings:
        source = Path(name).expanduser().resolve(strict=True)
        size = source.stat().st_size
        if size < 2 * n or size % (2 * n):
            raise ValueError(f"{source} is not a whole number of {n}-channel INT16 frames")
        frames = size // (2 * n)
        segments.append({"path": str(source), "start_sample": first,
                         "n_samples": int(frames), "day_id": day_id})
        first += frames
    block = {"x_um": geometry["x_um"].tolist(), "y_um": geometry["y_um"].tolist(),
             "shank": geometry["shank"].tolist()}
    if geometry["z_um"] is not None:
        block["z_um"] = geometry["z_um"].tolist()
    if geometry["face"] is not None:
        block["face"] = geometry["face"].tolist()
    probe = {"probe_id": probe_id, "sample_rate_hz": float(sample_rate_hz),
             "gain_uv_per_count": float(gain_uv_per_count), "geometry": block,
             "bad_channels": geometry["bad_channels"], "segments": segments, "gaps": []}
    if geometry["face"] is not None:
        probe["neighborhood"] = {
            "same_face_min_channels": int(DEFAULT_SAME_FACE_MIN_CHANNELS
                                          if same_face_min_channels is None
                                          else same_face_min_channels),
            "same_face_radius_um": float(DEFAULT_SAME_FACE_RADIUS_UM
                                         if same_face_radius_um is None
                                         else same_face_radius_um)}
    payload = {"schema_version": 1, "session_id": session_id, "probes": [probe]}
    destination = Path(destination)
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return destination
