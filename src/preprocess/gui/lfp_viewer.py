from __future__ import annotations

import math
import zlib
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QBuffer, QDataStream, QElapsedTimer, QFileSystemWatcher, QIODevice, QPointF, QRectF, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QShortcut
from scipy import signal
from scipy.io.matlab import MatReadError
from scipy.spatial import cKDTree
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox,
    QPushButton, QScrollArea, QScrollBar, QSizePolicy, QSpinBox, QTabWidget, QToolButton, QToolTip, QVBoxLayout, QWidget,
    QWidgetAction,
)

from .background import start_background_read
from .signal_palette import COLOR_MAP_NAMES, palette_colors
from .lfp_recording import (
    EVENT_COLORS, ROLES, DisplayFilterBoundaryError, EventLane, LfpRecording, _interval_rows, save_session_copy,
)


BACKGROUND = "#101216"
PANEL = "#222325"
TEXT = "#edf0f4"
MUTED = "#a9adb5"
GRID = "#34363b"
SELECTION = "#273b52"
SELECTION_EDGE = "#8eb9eb"
BAD = "#89919c"
DEFAULT_SPACING = 10.0
MAX_SPACING_RATIO = 9.6
TAG_RING = "#d8dae0"
HIDDEN = "#728090"
GUTTER = 82
FOOTER = 57
ROLE_LABELS = {
    "Ripple": "Ripple", "RippleNoise": "Ripple noise", "Theta": "Theta",
    "SharpWave": "Sharp wave", "SlowWave": "Delta / slow wave", "DentateSpike": "Dentate hilus",
    "DentateMolecular": "Dentate molecular", "Bad": "Bad",
}
PALETTES = COLOR_MAP_NAMES
@lru_cache(maxsize=len(PALETTES))
def _bitmap_palette(name: str) -> np.ndarray:
    return np.asarray([list(bytes.fromhex(color[1:])) for color in palette_colors(name, 256)], dtype=np.uint8)


def _rgba(color: str | QColor, alpha: int) -> QColor:
    shade = QColor(color)
    shade.setAlpha(alpha)
    return shade


class _DisplayFilterError(ValueError):
    """A valid recording window that cannot be rendered with the chosen filter."""


@dataclass
class _WaveformView:
    start: float
    span: float
    channels: set[int] | None
    scroll: int
    spacing: float
    event: tuple[int, float, int] | None


@dataclass(frozen=True)
class _CanvasClick:
    canvas: QWidget
    position: QPointF
    timestamp: int
    previous: set[int]
    selection: set[int]


@dataclass(frozen=True)
class _SignalWindow:
    times: np.ndarray
    low: np.ndarray
    high: np.ndarray
    peak: np.ndarray
    masked: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]]

    def trace(self, column: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if column in self.masked:
            return self.masked[column]
        return self.times, self.low[:, column], self.high[:, column], self.peak[column]


class SignalCanvas(QWidget):
    def __init__(self, viewer: LfpViewer) -> None:
        super().__init__()
        self.viewer = viewer
        self.setMinimumSize(300, 260)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.drag: QPointF | None = None
        self.drag_end: QPointF | None = None
        self.press_time = 0
        self.cursor: QPointF | None = None
        self.cache_key: tuple | None = None
        self.cached = None
        self.render_key: tuple | None = None
        self.rendered: QPixmap | None = None
        self._requested_window = None
        self._failed_window = None
        self._window_read = None
        self._window_timer = QTimer(self)
        self._window_timer.setInterval(8)
        self._window_timer.timeout.connect(self._finish_window_read)
        self._window_age = QElapsedTimer()
        self.waveform_painted = False

    def _mask_intervals(self, first: int, stop: int, lanes: tuple[EventLane, ...]):
        rate = self.viewer.recording.rate

        def sample_at_or_after(time: float) -> int:
            sample = math.ceil(time * rate)
            if (sample - 1) / rate >= time:
                return sample - 1
            return sample + int(sample / rate < time)

        masks = []
        for lane in lanes:
            intervals, _ = lane.in_window(first / rate, stop / rate)
            bounds = []
            for start, end in intervals:
                lo, hi = max(first, sample_at_or_after(start)), min(stop, sample_at_or_after(end))
                if start < end and lo <= hi:
                    bounds.append((lo, hi))
            if bounds:
                masks.append((lane.artifact_channels, tuple(bounds)))
        return tuple(masks)

    def _rows(self, channels: list[int], r: QRectF):
        spacing = self.viewer.spacing
        for index in range(len(channels)):
            yield QRectF(r.left(), r.top() + index * spacing, r.width(), spacing)

    def _row_at(self, y: float, channels: list[int]) -> int | None:
        return next((index for index, row in enumerate(self._rows(channels, self.plot_rect()))
                     if row.top() <= y < row.bottom()), None)

    def plot_rect(self) -> QRectF:
        return QRectF(GUTTER, 23, max(1, self.width() - GUTTER - 12), self.viewer.signal_height())

    def _time(self, x: float) -> float:
        r = self.plot_rect()
        frac = min(max((x - r.left()) / r.width(), 0.0), 1.0)
        return self.viewer.start + frac * self.viewer.span

    def _x(self, time: float) -> float:
        r = self.plot_rect()
        return r.left() + (time - self.viewer.start) * r.width() / self.viewer.span

    def _request_window(self, channels: list[int], pixels: int, trace_masks: tuple[EventLane, ...]) -> None:
        view = self.viewer
        fs = view.recording.rate
        first = max(0, math.floor(view.start * fs))
        stop = min(view.sample_count, math.ceil((view.start + view.span) * fs))
        masks = self._mask_intervals(first, stop, trace_masks)
        key = first, stop, tuple(channels), pixels, masks, view.bandpass_revision
        self._requested_window = key
        if key == self._failed_window or self._window_read is not None or (key == self.cache_key and not self._window_age.hasExpired(1000)):
            return
        recording, stamp = view.recording, view._source_stamp
        sos = view.bandpass_sos if view.bandpass_enabled.isChecked() else None
        padding, edge = view.bandpass_padding, view.bandpass_edge
        verify_only = key == self.cache_key and sos is None
        self._window_read = key, start_background_read(
            lambda: SignalCanvas._read_window(recording, stamp, first, stop, channels, pixels, sos, padding, edge,
                                             masks=masks, verify_only=verify_only)
        )
        self._window_timer.start()

    def _finish_window_read(self) -> None:
        key, future = self._window_read
        if not future.done():
            return
        self._window_read = None
        self._window_timer.stop()
        if key == self._requested_window:
            try:
                result = future.result()
            except _DisplayFilterError as exc:
                self.cache_key = self.cached = None
                self._failed_window = key
                self.viewer.set_bandpass_window_status(str(exc))
            except Exception as exc:
                self.cache_key = self.cached = None
                self.viewer.source_unavailable()
                self.viewer.feedback.setToolTip(str(exc))
            else:
                self._window_age.start()
                self._failed_window = None
                if result is None:  # The sample window and the rendered layer are still valid.
                    return
                self.cache_key = key
                self.cached, detail = result
                self.viewer.set_bandpass_window_status(detail)
        self.render_key = None
        self.update()

    @staticmethod
    def _read_window(recording, stamp, first, stop, channels, pixels, sos, padding, edge, *, masks=(), verify_only=False):
        expected = dict(zip(recording.source_paths, stamp, strict=True))
        touched = set()
        offset = 0
        for chunk in recording.chunks:
            if first < offset + chunk.samples and stop > offset:
                touched.add(chunk.path)
            offset += chunk.samples
            if offset >= stop:
                break

        def verify_source() -> None:
            if any(LfpViewer._file_stamp(path) != expected[path] for path in touched):
                raise OSError("Recording changed while reading the signal preview.")

        verify_source()
        if verify_only:
            return None
        short_epoch = False

        def transform(values):
            nonlocal short_epoch
            short_epoch |= len(values) - 1 < edge
            return LfpViewer.filter_epoch_window(values, sos, edge)

        boundary_issue = recording.display_filter_boundary_error() if sos is not None else None
        if sos is not None and not boundary_issue:
            try:
                window = recording.read_samples(first, stop, channels, transform=transform, padding=padding)
            except DisplayFilterBoundaryError as exc:
                boundary_issue = str(exc)
            else:
                boundary_issue = recording.display_filter_boundary_error()
        if sos is None or boundary_issue:
            window = recording.read_samples(first, stop, channels)
        verify_source()
        if not window.size:
            return None, ""
        step = max(1, math.ceil(len(window) / pixels))
        ix = np.arange(0, len(window), step)
        boundaries = np.asarray(recording.signal_boundaries(), dtype=int)
        cuts = boundaries[(first < boundaries) & (boundaries < stop)] - first
        if cuts.size:
            ix = np.union1d(ix, cuts)
        stride = max(1, len(window) // max(2, pixels))
        low, high, peak = SignalCanvas._summarize(window, ix, window[::stride])
        masked = {}
        for column, channel in enumerate(channels):
            intervals = [(start - first, end - first) for scope, bounds in masks if channel in scope
                         for start, end in bounds]
            if not intervals:
                continue
            visible = np.ones(len(window), dtype=bool)
            for start, end in intervals:
                visible[start:end] = False
            # Split only this channel's bins so its visible edge samples stay in
            # the envelope without changing the sample grid of unmasked channels.
            edges = np.asarray([edge for interval in intervals for edge in interval if 0 < edge < len(window)], dtype=int)
            channel_ix = np.union1d(ix, edges)
            values = window[:, column:column + 1].astype(np.float32, copy=True)
            values[~visible] = np.nan
            representative = values[visible]
            thin = max(1, len(representative) // max(2, pixels))
            bottom, top, norm = SignalCanvas._summarize(values, channel_ix, representative[::thin])
            masked[column] = ((first + channel_ix) / recording.rate, bottom[:, 0], top[:, 0], norm[0])
        detail = (f"Unavailable · showing unfiltered data. {boundary_issue}" if boundary_issue else
                  "On · reduced padding for a short epoch" if short_epoch else "")
        return _SignalWindow((first + ix) / recording.rate, low, high, peak, masked), detail

    @staticmethod
    def _summarize(window, ix, representative):
        low = np.minimum.reduceat(window, ix, axis=0).astype(np.float32)
        high = np.maximum.reduceat(window, ix, axis=0).astype(np.float32)
        representative = representative.astype(np.float32, copy=False)
        present = np.isfinite(representative)
        if representative.size and present.all():
            baseline = np.median(representative, axis=0)
            peak = np.percentile(np.abs(representative - baseline), 98, axis=0)
        else:
            columns = present.any(axis=0)
            baseline = np.zeros(window.shape[1], dtype=np.float32)
            peak = np.ones(window.shape[1], dtype=np.float32)
            if columns.any():
                valid = np.where(present[:, columns], representative[:, columns], np.nan)
                baseline[columns] = np.nanmedian(valid, axis=0)
                peak[columns] = np.nanpercentile(np.abs(valid - baseline[columns]), 98, axis=0)
        peak[peak == 0] = 1
        low -= baseline
        high -= baseline
        return low, high, peak

    def _draw_signals(self, p: QPainter, r: QRectF, channels: list[int], artifact_lanes=()) -> None:
        view = self.viewer
        bad_channels = view.bad_channels
        data = self.cached if self.cache_key == self._requested_window else None
        scale = view.scale_control.value()
        label_font = p.font()
        label_font.setPixelSize(max(1, min(p.fontMetrics().height(), int(view.spacing))))
        p.save()
        p.setFont(label_font)
        rows = list(self._rows(channels, r))
        for row, channel in zip(rows, channels, strict=True):
            top, height = row.top(), row.height()
            baseline = row.center().y()
            if channel in view.selected:
                p.fillRect(QRectF(0, top, self.width() - 10, height), QColor(SELECTION))
                p.fillRect(QRectF(0, top, 2, height), QColor(SELECTION_EDGE))
            p.setPen(QColor("#2d333d"))
            p.drawLine(QPointF(r.left(), baseline), QPointF(r.right(), baseline))
            p.setPen(QColor(BAD if channel in bad_channels else "#b8c7da"))
            detail = view.recording.regions.get(channel, "")
            prefix = "× " if channel in bad_channels else ""
            text = f"{prefix}{channel}  {detail}" if detail else f"{prefix}{channel}"
            width = GUTTER - 10
            text = p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width)
            p.drawText(QRectF(6, top, width, height),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        p.restore()
        if data is None:
            return
        if view.bitmap:
            xs = r.left() + (data.times - view.start) * r.width() / view.span
            values = np.where(np.abs(data.low) >= np.abs(data.high), data.low, data.high)
            values = np.where(np.isfinite(values), values, 0)
            indices = np.rint((np.clip(values.T * scale / data.peak[:, None], -1, 1) + 1) * 127.5).astype(np.uint8)
            colors = np.empty((*indices.shape, 3), dtype=np.uint8)
            for row, channel in enumerate(channels):
                if channel in bad_channels:
                    colors[row] = indices[row, :, None]
                else:
                    colors[row] = _bitmap_palette(view.channel_palettes.get(channel, view.color_map.currentText()))[indices[row]]
            colors = np.ascontiguousarray(colors)
            bitmap = QImage(colors.data, colors.shape[1], colors.shape[0], colors.strides[0],
                            QImage.Format.Format_RGB888)
            p.drawImage(QRectF(xs[0], r.top(), max(1, r.right() - xs[0]), len(channels) * view.spacing),
                        bitmap)
        else:
            for lane in artifact_lanes:
                self._draw_artifact_rows(p, r, channels, lane)
            # QDataStream encodes a polygon as a count and double-precision
            # QPointF coordinates. Build it in bulk instead of appending Qt points.
            boundaries = np.asarray(view.recording.signal_boundaries()) / view.recording.rate
            boundary_times = boundaries[(data.times[0] < boundaries) & (boundaries <= data.times[-1])]
            p.save()
            # Trace excursions can overlap adjacent rows, but stay out of the labels and lanes.
            p.setClipRect(r)
            p.setPen(QPen(QColor(MUTED), 1, Qt.PenStyle.DotLine))
            for time in boundary_times:
                x = self._x(float(time))
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            for index, (row, channel) in enumerate(zip(rows, channels, strict=True)):
                times, low, high, peak = data.trace(index)
                xs = r.left() + (times - view.start) * r.width() / view.span
                vertices = np.empty((2 * len(xs), 2), dtype=">f8")
                vertices[:, 0] = np.repeat(xs, 2)
                baseline = row.center().y()
                gain = DEFAULT_SPACING * 0.35 * scale / peak
                vertices[0::2, 1] = baseline - high * gain
                vertices[1::2, 1] = baseline - low * gain
                breaks = np.zeros(len(xs), dtype=bool)
                breaks[np.searchsorted(times, boundary_times)] = True
                for scope, bounds in self.cache_key[-2]:
                    if channel in scope:
                        # Even a sub-sample mask splits the polyline.
                        seams = [lo / view.recording.rate for lo, hi in bounds
                                 if lo == hi and times[0] < lo / view.recording.rate <= times[-1]]
                        breaks[np.searchsorted(times, seams)] = True
                valid = np.isfinite(low) & np.isfinite(high)
                starts = np.flatnonzero(valid & (breaks | ~np.r_[False, valid[:-1]]))
                ends = np.flatnonzero(valid & (np.r_[breaks[1:], True] | ~np.r_[valid[1:], False])) + 1
                selected = channel in view.selected
                p.setPen(QPen(QColor(view.channel_color(channel)), 1.6 if selected else 1.0))
                for start, stop in zip(starts, ends, strict=True):
                    points = vertices[2 * start:2 * stop]
                    encoded = QByteArray(len(points).to_bytes(4, "big") + points.tobytes())
                    stream = QDataStream(encoded)
                    polygon = QPolygonF()
                    stream >> polygon
                    if len(points) == 2 and points[0, 1] == points[1, 1]:
                        p.drawPoint(QPointF(*points[0]))
                        continue
                    p.drawPolyline(polygon)
            p.restore()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BACKGROUND))
        p.setPen(QColor(MUTED))
        r = self.plot_rect()
        view = self.viewer
        channels = view.display_channels()
        enabled = view.enabled_lanes()
        trace_masks = view.trace_masks(enabled)
        if view._source_invalid or view.selection_unconfirmed:
            p.drawText(r, Qt.AlignmentFlag.AlignCenter.value | Qt.TextFlag.TextWordWrap.value,
                       "Recording changed or unavailable. Reload the Basepath preview.")
            return
        if channels and view.bandpass_error:
            p.drawText(r, Qt.AlignmentFlag.AlignCenter.value | Qt.TextFlag.TextWordWrap.value, view.bandpass_error)
        elif channels:
            self._request_window(channels, min(1500, max(1, int(r.width()))), trace_masks)
            key = (self.size(), r, view.start, view.span, view.spacing, view.scale_control.value(), view.bitmap,
                   tuple(channels), frozenset(view.selected), tuple(view.tags["Bad"]), view.bandpass_revision,
                   tuple(view.recording.regions.get(ch) for ch in channels),
                   tuple(view.channel_color(ch) for ch in channels), tuple(id(lane) for lane in trace_masks))
            if key != self.render_key:
                self.render_key = key
                self.rendered = QPixmap(self.size())
                self.rendered.fill(Qt.GlobalColor.transparent)
                with QPainter(self.rendered) as signals:
                    self._draw_signals(signals, r, channels, trace_masks)
            p.drawPixmap(0, 0, self.rendered)
            if self.cache_key == self._requested_window and self.cached is not None:
                self.waveform_painted = True
                view.start_saved_events()
            if self.cache_key != self._requested_window and self._failed_window != self._requested_window:
                p.setPen(QColor(MUTED))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Loading waveform…")
        else:
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "All channels hidden. Use Show all to restore them.")
        lanes_top = r.bottom() + 4
        p.save()
        p.setClipRect(r)
        if view.overlay.isChecked():
            for _, lane in enabled:
                if not lane.artifact:
                    self._draw_lane_marks(p, lane, r.top(), r.height(), overlay=True)
                elif view.bitmap and lane.artifact_channels is not None:
                    self._draw_artifact_rows(p, r, channels, lane)
        if view.current_event is not None:
            index, time, _ = view.current_event
            x = self._x(time)
            lane = view.recording.lanes[index]
            p.setPen(QPen(QColor(lane.color), 1.4, Qt.PenStyle.DashLine))
            if not lane.artifact:
                p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            elif lane.artifact_channels is not None:
                for row, channel in zip(self._rows(channels, r), channels, strict=True):
                    if channel in lane.artifact_channels:
                        p.drawLine(QPointF(x, row.top()), QPointF(x, row.bottom()))
        if self.drag is not None and self.drag_end is not None:
            area, _, _ = self._drag_area(self.drag, self.drag_end)
            if area is not None:
                p.fillRect(area, _rgba(SELECTION_EDGE, 35))
                p.setPen(QPen(_rgba(SELECTION_EDGE, 190), 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(area)
        if self.cursor is not None and r.contains(self.cursor):
            p.setPen(QPen(_rgba(TEXT, 155), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(self.cursor.x(), r.top()), QPointF(self.cursor.x(), r.bottom()))
        p.restore()
        for row, (_, lane) in enumerate(enabled):
            top = lanes_top + row * 19
            active = lane is view._keyboard_lane
            p.fillRect(QRectF(0, top, self.width(), 18), QColor(SELECTION if active else PANEL))
            if active:
                p.fillRect(QRectF(0, top, 2, 18), QColor(SELECTION_EDGE))
            p.fillRect(QRectF(6, top + 6, 3, 6), QColor(lane.color))
            p.setPen(QColor(MUTED))
            text = lane.name.split(" · ", 1)[-1] if lane.artifact else lane.name
            if text == "Scope unknown":
                text = "Unknown"
            label = p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, GUTTER - 16)
            p.drawText(QRectF(13, top, GUTTER - 16, 18), Qt.AlignmentFlag.AlignVCenter, label)
            p.save()
            p.setClipRect(QRectF(r.left(), top, r.width(), 18))
            self._draw_lane_marks(p, lane, top + 2, 14)
            p.restore()
        bottom = lanes_top + len(enabled) * 19 + 4
        p.setPen(QColor(GRID))
        p.drawLine(QPointF(r.left(), bottom), QPointF(r.right(), bottom))
        self._draw_time_axis(p, r, bottom, above=False)
        self._draw_time_axis(p, r, r.top(), above=True)

    def _draw_time_axis(self, painter, rect, y, *, above):
        view = self.viewer
        painter.setPen(QColor(MUTED))
        for index in range(5):
            fraction = index / 4
            x = rect.left() + fraction * rect.width()
            painter.drawLine(QPointF(x, y), QPointF(x, y + (-5 if above else 5)))
            label = f"{view.start + fraction * view.span:.3f} s"
            width = painter.fontMetrics().horizontalAdvance(label)
            label_x = min(max(x - width / 2, rect.left()), rect.right() - width)
            painter.drawText(QPointF(label_x, y + (-8 if above else 20)), label)

    def _draw_lane_marks(self, p: QPainter, lane, y: float, height: float, *, overlay=False) -> None:
        view = self.viewer
        intervals, peaks = lane.in_window(view.start, view.start + view.span)
        for start, end in intervals:
            x = self._x(max(start, view.start))
            end = min(end, view.start + view.span)
            p.fillRect(QRectF(x, y, max(1.0, self._x(end) - x), height),
                       _rgba(lane.color, (40 if lane.artifact else 24) if overlay else 130))
        p.setPen(QPen(_rgba(lane.color, 130 if overlay else 245), 1,
                      Qt.PenStyle.DashLine if overlay and lane.artifact else Qt.PenStyle.SolidLine))
        for peak in peaks:
            x = self._x(peak)
            p.drawLine(QPointF(x, y), QPointF(x, y + height))

    def _draw_artifact_rows(self, p: QPainter, r: QRectF, channels: list[int], lane: EventLane) -> None:
        p.save()
        p.setClipRect(r, Qt.ClipOperation.IntersectClip)
        for row, channel in zip(self._rows(channels, r), channels, strict=True):
            if channel in lane.artifact_channels:
                self._draw_lane_marks(p, lane, row.top(), row.height(), overlay=True)
        p.restore()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.viewer.clear_canvas_click()
            self.drag = event.position()
            self.drag_end = None
            self.press_time = event.timestamp()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self.cursor = event.position()
        index = self._event_lane_at(self.cursor.y())
        lane = self.viewer.recording.lanes[index] if index is not None else None
        self.setToolTip(lane.name if lane is not None else "")
        self.viewer.update_cursor_time()
        if self.drag is not None and self.plot_rect().contains(self.drag):
            self.drag_end = event.position()
        self.update()

    def _event_lane_at(self, y: float) -> int | None:
        row = math.floor((y - self.plot_rect().bottom() - 4) / 19)
        enabled = self.viewer.enabled_lanes()
        return enabled[row][0] if 0 <= row < len(enabled) else None

    def _drag_area(self, start: QPointF, stop: QPointF) -> tuple[QRectF | None, bool, bool]:
        r = self.plot_rect()
        horizontal = abs(stop.x() - start.x()) >= 6
        vertical = abs(stop.y() - start.y()) >= 6
        if not r.contains(start) or not (horizontal or vertical):
            return None, False, False
        left, right = sorted((start.x(), max(r.left(), min(r.right(), stop.x())))) if horizontal else (r.left(), r.right())
        top, bottom = sorted((start.y(), max(r.top(), min(r.bottom(), stop.y())))) if vertical else (r.top(), r.bottom())
        return QRectF(left, top, right - left, bottom - top), horizontal, vertical

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton and 0 <= event.position().x() < GUTTER:
            channels = self.viewer.display_channels()
            row = self._row_at(event.position().y(), channels)
            if row is not None:
                channel = channels[row]
                if self.viewer.can_edit_manual_bad(channel) and channel not in self.viewer.bad_channels:
                    menu = QMenu(self)
                    menu.aboutToHide.connect(menu.deleteLater)
                    menu.addAction(f"Mark channel {channel} as Bad",
                                   lambda: self.viewer.manualBadRequested.emit(channel, True))
                    menu.popup(event.globalPosition().toPoint())
                event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton or self.drag is None:
            return
        start, self.drag = self.drag, None
        self.drag_end = None
        stop = event.position()
        area, horizontal, vertical = self._drag_area(start, stop)
        if area is not None:
            r = self.plot_rect()
            channels = self.viewer.display_channels()
            if vertical:
                selected_rows = {ch for row, ch in zip(self._rows(channels, r), channels, strict=True)
                                 if row.top() < area.bottom() and area.top() < row.bottom()}
            else:
                selected_rows = None
            times = (self._time(area.left()), self._time(area.right())) if horizontal else None
            self.viewer.zoom_waveform_selection(times, selected_rows)
        else:
            channels = self.viewer.display_channels()
            row = self._row_at(start.y(), channels)
            if row is not None:
                self.viewer.select_event_lane(None)
                self.viewer.select_canvas_channel(self, channels[row], start, self.press_time, event, from_probe=False)
            else:
                self.viewer.select_event_lane(self._event_lane_at(start.y()))
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        index = self._event_lane_at(event.position().y())
        if event.button() == Qt.MouseButton.LeftButton and index is not None:
            self.drag = self.drag_end = None
            self.viewer.select_event_lane(index, toggle=False)
            self.viewer.jump_to_nearest(index, self._time(event.position().x()))
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.plot_rect().contains(event.position()):
            self.drag = None
            self.drag_end = None
            previous = self.viewer.selection_before_double_click(self, event)
            self.viewer.reset_zoom(self._time(event.position().x()))
            self.viewer.restore_canvas_selection(previous)

    def leaveEvent(self, _event) -> None:  # noqa: N802
        self.cursor = None
        self.viewer.update_cursor_time()
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.viewer.zoom_time(1.25 ** steps, self._time(event.position().x()))
        elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.viewer.scale_spacing(1.1 ** steps)
        elif steps:
            self.viewer.channel_scroll.setValue(self.viewer.channel_scroll.value() - int(np.sign(steps)) * 3)
        event.accept()

    def resizeEvent(self, _event) -> None:  # noqa: N802
        self.viewer.update_channel_scroll()


def _channel_number_font(base: QFont) -> QFont:
    font = QFont(base)
    font.setPixelSize(11)
    font.setWeight(QFont.Weight.Normal)
    font.setItalic(False)
    return font


class ChannelGroupsCanvas(QWidget):
    ROW = 22
    HEADER = 25

    def __init__(self, viewer: LfpViewer) -> None:
        super().__init__()
        self.viewer = viewer
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.update_groups()

    def update_groups(self) -> None:
        self.groups = [
            (group, members) for group, members in self.viewer.group_channels.items()
            if self.viewer.active_probe is None or group[0] == self.viewer.active_probe
        ]
        self.positions = {
            channel: (column, row) for column, (_, members) in enumerate(self.groups)
            for row, channel in enumerate(members)
        }
        digits = len(str(self.viewer.recording.count - 1))
        self.column_minimum = max(68, 32 + 8 * digits)
        self.setMinimumSize(
            self.column_minimum * len(self.groups),
            self.HEADER + self.ROW * max(len(members) for _, members in self.groups) + 6,
        )
        self.update()

    def cell_rect(self, channel: int) -> QRectF:
        column, row = self.positions[channel]
        width = self.width() / len(self.groups)
        return QRectF(column * width + 4, self.HEADER + row * self.ROW, width - 8, self.ROW - 2)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(event.rect(), QColor(BACKGROUND))
        visible = QRectF(event.rect())
        header_font = p.font()
        number_font = _channel_number_font(header_font)
        width = self.width() / len(self.groups)
        for column, (group, members) in enumerate(self.groups):
            left = column * width
            header = QRectF(left, 0, width, self.HEADER)
            if header.intersects(visible):
                p.fillRect(header, QColor(PANEL))
                p.setFont(header_font)
                p.setPen(QColor(MUTED))
                title = p.fontMetrics().elidedText(self.viewer.group_name(group), Qt.TextElideMode.ElideRight,
                                                 max(1, int(width) - 8))
                p.drawText(header, Qt.AlignmentFlag.AlignCenter, title)
            p.setFont(number_font)
            first = max(0, int((visible.top() - self.HEADER) // self.ROW))
            last = min(len(members), int((visible.bottom() - self.HEADER) // self.ROW) + 1)
            for channel in members[first:last]:
                cell = self.cell_rect(channel)
                if not cell.intersects(visible):
                    continue
                selected = channel in self.viewer.selected
                if selected:
                    p.setPen(QPen(QColor(SELECTION_EDGE), 1))
                    p.setBrush(QColor(SELECTION))
                    p.drawRoundedRect(cell, 4, 4)
                center = QPointF(cell.left() + 11, cell.center().y())
                self.viewer.draw_contact(p, channel, center, radius=3.5)
                p.setPen(QColor(TEXT if selected else HIDDEN if channel in self.viewer.hidden else MUTED))
                text = QRectF(cell.left() + 22, cell.top(), cell.width() - 24, cell.height())
                p.drawText(text, Qt.AlignmentFlag.AlignVCenter, str(channel))

    def _hit(self, point: QPointF) -> int | None:
        width = self.width() / len(self.groups)
        column = int(point.x() // width)
        row = int((point.y() - self.HEADER) // self.ROW)
        if 0 <= column < len(self.groups) and 0 <= row < len(self.groups[column][1]):
            channel = self.groups[column][1][row]
            if self.cell_rect(channel).contains(point):
                return channel
        return None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            channel = self._hit(event.position())
            if channel is None:
                self.viewer.clear_channel_crop()
            else:
                self.viewer.toggle_selected_manual_bad(channel)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            channel = self._hit(event.position())
            if channel is not None:
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                self.viewer.select_channel(channel, event.modifiers())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        channel = self._hit(event.position())
        if channel is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), self.viewer.channel_tooltip(channel), self)


class ProbeCanvas(QWidget):
    def __init__(self, viewer: LfpViewer) -> None:
        super().__init__()
        self.viewer = viewer
        self.hits: dict[int, QPointF] = {}
        self.label_hits: dict[int, QRectF] = {}
        self.setObjectName("probeGeometry")
        self.setMinimumHeight(108)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.drag_start: QPointF | None = None
        self.drag_end: QPointF | None = None
        self.press_time = 0
        self.pan_start: QPointF | None = None
        self.pan_origin = QPointF()
        self.zoom = 1.0
        self.pan = QPointF()
        self.overlap_menu = QMenu(self)
        self.overlap_menu.setObjectName("geometryOverlapMenu")
        self._overlap_request: tuple[tuple[int, ...], QPointF, Qt.KeyboardModifier] | None = None
        self._overlap_timer = QTimer(self)
        self._overlap_timer.setSingleShot(True)
        self._overlap_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._overlap_timer.timeout.connect(self._show_overlap_menu)
        self.update_geometry()

    def update_geometry(self) -> None:
        groups = defaultdict(list)
        for contact in self.viewer.recording.contacts:
            if self.viewer.active_probe is None or contact.probe == self.viewer.active_probe:
                groups[contact.probe].append(contact)
        self.groups = {}
        self.bounds = {}
        self.diamonds: set[int] = set()
        self.coincident_channels: dict[int, tuple[int, ...]] = {}
        for probe, members in sorted(groups.items()):
            xs = [contact.x for contact in members]
            ys = [contact.y for contact in members]
            self.bounds[probe] = min(xs), max(xs), min(ys), max(ys)
            sites = defaultdict(list)
            for contact in members:
                sites[contact.x, contact.y].append(contact)
            marks = []
            for coincident in sites.values():
                paired = (len(coincident) == 2 and all(math.isfinite(c.z) for c in coincident)
                          and coincident[0].z != coincident[1].z)
                if paired:
                    lower, higher = sorted(coincident, key=lambda contact: contact.z)
                    # A screen-space offset separates the two faces at the same physical XY.
                    marks.extend(((lower, -5.5), (higher, 5.5)))
                    self.diamonds.add(higher.channel)
                else:
                    marks.extend((contact, 0.0) for contact in coincident)
                    if len(coincident) > 1:
                        channels = tuple(sorted(contact.channel for contact in coincident))
                        self.coincident_channels.update((channel, channels) for channel in channels)
            self.groups[probe] = marks
        self.fit_view()

    def fit_view(self) -> None:
        self.zoom = 1.0
        self.pan = QPointF()
        self.pan_start = None
        self.drag_start = self.drag_end = None
        self.unsetCursor()
        QToolTip.hideText()
        self._project_contacts()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if (self.zoom == 1.0 and self.pan.isNull()) or not self.probe_centers:
            self.fit_view()
            return
        # Keep the same physical displacement from a probe's center. The base
        # fit and the column positions both change when the viewport is resized.
        before = self._projection_center
        probe = min(self.probe_centers, key=lambda key: abs(self.probe_centers[key] - before.x()))
        old_origin = QPointF(self.probe_centers[probe], before.y() * self.zoom + self.pan.y())
        old_scale = self._projection_scale
        self._project_contacts()
        after = self._projection_center
        new_origin = QPointF(self.probe_centers[probe], after.y() * self.zoom + self.pan.y())
        shift = after + (old_origin - before) * (self._projection_scale / old_scale) - new_origin
        self.pan += shift
        if self.pan_start is not None:
            self.pan_origin += shift
        self._project_contacts()

    def _contact_area(self) -> QRectF:
        return QRectF(0, 23, self.width(), max(1, self.height() - 40))

    def _project_contacts(self) -> None:
        self._overlap_timer.stop()
        self._overlap_request = None
        self.hits.clear()
        self.label_hits.clear()
        self.probe_centers: dict[int, float] = {}
        self.point_spacing: dict[int, float] = {}
        self.marker_radius = 4.5
        self._hit_tree: cKDTree | None = None
        if self.groups:
            area = self._contact_area()
            margin = min(14.0, area.width() / 8)
            usable_width = max(1.0, area.width() - 2 * margin)
            padding = min(38.0, usable_width / (2 * len(self.groups)))
            spans = {probe: x_max - x_min for probe, (x_min, x_max, _, _) in self.bounds.items()}
            total_span = sum(spans.values())
            depth = max(y_max - y_min for _, _, y_min, y_max in self.bounds.values())
            fit_x = (usable_width - len(spans) * padding) / total_span if total_span else math.inf
            fit_y = max(1.0, area.height() - 26) / depth if depth else math.inf
            fit_scale = min(fit_x, fit_y)
            if not math.isfinite(fit_scale):
                fit_scale = 1.0
            self._projection_scale = fit_scale
            self._projection_center = area.center()
            spare = max(0.0, usable_width - total_span * fit_scale - len(spans) * padding) / len(spans)
            left = margin
            for probe, members in self.groups.items():
                col_width = spans[probe] * fit_scale + padding + spare
                center = left + col_width * 0.5
                self.probe_centers[probe] = center * self.zoom + self.pan.x()
                x_min, x_max, y_min, y_max = self.bounds[probe]
                x_mid = x_min + (x_max - x_min) / 2
                y_mid = y_min + (y_max - y_min) / 2
                for contact, face_offset in members:
                    x = (center + (contact.x - x_mid) * fit_scale) * self.zoom + self.pan.x()
                    y = (area.center().y() - (contact.y - y_mid) * fit_scale) * self.zoom + self.pan.y()
                    self.hits[contact.channel] = QPointF(x + face_offset, y)
                left += col_width
            self._point_channels = tuple(self.hits)
            xy = np.array([(point.x(), point.y()) for point in self.hits.values()])
            self._hit_tree = cKDTree(xy)
            distances, _ = self._hit_tree.query(xy, k=2)
            nearest = distances[:, 1]
            self.point_spacing = dict(zip(self._point_channels, nearest))
            positive_spacing = nearest[np.isfinite(nearest) & (nearest > 0)]
            if positive_spacing.size:
                # Use the dense end of the spacing distribution without letting
                # one unusually close pair set the size for the whole viewport.
                pitch = float(np.percentile(positive_spacing, 10))
                self.marker_radius = min(4.5, max(1.4, 0.33 * pitch))
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(BACKGROUND))
        p.setPen(QColor(MUTED))
        if not self.groups:
            p.drawText(self.rect().adjusted(10, 0, -10, 0),
                       Qt.AlignmentFlag.AlignCenter.value | Qt.TextFlag.TextWordWrap.value, "No probe geometry")
            return

        area = self._contact_area()
        header_area = QRectF(2, 2, max(0, self.width() - 4), 20)
        single_probe = len(self.probe_centers) == 1
        headers = []
        for probe, center in self.probe_centers.items():
            text = f"Probe {probe}"
            title_width = p.fontMetrics().horizontalAdvance(text)
            if single_probe:
                center = header_area.center().x()
            rect = QRectF(center - title_width / 2, 2, title_width, 20)
            if header_area.contains(rect) and not any(rect.intersects(other) for other in headers):
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                headers.append(rect)

        p.save()
        p.setClipRect(area)
        edge = self.marker_radius + 3
        obstacles = []
        visible = {}
        for channel in sorted(self.hits, key=lambda ch: ch in self.viewer.selected):
            dot = self.hits[channel]
            bounds = QRectF(dot.x() - edge, dot.y() - edge, 2 * edge, 2 * edge)
            if bounds.intersects(area):
                self.viewer.draw_contact(p, channel, dot, radius=self.marker_radius,
                                         diamond=channel in self.diamonds)
                obstacles.append(bounds)
                if area.contains(dot):
                    visible[channel] = dot

        p.setFont(_channel_number_font(p.font()))
        metrics = p.fontMetrics()
        height = metrics.height()
        label_hits = {}
        for channel, dot in visible.items():
            width = metrics.horizontalAdvance(str(channel)) + 1
            top = dot.y() - height / 2
            for x in (dot.x() + edge + 2, dot.x() - edge - width - 2):
                rect = QRectF(x, top, width, height)
                if area.contains(rect) and not any(rect.intersects(other) for other in obstacles):
                    label_hits[channel] = rect
                    obstacles.append(rect.adjusted(-2, 0, 2, 0))
                    break
            else:
                label_hits.clear()
                break
        self.label_hits = label_hits
        for channel, rect in label_hits.items():
            color = (TEXT if channel in self.viewer.selected else
                     MUTED if self.viewer.channel_in_view(channel) else HIDDEN)
            p.setPen(QColor(color))
            p.drawText(rect, Qt.AlignmentFlag.AlignVCenter, str(channel))
        if self.drag_start is not None and self.drag_end is not None:
            box = QRectF(self.drag_start, self.drag_end).normalized()
            p.fillRect(box, _rgba(SELECTION_EDGE, 36))
            p.setPen(QPen(QColor(SELECTION_EDGE), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(box)
        p.restore()
        if visible and not self.label_hits:
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(3, area.bottom(), self.width() - 6, 17), Qt.AlignmentFlag.AlignCenter,
                       "Zoom for labels · Channel numbers lists all")

    def _contact_at(self, point: QPointF) -> tuple[int | None, tuple[int, ...], bool]:
        area = self._contact_area()
        if not area.contains(point):
            return None, (), False
        for channel, rect in self.label_hits.items():
            if rect.contains(point):
                return (channel if self.viewer.channel_in_view(channel) else None), (), False
        if self._hit_tree is None:
            return None, (), False
        xy = (point.x(), point.y())
        distances, indexes = self._hit_tree.query(xy, k=2)
        if distances[0] > 7:
            return None, (), False
        channel = self._point_channels[indexes[0]]
        if not area.contains(self.hits[channel]):
            return None, (), False
        coincident = self.coincident_channels.get(channel)
        if coincident:
            others, _ = self._hit_tree.query(xy, k=len(coincident) + 1)
            if others[-1] - distances[0] < 1.5:
                return None, (), True
            choices = tuple(ch for ch in coincident if self.viewer.channel_in_view(ch))
            return None, choices, False
        if not self.viewer.channel_in_view(channel):
            return None, (), False
        if self.point_spacing[channel] < 3 or distances[1] - distances[0] < 1.5:
            return None, (), True
        return channel, (), False

    def _hit(self, point: QPointF) -> int | None:
        return self._contact_at(point)[0]

    def _show_overlap_menu(self) -> None:
        if self._overlap_request is None or not self.isVisible():
            self._overlap_request = None
            return
        channels, position, modifiers = self._overlap_request
        self._overlap_request = None
        choices = [channel for channel in channels if self.viewer.channel_in_view(channel)]
        if not choices:
            return
        self.overlap_menu.clear()
        self.overlap_menu.addSection("Contacts at this position")
        for channel in choices:
            action = self.overlap_menu.addAction(f"Channel {channel}")
            action.triggered.connect(
                lambda _checked=False, ch=channel: self.viewer.select_channels({ch}, modifiers)
            )
        self.overlap_menu.popup(position.toPoint())

    def reveal_channel(self, channel: int) -> None:
        point = self.hits.get(channel)
        area = self._contact_area()
        if point is not None and not area.adjusted(12, 8, -12, -8).contains(point):
            self.pan += area.center() - point
            self._project_contacts()

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta or not self.groups:
            event.ignore()
            return
        event.accept()
        if self.drag_start is not None or self.pan_start is not None:
            return
        anchor = event.position()
        zoom = max(1.0, min(128.0, self.zoom * 1.2 ** max(-12.0, min(12.0, delta / 120))))
        if zoom == 1.0:
            self.fit_view()
        elif zoom != self.zoom:
            self.pan = anchor - (anchor - self.pan) * (zoom / self.zoom)
            self.zoom = zoom
            QToolTip.hideText()
            self._project_contacts()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._overlap_timer.stop()
        self._overlap_request = None
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            if self.drag_start is None:
                self.pan_start = event.position()
                self.pan_origin = QPointF(self.pan)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                QToolTip.hideText()
            event.accept()
        elif (event.button() == Qt.MouseButton.LeftButton and self.pan_start is None
              and self._contact_area().contains(event.position())):
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.viewer.clear_canvas_click()
            self.drag_start = event.position()
            self.press_time = event.timestamp()
            QToolTip.hideText()
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self.pan_start = None
            self.unsetCursor()
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton or self.drag_start is None:
            return
        if (event.position() - self.drag_start).manhattanLength() >= 5:
            area = QRectF(self.drag_start, event.position()).normalized().intersected(self._contact_area())
            channels = {channel for channel, point in self.hits.items() if area.contains(point)}
            if channels:
                additive = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                self.viewer.crop_probe_selection(channels, additive=additive)
        else:
            channel, choices, _ambiguous = self._contact_at(event.position())
            if channel is not None:
                self.viewer.select_canvas_channel(self, channel, self.drag_start, self.press_time, event)
            elif choices:
                # Allow the existing double-click gesture to clear the crop.
                self._overlap_request = (choices, event.globalPosition(), event.modifiers())
                self._overlap_timer.start(QApplication.doubleClickInterval())
        self.drag_start = self.drag_end = None
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._overlap_timer.stop()
            self._overlap_request = None
            self.drag_start = self.drag_end = None
            self.viewer.clear_canvas_click()
            channel, choices, ambiguous = self._contact_at(event.position())
            if channel is not None:
                self.viewer.toggle_selected_manual_bad(channel)
            elif not choices and not ambiguous:
                self.viewer.clear_channel_crop()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.pan_start is not None:
            self.pan = self.pan_origin + event.position() - self.pan_start
            self._project_contacts()
            return
        if self.drag_start is not None:
            if (event.position() - self.drag_start).manhattanLength() >= 5:
                self.drag_end = event.position()
                self.update()
            return
        channel, choices, ambiguous = self._contact_at(event.position())
        if channel is not None:
            text = self.viewer.channel_tooltip(channel)
        elif choices:
            text = "Contacts share this position. Click to choose a channel."
        elif ambiguous:
            text = "Contacts are too close to select here. Zoom in or use Channel numbers."
        else:
            QToolTip.hideText()
            return
        QToolTip.showText(event.globalPosition().toPoint(), text, self)


class EpochOverview(QWidget):
    """Show the recording timeline and seek the waveform with one click."""

    def __init__(self, viewer: LfpViewer) -> None:
        super().__init__(viewer)
        self.viewer = viewer
        self.segments = self._recording_segments()
        self.setFixedHeight(35)
        self.setMouseTracking(True)
        self.setAccessibleName("Session epochs")

    def _recording_segments(self) -> list[tuple[str, float, float]]:
        from .lfp_detection import verified_edges

        recording = self.viewer.recording
        saved = []
        raw_epochs_verified = (
            recording.source_kind == "DAT"
            and (getattr(recording, "acquisition_clock_verified", False) or recording.filter_edges is not None)
        )
        if (recording.event_timeline_verified and not raw_epochs_verified
                and not recording.path.with_suffix(".lfp_metadata.json").is_file()):
            for index, epoch in enumerate(recording.session_epochs, 1):
                try:
                    start, stop = float(epoch["startTime"]), float(epoch["stopTime"])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(start) and math.isfinite(stop) and 0 <= start < stop <= recording.duration + 1 / recording.rate:
                    saved.append((str(epoch.get("name") or f"Epoch {index}"), start, min(stop, recording.duration)))
        if saved:
            return sorted(saved, key=lambda item: item[1])
        if recording.source_kind == "LFP":
            try:
                edges = verified_edges(recording)
            except (KeyError, TypeError, ValueError, OSError):
                edges = (0, recording.sample_count)
        else:
            edges = recording.filter_edges or tuple(np.r_[0, np.cumsum([chunk.samples for chunk in recording.chunks])])
        names = recording.epoch_names
        return [(names[index] if len(names) == len(edges) - 1 and names[index] else f"Epoch {index + 1}",
                 start / recording.rate, stop / recording.rate)
                for index, (start, stop) in enumerate(zip(edges, edges[1:]))]

    def _bar(self) -> QRectF:
        return QRectF(6, 15, max(1, self.width() - 12), 18)

    def _x(self, time: float) -> float:
        bar = self._bar()
        return bar.x() + bar.width() * time / self.viewer.recording.duration

    def _time(self, point: QPointF) -> float | None:
        bar = self._bar()
        if not bar.contains(point):
            return None
        return min(1.0, max(0.0, (point.x() - bar.left()) / bar.width())) * self.viewer.recording.duration

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        bar = self._bar()
        painter.fillRect(self.rect(), QColor(BACKGROUND))
        painter.setPen(QColor(MUTED))
        painter.drawText(QRectF(6, 0, self.width() - 12, 14), Qt.AlignmentFlag.AlignVCenter, "Session epochs")
        painter.fillRect(bar, QColor(GRID))
        if self.viewer.recording.duration <= 0:
            return
        for index, (name, start, stop) in enumerate(self.segments):
            left, right = self._x(start), self._x(stop)
            rect = QRectF(left, bar.top(), max(1, right - left), bar.height()).intersected(bar)
            painter.fillRect(rect, _rgba(EVENT_COLORS[index % len(EVENT_COLORS)], 220))
            if rect.width() > 20:
                text = painter.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, max(1, int(rect.width() - 8)))
                painter.setPen(QColor(BACKGROUND))
                painter.drawText(rect.adjusted(4, 0, -4, 0), Qt.AlignmentFlag.AlignVCenter, text)
        left, right = self._x(self.viewer.start), self._x(self.viewer.start + self.viewer.span)
        window_width = min(bar.width(), max(3, right - left))
        left = max(bar.left(), min(bar.right() - window_width, left))
        painter.setPen(QPen(QColor(TEXT), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(left, bar.top() + 0.5, window_width, bar.height() - 1))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and (time := self._time(event.position())) is not None:
            self.viewer.set_range(time - self.viewer.span / 2, self.viewer.span)
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        time = self._time(event.position())
        if time is None:
            QToolTip.hideText()
            return
        names = [f"{name} · {start:.3f}–{stop:.3f} s"
                 for name, start, stop in self.segments if start <= time <= stop]
        QToolTip.showText(event.globalPosition().toPoint(), "\n".join(names) or f"{time:.3f} s", self)


class LfpViewer(QWidget):
    tagsChanged = Signal()
    manualBadRequested = Signal(int, bool)

    def __init__(
        self, recording: LfpRecording, parent: QWidget | None = None, *,
        manual_bad: list[int] | None = None,
    ) -> None:
        super().__init__(parent)
        self.recording = recording
        self._detected_lane_indices: dict[str, int] = {}
        self._event_target_chosen = False
        self._initial_swr_selected = False
        self._saved_events_read = None
        self._artifact_stamps = recording.artifact_stamps
        self._artifact_refresh_pending = True
        self._artifact_watcher = QFileSystemWatcher(self)
        self._artifact_watcher.directoryChanged.connect(self._queue_artifact_refresh)
        self._artifact_watcher.fileChanged.connect(self._queue_artifact_refresh)
        self._saved_events_timer = QTimer(self)
        self._saved_events_timer.setInterval(40)
        self._saved_events_timer.timeout.connect(self._finish_saved_events)
        self.sample_count = recording.sample_count
        self._source_stamp = getattr(recording, "signal_source_stamp", None)
        if self._source_stamp is None:
            self._source_stamp = tuple(self._file_stamp(path) for path in recording.source_paths)
        self._source_timer = QElapsedTimer()
        self._source_timer.start()
        self._source_invalid = False
        self.selection_unconfirmed = False
        self.require_verified_paint = False
        self.metadata_stale = False
        self.can_request_manual_bad = False
        self.tags = {role: list(channels) for role, channels in self.recording.source_tags.items()}
        self.tags["Bad"] = sorted(set(manual_bad or ()).intersection(range(recording.count)))
        self.pipeline_manual_bad = set(self.tags["Bad"])
        self.manual_bad_issue: str | None = None
        self.tag_destination = None
        self.tag_copy_stamp = None
        self.local_tags_loaded = False
        self.tag_copy_message = ""
        self.tag_destination_blocked = False
        self.saved_tags = {role: list(channels) for role, channels in self.tags.items()}
        self.saved_protected = self.recording.protected
        self.hidden: set[int] = set()
        self.selected: set[int] = set()
        self.probe_crop: set[int] | None = None
        self.waveform_crop: set[int] | None = None
        self._waveform_restore: _WaveformView | None = None
        self._spacing_before_row_zoom: float | None = None
        self._canvas_click: _CanvasClick | None = None
        self.active_probe: int | None = None
        self.contacts_by_channel = {c.channel: c for c in self.recording.contacts}
        self.group_channels = self._channel_groups()
        self.waveform_channel_order = (
            tuple(channel for members in self.group_channels.values() for channel in members)
            if self.contacts_by_channel else tuple(range(self.recording.count))
        )
        self.probe_by_channel = {
            ch: group[0] for group, channels in self.group_channels.items() for ch in channels
        }
        self.trace_colors: dict[int, str] = {}
        self.channel_palettes: dict[int, str] = {}
        self.palette_overrides: dict[tuple[str, object], str] = {}
        self._palette_keys: list[object] = []
        self.bandpass_sos: np.ndarray | None = None
        self.bandpass_revision = 0
        self.bandpass_padding = self.bandpass_edge = 0
        self.bandpass_error = ""
        self.start = 0.0
        self.max_span = min(self.recording.duration, 60.0, 150_000 / self.recording.rate)
        self.default_span = min(self.max_span, 2.0)
        self.span = self.default_span
        self.spacing = DEFAULT_SPACING
        self.bitmap = False
        self.current_event: tuple[int, float, int] | None = None
        self._keyboard_lane: EventLane | None = None
        self.setObjectName("signalWorkspace")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.controls = self._build_controls()
        self._build_toolbar(layout)
        self.epoch_bar = EpochOverview(self)
        layout.addWidget(self.epoch_bar)
        self._build_time_controls(layout)
        layout.addWidget(self.bandpass_status)
        center = QFrame()
        center.setObjectName("signalSurface")
        center_layout = QHBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 4, 0)
        center_layout.setSpacing(2)
        self.canvas = SignalCanvas(self)
        center_layout.addWidget(self.canvas, 1)
        self.channel_scroll = QScrollBar(Qt.Orientation.Vertical)
        self.channel_scroll.setAccessibleName("Visible channel range")
        self.channel_scroll.valueChanged.connect(self.canvas.update)
        center_layout.addWidget(self.channel_scroll)
        layout.addWidget(center, 1)
        self.probe_panel = self._build_probe()
        self.tags_panel = self._build_tags_panel()

        bottom = QHBoxLayout()
        self.timeline = QScrollBar(Qt.Orientation.Horizontal)
        self.timeline.setAccessibleName("Recording time")
        self.timeline.setRange(0, 100_000)
        self.timeline.valueChanged.connect(self._seek_timeline)
        bottom.addWidget(self.timeline, 1)
        layout.addLayout(bottom)
        if self.recording.notes:
            self.feedback.setText(self.recording.notes[0])
            self.feedback.setToolTip("\n".join(self.recording.notes))
        self.setTabOrder(self.start_control, self.span_control)
        self._bind_shortcuts()
        self._color_mode_changed()
        self.refresh_state()

    @staticmethod
    def _file_stamp(path: Path) -> tuple[int, int, int, int]:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def source_available(self, *, force: bool = False) -> bool:
        if self._source_invalid or self.selection_unconfirmed:
            return False
        if not force and not self._source_timer.hasExpired(1000):
            return True
        self._source_timer.restart()
        try:
            stamp = tuple(self._file_stamp(path) for path in self.recording.source_paths)
        except OSError:
            self.source_unavailable()
            return False
        if stamp != self._source_stamp:
            self.source_unavailable()
        return not self._source_invalid

    def source_unavailable(self) -> None:
        self._source_invalid = True
        self.canvas.waveform_painted = False
        self.canvas.update()
        self.feedback.setText("Recording changed or unavailable. Reload the Basepath preview.")
        self.save_button.setEnabled(False)
        self.save_button.setToolTip("Reopen the recording before saving assignments.")

    def set_selection_unconfirmed(self, unconfirmed: bool) -> None:
        if self.selection_unconfirmed == unconfirmed:
            return
        self.selection_unconfirmed = unconfirmed
        if unconfirmed:
            self.require_verified_paint = True
            self.canvas.waveform_painted = False
            self.canvas._requested_window = self.canvas.cache_key = self.canvas.cached = None
            self.canvas.render_key = None
        self.refresh_state()

    def _button(self, text: str, callback) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(callback)
        return button

    def _build_toolbar(self, layout: QVBoxLayout) -> None:
        toolbar = QHBoxLayout()
        toolbar.setSpacing(5)
        self.controls_button = QToolButton()
        self.controls_button.setText("Display && Events")
        self.controls_button.setProperty("hasPopup", True)
        self.controls_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.controls_button)
        content = QWidgetAction(menu)
        content.setDefaultWidget(self.controls)
        menu.addAction(content)
        self.controls_button.setMenu(menu)
        toolbar.addWidget(QLabel("View"))
        self.view_style = QComboBox()
        self.view_style.addItems(["Trace", "Bitmap"])
        self.view_style.setAccessibleName("Display mode")
        self.view_style.currentIndexChanged.connect(self._set_display)
        toolbar.addWidget(self.view_style)
        toolbar.addWidget(QLabel("Scale"))
        self.scale_control = QDoubleSpinBox()
        self.scale_control.setDecimals(3)
        self.scale_control.setRange(0.05, 20.0)
        self.scale_control.setValue(1.0)
        self.scale_control.setSingleStep(0.1)
        self.scale_control.setAccessibleName("Trace scale multiplier")
        self.scale_control.setToolTip("Trace gain. Waveforms may overlap at higher gain or tighter spacing.")
        self.scale_control.setKeyboardTracking(False)
        self.scale_control.valueChanged.connect(self._set_gain_scale)
        toolbar.addWidget(self.scale_control)
        toolbar.addWidget(QLabel("Spacing"))
        self.spacing_control = QDoubleSpinBox()
        self.spacing_control.setDecimals(4)
        self.spacing_control.setRange(0.0001, MAX_SPACING_RATIO)
        self.spacing_control.setSingleStep(0.1)
        self.spacing_control.setValue(1.0)
        self.spacing_control.setSuffix("×")
        self.spacing_control.setAccessibleName("Channel spacing multiplier")
        self.spacing_control.setToolTip("Channel center spacing. 1× is 10 pixels.")
        self.spacing_control.valueChanged.connect(self._set_spacing_ratio)
        toolbar.addWidget(self.spacing_control)
        toolbar.addStretch(1)
        toolbar.addWidget(self.controls_button)
        layout.addLayout(toolbar)

    def _build_time_controls(self, layout: QVBoxLayout) -> None:
        time_row = QHBoxLayout()
        time_row.setSpacing(6)
        self.start_control = QDoubleSpinBox()
        self.span_control = QDoubleSpinBox()
        for name, box in (("Start", self.start_control), ("Duration", self.span_control)):
            box.setDecimals(6)
            box.setSuffix(" s")
            box.setKeyboardTracking(False)
            box.setAccessibleName(f"Window {name.lower()} in seconds")
            time_row.addWidget(QLabel(name))
            time_row.addWidget(box)
        self.start_control.setRange(0, self.recording.duration)
        self.span_control.setRange(min(self.max_span, 1 / self.recording.rate), self.max_span)
        self.start_control.valueChanged.connect(lambda start: self.set_range(start, self.span))
        self.span_control.valueChanged.connect(lambda span: self.set_range(self.start, span))
        time_row.addStretch(1)
        time_row.addWidget(QLabel("Time"))
        self.cursor_time_label = QLabel("—")
        self.cursor_time_label.setObjectName("hintLabel")
        self.cursor_time_label.setMinimumWidth(
            self.cursor_time_label.fontMetrics().horizontalAdvance(f"{self.recording.duration:.3f} s") + 4
        )
        self.cursor_time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.cursor_time_label.setAccessibleName("Time under cursor in seconds")
        time_row.addWidget(self.cursor_time_label)
        layout.addLayout(time_row)

    def _build_bandpass_controls(self, layout: QVBoxLayout) -> None:
        row = QHBoxLayout()
        row.setSpacing(5)
        self.bandpass_enabled = QCheckBox("Bandpass")
        self.bandpass_enabled.setToolTip("Filter the displayed DAT or LFP only")
        row.addWidget(self.bandpass_enabled)
        nyquist = self.recording.rate / 2
        self.bandpass_low = QDoubleSpinBox()
        self.bandpass_high = QDoubleSpinBox()
        for label, box, value in (
            ("Low", self.bandpass_low, min(500.0, 0.2 * nyquist)),
            ("High", self.bandpass_high, min(6000.0, 0.8 * nyquist)),
        ):
            box.setDecimals(3)
            box.setRange(0, 1_000_000)
            box.setKeyboardTracking(False)
            box.setValue(value)
            box.setSuffix(" Hz")
            box.setAccessibleName(f"Bandpass {label.lower()} cutoff in Hz")
            box.setEnabled(False)
            row.addWidget(QLabel(label))
            row.addWidget(box)
            box.valueChanged.connect(self._bandpass_changed)
        row.addStretch(1)
        layout.addLayout(row)
        self.bandpass_status = QLabel()
        self.bandpass_status.setObjectName("hintLabel")
        self.bandpass_status.setWordWrap(True)
        self.bandpass_status.setVisible(False)
        self.bandpass_enabled.toggled.connect(self._bandpass_changed)

    def _bandpass_changed(self, *_args) -> None:
        enabled = self.bandpass_enabled.isChecked()
        self.bandpass_low.setEnabled(enabled)
        self.bandpass_high.setEnabled(enabled)
        self.bandpass_revision += 1
        self.bandpass_sos = None
        self.bandpass_error = ""
        if enabled:
            low, high = self.bandpass_low.value(), self.bandpass_high.value()
            rate = self.recording.rate
            if not 0 < low < high < rate / 2:
                self.bandpass_error = f"Use 0 < low < high < {rate / 2:g} Hz for this recording."
            else:
                try:
                    sos = signal.butter(3, (low, high), btype="bandpass", fs=rate, output="sos")
                except (ValueError, FloatingPointError):
                    self.bandpass_error = "Unable to design this bandpass. Choose a wider range inside the limits."
                else:
                    self.bandpass_sos = sos
                    zeros = min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0))
                    self.bandpass_edge = 3 * (2 * len(sos) + 1 - zeros)
                    # Keep several low-cutoff periods around the view, within a bounded read budget.
                    self.bandpass_padding = min(150_000, max(3 * self.bandpass_edge, math.ceil(3 * rate / low)))
        issue = self.recording.display_filter_boundary_error() if enabled and not self.bandpass_error else None
        self.set_bandpass_window_status(
            f"Unavailable · showing unfiltered data. {issue}" if issue else self.bandpass_error
        )
        self.canvas.update()

    def set_bandpass_window_status(self, detail: str) -> None:
        enabled = self.bandpass_enabled.isChecked()
        if enabled:
            self.bandpass_status.setText(f"Bandpass · {detail}" if detail else "Bandpass on · display only")
        self.bandpass_status.setVisible(enabled)

    @staticmethod
    def filter_epoch_window(values: np.ndarray, sos: np.ndarray, max_edge: int) -> np.ndarray:
        if len(values) < 2:
            raise _DisplayFilterError("This window has an epoch too short to filter. Pan or turn Bandpass off.")
        output = np.empty(values.shape, dtype=np.float32)
        edge = min(max_edge, len(values) - 1)
        try:
            for first in range(0, values.shape[1], 12):
                stop = min(first + 12, values.shape[1])
                filtered = signal.sosfiltfilt(sos, values[:, first:stop], axis=0, padlen=edge)
                if not np.isfinite(filtered).all() or np.max(np.abs(filtered)) > np.finfo(np.float32).max:
                    raise _DisplayFilterError("The filter produced non-finite values. Adjust the cutoffs.")
                output[:, first:stop] = filtered
        except (ValueError, FloatingPointError) as exc:
            if isinstance(exc, _DisplayFilterError):
                raise
            raise _DisplayFilterError("Bandpass could not filter this window. Adjust the cutoffs or pan.") from exc
        return output

    def _build_controls(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("inspectorPanel")
        panel.setMinimumWidth(245)
        box = QVBoxLayout(panel)
        self._build_bandpass_controls(box)
        title = QLabel("Events")
        title.setObjectName("sectionTitle")
        box.addWidget(title)
        nav_row = QHBoxLayout()
        nav_row.addWidget(self._button("←", lambda: self.navigate(-1)))
        nav_row.addWidget(self._button("→", lambda: self.navigate(1)))
        self.mode = QComboBox()
        self.mode.addItems(["Pan 25%", "Jump to event"])
        self.mode.setAccessibleName("Navigation mode")
        nav_row.addWidget(self.mode, 1)
        self.mode.activated.connect(lambda _index: self.select_event_lane(None))
        box.addLayout(nav_row)
        self.event_target = QComboBox()
        self.event_target.setAccessibleName("Event type to navigate")
        self.lane_checks = QListWidget()
        self.lane_checks.setAccessibleName("Visible event lanes")
        self.lane_checks.setMaximumHeight(130)
        for i, lane in enumerate(self.recording.lanes):
            self.event_target.addItem(lane.name, i)
            item = QListWidgetItem(lane.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if lane.name == "SWR" or lane.artifact
                               else Qt.CheckState.Unchecked)
            self.lane_checks.addItem(item)
        self.lane_checks.itemChanged.connect(self._lane_change)
        if not self.recording.lanes:
            self.event_target.addItem("No saved events")
            self.event_target.setEnabled(False)
        else:
            for i, lane in enumerate(self.recording.lanes):
                if lane.name == "SWR":
                    self.event_target.setCurrentIndex(i)
                    break
        self.event_target.currentIndexChanged.connect(self._clear_current_event)
        self.event_target.activated.connect(self._event_target_activated)
        box.addWidget(self.event_target)
        box.addWidget(self.lane_checks)
        self.lane_limit_label = QLabel()
        self.lane_limit_label.setWordWrap(True)
        box.addWidget(self.lane_limit_label)
        self.overlay = QCheckBox("Overlay events on signal")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(self._lane_change)
        box.addWidget(self.overlay)
        self.overlap_only = QCheckBox("Jump only to artifact overlaps")
        self.overlap_only.setToolTip("Filter event navigation by intersection with saved artifact intervals.")
        self.overlap_only.toggled.connect(self._clear_current_event)
        box.addWidget(self.overlap_only)
        box.addStretch(1)
        view_actions = QHBoxLayout()
        self.hide_button = self._button("Hide selected", self.hide_selected)
        self.show_all_button = self._button("Show all channels", self.show_all)
        view_actions.addWidget(self.hide_button)
        view_actions.addWidget(self.show_all_button)
        box.addLayout(view_actions)
        box.addWidget(self._button("Save screenshot…", self.save_screenshot))
        self.feedback = QLabel()
        self.feedback.setObjectName("hintLabel")
        self.feedback.setWordWrap(True)
        box.addWidget(self.feedback)
        hint = QLabel("Drag to zoom time or channels. Double-click restores the prior view.\n"
                      "Ctrl+wheel zooms time · Shift+wheel changes spacing")
        hint.setWordWrap(True)
        box.addWidget(hint)
        return panel

    def _build_probe(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("inspectorPanel")
        box = QVBoxLayout(panel)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(5)
        map_header = QHBoxLayout()
        label = QLabel("Channel Groups")
        label.setObjectName("sectionTitle")
        map_header.addWidget(label, 1)
        self.probe_selector = QComboBox()
        self.probe_selector.setAccessibleName("Display probe")
        self.probe_selector.addItem("All probes", None)
        for probe in sorted({probe for probe in self.probe_by_channel.values() if probe is not None}):
            self.probe_selector.addItem(f"Probe {probe}", probe)
        self.probe_selector.setVisible(self.probe_selector.count() > 1)
        self.probe_selector.currentIndexChanged.connect(self._probe_filter_changed)
        map_header.addWidget(self.probe_selector)
        box.addLayout(map_header)
        self.map_status = label
        self.probe = ProbeCanvas(self)
        self.channel_groups = ChannelGroupsCanvas(self)
        self.group_scroll = QScrollArea()
        self.group_scroll.setObjectName("probeScroll")
        self.group_scroll.setWidgetResizable(True)
        self.group_scroll.setMinimumHeight(108)
        self.group_scroll.setWidget(self.channel_groups)
        self.channel_tabs = QTabWidget()
        self.channel_tabs.addTab(self.group_scroll, "Channel numbers")
        self.channel_tabs.addTab(self.probe, "Geometry")
        self.channel_tabs.setTabToolTip(0, "Show every channel number for the current probe selection.")
        self.channel_tabs.setTabToolTip(1, "Show physical contacts. Click to identify a channel.")
        self.channel_tabs.setTabEnabled(1, bool(self.recording.contacts))
        self.channel_tabs.setCurrentIndex(1 if self.recording.contacts else 0)
        self.geometry_fit = QToolButton()
        self.geometry_fit.setText("Fit")
        self.geometry_fit.setToolTip("Fit all contacts in the current probe view")
        self.geometry_fit.clicked.connect(self.probe.fit_view)
        self.channel_tabs.setCornerWidget(self.geometry_fit)
        self.geometry_fit.setVisible(self.channel_tabs.currentWidget() is self.probe)
        self.channel_tabs.currentChanged.connect(
            lambda _index: self.geometry_fit.setVisible(self.channel_tabs.currentWidget() is self.probe)
        )
        self.channel_tabs.currentChanged.connect(self._channel_numbers_tab_changed)
        box.addWidget(self.channel_tabs, 1)
        legend = QLabel("0-based · Ctrl/Shift-click to select")
        self.channel_scope_label = legend
        geometry_hint = QLabel("Wheel to zoom · right drag to pan · left drag to crop")
        geometry_hint.setObjectName("hintLabel")
        geometry_hint.setWordWrap(True)
        geometry_hint.setVisible(self.channel_tabs.currentWidget() is self.probe)
        self.channel_tabs.currentChanged.connect(
            lambda _index: geometry_hint.setVisible(self.channel_tabs.currentWidget() is self.probe)
        )
        legend.setObjectName("hintLabel")
        legend.setWordWrap(True)
        geometry_hint.setToolTip("Right or middle drag pans. Double-click empty space to fit and clear the channel crop. "
                                 "Double-click a selected contact to toggle manual Bad.")
        legend.setToolTip(
                          "Circle and diamond distinguish lower and higher Z at the same XY. "
                          "Gray contacts are Bad. Pale outlines mark tagged channels.")
        box.addWidget(legend)
        box.addWidget(geometry_hint)
        self.selection_label = QLabel()
        self.selection_label.setWordWrap(True)
        box.addWidget(self.selection_label)
        self.colors_button = QToolButton()
        self.colors_button.setText("Colors")
        self.colors_button.setProperty("hasPopup", True)
        self.colors_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        color_menu = QMenu(self.colors_button)
        color_action = QWidgetAction(color_menu)
        colors_panel = QFrame()
        colors_panel.setObjectName("inspectorPanel")
        color_layout = QVBoxLayout(colors_panel)
        color_action.setDefaultWidget(colors_panel)
        color_menu.addAction(color_action)
        self.colors_button.setMenu(color_menu)
        color_row = QHBoxLayout()
        color_row.addStretch(1)
        color_row.addWidget(self.colors_button)
        box.addLayout(color_row)

        palette_form = QFormLayout()
        palette_form.setSpacing(4)
        self.color_map = QComboBox()
        self.color_map.addItems(PALETTES)
        self.color_map.setCurrentText("summer")
        self.color_map.setAccessibleName("Waveform color map")
        self.color_map.setToolTip("Palette for traces, contact dots, and bitmap amplitudes.")
        self.color_map.currentTextChanged.connect(self._refresh_colors)
        palette_form.addRow("Color map", self.color_map)
        self.color_mode = QComboBox()
        self.color_mode.addItems(["all", "per group", "per region", "per probe", "per shank"])
        self.color_mode.setAccessibleName("Waveform color mode")
        self.color_mode.currentTextChanged.connect(self._color_mode_changed)
        palette_form.addRow("Color mode", self.color_mode)
        color_layout.addLayout(palette_form)
        self.partition_palette_row = QWidget()
        partition_layout = QHBoxLayout(self.partition_palette_row)
        partition_layout.setContentsMargins(0, 0, 0, 0)
        self.color_partition = QComboBox()
        self.color_partition.setAccessibleName("Channel color partition")
        self.color_partition.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.color_partition.setMinimumContentsLength(8)
        self.color_partition.currentIndexChanged.connect(self._sync_partition_palette)
        self.partition_color_map = QComboBox()
        self.partition_color_map.addItem("Use color map", None)
        for name in PALETTES:
            self.partition_color_map.addItem(name, name)
        self.partition_color_map.setAccessibleName("Palette for selected channel partition")
        self.partition_color_map.currentIndexChanged.connect(self._partition_palette_changed)
        partition_layout.addWidget(self.color_partition, 1)
        partition_layout.addWidget(self.partition_color_map, 1)
        color_layout.addWidget(self.partition_palette_row)
        # Keep the QWidgetAction's size stable while its menu is open. Qt can
        # otherwise compress the original rows when the partition row appears.
        for combo in (self.color_map, self.color_mode, self.color_partition, self.partition_color_map):
            combo.setMinimumHeight(max(28, combo.sizeHint().height()))
        colors_panel.setMinimumSize(colors_panel.sizeHint())
        return panel

    def _build_tags_panel(self) -> QWidget:
        tags_panel = QGroupBox("Channel Tags")
        tags_box = QVBoxLayout(tags_panel)
        tags_box.setContentsMargins(8, 8, 8, 8)
        tags_box.setSpacing(4)
        self.tags_selection_label = QLabel()
        self.tags_selection_label.setWordWrap(True)
        self.tags_selection_label.setToolTip("Choose contacts in the signal or channel map to assign roles.")
        tags_box.addWidget(self.tags_selection_label)
        self.assignment_state = QLabel("Unsaved assignments")
        self.assignment_state.setObjectName("hintLabel")
        tags_box.addWidget(self.assignment_state)
        self.conflict_label = QLabel("Incompatible roles. Hover for channels.")
        self.conflict_label.setWordWrap(True)
        tags_box.addWidget(self.conflict_label)
        instructions = QLabel("0-based IDs. Select a channel, then click a role. Click again to clear.")
        instructions.setWordWrap(True)
        instructions.setObjectName("hintLabel")
        tags_box.addWidget(instructions)
        self.role_buttons = {}
        self.role_values = {}
        self.tags_selection_label.setAccessibleName("Selected channels for tag assignment")
        tags_grid = QGridLayout()
        tags_grid.setSpacing(4)
        tags_grid.setColumnStretch(1, 1)
        role_order = ("Ripple", "SharpWave", "RippleNoise", "Theta", "SlowWave",
                      "DentateSpike", "DentateMolecular")
        for row, role in enumerate(role_order):
            label = {"RippleNoise": "Ripple noise (optional)", "SlowWave": "Delta",
                     "DentateMolecular": "Molecular"}.get(role, ROLE_LABELS[role])
            button = self._button(label, lambda checked, value=role: self.toggle_role(value))
            button.setCheckable(True)
            self.role_buttons[role] = button
            value = QLabel()
            value.setWordWrap(True)
            self.role_values[role] = value
            tags_grid.addWidget(button, row, 0)
            tags_grid.addWidget(value, row, 1)
        tags_box.addLayout(tags_grid)
        tools = QToolButton()
        tools.setText("Tag files")
        tools.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        actions = QMenu(tools)
        self.load_tags_button = actions.addAction("Import channel tags…", self.open_assignments)
        self.save_button = actions.addAction("Export channel tags…", self.save_assignments)
        self.discard_tags_action = actions.addAction("Discard tag edits", self.discard_tag_edits)
        tools.setMenu(actions)
        tags_box.addWidget(tools, 0, Qt.AlignmentFlag.AlignLeft)
        self.copy_status = QLabel()
        self.copy_status.setObjectName("hintLabel")
        self.copy_status.setWordWrap(True)
        tags_box.addWidget(self.copy_status)
        return tags_panel

    def _visible_selection(self) -> set[int]:
        return {channel for channel in self.selected if self.channel_in_view(channel)}

    def _bind_shortcuts(self) -> None:
        self._shortcuts = []
        for key, action in (
            ("Left", lambda: self.navigate(-1)), ("Right", lambda: self.navigate(1)),
            ("Up", lambda: self._step_channel(-1)),
            ("Down", lambda: self._step_channel(1)),
            ("Ctrl+End", lambda: self.set_range(self.recording.duration - self.span, self.span)),
            ("Ctrl+I", lambda: self.scale_gain(1.25)), ("Ctrl+D", lambda: self.scale_gain(1 / 1.25)),
            ("Ctrl+[", lambda: self.scale_spacing(1 / 1.15)), ("Ctrl+]", lambda: self.scale_spacing(1.15)),
            ("Ctrl+S", self.save_screenshot),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setEnabled(False)
            shortcut.activated.connect(action)
            self._shortcuts.append(shortcut)

    def _step_channel(self, direction: int) -> None:
        channels = self.available_channels()
        if not channels:
            return
        selected = [index for index, channel in enumerate(channels) if channel in self.selected]
        if selected:
            target = (min(selected) if direction < 0 else max(selected)) + direction
        else:
            target = self.channel_scroll.value()
        self.select_channel(channels[max(0, min(len(channels) - 1, target))])

    def update_shortcut_scope(self, focused: QWidget | None) -> None:
        active = (
            self.isVisible() and focused is not None
            and (focused in (self, self.probe_panel) or self.isAncestorOf(focused)
                 or self.probe_panel.isAncestorOf(focused) or self.tags_panel.isAncestorOf(focused))
            and not isinstance(focused, (QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit, QListWidget))
        )
        for shortcut in self._shortcuts:
            shortcut.setEnabled(active)

    def _set_display(self, index: int) -> None:
        self.bitmap = index == 1
        self.canvas.update()

    def available_channels(self) -> list[int]:
        return [ch for ch in self.waveform_channel_order if self.channel_in_view(ch)]

    def channel_in_view(self, channel: int) -> bool:
        return (
            self._in_probe_scope(channel)
            and (self.probe_crop is None or channel in self.probe_crop)
            and (self.waveform_crop is None or channel in self.waveform_crop)
        )

    def _in_probe_scope(self, channel: int) -> bool:
        return channel not in self.hidden and (self.active_probe is None or self.probe_by_channel[channel] == self.active_probe)

    def _probe_filter_changed(self, _index: int) -> None:
        self.active_probe = self.probe_selector.currentData()
        self.probe_crop = self.waveform_crop = self._waveform_restore = None
        self.clear_canvas_click()
        if self._spacing_before_row_zoom is not None:
            self.spacing = self._spacing_before_row_zoom
            self._spacing_before_row_zoom = None
        self.selected.intersection_update(self.available_channels())
        self.channel_groups.update_groups()
        self.probe.update_geometry()
        if self.color_mode.currentText() in {"per probe", "per shank"}:
            self._color_mode_changed()
        self.refresh_state()
        self.channel_scroll.setValue(0)

    def crop_probe_selection(self, channels: set[int], *, additive: bool) -> None:
        scoped = {ch for ch in channels if self._in_probe_scope(ch)
                  and (self.waveform_crop is None or ch in self.waveform_crop)
                  and (additive or self.probe_crop is None or ch in self.probe_crop)}
        if not scoped:
            return
        self.probe_crop = (self.probe_crop or set()) | scoped if additive else scoped
        self.selected.intersection_update(self.available_channels())
        self.refresh_state()
        self.channel_scroll.setValue(0)

    def clear_probe_crop(self) -> None:
        self.probe_crop = None
        self.refresh_state()
        self.channel_scroll.setValue(0)

    def clear_channel_crop(self) -> None:
        self.probe_crop = self.waveform_crop = self._waveform_restore = None
        if self._spacing_before_row_zoom is not None:
            self.spacing = self._spacing_before_row_zoom
            self._spacing_before_row_zoom = None
        self.probe.fit_view()
        self.refresh_state()
        self.channel_scroll.setValue(0)

    def display_channels(self) -> list[int]:
        offset = self.channel_scroll.value()
        return self.available_channels()[offset:offset + self._channel_page_size()]

    def _channel_page_size(self) -> int:
        return max(1, math.floor(self.signal_height() / self.spacing + 1e-9))

    def signal_height(self) -> int:
        lanes = len(self.enabled_lanes())
        room = self.canvas.height() - FOOTER if hasattr(self, "canvas") else 450
        return max(self.spacing, room - lanes * 19)

    def start_saved_events(self) -> None:
        recording = self.recording
        if (not recording.event_timeline_verified or self._saved_events_read is not None
                or self.metadata_stale or self._source_invalid or self.selection_unconfirmed):
            return
        if not self._artifact_watcher.directories():
            self._artifact_watcher.addPath(str(recording.event_directory()))
        session = recording.deferred_event_session
        if session is not None:
            self._saved_events_read = start_background_read(lambda: recording.read_deferred_events(session))
        elif self._artifact_refresh_pending:
            self._artifact_refresh_pending = False
            stamps = self._artifact_stamps
            self._saved_events_read = start_background_read(lambda: recording.read_artifact_updates(stamps))
        else:
            return
        self._saved_events_timer.start()

    def _queue_artifact_refresh(self, _path: str) -> None:
        self._artifact_refresh_pending = True
        self.start_saved_events()

    def _finish_saved_events(self) -> None:
        future = self._saved_events_read
        if future is None or not future.done():
            return
        self._saved_events_timer.stop()
        self._saved_events_read = None
        if self.metadata_stale or self._source_invalid or self.selection_unconfirmed:
            return
        initial_read = self.recording.deferred_event_session is not None
        self.recording.deferred_event_session = None
        try:
            if initial_read:
                lanes, notes, self._artifact_stamps = future.result()
                for lane in lanes:
                    self._append_event_lane(lane, checked=lane.name == "SWR" or lane.artifact)
            else:
                self._artifact_stamps, updates, notes = future.result()
                watched = set(self._artifact_watcher.files())
                new_files = [str(path) for path, stamp in self._artifact_stamps.items()
                             if stamp is not None and str(path) not in watched]
                if new_files:
                    self._artifact_watcher.addPaths(new_files)
                if updates:
                    checks = {
                        (lane.source_path, lane.name): self.lane_checks.item(index).checkState()
                        for index, lane in enumerate(self.recording.lanes) if lane.source_path in updates
                    }
                    self.remove_detected_events(set(), paths=set(updates))
                    for lanes in updates.values():
                        for lane in lanes:
                            checked = checks.get((lane.source_path, lane.name), Qt.CheckState.Checked)
                            self._append_event_lane(lane, checked=checked == Qt.CheckState.Checked)
            self.recording.notes.extend(notes)
            if notes:
                self.feedback.setToolTip("\n".join(self.recording.notes))
            self.update_channel_scroll()
            self.canvas.update()
        except Exception as exc:
            if not initial_read:
                paths = {lane.source_path for lane in self.recording.lanes if lane.artifact and lane.source_path}
                self.remove_detected_events(set(), paths=paths)
                self._artifact_stamps = {}
            self.feedback.setText(str(exc))
        self.start_saved_events()

    def _append_event_lane(self, lane: EventLane, *, checked: bool) -> tuple[int, QListWidgetItem]:
        index = len(self.recording.lanes)
        self.recording.lanes.append(lane)
        with QSignalBlocker(self.event_target), QSignalBlocker(self.lane_checks):
            if not self.event_target.isEnabled():
                self.event_target.clear()
                self.event_target.setEnabled(True)
            self.event_target.addItem(lane.name, index)
            item = QListWidgetItem(lane.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.lane_checks.addItem(item)
        return index, item

    @staticmethod
    def read_detected_event_lane(path: Path, target: str, duration: float, payload: dict) -> EventLane:
        from .lfp_detection import TARGETS

        _, _, _, color = TARGETS[target]
        stamps = _interval_rows(payload.get("timestamps", []))
        peaks = np.asarray(payload.get("peaks", []), dtype=float).reshape(-1)
        finite_peaks = peaks[np.isfinite(peaks)]
        if (not np.isfinite(stamps).all() or np.any(stamps[:, 0] < 0)
                or np.any(stamps[:, 1] > duration + 1e-9) or np.any(stamps[:, 0] > stamps[:, 1])
                or np.any(finite_peaks < 0) or np.any(finite_peaks > duration + 1e-9)):
            raise ValueError(f"Invalid event timing in {path.name}.")
        order = np.argsort(stamps[:, 0], kind="stable")
        paired = None
        extras = finite_peaks
        if len(stamps) == len(peaks):
            in_interval = np.isfinite(peaks) & (peaks >= stamps[:, 0]) & (peaks <= stamps[:, 1])
            paired = np.where(in_interval, peaks, np.nan)[order]
            extras = peaks[np.isfinite(peaks) & ~in_interval]
        name = {"Ripple": "SWR", "SlowWave": "Delta", "DentateSpike": "Dentate", "Theta": "Theta"}[target]
        return EventLane(name, EVENT_COLORS[color], stamps[order], np.sort(finite_peaks),
                         paired_peaks=paired, unpaired_peaks=extras, source_path=path.resolve())

    def add_detected_event_lane(self, target: str, lane: EventLane, *, focus: bool = True) -> None:
        from .lfp_detection import TARGETS

        label = TARGETS[target][0]
        index = self._detected_lane_indices.get(target)
        if index is None:
            index = next((i for i, current in enumerate(self.recording.lanes)
                          if current.source_path == lane.source_path), None)
        if index is None:
            index, item = self._append_event_lane(lane, checked=True)
        else:
            if self.recording.lanes[index] is self._keyboard_lane:
                self.select_event_lane(None)
            self.recording.lanes[index] = lane
            item = self.lane_checks.item(index)
            item.setText(lane.name)
            self.event_target.setItemText(index, lane.name)
            item.setCheckState(Qt.CheckState.Checked)
        self._detected_lane_indices[target] = index
        source_tip = f"{label} result\n{lane.source_path}"
        item.setToolTip(source_tip)
        self.event_target.setItemData(index, source_tip, Qt.ItemDataRole.ToolTipRole)
        initial_swr = target == "Ripple" and not self._initial_swr_selected
        if target == "Ripple":
            self._initial_swr_selected = True
        if focus or (initial_swr and not self._event_target_chosen):
            self.event_target.setCurrentIndex(index)
        if self.event_target.currentData() == index:
            self._clear_current_event()
        else:
            self.update_channel_scroll()
            self.canvas.update()

    def remove_detected_events(self, targets: set[str] | None = None, *, paths: set[Path] | None = None) -> None:
        indices = {index for target, index in self._detected_lane_indices.items()
                   if targets is None or target in targets}
        if paths:
            indices.update(index for index, lane in enumerate(self.recording.lanes) if lane.source_path in paths)
        if not indices:
            return
        if any(self.recording.lanes[index] is self._keyboard_lane for index in indices):
            self.select_event_lane(None)
        with QSignalBlocker(self.event_target), QSignalBlocker(self.lane_checks):
            for index in sorted(indices, reverse=True):
                del self.recording.lanes[index]
                self.event_target.removeItem(index)
                self.lane_checks.takeItem(index)
            for index in range(self.event_target.count()):
                self.event_target.setItemData(index, index)
            self.event_target.setEnabled(bool(self.recording.lanes))
            if not self.recording.lanes:
                self.event_target.addItem("No saved events")
        self._detected_lane_indices = {
            target: index - sum(previous < index for previous in indices)
            for target, index in self._detected_lane_indices.items() if index not in indices
        }
        self._clear_current_event()

    def enabled_lanes(self) -> list[tuple[int, object]]:
        # Keep the chosen lane visible when there is room for only some checked lanes.
        room = self.canvas.height() if hasattr(self, "canvas") else 450
        limit = max(0, (room - FOOTER - 115) // 19)
        checked = [(i, lane) for i, lane in enumerate(self.recording.lanes)
                   if self.lane_checks.item(i).checkState() == Qt.CheckState.Checked]
        target = self.event_target.currentData()
        if self._keyboard_lane is not None:
            target = next((i for i, lane in checked if lane is self._keyboard_lane), target)
        checked.sort(key=lambda entry: entry[0] != target)
        return sorted(checked[:limit], key=lambda entry: entry[0])

    def trace_masks(self, enabled=None) -> tuple[EventLane, ...]:
        if self.bitmap or not self.overlay.isChecked():
            return ()
        lanes = self.enabled_lanes() if enabled is None else enabled
        return tuple(lane for _, lane in lanes if lane.artifact and lane.artifact_channels)

    def update_channel_scroll(self) -> None:
        if not hasattr(self, "channel_scroll"):
            return
        available = self.available_channels()
        count = len(available)
        with QSignalBlocker(self.spacing_control):
            self.spacing_control.setValue(self.spacing / DEFAULT_SPACING)
        page = self._channel_page_size()
        # Keep the live top channel when a lane or resize changes the page size.
        offset = min(self.channel_scroll.value(), count - 1)
        self.channel_scroll.setRange(0, max(0, count - page, offset))
        self.channel_scroll.setPageStep(page)
        checked = sum(
            self.lane_checks.item(i).checkState() == Qt.CheckState.Checked
            for i in range(self.lane_checks.count())
        )
        visible = len(self.enabled_lanes())
        self.lane_limit_label.setVisible(checked > visible)
        self.lane_limit_label.setText(f"{visible} of {checked} checked lanes fit. Uncheck lanes to show others.")

    def _seek_timeline(self, value: int) -> None:
        self.set_range((self.recording.duration - self.span) * value / 100_000, self.span)

    def set_range(self, start: float, span: float, *, keep_event: bool = False) -> None:
        self.span = min(self.max_span, max(min(self.max_span, 1 / self.recording.rate), span))
        self.start = max(0, min(start, self.recording.duration - self.span))
        if not keep_event:
            self.current_event = None
        self.refresh_time()

    def zoom_time(self, factor: float, anchor: float | None = None) -> None:
        anchor = self.start + self.span / 2 if anchor is None else anchor
        fraction = (anchor - self.start) / self.span
        span = min(self.max_span, max(min(self.max_span, 1 / self.recording.rate), self.span / factor))
        self.set_range(anchor - span * fraction, span)

    def reset_zoom(self, midpoint: float) -> None:
        previous = self._waveform_restore
        if previous is None:
            self.set_range(midpoint - self.default_span / 2, self.default_span)
            return
        self._waveform_restore = None
        self._spacing_before_row_zoom = None
        self.waveform_crop = previous.channels
        self.spacing = previous.spacing
        self.current_event = previous.event
        self.set_range(previous.start, previous.span, keep_event=True)
        self.refresh_state()
        self.channel_scroll.setValue(previous.scroll)

    def zoom_waveform_selection(self, times: tuple[float, float] | None, channels: set[int] | None) -> None:
        if channels == set() or (times is None and channels is None):
            return
        if times is not None and times[0] >= times[1]:
            times = None
            if channels is None:
                return
        if self._waveform_restore is None:
            self._waveform_restore = _WaveformView(
                self.start, self.span, self.waveform_crop, self.channel_scroll.value(), self.spacing, self.current_event,
            )
        if times is not None:
            self.set_range(times[0], times[1] - times[0])
        if channels is not None:
            self.waveform_crop = channels
            spacing = min(MAX_SPACING_RATIO * DEFAULT_SPACING, self.signal_height() / len(channels))
            if spacing > self.spacing:
                if self._spacing_before_row_zoom is None:
                    self._spacing_before_row_zoom = self.spacing
                self.spacing = spacing
            self.selected.intersection_update(self.available_channels())
            self.refresh_state()
            self.channel_scroll.setValue(0)

    def scale_gain(self, factor: float) -> None:
        self.scale_control.setValue(self.scale_control.value() * factor)

    def _set_gain_scale(self, _scale: float) -> None:
        self.canvas.update()

    def scale_spacing(self, factor: float) -> None:
        self.spacing_control.setValue(self.spacing_control.value() * factor)

    def _set_spacing_ratio(self, ratio: float) -> None:
        self._spacing_before_row_zoom = None
        self.spacing = ratio * DEFAULT_SPACING
        self.refresh_time()

    def refresh_time(self) -> None:
        self.update_channel_scroll()
        with QSignalBlocker(self.start_control), QSignalBlocker(self.span_control), QSignalBlocker(self.timeline):
            self.start_control.setValue(self.start)
            self.span_control.setValue(self.span)
            travel = self.recording.duration - self.span
            self.timeline.setEnabled(travel > 0)
            self.timeline.setValue(round(100_000 * self.start / travel) if travel > 0 else 0)
            self.timeline.setPageStep(max(1, round(100_000 * self.span / self.recording.duration)))
        self.update_cursor_time()
        self.epoch_bar.update()
        self.canvas.update()

    def update_cursor_time(self) -> None:
        cursor = self.canvas.cursor
        time = f"{self.canvas._time(cursor.x()):.3f} s" if cursor is not None and self.canvas.plot_rect().contains(cursor) else "—"
        self.cursor_time_label.setText(time)

    def _lane_change(self, *_args) -> None:
        if self._keyboard_lane is not None and not any(
            lane is self._keyboard_lane for _, lane in self.enabled_lanes()
        ):
            self._keyboard_lane = None
            self.current_event = None
        self.update_channel_scroll()
        self.canvas.update()

    def _event_target_activated(self, _index: int) -> None:
        self.select_event_lane(None)
        self._event_target_chosen = True

    def select_event_lane(self, index: int | None, *, toggle: bool = True) -> None:
        lane = self.recording.lanes[index] if index is not None else None
        if toggle and lane is self._keyboard_lane:
            lane = None
        if lane is self._keyboard_lane:
            return
        self._keyboard_lane = lane
        self._clear_current_event()
        if lane is not None:
            self.feedback.setText(f"{lane.name} · Left/Right to navigate")

    def _clear_current_event(self, *_args) -> None:
        self.current_event = None
        if self._waveform_restore is not None:
            self._waveform_restore.event = None
        self._lane_change()

    def _event_times(self, index: int) -> np.ndarray:
        all_lanes = self.recording.lanes
        anchors, intervals = all_lanes[index].anchors()
        valid = (anchors >= 0) & (anchors <= self.recording.duration)
        if self.overlap_only.isChecked():
            artifacts = [lane.timestamps for i, lane in enumerate(all_lanes)
                         if lane.artifact and i != index and lane.timestamps.size]
            if not artifacts:
                return np.empty(0)
            union = np.concatenate(artifacts)
            union = union[np.argsort(union[:, 0])]
            ends = np.r_[-np.inf, np.maximum.accumulate(union[:, 1])]
            valid &= ends[np.searchsorted(union[:, 0], intervals[:, 1], side="right")] >= intervals[:, 0]
        return np.sort(anchors[valid], kind="stable")

    def _jump_to(self, index: int, times: np.ndarray, row: int) -> None:
        time = float(times[row])
        self.current_event = index, time, row
        self.set_range(time - self.span / 2, self.span, keep_event=True)
        self.feedback.setText(f"{self.recording.lanes[index].name} at {time:.3f} s")

    def jump_to_nearest(self, index: int, time: float) -> None:
        stamps = self._event_times(index)
        if stamps.size:
            self._jump_to(index, stamps, int(np.argmin(np.abs(stamps - time))))

    def navigate(self, direction: int) -> None:
        index = next((index for index, lane in self.enabled_lanes() if lane is self._keyboard_lane), None)
        if index is None and self.mode.currentIndex() == 0:
            self.set_range(self.start + direction * self.span / 4, self.span)
            return
        if index is None:
            index = self.event_target.currentData()
        if index is None:
            self.feedback.setText("No saved event lanes.")
            return
        stamps = self._event_times(index)
        origin = (self.current_event[1] if self.current_event is not None and self.current_event[0] == index
                  else self.start + self.span / 2)
        # An interval midpoint and its saved peak can differ by float rounding.
        edge = origin + direction * 4 * math.ulp(origin)
        ix = np.searchsorted(stamps, edge, side="left" if direction < 0 else "right") - int(direction < 0)
        if 0 <= ix < len(stamps):
            self._jump_to(index, stamps, int(ix))
        else:
            self.feedback.setText("No matching event in this direction.")

    def _channel_groups(self) -> dict[tuple[int | None, int], list[int]]:
        groups = defaultdict(list)
        chanmap = self.recording.normalized_chanmap
        if chanmap is not None:
            ids = np.asarray(chanmap["chanMap0ind"] if "chanMap0ind" in chanmap else chanmap["chanMap"] - 1).ravel()
            probes = np.asarray(chanmap.get("probe_ids", np.ones(ids.size))).ravel()
            shanks = np.asarray(chanmap.get("kcoords", np.ones(ids.size))).ravel()
            for ch, probe, shank in zip(ids, probes, shanks, strict=True):
                groups[int(probe), int(shank)].append(int(ch))
            for members in groups.values():
                def physical_order(ch: int) -> tuple[float, float, float, int]:
                    contact = self.contacts_by_channel.get(ch)
                    if contact is None:
                        return math.inf, 0, 0, ch
                    return -contact.y, contact.x, contact.z if math.isfinite(contact.z) else 0, ch

                members.sort(key=physical_order)

            def shank_order(group: tuple[int, int]) -> tuple[int, float, int]:
                probe, shank = group
                left_edge = min((self.contacts_by_channel[ch].x for ch in groups[group]
                                 if ch in self.contacts_by_channel), default=math.inf)
                return probe, left_edge, shank

            # ProbeCanvas lays out probes by ID and projects physical X left to right.
            return {group: groups[group] for group in sorted(groups, key=shank_order)}
        elif self.recording.xml_groups:
            for i, members in enumerate(self.recording.xml_groups, 1):
                groups[None, i].extend(members)
        else:
            for ch in range(self.recording.count):
                groups[None, 1 + ch // 32].append(ch)
        return dict(sorted(groups.items()))

    @staticmethod
    def group_name(group: tuple[int | None, int]) -> str:
        probe, shank = group
        return f"P{probe} · S{shank}" if probe is not None else f"Group {shank}"

    def _color_partitions(self) -> dict[object, list[int]]:
        groups = self.group_channels
        mode = self.color_mode.currentText()
        if mode == "per shank":
            if self.recording.normalized_chanmap is None:
                return {None: list(self.waveform_channel_order)}
            return dict(groups)
        if mode == "per group":
            return dict(groups)
        if mode == "all":
            return {None: list(self.waveform_channel_order)}
        partitions = defaultdict(list)
        for channel in self.waveform_channel_order:
            key = (self.recording.regions.get(channel, "Unassigned") if mode == "per region"
                   else self.probe_by_channel[channel])
            partitions[key].append(channel)
        return dict(partitions)

    def _color_mode_changed(self, *_args) -> None:
        mode = self.color_mode.currentText()
        previous_index = self.color_partition.currentIndex()
        previous_key = self._palette_keys[previous_index] if previous_index >= 0 else None
        self._palette_keys = list(self._color_partitions())
        if mode == "per probe" and self.active_probe is not None:
            self._palette_keys = [self.active_probe]
        elif mode == "per shank" and self.active_probe is not None:
            self._palette_keys = [key for key in self._palette_keys if key is not None and key[0] == self.active_probe]
        self._palette_regions = tuple(self.recording.regions.items())
        with QSignalBlocker(self.color_partition):
            self.color_partition.clear()
            if mode != "all":
                for key in self._palette_keys:
                    if mode in {"per group", "per shank"}:
                        name = self.group_name(key) if key is not None else "Unassigned shank"
                    elif mode == "per probe":
                        name = f"Probe {key}" if key is not None else "Unassigned probe"
                    else:
                        name = str(key)
                    self.color_partition.addItem(name)
                if previous_index >= 0 and previous_key in self._palette_keys:
                    self.color_partition.setCurrentIndex(self._palette_keys.index(previous_key))
        self.color_partition.setEnabled(len(self._palette_keys) > 1)
        self.partition_palette_row.setEnabled(mode != "all")
        self._sync_partition_palette()
        self._refresh_colors()

    def _sync_partition_palette(self, *_args) -> None:
        index = self.color_partition.currentIndex()
        name = None
        if index >= 0:
            name = self.palette_overrides.get((self.color_mode.currentText(), self._palette_keys[index]))
        with QSignalBlocker(self.partition_color_map):
            self.partition_color_map.setCurrentIndex(self.partition_color_map.findData(name))

    def _partition_palette_changed(self, _index: int) -> None:
        partition_index = self.color_partition.currentIndex()
        if partition_index < 0:
            return
        key = self.color_mode.currentText(), self._palette_keys[partition_index]
        palette = self.partition_color_map.currentData()
        if palette is None:
            self.palette_overrides.pop(key, None)
        else:
            self.palette_overrides[key] = palette
        self._refresh_colors()

    def _refresh_colors(self, *_args) -> None:
        mode = self.color_mode.currentText()
        base = self.color_map.currentText()
        self.trace_colors = {}
        self.channel_palettes = {}
        for key, channels in self._color_partitions().items():
            name = self.palette_overrides.get((mode, key), base)
            colors = palette_colors(name, len(channels))
            self.trace_colors.update(zip(channels, colors, strict=True))
            self.channel_palettes.update(dict.fromkeys(channels, name))
        self.canvas.render_key = None
        self.canvas.update()
        self.channel_groups.update()
        self.probe.update()

    def channel_color(self, channel: int) -> str:
        if channel in self.bad_channels:
            return BAD
        return self.trace_colors.get(channel, TEXT)

    def draw_contact(
        self, painter: QPainter, channel: int, center: QPointF, *, radius: float, diamond: bool = False,
    ) -> None:
        visible = self.channel_in_view(channel)
        selected = channel in self.selected
        tagged = any(channel in self.tags[role] for role in ROLES[:-1])
        bad = channel in self.bad_channels

        def marker_path(size: float) -> QPainterPath:
            path = QPainterPath()
            if diamond:
                path.moveTo(center.x(), center.y() - size)
                path.lineTo(center.x() + size, center.y())
                path.lineTo(center.x(), center.y() + size)
                path.lineTo(center.x() - size, center.y())
                path.closeSubpath()
            else:
                path.addEllipse(center, size, size)
            return path

        marker = marker_path(radius)
        fill = _rgba(self.channel_color(channel), 255 if visible else 75)
        if bad or tagged:
            # Fill the outline inside the marker so all contact bodies have the same extent.
            inner = marker_path(radius - min(1.4, 0.4 * radius))
            marker.addPath(inner)
            marker.setFillRule(Qt.FillRule.OddEvenFill)
            painter.fillPath(marker, _rgba(BAD if bad else TAG_RING, 255 if visible else 100))
            marker = inner
        painter.fillPath(marker, fill)
        if selected:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(SELECTION_EDGE), 1.2))
            painter.drawEllipse(center, radius + 2.3, radius + 2.3)

    def channel_tooltip(self, channel: int) -> str:
        details = [f"Channel {channel} · CellExplorer {channel + 1}"]
        contact = self.contacts_by_channel.get(channel)
        if contact is not None:
            details.append(f"Probe {contact.probe} · shank {contact.shank} · "
                           f"X {contact.x:g}, Y {contact.y:g}, Z {contact.z:g} µm")
            if contact.name and contact.name != "[]":
                details.append(contact.name)
        if channel in self.recording.regions:
            details.append(self.recording.regions[channel])
        details.append(self.channel_status(channel))
        if not self.channel_in_view(channel):
            details.append("Outside this view. Use Show all to restore.")
        return "\n".join(details)

    def channel_status(self, channel: int) -> str:
        labels = [name for name, channels in (
            ("Session Bad", self.recording.source_bad),
            ("XML skipped", self.recording.xml_skipped),
            ("Outside XML spike groups", self.recording.xml_omitted),
            ("Map disconnected", self.recording.map_bad),
            ("Manual Bad", self.tags["Bad"]),
        ) if channel in channels]
        if channel in self.hidden:
            labels.append("Hidden")
        labels.extend(ROLE_LABELS[role] for role in ROLES[:-1] if channel in self.tags[role])
        return " · ".join(labels) if labels else "Untagged"

    @property
    def bad_channels(self) -> set[int]:
        return self.recording.protected | set(self.tags["Bad"])

    def can_edit_manual_bad(self, channel: int) -> bool:
        return (self.can_request_manual_bad and not self.metadata_stale and not self._source_invalid
                and not self.selection_unconfirmed
                and self.recording.pipeline_channel_ids is not None and channel not in self.recording.protected)

    def toggle_selected_manual_bad(self, channel: int | None) -> None:
        if channel is not None and channel in self.selected and self.can_edit_manual_bad(channel):
            self.manualBadRequested.emit(channel, channel not in self.pipeline_manual_bad)

    def eligible_for_role(self, role: str) -> set[int]:
        if self.metadata_stale:
            return set()
        selected = self._visible_selection()
        eligible = selected - self.bad_channels
        if role == "RippleNoise":
            eligible -= set(self.tags["Ripple"]) | set(self.tags["SharpWave"])
        elif role == "Ripple":
            eligible -= set(self.tags["RippleNoise"])
        return eligible

    def select_channel(self, channel: int, modifiers=Qt.KeyboardModifier.NoModifier, *, from_probe=True) -> None:
        self.select_channels({channel}, modifiers, from_probe=from_probe)

    def clear_canvas_click(self) -> None:
        self._canvas_click = None

    def select_canvas_channel(
        self, canvas: QWidget, channel: int, position: QPointF, timestamp: int, event: QMouseEvent, *,
        from_probe: bool = True,
    ) -> None:
        previous = set(self.selected)
        self.select_channel(channel, event.modifiers(), from_probe=from_probe)
        if previous != self.selected:
            self._canvas_click = _CanvasClick(canvas, QPointF(position), timestamp, previous, set(self.selected))

    def selection_before_double_click(self, canvas: QWidget, event: QMouseEvent) -> set[int] | None:
        click, self._canvas_click = self._canvas_click, None
        if click is None or click.canvas is not canvas or self.selected != click.selection:
            return None
        elapsed = event.timestamp() - click.timestamp
        distance = (event.position() - click.position).manhattanLength()
        if (0 < elapsed <= QApplication.doubleClickInterval()
                and distance <= QApplication.styleHints().mouseDoubleClickDistance()):
            return click.previous
        return None

    def restore_canvas_selection(self, previous: set[int] | None) -> None:
        if previous is not None:
            self.selected = previous.intersection(self.available_channels())
            self.refresh_state()

    def select_channels(self, channels: set[int], modifiers, *, from_probe=True) -> None:
        targets = {channel for channel in channels if self.channel_in_view(channel)}
        if not targets:
            return
        if modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            self.selected.symmetric_difference_update(targets)
        else:
            self.selected = targets
        channel = min(targets)
        if from_probe and channel in self.selected:
            visible = self.display_channels()
            if channel not in visible:
                self.channel_scroll.setValue(max(0, self.available_channels().index(channel) - len(visible) // 2))
        elif not from_probe and self.channel_tabs.currentWidget() is self.probe:
            self.probe.reveal_channel(channel)
        self.refresh_state()
        if self.channel_tabs.currentWidget() is self.group_scroll and channel in self.selected:
            self._scroll_to_channel_number(channel)

    def _channel_numbers_tab_changed(self, _index: int) -> None:
        if self.channel_tabs.currentWidget() is self.group_scroll and self.selected:
            channel = min(self.selected)
            QTimer.singleShot(0, self.group_scroll, lambda: self._scroll_to_channel_number(channel))

    def _scroll_to_channel_number(self, channel: int) -> None:
        if channel in self.channel_groups.positions:
            center = self.channel_groups.cell_rect(channel).center()
            self.group_scroll.ensureVisible(round(center.x()), round(center.y()), 16, 24)

    def toggle_role(self, role: str) -> None:
        if self.metadata_stale or self.tag_destination_blocked or role == "Bad":
            return
        try:
            if not self.recording.metadata_current():
                self.mark_metadata_stale()
                return
        except OSError:
            self.mark_metadata_stale()
            return
        existing = self.tags[role]
        selected = self._visible_selection()
        if len(selected) == 1:
            channel = next(iter(selected))
            if channel in existing:
                existing.remove(channel)
            elif channel in self.eligible_for_role(role):
                existing[:] = [channel]
        self.refresh_state()
        self.tagsChanged.emit()

    def set_manual_bad(self, channels: list[int], *, issue: str | None = None) -> None:
        current = set(channels).intersection(range(self.recording.count))
        if current != self.pipeline_manual_bad or issue != self.manual_bad_issue:
            self.pipeline_manual_bad = current
            self.manual_bad_issue = issue
            self.tags["Bad"] = sorted(current)
            self.saved_tags["Bad"] = sorted(current)
            self.refresh_state()

    def mark_metadata_stale(self) -> None:
        self.metadata_stale = True
        self.refresh_state()

    def hide_selected(self) -> None:
        self.hidden.update(self.selected)
        self.selected.clear()
        self.refresh_state()

    def show_all(self) -> None:
        self.hidden.clear()
        with QSignalBlocker(self.probe_selector):
            self.probe_selector.setCurrentIndex(0)
        self._probe_filter_changed(0)

    def refresh_state(self) -> None:
        scope = self.recording.count
        if self.active_probe is not None:
            scope = sum(probe == self.active_probe for probe in self.probe_by_channel.values())
        shown = len(self.available_channels())
        self.channel_scope_label.setText(f"{shown} of {scope} channels in waveforms"
                                         if shown != scope else "0-based · Ctrl/Shift-click to select")
        selected = sorted(self.selected)
        if len(selected) == 1:
            ch = selected[0]
            region = self.recording.regions.get(ch)
            self.selection_label.setText(f"Selected ch {ch} · CellExplorer {ch + 1}" + (f" · {region}" if region else "")
                                         + f"\n{self.channel_status(ch)}")
        elif selected:
            numbers = ", ".join(map(str, selected[:8]))
            self.selection_label.setText(f"Selected ch {numbers}" if len(selected) <= 8 else
                                         f"Selected ch {numbers}, … ({len(selected)} total)")
        else:
            self.selection_label.setText("Selected ch · none")
        self.selection_label.setToolTip(", ".join(map(str, selected)))
        self.hide_button.setEnabled(bool(self.selected - self.hidden))
        self.tags_selection_label.setText(self.selection_label.text())
        self.tags_selection_label.setToolTip(self.selection_label.toolTip())
        self.show_all_button.setEnabled(bool(self.hidden or self.probe_crop is not None
                                             or self.waveform_crop is not None or self.active_probe is not None))
        visible_selection = self._visible_selection()
        available = not (self.metadata_stale or self._source_invalid or self.selection_unconfirmed
                         or self.tag_destination_blocked)
        for role, button in self.role_buttons.items():
            assigned = visible_selection.intersection(self.tags[role])
            button.setEnabled(available and len(visible_selection) == 1 and
                              bool(assigned or self.eligible_for_role(role)))
            button.setChecked(bool(assigned))
            if len(visible_selection) != 1:
                action = "Select exactly one channel."
            elif assigned:
                action = "Clear the selected assignment."
            elif self.tags[role]:
                action = "Replace the assigned channel."
            else:
                action = "Assign the selected channel."
            button.setToolTip(action)
            self.role_values[role].setText(", ".join(map(str, self.tags[role])) or "—")
        name = (self.recording.map_path.name if self.recording.map_path is not None else
                "Recorded probe geometry" if self.recording.map_layout is not None else "No chanMap loaded")
        region_source = ("Current anatomical assignments" if self.recording.anatomical_overrides is not None else
                         self.recording.anatomical_map_path or self.recording.session_path)
        anatomy_detail = self.recording.anatomical_map_issue or self.recording.anatomical_csv_issue
        self.map_status.setToolTip("\n".join(filter(None, (
            name, f"Anatomical labels: {region_source or 'None'}", anatomy_detail,
            f"Session Bad: {len(self.recording.source_bad)}\n"
            f"XML skipped: {len(self.recording.xml_skipped)}\n"
            f"Outside XML spike groups: {len(self.recording.xml_omitted)}\n"
            f"Map disconnected: {len(self.recording.map_bad)}\nManual Bad: {len(self.tags['Bad'])}",
        ))))
        conflicts = self.recording.assignment_conflicts(self.tags)
        self.conflict_label.setVisible(bool(conflicts))
        self.conflict_label.setToolTip("\n".join(conflicts))
        can_copy = self.recording.session_path is not None
        restriction = ("Reconfirm the recording to use these assignments." if self.selection_unconfirmed else
                       "Metadata changed. Reload to apply new channel settings." if self.metadata_stale else
                       self.recording.channel_mapping_issue)
        self.save_button.setEnabled(can_copy and not restriction and not conflicts and not self._source_invalid
                                    and not self.tag_destination_blocked and not self.manual_bad_issue)
        self.load_tags_button.setEnabled(can_copy and not restriction and not self._source_invalid
                                         and not self.tag_destination_blocked)
        self.discard_tags_action.setEnabled(self.has_unsaved_assignments())
        self.copy_status.setText(restriction or self.manual_bad_issue or self.tag_copy_message or (
            "No matching session.mat. Roles are temporary."
            if not can_copy else ""
        ))
        self.copy_status.setVisible(bool(self.copy_status.text()))
        self.load_tags_button.setToolTip(
            "Open channel assignments from a saved CellExplorer session copy" if can_copy else
            "A matching session.mat is needed to load saved assignments."
        )
        self.save_button.setToolTip(
            "A matching session.mat is needed to save a CellExplorer copy." if not can_copy else
            "Resolve incompatible roles to save." if conflicts else
            "Open a matching chanMap to save." if self.recording.map_invalid else
            "Reopen the recording before saving assignments." if self._source_invalid else
            "Save a separate CellExplorer session copy."
        )
        if self.color_mode.currentText() == "per region" and self._palette_regions != tuple(self.recording.regions.items()):
            self._color_mode_changed()
        self.assignment_state.setVisible(self.has_unsaved_assignments())
        self.update_channel_scroll()
        self.refresh_time()
        self.channel_groups.update()
        self.probe.update()

    def has_unsaved_assignments(self) -> bool:
        if self.recording.session_path is None:
            return any(self.tags[role] != self.saved_tags[role] for role in ROLES if role != "Bad")
        return self.tags != self.saved_tags or self.recording.protected != self.saved_protected

    def approve_discard(self) -> bool:
        message = ("Discard temporary analysis roles? No matching session.mat is available to save them."
                   if self.recording.session_path is None else "Discard the unsaved channel assignments?")
        return not self.has_unsaved_assignments() or QMessageBox.question(
            self, "Unsaved channel assignments", message,
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Discard

    def mark_tags_saved(self) -> None:
        self.saved_tags = {role: list(channels) for role, channels in self.tags.items()}
        self.saved_protected = self.recording.protected
        self.refresh_state()

    def load_tag_values(self, tags) -> None:
        self.tags = {role: list(channels) for role, channels in tags.items()}
        # Copies retain Bad for CellExplorer and integrity checking; Ephys owns the live manual list.
        self.tags["Bad"] = sorted(self.pipeline_manual_bad)
        self.mark_tags_saved()

    def discard_tag_edits(self) -> None:
        if self.has_unsaved_assignments() and self.approve_discard():
            self.load_tag_values(self.saved_tags)
            self.tagsChanged.emit()

    def open_assignments(self) -> None:
        if not self.approve_discard():
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open saved channel assignments", str(self.recording.path.parent),
            "CellExplorer session (*.session.mat)",
        )
        if filename:
            try:
                tags = self.recording.read_copy(Path(filename))
            except (OSError, KeyError, TypeError, ValueError, NotImplementedError, MatReadError) as exc:
                QMessageBox.warning(self, "Open assignments", str(exc))
                return
            self.load_tag_values(tags)
            self.feedback.setText(f"Loaded assignments from {Path(filename).name}")
            self.tagsChanged.emit()

    def save_assignments(self) -> None:
        if self.manual_bad_issue:
            QMessageBox.warning(self, "Save session copy", self.manual_bad_issue)
            return
        if self.metadata_stale:
            QMessageBox.warning(self, "Save session copy", "Reload the Basepath preview before saving.")
            return
        if not self.source_available(force=True):
            QMessageBox.warning(self, "Save session copy", "Reopen the recording before saving assignments.")
            return
        try:
            self.recording.validate_assignment_save(self.tags)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Save session copy", str(exc))
            return
        cleared = self.recording.cleared_roles(self.tags)
        if cleared and QMessageBox.question(
            self, "Remove empty channel roles",
            f"The copy will omit {', '.join(ROLE_LABELS[role] for role in cleared)} because no channels "
            "are assigned. Any metadata within those role fields will also be omitted.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Ok:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save a separate CellExplorer session copy",
            str(Path.home() / f"{self.recording.basename}.lfp-viewer.session.mat"),
            "CellExplorer session (*.session.mat)", options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if filename:
            if not self.source_available(force=True):
                QMessageBox.warning(self, "Save session copy", "Reopen the recording before saving assignments.")
                return
            try:
                save_session_copy(self.recording, Path(filename), self.tags)
            except (OSError, KeyError, TypeError, ValueError, MatReadError, zlib.error) as exc:
                QMessageBox.warning(self, "Save session copy", str(exc))
                return
            self.feedback.setText(f"Saved CellExplorer session copy: {Path(filename).name}")
            self.mark_tags_saved()

    def save_screenshot(self) -> None:
        if self.display_channels() and (self.canvas.cached is None or
                                        self.canvas.cache_key != self.canvas._requested_window):
            QMessageBox.information(self, "Save screenshot", "Wait for the current waveform to finish loading.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Signal Viewer screenshot", str(Path.home() / f"{self.recording.basename}.signal.png"),
            "PNG image (*.png)", options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not filename:
            return
        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(".png")
        if path.suffix.lower() != ".png" or ":" in path.name:
            QMessageBox.warning(self, "Save screenshot", "Choose a filename ending in .png.")
            return
        image = QBuffer()
        if not image.open(QIODevice.OpenModeFlag.WriteOnly) or not self.window().grab().save(image, "PNG"):
            QMessageBox.warning(self, "Save screenshot", "Could not encode the PNG image.")
            return
        try:
            with path.open("xb") as handle:
                handle.write(bytes(image.data()))
        except OSError as exc:
            QMessageBox.warning(self, "Save screenshot", str(exc))

    def release(self) -> None:
        watched_paths = self._artifact_watcher.directories() + self._artifact_watcher.files()
        if watched_paths:
            self._artifact_watcher.removePaths(watched_paths)
        self._saved_events_timer.stop()
        if self._saved_events_read is not None:
            self._saved_events_read.cancel()
            self._saved_events_read = None
        for shortcut in self._shortcuts:
            shortcut.setEnabled(False)
        self.canvas.cache_key = self.canvas.render_key = None
        self.canvas.cached = self.canvas.rendered = None
        self.canvas._window_timer.stop()
        if self.canvas._window_read is not None:
            self.canvas._window_read[1].cancel()
            self.canvas._window_read = None
        self.probe_panel.deleteLater()
        self.tags_panel.deleteLater()
        self.deleteLater()
