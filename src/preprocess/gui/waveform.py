"""Waveform primitives shared by Signal Viewer and saved WILD-X motion signals."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QBuffer, QDataStream, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QKeySequence, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import QDoubleSpinBox, QFileDialog, QLabel, QMessageBox, QWidget

TEXT = "#edf0f4"
MUTED = "#a9adb5"
SELECTION_EDGE = "#8eb9eb"
MAX_SPACING_RATIO = 9.6


def rgba(color: str | QColor, alpha: int) -> QColor:
    shade = QColor(color)
    shade.setAlpha(alpha)
    return shade


class WaveformCanvas(QWidget):
    def __init__(self, viewer) -> None:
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

    def _rows(self, channels: list[int], r: QRectF):
        spacing = self.viewer.spacing
        for index in range(len(channels)):
            yield QRectF(r.left(), r.top() + index * spacing, r.width(), spacing)

    def _row_at(self, y: float, channels: list[int]) -> int | None:
        return next((index for index, row in enumerate(self._rows(channels, self.plot_rect()))
                     if row.top() <= y < row.bottom()), None)

    def _time(self, x: float) -> float:
        r = self.plot_rect()
        frac = min(max((x - r.left()) / r.width(), 0.0), 1.0)
        return self.viewer.start + frac * self.viewer.span

    def _x(self, time: float) -> float:
        r = self.plot_rect()
        return r.left() + (time - self.viewer.start) * r.width() / self.viewer.span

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

    @staticmethod
    def _draw_trace(p, xs, low, high, baseline, gain, breaks, *, points_only=False):
        # Construct a QPolygonF in bulk. Never connect across invalid bins or time gaps.
        vertices = np.empty((2 * len(xs), 2), dtype=">f8")
        vertices[:, 0] = np.repeat(xs, 2)
        vertices[0::2, 1] = baseline - high * gain
        vertices[1::2, 1] = baseline - low * gain
        valid = np.isfinite(low) & np.isfinite(high)
        starts = np.flatnonzero(valid & (breaks | ~np.r_[False, valid[:-1]]))
        ends = np.flatnonzero(valid & (np.r_[breaks[1:], True] | ~np.r_[valid[1:], False])) + 1
        for start, stop in zip(starts, ends, strict=True):
            points = vertices[2 * start:2 * stop]
            encoded = QByteArray(len(points).to_bytes(4, "big") + points.tobytes())
            stream = QDataStream(encoded)
            polygon = QPolygonF()
            stream >> polygon
            if len(points) == 2 and points[0, 1] == points[1, 1]:
                p.drawPoint(QPointF(*points[0]))
                continue
            if points_only:
                p.drawPoints(polygon)
            else:
                p.drawPolyline(polygon)

    def _draw_cursor(self, p, r):
        if self.drag is not None and self.drag_end is not None:
            area, _, _ = self._drag_area(self.drag, self.drag_end)
            if area is not None:
                p.fillRect(area, rgba(SELECTION_EDGE, 35))
                p.setPen(QPen(rgba(SELECTION_EDGE, 190), 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(area)
        if self.cursor is not None and r.contains(self.cursor):
            p.setPen(QPen(rgba(TEXT, 155), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(self.cursor.x(), r.top()), QPointF(self.cursor.x(), r.bottom()))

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

    def _drag_area(self, start: QPointF, stop: QPointF) -> tuple[QRectF | None, bool, bool]:
        r = self.plot_rect()
        horizontal = abs(stop.x() - start.x()) >= 6
        vertical = abs(stop.y() - start.y()) >= 6
        if not r.contains(start) or not (horizontal or vertical):
            return None, False, False
        left, right = sorted((start.x(), max(r.left(), min(r.right(), stop.x())))) if horizontal else (r.left(), r.right())
        top, bottom = sorted((start.y(), max(r.top(), min(r.bottom(), stop.y())))) if vertical else (r.top(), r.bottom())
        return QRectF(left, top, right - left, bottom - top), horizontal, vertical

    def _zoom_drag(self, start, stop):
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
            return True
        return False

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


def add_trace_controls(view, toolbar):
    toolbar.addWidget(QLabel("Scale"))
    view.scale_control = QDoubleSpinBox()
    view.scale_control.setDecimals(3)
    view.scale_control.setRange(0.05, 20.0)
    view.scale_control.setValue(1.0)
    view.scale_control.setSingleStep(0.1)
    view.scale_control.setAccessibleName("Trace scale multiplier")
    view.scale_control.setToolTip("Trace gain. Waveforms may overlap at higher gain or tighter spacing.")
    view.scale_control.setKeyboardTracking(False)
    view.scale_control.valueChanged.connect(view._set_gain_scale)
    toolbar.addWidget(view.scale_control)
    toolbar.addWidget(QLabel("Spacing"))
    view.spacing_control = QDoubleSpinBox()
    view.spacing_control.setDecimals(4)
    view.spacing_control.setRange(0.0001, MAX_SPACING_RATIO)
    view.spacing_control.setSingleStep(0.1)
    view.spacing_control.setValue(1.0)
    view.spacing_control.setSuffix("×")
    view.spacing_control.setAccessibleName("Channel spacing multiplier")
    view.spacing_control.setToolTip("Channel center spacing. 1× is 10 pixels.")
    view.spacing_control.valueChanged.connect(view._set_spacing_ratio)
    toolbar.addWidget(view.spacing_control)


def add_time_controls(view, time_row):
    view.start_control = QDoubleSpinBox()
    view.span_control = QDoubleSpinBox()
    for name, box in (("Start", view.start_control), ("Duration", view.span_control)):
        box.setDecimals(6)
        box.setSuffix(" s")
        box.setKeyboardTracking(False)
        box.setAccessibleName(f"Window {name.lower()} in seconds")
        time_row.addWidget(QLabel(name))
        time_row.addWidget(box)


def waveform_shortcuts(view, target, jump_to_end):
    shortcuts = []
    for key, action in (
        ("Left", lambda: view.navigate(-1)), ("Right", lambda: view.navigate(1)),
        ("Up", lambda: view._step_channel(-1)),
        ("Down", lambda: view._step_channel(1)),
        ("Ctrl+End", jump_to_end),
        ("Ctrl+I", lambda: view.scale_gain(1.25)), ("Ctrl+D", lambda: view.scale_gain(1 / 1.25)),
        ("Ctrl+[", lambda: view.scale_spacing(1 / 1.15)), ("Ctrl+]", lambda: view.scale_spacing(1.15)),
        ("Ctrl+S", view.save_screenshot),
    ):
        shortcut = QShortcut(QKeySequence(key), target)
        if target is view:
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setEnabled(False)  # Signal Viewer routes focus across docked panes.
        else:
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        shortcut.activated.connect(action)
        shortcuts.append(shortcut)
    return shortcuts


def save_waveform_png(view, title, filename):
    filename, _ = QFileDialog.getSaveFileName(
        view, title, str(Path.home() / filename),
        "PNG image (*.png)", options=QFileDialog.Option.DontConfirmOverwrite,
    )
    if not filename:
        return
    path = Path(filename)
    if not path.suffix:
        path = path.with_suffix(".png")
    if path.suffix.lower() != ".png" or ":" in path.name:
        QMessageBox.warning(view, "Save screenshot", "Choose a filename ending in .png.")
        return
    image = QBuffer()
    if not image.open(QIODevice.OpenModeFlag.WriteOnly) or not view.window().grab().save(image, "PNG"):
        QMessageBox.warning(view, "Save screenshot", "Could not encode the PNG image.")
        return
    try:
        with path.open("xb") as handle:
            handle.write(bytes(image.data()))
    except OSError as exc:
        QMessageBox.warning(view, "Save screenshot", str(exc))
