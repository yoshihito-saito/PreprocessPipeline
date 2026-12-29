"""Read-only inspection of saved behavior products. No raw clock replay or fusion."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from PySide6.QtCore import QObject, QPointF, QRectF, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QScrollBar, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from ..behavior import _find_existing_mat, _load_mergepoints, load_saved_behavior
from ..io import validate_mat_output
from ..wildx_imu import _NAMES, _UNITS
from .background import start_background_read
from .waveform import (
    WaveformCanvas, add_time_controls, add_trace_controls, rgba, save_waveform_png, waveform_shortcuts,
)

IMU_LABEL = "IMU (WILD-X)"

_CYAN, _GOLD, _RED, _LILAC = "#5cd5dc", "#ffc46b", "#ff8686", "#b9a4ff"
_INK, _LIGHT, _PANEL = "#e4eaf1", "#aab6c6", "#101318"


@dataclass
class Signals:
    bounds: tuple[float, float] | None = None
    imu: np.ndarray | None = None
    values: np.ndarray | None = None
    rate: float = 0
    gaps: list[tuple[float, float]] = field(default_factory=list)
    missing: int | None = None
    orientation_count: int = 0
    digital: dict | None = None
    frames: dict | None = None
    sources: dict[str, tuple[str, Path]] = field(default_factory=dict)


def result_location(path: Path, output: Path) -> str:
    """Identify the selected MAT by its lookup directory, including resumed sessions."""
    return "Local" if path.parent == output else "Storage"


def _vector(value, dtype=float):
    return np.asarray(value, dtype=dtype).reshape(-1)


def _validate_times(signal, t):
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Invalid or reversed timestamps")
    if signal.bounds and (t[0] < signal.bounds[0] or t[-1] >= signal.bounds[1]):
        raise ValueError("Times outside saved MergePoints")


def _records(info):
    return _vector(info["recordings"], object)


def _sensor_rows(path, signals):
    imu = validate_mat_output(path, "IMU")["IMU"]
    info = imu["processinginfo"]
    if (info.get("producer") != "PreprocessPipeline" or info.get("indexBase") != 0
            or info.get("timeReference") != "neural_session_seconds"):
        raise ValueError("No verified neural time reference for this IMU format")
    t = _vector(imu["timestamps"])
    values = np.atleast_2d(imu["data"])
    indices = _vector(imu["epochIndex"])
    names = _vector(info["epochNames"], str).tolist()
    columns = _vector(imu["channelNames"], str).tolist()
    units = _vector(imu["units"], str).tolist()
    if (columns not in (_NAMES, _NAMES + ["qw", "qx", "qy", "qz"]) or units[:9] != _UNITS
            or (signals and names != list(signals))
            or values.shape != (len(t), len(columns)) or len(indices) != len(t)
            or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not np.isin(indices, np.arange(len(names))).all() or np.any(np.diff(indices) < 0)
            or len(names) != len(set(names))):
        raise ValueError("Inconsistent IMU rows, axes or units")
    valid = np.atleast_2d(imu["validMask"])
    if valid.shape != values.shape:
        raise ValueError("Invalid IMU validity mask")
    # Keep only the displayed channels. Release the source slot ledgers after loading.
    values = values.astype(np.float32)
    values[~valid.astype(bool)] = np.nan
    records = {r["recording"]: r for r in _records(info)}
    result = {}
    for index in np.unique(indices).astype(int):
        a, b = np.searchsorted(indices, [index, index + 1])
        name = names[index]
        record = records[name]
        view = Signals(bounds=signals[name].bounds if name in signals else None)
        view.imu, view.values = t[a:b], values[a:b]
        _validate_times(view, view.imu)
        if len(columns) == 13:
            view.orientation_count = int(np.isfinite(view.values[:, 9:]).all(axis=1).sum())
        view.rate = float(record.get("outputRateHz", 0))
        if "missingSlots" in record:
            view.missing = int(record["missingSlots"])
            starts = _vector(record["gapStarts"])
            lengths = _vector(record["gapLengths"])
            if len(starts) != len(lengths) or lengths.sum() != view.missing or np.any(lengths <= 0):
                raise ValueError("IMU gap counts disagree")
            if len(starts):
                # The source slot origin can precede a cropped epoch. Anchor at a
                # retained filter center, including the half-slot phase.
                first_row = int(_vector(imu["sourceRow"])[a])
                slot = np.ravel(record["counter"])[first_row] + .5 * np.ravel(record["halfSlot"])[0]
                hz = float(record["sourceRateHz"])
                view.gaps = list(zip(view.imu[0] + (starts - slot) / hz, lengths / hz, strict=True))
        result[name] = view
    signals.update(result)


def _events(path, signals):
    digital = validate_mat_output(path, "digitalIn")["digitalIn"]
    info = digital.get("processinginfo", {})
    if info.get("sourceFormat") != "wildx_gpio":
        return None
    if info.get("timeReference") != "neural_session_seconds":
        raise ValueError("Unknown digital clock")
    records = _records(info)
    for row in records:
        name = row["recording"]
        t = _vector(row["sessionSeconds"])
        edge = _vector(row.get("extrapolated", np.zeros(len(t), bool)), bool)
        if not t.size or len(t) != edge.size or np.any(edge & ~np.isfinite(t)):
            raise ValueError("Invalid digital event flags")
        if np.isfinite(t).any():
            _validate_times(signals.get(name, Signals()), t[np.isfinite(t)])
    for row in records:
        signals.setdefault(row["recording"], Signals()).digital = row
    return info["inputFingerprint"]


def _camera(path, signals, gpio_id):
    saved = load_saved_behavior(path).behavior
    info = saved.get("processinginfo", {}).get("synchronization", {})
    if info.get("clock") == "video":
        raise ValueError("Video time only. No alignment to neural time.")
    if info.get("clock") != "neural_session_seconds":
        raise ValueError("No saved frame correspondence")
    if gpio_id is not None and str(info.get("gpioFingerprint", "")) != gpio_id:
        raise ValueError("Tracking and digital inputs belong to different exports")
    records = _records(info)
    for row in records:
        t = _vector(row["timestamps"])
        mapped = _vector(row["timeMapped"], bool)
        edge = _vector(row.get("timeExtrapolated", False), bool)
        if edge.size == 1 and not edge[0]:
            edge = np.zeros(len(t), bool)
        if (not np.array_equal(mapped, np.isfinite(t)) or edge.size != len(t)
                or np.any(edge & ~mapped) or np.size(row["frameIndex"]) != len(t)):
            raise ValueError("Inconsistent frame timing flags")
        row["timeExtrapolated"] = edge
        _validate_times(signals.get(row["recording"], Signals()), t[mapped])
    for row in records:
        signals.setdefault(row["recording"], Signals()).frames = row


def _read(base, output, name, previous):
    merge = _find_existing_mat(base, name, output, ".MergePoints.events.mat")
    imu = _find_existing_mat(base, name, output, ".IMU.timeseries.mat")
    gpio = _find_existing_mat(base, "", output, "digitalIn.events.mat")
    camera = _find_existing_mat(base, name, output, ".animal.behavior.mat")

    def version(path):
        if path is None:
            return None
        stat = path.stat()
        return path, stat.st_size, stat.st_mtime_ns, stat.st_ino

    paths = (merge, imu, gpio, camera)
    key = tuple(map(version, paths))
    if previous and not previous[2] and previous[0] == key:
        return previous
    signals, warnings = {}, []
    if merge:
        names, bounds = _load_mergepoints(base, name, output)
        signals = {n: Signals(tuple(pair)) for n, pair in zip(names, bounds, strict=True)}
    gpio_id = None
    for label, path, reader in (("IMU", imu, _sensor_rows), ("Digital", gpio, _events), ("Tracking", camera, _camera)):
        if path is None:
            continue
        try:
            if reader is _events:
                gpio_id = reader(path, signals)
            elif reader is _camera:
                reader(path, signals, gpio_id)
            else:
                reader(path, signals)
        except Exception as exc:
            warnings.append(f"{label} unavailable · {exc}")
    if tuple(map(version, paths)) != key:
        raise ValueError("Saved files changed during loading. Select the tab again.")
    signals = {n: v for n, v in signals.items() if v.imu is not None or v.digital or v.frames}
    for view in signals.values():
        # Only include successfully loaded data for this recording.
        for label, path, data in (("Tracking", camera, view.frames), ("GPIO", gpio, view.digital),
                                  ("IMU", imu, view.imu), ("MergePoints", merge, view.bounds)):
            if path is not None and data is not None:
                view.sources[label] = (result_location(path, output), path)
    return key, signals, warnings


def _combo():
    box = QComboBox()
    box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    return box


def _style(ax):
    ax.set_facecolor(_PANEL)
    ax.tick_params(colors=_LIGHT, labelsize=9, length=0, pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.2f}"))
    ax.grid(axis="x", color="#29313a", linewidth=.65)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


class _Panel(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        self.header = QHBoxLayout()
        self.recording = _combo()
        self.header.addWidget(QLabel("Recording"))
        self.header.addWidget(self.recording, 1)
        layout.addLayout(self.header)
        self.summary = QLabel()
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setWordWrap(True)
        self.sources = QLabel()
        self.sources.setTextFormat(Qt.TextFormat.PlainText)
        self.sources.setWordWrap(True)
        self.sources.setObjectName("hintLabel")
        status = QVBoxLayout()
        status.setSpacing(2)
        status.addWidget(self.sources)
        status.addWidget(self.summary)
        layout.addLayout(status)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName("hintLabel")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.note)

    def _show_sources(self, sources):
        self.sources.setText("     |     ".join(f"{name} · {origin}" for name, (origin, _) in sources.items()))
        self.sources.setToolTip("\n".join(f"{name} · {origin} · {path}" for name, (origin, path) in sources.items()))
        self.sources.setVisible(bool(sources))

    def empty(self, message):
        self._show_sources({})
        self.summary.setText(message)
        self.note.clear()
        self.canvas.hide()
        self.recording.setEnabled(False)

    def show_record(self, rows, selected, warnings):
        with QSignalBlocker(self.recording):
            self.recording.clear()
            self.recording.addItems(list(rows))
            self.recording.setCurrentText(selected)
        self.recording.setToolTip(selected)
        self.recording.setEnabled(True)
        self.canvas.show()
        self.draw(rows[selected])
        self.note.setText("    ".join([*warnings, "Saved results · Source files and hardware timing have not been rechecked."]))


class _ImuCanvas(WaveformCanvas):
    """Use the saved neural timestamps, including gaps and irregular source rows."""

    axes = [(f"{label} {axis}", unit, color)
            for label, unit in (("Accel", "m/s²"), ("Gyro", "rad/s"), ("Mag", "µT"))
            for axis, color in zip("XYZ", (_CYAN, _GOLD, _LILAC))]
    axes += [(f"Orientation {axis}", "", color)
             for axis, color in zip("WXYZ", (_INK, _CYAN, _GOLD, _LILAC))]

    def plot_rect(self):
        gutter = self.fontMetrics().horizontalAdvance("Orientation W") + 24
        return QRectF(gutter, 23, max(1, self.width() - gutter - 12), max(1, self.height() - 51))

    def showEvent(self, event):
        super().showEvent(event)
        self.setFocus()

    def paintEvent(self, event):
        view = self.viewer
        if view.signal is None:
            return
        # Mouse movement only repaints the cursor and selection rectangle.
        if self.rendered is None or self.rendered.size() != self.size():
            self.rendered = QPixmap(self.size())
            self.rendered.fill(QColor(_PANEL))
            with QPainter(self.rendered) as painter:
                self._waveforms(painter)
        with QPainter(self) as painter:
            painter.drawPixmap(0, 0, self.rendered)
            self._draw_cursor(painter, self.plot_rect())

    def _waveforms(self, p):
        view = self.viewer
        signal = view.signal
        rect = self.plot_rect()
        self._draw_time_axis(p, rect, rect.top(), above=True)
        self._draw_time_axis(p, rect, rect.bottom(), above=False)
        lo = signal.imu.searchsorted(view.start)
        hi = signal.imu.searchsorted(view.start + view.span, side="right")
        times = signal.imu[lo:hi]
        if not len(times):
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No samples in this window")
            return

        # Split buckets at time gaps and missing-value transitions so even a
        # one-row dropout cannot disappear inside an envelope on zoom out.
        values = signal.values[lo:hi]
        pixels = min(1500, int(rect.width()))
        bins = ((times - view.start) * pixels / view.span).astype(int)
        gaps = np.zeros(len(times), bool)
        if signal.rate:
            gaps[1:] = np.diff(times) * signal.rate > 1.5
        p.save()
        p.setClipRect(rect)
        for start, duration in signal.gaps:
            if start <= view.start + view.span and start + duration >= view.start:
                left = self._x(start)
                p.fillRect(QRectF(left, rect.top(), max(1., self._x(start + duration) - left),
                                  rect.height()), rgba(_RED, 86))
                seam = times.searchsorted(start + duration)
                if seam < len(times):
                    gaps[seam] = True
        p.restore()
        valid = np.isfinite(values)
        changes = np.any(valid[1:] != valid[:-1], axis=1)
        ix = np.flatnonzero(np.r_[True, (np.diff(bins) != 0) | changes | gaps[1:]])
        low, high, peak = self._summarize(values, ix, values[ix])
        xs = rect.left() + (times[ix] - view.start) * rect.width() / view.span
        channels = view.display_channels()
        for row, ch in zip(self._rows(channels, rect), channels, strict=True):
            name, unit, color = self.axes[ch]
            center = row.center().y()
            selected = ch == view.selected
            if selected:
                p.fillRect(QRectF(0, row.top(), rect.right(), row.height()), rgba(color, 24))
            p.setPen(QColor("#2d333d"))
            p.drawLine(QPointF(rect.left(), center), QPointF(rect.right(), center))
            p.setPen(QColor(color))
            p.drawText(QRectF(6, row.top(), rect.left() - 9, row.height()),
                       Qt.AlignmentFlag.AlignVCenter, f"{name}  {unit}".rstrip())
        p.save()
        p.setClipRect(rect)
        for row, ch in zip(self._rows(channels, rect), channels, strict=True):
            p.setPen(QPen(QColor(self.axes[ch][2]), 1.6 if ch == view.selected else 1.0))
            gain = view.base_spacing * 0.35 * view.scale_control.value() / peak[ch]
            self._draw_trace(p, xs, low[:, ch], high[:, ch], row.center().y(), gain, gaps[ix],
                             points_only=not signal.rate)
        p.restore()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus()
            self.drag, self.drag_end = event.position(), None

    def mouseMoveEvent(self, event):
        self.cursor = event.position()
        self.viewer.update_cursor_time()
        if self.drag is not None:
            self.drag_end = self.cursor
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.drag is None:
            return
        start = self.drag
        self.drag = self.drag_end = None
        if not self._zoom_drag(start, event.position()):
            channels = self.viewer.display_channels()
            index = self._row_at(start.y(), channels)
            if index is not None:
                self.viewer.select_channel(channels[index])
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.plot_rect().contains(event.position()):
            self.drag = self.drag_end = None
            self.viewer.reset_zoom(self._time(event.position().x()))


class _ImuPanel(_Panel):
    def __init__(self):
        super().__init__()
        self.signal = None
        self.start, self.span = 0., 10.
        self.channels = []
        self.selected = None
        self.restore = None
        self.canvas = _ImuCanvas(self)
        self.canvas.rendered = None
        self.canvas.setToolTip(
            "← →  Move by ¼ window    ↑ ↓  Select axis    Ctrl+End  Last window\n"
            "Ctrl+I / D  Gain    Ctrl+[ / ]  Spacing    Ctrl+S  Save PNG\n"
            "Drag to zoom, double-click to restore. Ctrl+wheel zooms time. Shift+wheel adjusts spacing.\n"
            "Each trace is centered and scaled separately. Hover to read the saved value."
        )
        self.channel_scroll = QScrollBar(Qt.Orientation.Vertical)
        self.channel_scroll.valueChanged.connect(self._redraw)
        add_trace_controls(self, self.header)
        self.spacing_control.setToolTip("1× fits all sensor axes in the available height.")
        self.spacing_control.setMinimum(.25)
        time_row = QHBoxLayout()
        add_time_controls(self, time_row)
        self.start_control.valueChanged.connect(lambda start: self.set_range(start, self.span))
        self.span_control.valueChanged.connect(lambda span: self.set_range(self.start, span))
        self.readout = QLabel()
        self.readout.setObjectName("hintLabel")
        self.readout.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        time_row.addWidget(self.readout, 1)
        self.layout().insertLayout(1, time_row)
        traces = QHBoxLayout()
        traces.addWidget(self.canvas, 1)
        traces.addWidget(self.channel_scroll)
        self.layout().insertLayout(3, traces, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100000)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.channel_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.gap = QComboBox()
        row = QHBoxLayout()
        row.addWidget(self.slider, 1)
        row.addWidget(self.gap)
        self.layout().insertLayout(4, row)
        self.slider.valueChanged.connect(self._seek)
        self.gap.activated.connect(self._jump)
        self.recording.activated.connect(lambda: self.canvas.setFocus())
        self._shortcuts = waveform_shortcuts(self, self.canvas, lambda: self.set_range(self.end, self.span))
        self.empty("Select a recording to open saved sensors.")

    def empty(self, message):
        super().empty(message)
        self.signal = None
        self.canvas.rendered = None
        self.readout.clear()
        self.gap.clear()
        self.gap.hide()
        self.channel_scroll.hide()
        self.slider.hide()
        for widget in (self.start_control, self.span_control, self.scale_control, self.spacing_control):
            widget.setEnabled(False)

    def draw(self, view):
        self.gap.clear()
        if view.imu is None:
            self.empty(f"No saved {IMU_LABEL} for this recording.")
            self.recording.setEnabled(True)
            return
        for widget in (self.start_control, self.span_control, self.scale_control, self.spacing_control):
            widget.setEnabled(True)
        self._show_sources({k: v for k, v in view.sources.items() if k in ("IMU", "MergePoints")})
        self.slider.show()
        self.gap.addItem("Go to gap")
        for i, (start, duration) in enumerate(view.gaps):
            self.gap.addItem(f"{i + 1}  ·  {start:,.3f} s  ·  {duration * 1000:.1f} ms", start + duration / 2)
        self.gap.setEnabled(bool(view.gaps))
        self.gap.setVisible(bool(view.gaps))
        rate = f"{view.rate:g} Hz" if view.rate else "Native samples"
        gaps = (f"{len(view.gaps):,} gaps  ·  {view.missing:,} missing source slots"
                if view.missing is not None else "Source gaps unknown")
        posture = (f"Orientation in {view.orientation_count:,} rows" if view.orientation_count
                   else "Orientation unavailable" if view.values.shape[1] == 13 else "Orientation off")
        self.summary.setText(f"{rate}   ·   {len(view.imu):,} rows   ·   {gaps}   ·   {posture}")
        if self.signal is not view:
            self.signal = view
            self.selected = self.restore = None
            self.canvas.cursor = self.canvas.drag = self.canvas.drag_end = None
            self.channels = list(range(13 if view.orientation_count else 9))
            self.channel_scroll.setValue(0)
            self.begin = float(view.imu[0])
            self.min_span = 1 / view.rate if view.rate else .000001
            self.end = max(float(view.imu[-1]), self.begin + self.min_span)
            self.max_span = min(300., self.end - self.begin)
            self.set_range(self.begin, self.span)
            if self.canvas.isVisible():
                self.canvas.setFocus()
        else:
            self._redraw()

    @property
    def base_spacing(self):
        return max(20., self.canvas.plot_rect().height() / max(1, len(self.channels)))

    @property
    def spacing(self):
        return min(self.canvas.plot_rect().height(), self.base_spacing * self.spacing_control.value())

    def display_channels(self):
        offset = self.channel_scroll.value()
        return self.channels[offset:offset + self.channel_scroll.pageStep()]

    def update_channel_scroll(self):
        if self.signal is None:
            return
        page = max(1, int(self.canvas.plot_rect().height() / self.spacing + 1e-9))
        self.channel_scroll.setPageStep(page)
        self.channel_scroll.setRange(0, max(0, len(self.channels) - page))
        self.channel_scroll.setVisible(len(self.channels) > page)
        self._redraw()

    def _redraw(self):
        self.canvas.rendered = None
        self.canvas.update()

    def set_range(self, start, span):
        if self.signal is None:
            return
        self.span = min(self.max_span, max(self.min_span, span))
        self.start = max(self.begin, min(start, self.end - self.span))
        with QSignalBlocker(self.start_control), QSignalBlocker(self.span_control), QSignalBlocker(self.slider):
            self.start_control.setRange(self.begin, self.end - self.span)
            self.start_control.setValue(self.start)
            self.start_control.setSingleStep(self.span / 4)
            self.span_control.setRange(self.min_span, self.max_span)
            self.span_control.setValue(self.span)
            travel = self.end - self.begin - self.span
            self.slider.setEnabled(travel > 0)
            self.slider.setValue(round(self.slider.maximum() * (self.start - self.begin) / travel) if travel > 0 else 0)
            self.slider.setPageStep(max(1, round(self.slider.maximum() * self.span / (self.end - self.begin))))
        self.update_channel_scroll()
        self.update_cursor_time()

    def _seek(self, value):
        self.set_range(self.begin + value / self.slider.maximum() * (self.end - self.begin - self.span), self.span)

    def _jump(self, index):
        if index:
            self.set_range(self.gap.itemData(index) - self.span / 2, self.span)
            self.gap.setCurrentIndex(0)
            self.canvas.setFocus()

    def navigate(self, direction):
        self.set_range(self.start + direction * self.span / 4, self.span)

    def _step_channel(self, direction):
        index = (self.channels.index(self.selected) + direction if self.selected in self.channels
                 else self.channel_scroll.value())
        self.select_channel(self.channels[max(0, min(len(self.channels) - 1, index))])

    def select_channel(self, channel):
        self.selected = channel
        index = self.channels.index(channel)
        scroll = self.channel_scroll
        scroll.setValue(max(index - scroll.pageStep() + 1, min(scroll.value(), index)))
        self._redraw()

    def scale_gain(self, factor):
        self.scale_control.setValue(self.scale_control.value() * factor)

    def _set_gain_scale(self, _value):
        self._redraw()

    def scale_spacing(self, factor):
        self.spacing_control.setValue(self.spacing_control.value() * factor)

    def _set_spacing_ratio(self, _value):
        self.update_channel_scroll()

    def zoom_time(self, factor, anchor):
        span = min(self.max_span, max(self.min_span, self.span / factor))
        self.set_range(anchor - span * (anchor - self.start) / self.span, span)

    def zoom_waveform_selection(self, times, channels):
        if channels == set():
            return
        if self.restore is None:
            self.restore = self.start, self.span, self.channels, self.channel_scroll.value(), self.spacing_control.value()
        if channels:
            self.channels = sorted(channels)
            self.spacing_control.setValue(1.)
            self.channel_scroll.setValue(0)
        if times:
            self.set_range(times[0], times[1] - times[0])
        else:
            self.update_channel_scroll()

    def reset_zoom(self, midpoint):
        if self.restore is None:
            span = min(10., self.max_span)
            self.set_range(midpoint - span / 2, span)
        else:
            start, span, self.channels, scroll, ratio = self.restore
            self.restore = None
            self.spacing_control.setValue(ratio)
            self.set_range(start, span)
            self.channel_scroll.setValue(scroll)

    def update_cursor_time(self):
        cursor = self.canvas.cursor
        if self.signal is None or cursor is None or not self.canvas.plot_rect().contains(cursor):
            self.readout.setText("Time  —")
            return
        t = self.canvas._time(cursor.x())
        text = f"Time  {t:.3f} s"
        channels = self.display_channels()
        row = self.canvas._row_at(cursor.y(), channels)
        if row is not None:
            index = np.searchsorted(self.signal.imu, t)
            candidates = [i for i in (index - 1, index) if 0 <= i < len(self.signal.imu)]
            i = min(candidates, key=lambda j: abs(self.signal.imu[j] - t))
            dt = abs(self.signal.imu[i] - t)
            channel = channels[row]
            name, unit, _ = self.canvas.axes[channel]
            value = self.signal.values[i, channel]
            limit = .5 / self.signal.rate if self.signal.rate else self.span / self.canvas.plot_rect().width()
            if dt <= limit and np.isfinite(value):
                text += f"    {name}  {value:.5g} {unit}"
        self.readout.setText(text)

    def save_screenshot(self):
        save_waveform_png(self, f"Save {IMU_LABEL} screenshot", "imu.png")


class _SyncPanel(_Panel):
    def __init__(self):
        super().__init__()
        self.figure = Figure(facecolor=_PANEL, figsize=(6, 4))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(400, 300)
        self.layout().insertWidget(2, self.canvas, 1)
        self.empty("Select a recording to open saved results.")

    def empty(self, message):
        super().empty(message)
        self.figure.clear()

    def draw(self, view):
        self.figure.clear()
        self._show_sources(view.sources)
        gpio, frames = view.digital, view.frames
        lanes = {}
        stats = []
        if gpio:
            digital = _vector(gpio["sessionSeconds"])
            edge = _vector(gpio.get("extrapolated", np.zeros(len(digital))), bool)
            lanes["GPIO"] = digital, edge
            stats.append(f"GPIO   {np.isfinite(digital).sum():,} / {len(digital):,} events mapped")
        if frames:
            frame_time = _vector(frames["timestamps"])
            flags = frames["timeExtrapolated"]
            lanes["Camera"] = frame_time, flags
            stats.append(f"Camera   {np.isfinite(frame_time).sum():,} / {len(frame_time):,} frames mapped")
            excluded = "first" if frames.get("leadingExtra") else "last" if frames.get("terminalExtra") else ""
            if excluded:
                stats[-1] += f" · {excluded} pulse excluded"
        else:
            stats.append("No saved frame correspondence")
        if view.imu is not None:
            lanes[IMU_LABEL] = view.imu, None
            if view.missing is not None:
                stats.append(f"{IMU_LABEL}   {len(view.gaps):,} gaps   ·   {view.missing:,} missing slots")
        self.summary.setText("     |     ".join(stats))
        self.figure.subplots_adjust(left=max(.14, min(.28, 120 / self.figure.bbox.width)), right=.953, top=.897, bottom=.13, hspace=.93)
        coverage, detail = self.figure.subplots(2, 1, gridspec_kw={"height_ratios": [1.35, 1]})
        for ax in (coverage, detail):
            _style(ax)
        coverage.set_title("Neural time coverage", color=_INK, loc="left", fontsize=12, pad=17)
        legend = [Line2D([], [], color=c, lw=3, label=l) for c, l in (
            (_CYAN, "In support"), (_GOLD, "Extrapolated"), (_RED, "IMU gap"))]
        coverage.legend(handles=legend, loc="lower right", bbox_to_anchor=(1, 1.05),
                        frameon=False, fontsize=9, labelcolor=_LIGHT, ncol=3,
                        columnspacing=1, handlelength=1, handletextpad=.4)
        bounds = view.bounds
        available = [] if bounds else [t[np.isfinite(t)] for t, _ in lanes.values() if np.isfinite(t).any()]
        if available:
            bounds = min(t[0] for t in available), max(t[-1] for t in available)
            if bounds[0] == bounds[1]:
                bounds = bounds[0] - .5, bounds[1] + .5
        if bounds and bounds[1] > bounds[0]:
            a, b = bounds
            coverage.set_xlim(a, b)
            coverage.xaxis.set_major_formatter(StrMethodFormatter("{x:,.1f}"))
            centers = np.linspace(a, b, 1600, endpoint=False) + (b - a) / 3200
            for i, (label, (times, extrapolated)) in enumerate(lanes.items()):
                coverage.axhline(i, color="#25303c", lw=12, zorder=1)
                # Draw occupied time bins only. Never bridge a dropout with a line.
                hits = np.histogram(times, bins=1600, range=bounds)[0] > 0
                coverage.vlines(centers[hits], i - .15, i + .15, color=_CYAN, lw=1)
                if extrapolated is not None:
                    marks = np.histogram(times[extrapolated], bins=1600, range=bounds)[0] > 0
                    coverage.vlines(centers[marks], i - .20, i + .20, color=_GOLD, lw=1.5)
                if label == IMU_LABEL:
                    coverage.vlines([x for x, _ in view.gaps], i - .24, i + .24, color=_RED, lw=1.5)
        coverage.set_ylim(len(lanes) - .5, -.5)
        coverage.set_yticks(range(len(lanes)), list(lanes))
        coverage.set_xlabel("Neural session time (s)", color=_LIGHT, labelpad=6)
        if gpio:
            method = {"sdCausalAffine": "SD clock fit", "apRowInverse": "Recorded AP clock",
                      "qualifiedStartRelative": "Start-relative clock"}.get(gpio.get("clockMethod"), "GPIO clock")
            if gpio.get("driftEstimated") and "sampleRate" in gpio:
                ppm = float(gpio["periodUs"]) * float(gpio["sampleRate"]) - 1e6
                method += f"   ·   AP period vs nominal {ppm:+.2f} ppm"
            else:
                method += "   ·   Drift unmeasured"
            if gpio.get("pointCount"):
                method += f"   ·   {int(gpio['pointCount']):,} exchanges"
            self.figure.text(.055, .46, method, color=_LIGHT, fontsize=9)
        if frames or gpio:
            source = "Frame" if frames else "GPIO event"
            # Use the same lane as the overview, even when the last lane is IMU.
            t, extra = lanes["Camera" if frames else "GPIO"]
            valid = np.isfinite(t)
            classes = np.where(valid, np.where(extra, 1, 0), 2)
            detail.set_title(f"{source} correspondence", color=_INK, loc="left", fontsize=11, pad=15)
            detail.set_ylim(2.6, -.6)
            detail.set_xlim(0, len(t))
            detail.set_yticks([0, 1, 2], ["In support", "Extrapolated", "Unmapped"])
            detail.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            detail.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            for i, color in enumerate((_CYAN, _GOLD, _RED)):
                mask = classes == i
                detail.axhline(i, color="#25303c", lw=1)
                hits = np.unique(np.flatnonzero(mask) * 1400 // len(t))
                detail.vlines((hits + .5) * len(t) / 1400, i - .14, i + .14, color=color, lw=1.5)
                detail.text(.985, i - .24, f"{mask.sum():,}", transform=detail.get_yaxis_transform(),
                            color=color, ha="right", fontsize=9)
            detail.set_xlabel(f"{source} order in saved data", color=_LIGHT, fontsize=9, labelpad=6)
        else:
            detail.set_axis_off()
            detail.text(0, .45, "No saved digital events or camera timing for this recording.",
                        transform=detail.transAxes, color=_LIGHT)
        self.canvas.draw_idle()


class BehaviorViews(QObject):
    """Share one background read and the selected recording between both tabs."""

    def __init__(self, tabs):
        super().__init__(tabs)
        self.imu = _ImuPanel()
        self.sync = _SyncPanel()
        tabs.addTab(self.imu, IMU_LABEL)
        tabs.addTab(self.sync, "Synchronization")
        tabs.setTabToolTip(tabs.indexOf(self.sync), "Saved neural time coverage, trigger correspondence and IMU gaps.")
        self.timer = QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self._ready)
        self.imu.recording.currentTextChanged.connect(self._select)
        self.sync.recording.currentTextChanged.connect(self._select)
        self.pending = None
        self.reset()

    def reset(self, message="Select a basepath to view saved results."):
        self.timer.stop()
        if self.pending:
            self.pending.cancel()
            self.pending = None
        self.request = self.saved = None
        self.selected = ""
        for panel in (self.imu, self.sync):
            with QSignalBlocker(panel.recording):
                panel.recording.clear()
            panel.empty(message)

    def open(self, base, output, name):
        request = base, output, name
        if self.request != request:
            self.reset("Reading saved signals…")
            self.request = request
        if self.pending is None:
            saved = self.saved
            self.pending = start_background_read(lambda: _read(base, output, name, saved))
            self.timer.start()

    def _ready(self):
        if self.pending is None or not self.pending.done():
            return
        self.timer.stop()
        future, self.pending = self.pending, None
        try:
            saved = future.result()
            if saved is self.saved:
                return
            self.saved = saved
            _, rows, warnings = saved
            if not rows:
                self.reset("  ".join(warnings))
                if not warnings:
                    self.imu.empty(f"No saved motion data. Select {IMU_LABEL} and run the selected steps.")
                    self.sync.empty(f"Run Tracking with camera sync or process {IMU_LABEL} to see neural time coverage and gaps.")
                return
            selected = self.selected if self.selected in rows else next(
                (n for n, row in rows.items() if row.frames or row.digital), next(iter(rows)))
            self._select(selected)
        except Exception as exc:
            self.reset(f"Could not display saved signals · {exc}")

    def _select(self, name):
        if self.saved is None or not name:
            return
        _, rows, warnings = self.saved
        self.selected = name
        for panel in (self.imu, self.sync):
            panel.show_record(rows, name, warnings)
