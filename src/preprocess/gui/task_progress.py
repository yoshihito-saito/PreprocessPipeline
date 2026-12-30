"""GUI-thread display for the current local preparation and analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from queue import Empty, SimpleQueue

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget


class TaskProgress(QWidget):
    def __init__(self, elapsed_text, bar):
        super().__init__()
        self.setObjectName("executionProgressPanel")
        self.setAttribute(Qt.WA_StyledBackground)
        self._elapsed_text = elapsed_text
        self.selection = None
        self.current = None
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.drain)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.title = QLabel()
        self.title.setObjectName("miniHead")
        layout.addWidget(self.title)
        rows = QGridLayout()
        rows.setColumnStretch(0, 1)
        rows.setVerticalSpacing(2)
        self.rows = {}
        for row, stage in enumerate(("Session & Events", "LFP generation", "State scoring", "LFP Analysis", "Local work")):
            name = QLabel(stage)
            state = QLabel()
            state.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            rows.addWidget(name, row, 0)
            rows.addWidget(state, row, 1)
            self.rows[stage] = name, state
        layout.addLayout(rows)
        self.bar = bar
        layout.addWidget(self.bar)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.elapsed = QLabel()
        layout.addWidget(self.elapsed)
        layout.addStretch(1)

    def begin(self, selection, stages):
        self.selection = selection
        self._updates = SimpleQueue()
        self._start = datetime.now(timezone.utc)
        self.current = None
        self._reused = set()
        self._stages = stages
        for stage, (name, state) in self.rows.items():
            name.setVisible(stage in stages)
            state.setVisible(stage in stages)
            state.setText("Waiting")
        self.title.setText("Processing")
        self.update_stage(stages[0], "Starting…")
        self.drain()
        self._timer.start()
        # The worker only receives a reference to this job's queue, never a widget.
        updates = self._updates
        return lambda *event: updates.put(event)

    def drain(self):
        while True:
            try:
                event = self._updates.get_nowait()
            except Empty:
                break
            self.update_stage(*event)
        self.elapsed.setText("Elapsed " + self._elapsed_text(self._start, datetime.now(timezone.utc)))

    def update_stage(self, stage, detail, current=0, total=0):
        if self.current and stage != self.current:
            self.rows[self.current][1].setText("Reused" if self.current in self._reused else "Processed")
        self.current = stage
        if detail == "Reused":
            self._reused.add(stage)
        label = self.rows[stage][1]
        label.setText("Running")
        lines = detail.split(" · ") if stage == "LFP generation" else [detail]
        self.detail.setText("\n".join(lines))
        self.detail.setMinimumHeight(len(lines) * self.detail.fontMetrics().lineSpacing() + 2)
        self.bar.show()
        if total:
            # Long recordings can exceed the signed integer range of QProgressBar.
            self.bar.setRange(0, 1000)
            value = 1000 if current == total else min(999, round(1000 * current / total))
            self.bar.setValue(value)
            self.bar.setFormat(f"{value / 10:.1f}%")
        else:
            self.bar.setFormat("")
            self.bar.setRange(0, 0)

    def finish(self, status, detail=""):
        self._timer.stop()
        self.drain()
        self.title.setText(status)
        for stage in self._stages:
            state = self.rows[stage][1]
            if status == "Completed":
                state.setText("Reused" if stage in self._reused else "Completed")
            elif stage == self.current:
                state.setText(status)
            elif state.text() == "Waiting":
                state.setText("Not run")
        self.bar.hide()
        self.detail.setMinimumHeight(0)
        self.detail.setText(detail)
        self.current = None
