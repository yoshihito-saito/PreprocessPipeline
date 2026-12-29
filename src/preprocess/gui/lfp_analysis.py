"""LFP Analysis controls and the isolated detector process."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zlib
from copy import copy
from itertools import accumulate
from pathlib import Path

import numpy as np
from PySide6.QtCore import QFileSystemWatcher, QProcess, QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QLabel,
    QLineEdit, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

from src.preprocess.paths import reject_links
from src.preprocess.session_lineage import matching_session_sources, read_aster_continuity
from src.preprocess.transfer import file_digest
from src.preprocess.wildx_np import independent_lf_clock

from .background import start_background_read
from .lfp_detection import (
    DETECTOR_VERSION, RESULT_PREFIX, TARGETS, _blocks, _exclusive_output_lock, check_sources, event_path,
    _sleep_intervals, local_session_dir, result_identity, source_files, source_stamp, tagged_channels,
    verified_edges, verify_local_output,
)
from .lfp_recording import LfpRecording, _aligned_dat_events, save_session_copy
from .session_locks import SessionLocks


class LfpAnalysisControls(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.process: QProcess | None = None
        self._session_locks: SessionLocks | None = None
        self._event_viewer = None
        self._event_settings = None
        self._event_context = None
        self._event_scan = None
        self._event_scan_dirty = False
        self._tag_analysis_active = False
        self._event_stamps: dict[str, tuple] = {}
        self._event_issues: dict[str, str] = {}
        self.event_watcher = QFileSystemWatcher(self)
        self.event_timer = QTimer(self)
        self.event_timer.setSingleShot(True)
        self.event_timer.setInterval(180)
        self.event_timer.timeout.connect(self._scan_events)
        self.event_read_timer = QTimer(self)
        self.event_read_timer.setInterval(40)
        self.event_read_timer.timeout.connect(self._finish_event_scan)
        self.event_watcher.fileChanged.connect(self.schedule_event_scan)
        self.event_watcher.directoryChanged.connect(self.schedule_event_scan)
        self._buffer = b""
        self._results: list[str] = []
        self._saved_results: list[str] = []
        self._result_failed = False
        self._cancelled = False
        self._request_sent = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.targets = {}
        detectors = QGridLayout()
        detectors.setHorizontalSpacing(4)
        detectors.setVerticalSpacing(2)
        for index, (role, (name, *_rest)) in enumerate(TARGETS.items()):
            checkbox = QCheckBox(name)
            checkbox.toggled.connect(self.refresh)
            self.targets[role] = checkbox
            detectors.addWidget(checkbox, index // 2, index % 2)
        layout.addLayout(detectors)
        self.help = window._hint_label("")
        layout.addWidget(self.help)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.start = QLineEdit()
        self.start.setPlaceholderText("0")
        form.addRow("Start (s)", self.start)
        self.stop = QLineEdit()
        self.stop.setPlaceholderText("Recording end")
        form.addRow("Stop (s)", self.stop)
        self.state = QComboBox()
        self.state.addItems(["All", "Wake", "NREM", "REM"])
        form.addRow("Sleep state", self.state)
        self.metadata = QCheckBox("Use saved sleep / EMG")
        self.metadata.setToolTip(
            "Delta uses available NREM and low EMG. Dentate uses high EMG exclusion. "
            "Clear this option and choose All for an LFP-only run."
        )
        self.metadata.setChecked(True)
        layout.addLayout(form)
        layout.addWidget(self.metadata)

        advanced = QGroupBox()
        advanced_form = QFormLayout(advanced)
        advanced_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        advanced_form.setContentsMargins(2, 2, 2, 2)
        self.swr_threshold = self._threshold(2.5, 1.0)
        self.noise_threshold = self._threshold(3.0)
        self.delta_threshold = self._threshold(3.0)
        self.dentate_threshold = self._threshold(5.0)
        self.theta_cycles = self._threshold(3, 1.0)
        self.theta_cycles.setDecimals(0)
        for title, field in (
            ("SWR peak z", self.swr_threshold),
            ("Ripple noise limit z", self.noise_threshold),
            ("Delta amplitude z", self.delta_threshold),
            ("Dentate hilus z", self.dentate_threshold),
            ("Min. theta cycles", self.theta_cycles),
        ):
            advanced_form.addRow(title, field)
        window._add_disclosure(layout, "Detector options", advanced)
        self.run_panel = QWidget()
        run_layout = QVBoxLayout(self.run_panel)
        run_layout.setContentsMargins(5, 2, 5, 1)
        run_layout.setSpacing(3)
        self.output = window._hint_label("Tags and events save to Local work.")
        self.output.setAccessibleName("Local event output directory")
        run_layout.addWidget(self.output)

        self.cancel = QPushButton("Cancel detection")
        self.cancel.clicked.connect(self.cancel_detection)
        self.cancel.hide()
        run_layout.addWidget(self.cancel)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        run_layout.addWidget(self.progress)
        self.status = window._hint_label("")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.hide()
        run_layout.addWidget(self.status)
        self.event_status = window._hint_label("")
        self.event_status.setTextFormat(Qt.TextFormat.PlainText)
        self.event_status.hide()
        run_layout.addWidget(self.event_status)

    def show_status(self, summary: str, detail: str = "") -> None:
        self.status.setText(summary)
        self.status.setToolTip(detail)
        self.status.setVisible(bool(summary))

    @staticmethod
    def _threshold(default: float, minimum: float = 0.0) -> QDoubleSpinBox:
        field = QDoubleSpinBox()
        field.setDecimals(2)
        field.setRange(minimum, 1000)
        field.setValue(default)
        return field

    def sync_destination(self, settings) -> None:
        viewer = None if self.window._behavior_active() else self.window._lfp_viewer
        if viewer is not None and (viewer.selection_unconfirmed or viewer.metadata_stale or viewer._source_invalid):
            viewer = None
        context = (settings.local_root, settings.existing_session_dir, settings.basepath, settings.source_basepath,
                   settings.multi_day_enabled, self.window._recording_root(settings))
        if context != self._event_context or viewer is not self._event_viewer:
            self.clear_event_binding()
            self._event_context = context
            self._event_viewer = viewer
            self._event_settings = settings
            self.output.setToolTip("")
            self.schedule_event_scan()
        analysis_active = viewer is not None and self.window._lfp_analysis_active()
        if analysis_active:
            self._sync_manual_bad(settings, viewer)
            if not self._tag_analysis_active:
                self.schedule_event_scan()
        self._tag_analysis_active = analysis_active
        self.refresh()

    def clear_event_binding(self) -> None:
        self.event_timer.stop()
        self.event_read_timer.stop()
        if self._event_scan is not None:
            self._event_scan.cancel()
            self._event_scan = None
        self._event_scan_dirty = False
        self._set_event_watches(set())
        if self._event_viewer is not None:
            self._event_viewer.remove_detected_events()
        self._event_viewer = None
        self._event_settings = None
        self._event_context = None
        self._event_stamps.clear()
        self._event_issues.clear()
        self.event_status.hide()

    def schedule_event_scan(self, *_args) -> None:
        if self._event_scan is not None:
            self._event_scan_dirty = True
        elif self._event_viewer is not None:
            self.event_timer.start()

    def _set_event_watches(self, paths: set[str]) -> None:
        active = set(self.event_watcher.files()) | set(self.event_watcher.directories())
        if active - paths:
            self.event_watcher.removePaths(sorted(active - paths))
        if paths - active:
            self.event_watcher.addPaths(sorted(paths - active))

    def refresh(self, *_args) -> None:
        viewer = self.window._lfp_viewer
        checked = [target for target, widget in self.targets.items() if widget.isChecked()]
        detail = []
        if viewer is not None:
            for target in checked:
                try:
                    tagged_channels(target, viewer.tags, viewer.recording.count, viewer.recording.protected)
                except ValueError as exc:
                    detail.append(f"{TARGETS[target][0]}: {exc}")

        self.help.setText("\n".join(detail))
        self.help.setVisible(bool(detail))

    @staticmethod
    def _local_output(settings) -> Path:
        existing = Path(settings.existing_session_dir) if settings.existing_session_dir else None
        return local_session_dir(settings.local_root_path, existing, settings.basename)

    def saved_lfp(self, settings) -> Path:
        return self.resolve_saved_lfp(settings, self.window._recording_root(settings))

    @staticmethod
    def find_saved_lfp(settings, root) -> Path | None:
        if root is None or settings.multi_day_enabled:
            raise ValueError("Select one Basepath for LFP analysis.")
        roots = (LfpAnalysisControls._local_output(settings), settings.local_output_dir, root, settings.basepath_path)
        for folder in roots:
            if folder is None:
                continue
            candidate = (folder / f"{settings.basename}.lfp").resolve()
            if candidate.is_file() and candidate.with_suffix(".session.mat").is_file():
                return candidate
        return None

    @staticmethod
    def resolve_saved_lfp(settings, root) -> Path:
        path = LfpAnalysisControls.find_saved_lfp(settings, root)
        if path is None:
            raise ValueError("No matching .lfp and .session.mat found in Local work output or Basepath.")
        return path

    def _validate_timeline(self, viewer, lfp: LfpRecording) -> None:
        recording = viewer.recording
        if not viewer.source_available(force=True) or viewer.metadata_stale:
            raise ValueError("Reload the recording after the source or channel metadata change.")
        if self._validate_timeline_metadata(recording, lfp):
            viewer.refresh_state()

    @staticmethod
    def _validate_timeline_metadata(recording, lfp: LfpRecording) -> bool:
        if not recording.metadata_current():
            raise ValueError("Reload the recording after the source or channel metadata change.")
        adopted = False
        if recording.session_path is not None and source_stamp(recording.session_path) != recording.session_source_stamp:
            adopted = recording.adopt_aster_session()
            if not adopted:
                raise ValueError("The displayed session metadata changed. Reload the preview.")
        if recording.map_invalid or recording.xml_mapping_error or lfp.map_invalid or lfp.xml_mapping_error:
            raise ValueError("Load a verified XML / channel configuration before detection.")
        same_folder = recording.basepath == lfp.basepath
        if (recording.count != lfp.count or (recording.map_layout is not None and recording.map_layout != lfp.map_layout)
                or (not same_folder and (not recording.map_layout or recording.map_layout != lfp.map_layout))):
            raise ValueError("DAT and saved LFP do not have a verified common channel layout.")
        edges = verified_edges(lfp)
        if recording.source_kind == "LFP":
            if recording.path != lfp.path:
                raise ValueError("Preview the saved LFP used for detection.")
            return adopted
        if not recording.event_mergepoints_current():
            raise ValueError("DAT MergePoints changed. Reload signal preview from the Recording menu.")
        independent_lf = independent_lf_clock(lfp.path)
        raw_edges = (0, *accumulate(chunk.samples for chunk in recording.chunks))
        if len(recording.chunks) == 1 and recording.filter_edges is not None:
            raw_edges = recording.filter_edges
        within_one_sample = (
            len(raw_edges) == len(edges)
            and np.allclose(np.asarray(raw_edges) / recording.rate, np.asarray(edges) / lfp.rate,
                            rtol=0, atol=1 / lfp.rate + 1e-9)
        )
        # A single selected epoch still needs an identified entry in the saved LFP's MergePoints.
        aligned = (not getattr(recording, "explicit_subsession_selection", False) and same_folder
                   and recording.event_timeline_verified)
        mergepoints = lfp.mergepoints_path
        if not aligned and getattr(recording, "acquisition_clock_verified", False):
            aligned = (mergepoints is not None and mergepoints.is_file()
                       and _aligned_dat_events(lfp.basepath, lfp.basename, list(recording.epoch_names),
                                               recording.chunks, recording.rate))
        if independent_lf or not aligned or recording.display_filter_boundary_error() or not within_one_sample:
            raise ValueError("DAT and saved LFP clocks could not be verified together.")
        return adopted

    def _sync_manual_bad(self, settings, viewer) -> None:
        primary = self.window._viewer_for_settings(settings)
        if viewer is primary:
            return
        manual = settings.preprocess.reject_channels
        if not manual:
            viewer.set_manual_bad([])
            return
        issue = "Ephys exclusions cannot be mapped to the saved LFP channel layout."
        if primary is None:
            viewer.set_manual_bad([], issue=issue)
            return
        raw, lfp = primary.recording, viewer.recording
        try:
            if (not self.window._viewer_metadata_matches(settings, primary)
                    or raw.pipeline_channel_ids is None or not set(manual).issubset(raw.pipeline_channel_ids)
                    or raw.count != lfp.count or raw.map_layout != lfp.map_layout):
                raise ValueError(issue)
            same_session = raw.session_path is not None and raw.session_path == lfp.session_path
            if not same_session:
                if not raw.map_layout:
                    raise ValueError(issue)
                self._validate_timeline(primary, lfp)
        except (OSError, ValueError, KeyError, TypeError, NotImplementedError, MatReadError):
            viewer.set_manual_bad([], issue=issue)
        else:
            viewer.set_manual_bad(raw.viewer_bad_from_pipeline(manual))

    def _analysis_inputs(self):
        settings = self.window._collect_settings()
        viewer = self.window._viewer_for_settings(settings, for_analysis=True)
        if viewer is None:
            raise ValueError("Select a recording and assign its channel tags.")
        recording = self._matching_lfp(settings, viewer)
        self._sync_manual_bad(settings, viewer)
        if viewer.manual_bad_issue:
            raise ValueError(viewer.manual_bad_issue)
        return settings, viewer, recording

    def _matching_lfp(self, settings, viewer) -> LfpRecording:
        path = self.saved_lfp(settings)
        recording = self._lfp_for_preview(path, viewer.recording)
        self._validate_timeline(viewer, recording)
        return recording

    @staticmethod
    def _lfp_for_preview(path: Path, visible) -> LfpRecording:
        if visible.source_kind == "LFP" and visible.path == path and (
            visible.map_path is None or visible.map_path.parent == path.parent
        ) and (visible.xml_stamp is None or visible.xml_path.resolve().parent == path.parent):
            return visible
        return LfpRecording(path, load_events=False)

    @staticmethod
    def _tag_copy_path(destination: Path, basename: str) -> Path:
        return destination / f"{basename}.lfp-viewer.session.mat"

    @staticmethod
    def _tag_source(recording: LfpRecording) -> str:
        paths = [recording.path, recording.session_path, recording.xml_path, recording.map_path]
        return json.dumps({str(path.resolve()): source_stamp(path) for path in paths if path is not None},
                          sort_keys=True)

    def _sync_tag_destination(self, viewer, destination: Path | None) -> bool:
        if destination != viewer.tag_destination:
            if viewer.tag_destination is not None and viewer.has_unsaved_assignments():
                viewer.tag_destination_blocked = True
                viewer.tag_copy_message = "Local work changed. Restore the previous folder or discard tag edits."
                viewer.refresh_state()
                return False
            if viewer.local_tags_loaded:
                viewer.load_tag_values(viewer.recording.source_tags)
            viewer.tag_destination = destination
            viewer.tag_copy_stamp = None
            viewer.local_tags_loaded = False
            viewer.tag_copy_message = ""
        if viewer.tag_destination_blocked:
            viewer.tag_destination_blocked = False
            viewer.tag_copy_message = ""
            viewer.refresh_state()
        return True

    def _load_local_tags(self, viewer, settings, destination: Path, lfp: Path | None) -> None:
        if not self._sync_tag_destination(viewer, destination):
            return
        copy = self._tag_copy_path(destination, viewer.recording.basename)
        try:
            reject_links(copy)
            stamp = source_stamp(copy)
            basis = self._timeline_source_stamps(lfp) if lfp is not None else ()
            observed = (stamp, basis)
            if observed == viewer.tag_copy_stamp:
                return
            if viewer.has_unsaved_assignments():
                if stamp is not None or viewer.local_tags_loaded:
                    raise ValueError("Local tag copy changed. Discard tag edits to reload it.")
                return
            if stamp is None:
                if viewer.local_tags_loaded:
                    viewer.load_tag_values(viewer.recording.source_tags)
                viewer.local_tags_loaded = False
                viewer.tag_copy_message = ""
            elif lfp is not None:
                recording = self._matching_lfp(settings, viewer)
                tags = recording.read_copy(copy, auto_source=self._tag_source(recording))
                if source_stamp(copy) != stamp:
                    raise ValueError("The local tag copy changed while being read.")
                viewer.load_tag_values(tags)
                viewer.local_tags_loaded = True
                viewer.tag_copy_message = "Loaded local channel tags."
            else:
                raise ValueError("Local tags need a matching saved LFP.")
            viewer.tag_copy_stamp = observed
        except (KeyError, OSError, TypeError, ValueError, NotImplementedError, MatReadError, zlib.error) as exc:
            viewer.tag_copy_message = str(exc)
        viewer.refresh_state()
        self.refresh()

    def _save_local_tags(self, recording, path: Path, tags, expected, request: dict) -> None:
        destination = path.parent
        raw_roots = [Path(item) for item in request["raw_roots"]]
        verify_local_output(destination, recording.path, raw_roots)
        destination.mkdir(parents=True, exist_ok=True)
        verify_local_output(destination, recording.path, raw_roots)
        lock = path.with_name(f".{path.name}.lock")
        with _exclusive_output_lock(lock), tempfile.TemporaryDirectory(dir=destination) as staging:
            temporary = Path(staging) / path.name
            source = self._tag_source(recording)
            save_session_copy(recording, temporary, tags, auto_source=source)
            recording.read_copy(temporary, auto_source=source)
            check_sources(request["sources"])
            if result_identity(path) != expected:
                raise ValueError("The local tag copy changed after confirmation. Existing tags were kept.")
            if expected is not None:
                os.replace(temporary, path)
            elif os.name == "nt":
                temporary.rename(path)
            else:
                os.link(temporary, path)

    def _release_session_locks(self) -> None:
        if self._session_locks is not None:
            self._session_locks.release()
            self._session_locks = None

    def detector_settings(self) -> dict:
        return {
            "state": self.state.currentText(), "metadata": self.metadata.isChecked(),
            "swr_threshold": self.swr_threshold.value(), "noise_threshold": self.noise_threshold.value(),
            "delta_threshold": self.delta_threshold.value(), "dentate_threshold": self.dentate_threshold.value(),
            "theta_cycles": int(self.theta_cycles.value()),
        }

    def selection(self, settings):
        viewer = self.window._viewer_for_settings(settings, for_analysis=True)
        if viewer is None:
            raise ValueError("Select a recording and assign channels under LFP Analysis.")
        targets = tuple(target for target, check in self.targets.items() if check.isChecked())
        if not targets:
            raise ValueError("Choose at least one detector under LFP Analysis.")
        for target in targets:
            tagged_channels(target, viewer.tags, viewer.recording.count, viewer.recording.protected)
        return (targets, self.start.text(), self.stop.text(), self.detector_settings(),
                {key: tuple(values) for key, values in viewer.tags.items()},
                tuple(settings.preprocess.reject_channels))

    def start_detection(self, *, overwrite=False) -> None:
        if self.process is not None:
            return
        try:
            settings, viewer, recording = self._analysis_inputs()
            start = float(self.start.text()) if self.start.text().strip() else 0.0
            stop = float(self.stop.text()) if self.stop.text().strip() else None
            end = recording.duration if stop is None else stop
            if not 0 <= start < end <= recording.duration + 1e-9:
                raise ValueError(f"Enter a range inside the {recording.duration:.6f} s LFP.")
            targets = [target for target, check in self.targets.items() if check.isChecked()]
            if not targets:
                raise ValueError("Choose at least one detector.")
            destination = self._local_output(settings)
            if not self._sync_tag_destination(viewer, destination):
                raise ValueError(viewer.tag_copy_message)
            preview_tags = {key: list(channels) for key, channels in viewer.tags.items()}
            self._load_local_tags(viewer, settings, destination, recording.path)
            if viewer.tags != preview_tags:
                raise ValueError("Local channel tags changed. Review the assignments and run detection again.")
            tags = dict(preview_tags)
            tags["Bad"] = sorted(set(tags["Bad"]) | viewer.recording.protected | recording.protected)
            for target in targets:
                tagged_channels(target, tags, recording.count, recording.protected)
            recording.validate_assignment_save(preview_tags)
            blocks = list(_blocks(verified_edges(recording), recording.rate, start, min(end, recording.duration)))
            longest = max((last - first for _, _, first, last in blocks), default=0)
            minimum = 3 if set(targets) <= {"Theta", "SlowWave"} else 0.5
            if longest < max(64, round(recording.rate * minimum)):
                raise ValueError("The selected LFP range is too short for these detectors.")
            state = self.state.currentText()
            use_metadata = self.metadata.isChecked()
            use_nrem = (state == "All" and "SlowWave" in targets and use_metadata
                        and recording.path.with_suffix(".SleepState.states.mat").is_file())
            use_emg = (bool({"SlowWave", "DentateSpike"}.intersection(targets)) and use_metadata
                       and recording.path.with_suffix(".EMGFromLFP.LFP.mat").is_file())
            if independent_lf_clock(recording.path) and (
                state != "All" or use_nrem or use_emg
            ):
                raise ValueError("Choose All states and clear saved sleep / EMG for this independent LFP clock.")
            if state != "All" or use_nrem:
                _sleep_intervals(recording, "NREM" if use_nrem else state)
            copy = self._tag_copy_path(destination, recording.basename)
            copy_before = result_identity(copy)
            if copy_before is not None:
                observed = viewer.tag_copy_stamp
                if observed is None or observed[0] != copy_before["stamp"]:
                    raise ValueError(f"Review the local tag copy before replacing it. {viewer.tag_copy_message}")
                recording.read_copy(copy, auto_source=self._tag_source(recording))
            raw_source = settings.preprocess_source_path
            raw_roots = [raw_source.expanduser().absolute()] if raw_source is not None else []
            verify_local_output(destination, recording.path, raw_roots)
            sources = source_files(recording.path, recording.xml_path, recording.map_path)
            if not overwrite:
                from ..products import existing_product
                from .lfp_viewer import LfpViewer

                pending = []
                for target in targets:
                    path = existing_product(destination, recording.path.parent,
                                            event_path(destination, recording.basename, target).name)
                    if path is None and settings.basepath_path is not None:
                        path = existing_product(None, settings.basepath_path,
                                                event_path(destination, recording.basename, target).name)
                    if path is None:
                        pending.append(target)
                        continue
                    reject_links(path)
                    field = TARGETS[target][1]
                    payload = loadmat(path, simplify_cells=True, variable_names=[field])[field]
                    info = json.loads(payload["detectorinfo"]["preprocessPipeline"])
                    if (info.get("version") != DETECTOR_VERSION or info.get("lfp") != str(recording.path)
                            or info.get("interval_seconds") != [start, min(end, recording.duration)]
                            or info.get("tags") != tags or info.get("settings") != self.detector_settings()
                            or (info.get("sources") != sources and not matching_session_sources(
                                info.get("sources"), sources, recording.session_path,
                                read_aster_continuity(recording.session_path)))):
                        raise ValueError(f"Existing detector results do not match. Review before overwrite: {path}")
                    LfpViewer.read_detected_event_lane(path, target, recording.duration, payload)
                    self.window._append_log(f"Reused LFP events · {path}\n")
                if not pending:
                    self.show_status("Reused matching LFP events.")
                    self.schedule_event_scan()
                    return
                targets = pending
            expected = {target: result_identity(event_path(destination, recording.basename, target))
                        for target in targets}
            if not overwrite and any(value is not None for value in expected.values()):
                raise ValueError("An event output appeared during preparation. Review the selected files.")
            request = {
                "lfp": str(recording.path), "xml": str(recording.xml_path) if recording.xml_stamp else "",
                "chanmap": str(recording.map_path) if recording.map_path else "",
                "sources": sources,
                "targets": targets, "tags": tags, "start": start, "stop": stop,
                "output": str(destination), "local_root": str(settings.local_root_path.expanduser().absolute()),
                "existing": str(Path(settings.existing_session_dir).expanduser().absolute())
                if settings.existing_session_dir else "",
                "raw_roots": [str(path) for path in raw_roots],
                "expected": expected, "cancel_on_stdin_eof": True,
                "settings": self.detector_settings(),
            }
        except ImportError as exc:
            self.show_status('Install the [lfp] extra to run detection.',
                             f'{exc}\nIn the preprocessing environment, run python -m pip install -e ".[lfp]".')
            return
        except (ValueError, OSError, KeyError, TypeError, NotImplementedError, MatReadError, zlib.error) as exc:
            self.show_status("Check the detection setup.", str(exc))
            self.window._append_warning_log(f"LFP detection setup: {exc}\n")
            return
        existing = [target for target in targets if expected[target] is not None]
        cleared = recording.cleared_roles(preview_tags)
        if existing or cleared:
            paths = "\n".join(f"{TARGETS[target][0]}: {event_path(destination, recording.basename, target)}"
                              for target in existing)
            message = f"Range: {start:g} to {end:g} s."
            if existing:
                message += (
                    "\nSuccessful detection will replace each listed file in full, including manual edits. "
                    "A partial range or zero detected events still replaces the entire file.\n\n"
                    f"{paths}"
                )
            if cleared:
                message += f"\n\nEmpty roles will be omitted from the local tag copy: {', '.join(cleared)}."
            answer = QMessageBox.question(
                self, "Confirm detection and local changes", message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            try:
                current, current_viewer, current_lfp = self._analysis_inputs()
                if (current_viewer is not viewer or current_lfp.path != recording.path
                        or viewer.tags != preview_tags
                        or self._local_output(current) != destination):
                    raise ValueError("The source or local destination changed. Confirm the run again.")
                check_sources(request["sources"])
            except (ValueError, OSError, KeyError, TypeError, NotImplementedError, MatReadError) as exc:
                self.show_status("Check the detection setup.", str(exc))
                self.window._append_warning_log(f"LFP detection setup: {exc}\n")
                return
        try:
            verify_local_output(destination, recording.path, raw_roots)
            destination.mkdir(parents=True, exist_ok=True)
            verify_local_output(destination, recording.path, raw_roots)
            self._session_locks = SessionLocks(destination, recording.basepath)
            from src.execution.session import active_session_claim

            for folder in (destination, recording.basepath):
                claim = active_session_claim(pipeline_root=Path(), session_dir=folder)
                if claim and claim.get("owner") == "CellExplorer":
                    raise RuntimeError(f"CellExplorer still owns this session: {folder}")
            check_sources(request["sources"])
            for target in targets:
                if result_identity(event_path(destination, recording.basename, target)) != expected[target]:
                    raise ValueError("An event result changed after confirmation. Confirm the run again.")
            self._save_local_tags(recording, copy, preview_tags, copy_before, request)
            try:
                viewer.tag_copy_stamp = (source_stamp(copy), self._timeline_source_stamps(recording.path))
            except OSError:
                viewer.tag_copy_stamp = None
            viewer.local_tags_loaded = True
            viewer.tag_copy_message = "Channel tags saved to Local work."
            viewer.mark_tags_saved()
            self.window._append_log(f"Saved local channel tags: {copy}\n")

            process = QProcess(self)
            process.setProgram(sys.executable)
            process.setArguments(["-m", "src.preprocess.gui.lfp_detection"])
            from .app import REPO_ROOT

            process.setWorkingDirectory(str(REPO_ROOT))
            process.started.connect(lambda: self._send_request(process, request))
            process.readyReadStandardOutput.connect(self._read_output)
            process.readyReadStandardError.connect(self._log_stderr)
            process.finished.connect(self._finished)
            process.errorOccurred.connect(self._process_error)
            self.process = process
            self._results[:] = ["Channel tags saved to Local work."]
            self._saved_results.clear()
            self._result_failed = False
            self._buffer = b""
            self._cancelled = False
            self._request_sent = False
            self.progress.setRange(0, 0)
            self.progress.show()
            self.show_status("Starting LFP detection…", "\n".join(self._results))
            self.cancel.setEnabled(True)
            self.cancel.show()
            self.refresh()
            process.start()
        except Exception as exc:
            self.process = None
            self._release_session_locks()
            self.cancel.hide()
            self.progress.hide()
            self.refresh()
            self.show_status("Could not start LFP detection.", str(exc))
            self.window._append_warning_log(f"Could not start LFP detection: {exc}\n")

    def _send_request(self, process: QProcess, request: dict) -> None:
        process.write((json.dumps(request, allow_nan=False) + "\n").encode("utf-8"))
        self._request_sent = True
        if self._cancelled:
            process.closeWriteChannel()

    def cancel_detection(self) -> None:
        if self.process is not None:
            self._cancelled = True
            self.cancel.setEnabled(False)
            self.show_status("Cancelling after the current block…", "\n".join(self._results))
            if self._request_sent:
                self.process.closeWriteChannel()

    def _read_output(self) -> None:
        if self.process is None:
            return
        lines = (self._buffer + bytes(self.process.readAllStandardOutput())).split(b"\n")
        self._buffer = lines.pop()
        for line in lines:
            text = line.decode(errors="replace").strip()
            noise, separator, payload = text.partition(RESULT_PREFIX)
            if noise:
                self.window._append_log(noise + "\n")
            if not separator:
                continue
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                self.window._append_warning_log("An LFP worker progress message could not be read.\n")
                continue
            kind = event["kind"]
            if kind == "progress":
                self.progress.setRange(0, event["total"])
                self.progress.setValue(event["value"])
                if not self._cancelled:
                    self.show_status(f"Running {TARGETS[event['target']][0]}…", "\n".join(self._results))
            elif kind == "saved":
                self._report_saved(event)
            elif kind == "failed":
                self._result_failed = True
                failure = f"{TARGETS[event['target']][0]}: {event['message']}"
                self._results.append(failure)
                self.window._append_warning_log(f"{failure}\n")
            elif kind == "cancelled":
                self._cancelled = True
            elif kind == "error":
                self._result_failed = True
                self._results.append(event["message"])
                self.window._append_warning_log(f"{event['message']}\n")
            elif kind == "done" and self.progress.maximum() > 0:
                self.progress.setValue(self.progress.maximum())

    def _report_saved(self, event: dict) -> None:
        label = TARGETS[event["target"]][0]
        note = f"{label}: {event['count']} saved"
        from ..transfer import finish_output_changes

        path = Path(event["path"])
        try:
            finish_output_changes(path.parent, path.parent.name, saved=path)
        except (OSError, ValueError, KeyError) as exc:
            self.window._append_warning_log(f"Review local detector files manually before copying: {exc}\n")
        self.schedule_event_scan()
        self._saved_results.append(note)
        self._results.append(note)
        self.window._append_log(f"{note}\n{event['path']}\n")

    def _log_stderr(self) -> None:
        if self.process is not None:
            text = bytes(self.process.readAllStandardError()).decode(errors="replace")
            if text:
                self.window._append_log(text)

    def _process_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart and self.process is not None:
            message = self.process.errorString()
            self._results.append(message)
            self.window._append_warning_log(f"{message}\n")
            self._finished(-1)

    def _finished(self, exit_code, *_args) -> None:
        process = self.process
        if process is None:
            return
        self._read_output()
        self._log_stderr()
        self.process = None
        self._release_session_locks()
        process.deleteLater()
        self.cancel.hide()
        self.progress.hide()
        saved = len(self._saved_results)
        if self._cancelled:
            summary = "Cancelled. Completed files were kept."
        elif self._result_failed or exit_code != 0:
            summary = "Partial failure. See Log." if saved else "Detection failed. See Log."
        elif saved == 1:
            summary = self._saved_results[0]
        elif saved:
            summary = f"{saved} detection results saved."
        else:
            summary = "No event results were saved. See Log."
        self.show_status(summary, "\n".join(self._results))
        self.refresh()

    def _scan_events(self) -> None:
        viewer, settings = self._event_viewer, self._event_settings
        if (viewer is None or viewer is not self.window._lfp_viewer or viewer._source_invalid
                or viewer.metadata_stale or viewer.selection_unconfirmed):
            return
        current = copy(viewer.recording)
        source = viewer._source_stamp
        root = self._event_context[-1]
        known = self._event_stamps.copy()
        self._event_scan = start_background_read(
            lambda: LfpAnalysisControls._read_events(settings, root, current, source, known),
        )
        self.event_read_timer.start()

    def _finish_event_scan(self) -> None:
        future = self._event_scan
        if future is None or not future.done():
            return
        self._event_scan = None
        self.event_read_timer.stop()
        viewer, settings = self._event_viewer, self._event_settings
        if (viewer is None or viewer is not self.window._lfp_viewer or viewer._source_invalid
                or viewer.metadata_stale or viewer.selection_unconfirmed):
            return
        if self._event_scan_dirty:
            self._event_scan_dirty = False
            self.schedule_event_scan()
            return
        try:
            destination, lfp_path, watches, basis, updates, retry = future.result()
        except Exception as exc:
            viewer.remove_detected_events()
            self._event_stamps.clear()
            self.event_status.setText("Saved events could not be verified for this recording.")
            self.event_status.setToolTip(str(exc))
            self.event_status.show()
            return
        self._set_event_watches(watches)
        self.output.setToolTip(str(destination) if destination is not None else "")
        if self.window._lfp_analysis_active():
            if destination is not None:
                self._load_local_tags(viewer, settings, destination, lfp_path)
            else:
                self._sync_tag_destination(viewer, None)
        for target, (files, lane, errors) in updates.items():
            self._event_stamps[target] = basis, files
            if lane is None:
                viewer.remove_detected_events({target})
            else:
                viewer.add_detected_event_lane(target, lane, focus=False)
            if errors:
                self._event_issues[target] = "\n".join(errors)
            else:
                self._event_issues.pop(target, None)
        self.event_status.setText("Some saved events could not be matched to this recording.")
        self.event_status.setToolTip("\n".join(self._event_issues.values()))
        self.event_status.setVisible(bool(self._event_issues))
        if retry:
            self.schedule_event_scan()

    @staticmethod
    def _read_events(settings, root, current, signal_stamp, known):
        from .lfp_viewer import LfpViewer

        try:
            destination = LfpAnalysisControls._local_output(settings)
        except (OSError, ValueError):
            destination = None
        candidates = tuple(dict.fromkeys(path for path in (destination, current.basepath) if path is not None))
        try:
            lfp_path = LfpAnalysisControls.resolve_saved_lfp(settings, root)
        except (OSError, ValueError):
            lfp_path = None
        if lfp_path is not None and lfp_path.parent not in candidates:
            candidates += (lfp_path.parent,)
        paths = {
            target: [path for folder in candidates
                     for path in LfpAnalysisControls._result_paths(folder, current.basename, target)]
            for target in TARGETS
        }
        watches = set()
        for folder in candidates:
            nearest = next((parent for parent in (folder, *folder.parents) if parent.is_dir()), None)
            if nearest is not None:
                watches.add(str(nearest))
        observations = {}
        for target, files in paths.items():
            stamps = []
            for path in files:
                try:
                    stamp = source_stamp(path)
                except OSError:
                    stamp = None
                if stamp is not None:
                    watches.add(str(path))
                    stamps.append((path, tuple(stamp)))
            observations[target] = tuple(stamps)
        saved_basis = () if lfp_path is None else LfpAnalysisControls._timeline_source_stamps(lfp_path)
        sources = dict(saved_basis)
        if current.source_kind == "DAT":
            try:
                sources[str(current.dat_event_mergepoints)] = current.event_mergepoints_identity()
            except OSError:
                sources[str(current.dat_event_mergepoints)] = None
        if destination is not None:
            tag_copy = LfpAnalysisControls._tag_copy_path(destination, current.basename)
            if tag_copy.is_file():
                watches.add(str(tag_copy))
        source_basis = tuple(sources.items())
        watches.update(name for name, stamp in source_basis if stamp is not None)
        changed = {target: files for target, files in observations.items()
                   if known.get(target) != (source_basis, files)}

        matching = None
        match_error = ""
        has_events = any(changed.values())
        if has_events:
            if not current.metadata_current():
                raise ValueError("The displayed channel metadata changed. Reload the signal preview.")
            if tuple(LfpViewer._file_stamp(path) for path in current.source_paths) != signal_stamp:
                raise ValueError("The displayed signal files changed. Reload the signal preview.")
        if lfp_path is not None and has_events:
            try:
                candidate = LfpAnalysisControls._lfp_for_preview(lfp_path, current)
                LfpAnalysisControls._validate_timeline_metadata(current, candidate)
                matching = candidate
            except (OSError, KeyError, ValueError, TypeError, NotImplementedError, MatReadError) as exc:
                match_error = str(exc)
        try:
            source_info = (source_files(matching.path, matching.xml_path, matching.map_path)
                           if matching is not None else None)
        except OSError as exc:
            matching, source_info, match_error = None, None, str(exc)
        updates = {}
        retry = False
        for target, files in changed.items():
            lane = None
            errors = []
            for path, snapshot in files:
                try:
                    reject_links(path)
                    field = TARGETS[target][1]
                    variables = [field, "SWR", "swr", "ripples"] if target == "Ripple" else [field]
                    data = loadmat(path, simplify_cells=True, variable_names=variables)
                    payload = next((data[name] for name in variables if isinstance(data.get(name), dict)), None)
                    if payload is None:
                        raise ValueError("No compatible CellExplorer event payload.")
                    if source_stamp(path) != list(snapshot):
                        retry = True
                        raise ValueError("Event file changed while it was read.")
                    info = payload.get("detectorinfo")
                    provenance = info.get("preprocessPipeline") if isinstance(info, dict) else None
                    if provenance is not None:
                        meta = json.loads(provenance)
                        if (not isinstance(meta, dict) or matching is None or meta.get("version") != DETECTOR_VERSION
                                or meta.get("lfp") != str(matching.path)):
                            raise ValueError(match_error or "Result belongs to different LFP data or metadata.")
                        if meta.get("sources") != source_info and not matching_session_sources(
                            meta.get("sources"), source_info, matching.session_path,
                            read_aster_continuity(matching.session_path),
                        ):
                            raise ValueError("Result belongs to different LFP data or metadata.")
                    elif not LfpAnalysisControls._legacy_events_match(path.parent, current, matching):
                        raise ValueError(match_error or "Legacy event timestamps cannot be verified for this preview.")
                    lane = LfpViewer.read_detected_event_lane(
                        path, target, matching.duration if matching is not None else current.duration, payload,
                    )
                except (OSError, KeyError, ValueError, TypeError, NotImplementedError, MatReadError) as exc:
                    errors.append(f"{path.name}: {exc}")
                else:
                    break
            updates[target] = files, lane, errors
        if any(lane is not None for _, lane, _ in updates.values()):
            if tuple(LfpViewer._file_stamp(path) for path in current.source_paths) != signal_stamp:
                raise ValueError("The signal files changed while saved events were read.")
            if not current.metadata_current():
                raise ValueError("The channel metadata changed while saved events were read.")
            if ((lfp_path is not None and LfpAnalysisControls._timeline_source_stamps(lfp_path) != saved_basis)
                    or (current.source_kind == "DAT"
                        and current.event_mergepoints_identity() != sources[str(current.dat_event_mergepoints)])):
                return destination, lfp_path, watches, source_basis, {}, True
        return destination, lfp_path, watches, source_basis, updates, retry

    @staticmethod
    def _result_paths(folder: Path, basename: str, target: str) -> tuple[Path, ...]:
        path = event_path(folder, basename, target)
        return (path, folder / f"{basename}.swr.events.mat") if target == "Ripple" else (path,)

    @staticmethod
    def _timeline_source_stamps(path: Path) -> tuple:
        try:
            return tuple((name, tuple(stamp) if stamp is not None else None)
                         for name, stamp in source_files(path).items())
        except OSError:
            return ()

    @staticmethod
    def _legacy_events_match(folder: Path, recording, matching: LfpRecording | None) -> bool:
        if (folder == recording.basepath and recording.event_timeline_verified
                and recording.source_kind == "DAT" and recording.event_mergepoints_current()
                and not independent_lf_clock(folder / f"{recording.basename}.lfp")):
            return True
        if matching is None:
            return False
        if folder == matching.basepath:
            return True
        metadata = folder / f"{matching.basename}.session.mat"
        reject_links(metadata)
        return metadata.is_file() and file_digest(metadata) == file_digest(matching.session_path)
