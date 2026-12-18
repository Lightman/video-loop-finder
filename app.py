"""Desktop interface for the loop-point detector."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from shiboken6 import delete

from PySide6.QtCore import QObject, Qt, QThread, QUrl, QSettings, Signal, Slot
from PySide6.QtGui import QPalette
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDoubleSpinBox, QFileDialog,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QSpinBox, QProgressBar, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QHeaderView)

from detector import VIDEO_EXTENSIONS, Settings, _float_or, read_report, timestamp, tool, worker


class BatchRunner(QObject):
    progress = Signal(str, str, float)
    finished_file = Signal(dict)
    finished = Signal()

    def __init__(self, paths: list[str], settings: Settings, workers: int):
        super().__init__()
        self.paths = paths
        self.settings = settings
        self.workers = workers
        self.manager = None
        self.cancel_event = None
        self.cancel_requested = False

    def cancel(self):
        self.cancel_requested = True
        if self.cancel_event is not None:
            self.cancel_event.set()

    @Slot()
    def run(self):
        unfinished = set(self.paths)
        cancel_applied = False
        try:
            self.manager = multiprocessing.Manager()
            self.cancel_event = self.manager.Event()
            if self.cancel_requested:
                self.cancel_event.set()
            messages = self.manager.Queue()
            with concurrent.futures.ProcessPoolExecutor(max_workers=self.workers) as pool:
                futures = {pool.submit(worker, path, self.settings, self.cancel_event, messages): path
                           for path in self.paths}
                pending = set(futures)
                while pending:
                    if self.cancel_requested and not cancel_applied:
                        cancel_applied = True
                        self.cancel_event.set()
                        for future in pending:
                            future.cancel()
                    latest: dict[str, tuple[str, float]] = {}
                    try:
                        path, stage, fraction = messages.get(timeout=0.10)
                        latest[path] = (stage, fraction)
                        while True:
                            path, stage, fraction = messages.get_nowait()
                            latest[path] = (stage, fraction)
                    except queue.Empty:
                        pass
                    for path, (stage, fraction) in latest.items():
                        self.progress.emit(path, stage, fraction)
                    for future in list(pending):
                        if future.done():
                            pending.remove(future)
                            file_path = futures[future]
                            try:
                                result = future.result()
                            except concurrent.futures.CancelledError:
                                result = {"path": file_path, "cancelled": True}
                            except Exception as exc:
                                result = {"path": file_path, "error": str(exc)}
                            unfinished.discard(file_path)
                            self.finished_file.emit(result)
        except Exception as exc:
            for path in self.paths:
                if path in unfinished:
                    unfinished.discard(path)
                    self.finished_file.emit({"path": path, "error": str(exc)})
        finally:
            if self.manager:
                self.manager.shutdown()
            self.finished.emit()


class PreviewRunner(QObject):
    ready = Signal(str, str)
    failed = Signal(str, str)
    finished = Signal()

    def __init__(self, key: str, path: str, start: float, end: float, destination: Path,
                 origin: float | None = None):
        super().__init__()
        self.key, self.path, self.start, self.end, self.destination = key, path, start, end, destination
        self.origin = origin
        self._lock = threading.Lock()
        self._cancelled = False
        self._process: subprocess.Popen | None = None

    def cancel(self):
        with self._lock:
            self._cancelled = True
            if self._process is not None and self._process.poll() is None:
                self._process.kill()

    @Slot()
    def run(self):
        try:
            # Decode once. Concatenating copies preserves VFR timing and lets
            # seams play cleanly; the 1-frame cap gives the final frame its full
            # VFR duration so infinite playback wraps on the exact loop boundary.
            seek_args = []
            if self.origin is not None and (self.start - self.origin) > 2.5:
                seek_args = ["-ss", f"{self.start - self.origin - 1.5:.6f}"]
            filtergraph = (f"[0:v]trim=start={self.start:.9f}:end={self.end:.9f},"
                           "setpts=PTS-STARTPTS,scale=w='min(960,iw)':h=-2,"
                           "split=4[a][b][c][d];[d]trim=end_frame=1[cap];"
                           "[a][b][c][cap]concat=n=4:v=1:a=0[out]")
            command = [tool("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-nostdin", "-copyts",
                       *seek_args, "-i", self.path, "-filter_complex", filtergraph, "-map", "[out]", "-an",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                       "-fps_mode", "vfr", "-movflags", "+faststart", str(self.destination)]
            with self._lock:
                if self._cancelled:
                    return
                self._process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                                 text=True, errors="replace")
            _, stderr = self._process.communicate()
            if self._cancelled:
                return
            if self._process.returncode:
                raise RuntimeError(stderr.strip() or "FFmpeg could not create preview")
            self.ready.emit(self.key, str(self.destination))
        except Exception as exc:
            if not self._cancelled:
                self.failed.emit(self.key, str(exc))
        finally:
            self.finished.emit()


class PreviewWindow(QWidget):
    closed = Signal()

    def __init__(self, player, parent):
        super().__init__(parent, Qt.WindowType.Window)
        self.player = player
        self.loop_duration_ms = 0.0
        self.setWindowTitle("Loop preview")
        self.resize(1000, 650)
        self.setMinimumSize(420, 300)
        layout = QVBoxLayout(self)
        self.status = QLabel("Select a candidate to preview.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.video = QVideoWidget()
        self.video.setMinimumSize(160, 90)
        player.setVideoOutput(self.video)
        layout.addWidget(self.video, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat("Next restart: %p%")
        layout.addWidget(self.progress)
        self.timing = QLabel("0.00 / 0.00 s")
        layout.addWidget(self.timing)
        self.pause = QPushButton("Pause")
        self.pause.setEnabled(False)
        self.pause.clicked.connect(self._toggle_pause)
        self.replay = QPushButton("Restart")
        self.replay.setEnabled(False)
        self.replay.clicked.connect(self._replay)
        buttons = QHBoxLayout()
        buttons.addWidget(self.pause)
        buttons.addWidget(self.replay)
        buttons.addStretch()
        layout.addLayout(buttons)
        player.positionChanged.connect(self._update_progress)
        player.durationChanged.connect(lambda _: self._update_progress(player.position()))
        player.playbackStateChanged.connect(self._playback_state_changed)
        player.errorOccurred.connect(lambda error, message: self.status.setText("Playback failed: " + message))

    def reset(self):
        self.player.stop()
        self.player.setSource(QUrl())
        self.loop_duration_ms = 0.0
        self.progress.setValue(0)
        self.timing.setText("0.00 / 0.00 s")
        self.replay.setEnabled(False)
        self.pause.setEnabled(False)
        self.pause.setText("Pause")

    def _playback_state_changed(self, state):
        self.pause.setText("Resume" if state == QMediaPlayer.PlaybackState.PausedState else "Pause")
        self.pause.setEnabled(state != QMediaPlayer.PlaybackState.StoppedState)

    def _toggle_pause(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        elif not self.player.source().isEmpty():
            self.player.play()

    def _update_progress(self, position):
        duration = self.player.duration()
        if duration <= 0:
            self.progress.setValue(0)
            return
        loop_duration = self.loop_duration_ms if self.loop_duration_ms > 0 else duration / 3
        if loop_duration <= 0:
            self.progress.setValue(0)
            return
        elapsed = 0.0 if position >= duration else max(0.0, position % loop_duration)
        self.progress.setValue(round(1000 * elapsed / loop_duration))
        self.progress.setFormat("Next restart: %p%")
        self.timing.setText(f"{elapsed / 1000:.2f} / {loop_duration / 1000:.2f} s")

    def _replay(self):
        self.player.setPosition(0)
        self.player.play()

    def closeEvent(self, event):
        self.reset()
        self.closed.emit()
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.setWindowTitle("Video Loop Finder")
        self.resize(1100, 790)
        self.settings = settings if settings is not None else QSettings("Video Loop Finder", "Video Loop Finder")
        self._closed = False
        self._restoring = True
        self.thread = None
        self.runner = None
        self.preview_threads = []
        self.preview_workers = {}
        self.preview_cache = {}
        self.preview_pending = set()
        self.preview_number = 0
        self.preview_dir = tempfile.TemporaryDirectory(prefix="loop-finder-")
        self.current_key = None
        self.file_origins: dict[str, float | None] = {}
        self.total = self.completed = 0
        self.file_progress = {}
        self.player = QMediaPlayer(self)
        self.player.setLoops(QMediaPlayer.Loops.Infinite)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0)
        self.player.setAudioOutput(self.audio)
        self._build()
        try:
            self._restore_state()
        finally:
            self._restoring = False
        self._connect_preference_persistence()

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        font = self.font()
        font.setPointSizeF(font.pointSizeF() + 1.5)
        self.setFont(font)
        dark = self.palette().color(QPalette.ColorRole.Window).lightness() < 128
        secondary_bg, secondary_hover, secondary_text = (
            ("#253653", "#30466b", "#dbeafe") if dark else
            ("#e8f0ff", "#d7e7ff", "#1d4ed8"))
        self.setStyleSheet(f"""
            QPushButton {{ padding: 6px 14px; min-height: 25px; }}
            QPushButton[role="primary"] {{ background: #2563eb; color: white;
                border: 1px solid #1d4ed8; border-radius: 5px; font-weight: 600; }}
            QPushButton[role="primary"]:hover {{ background: #1d4ed8; }}
            QPushButton[role="primary"]:disabled {{ background: #7589ad; color: #e5e7eb; }}
            QPushButton[role="secondary"] {{ background: {secondary_bg}; color: {secondary_text};
                border: 1px solid {secondary_hover}; border-radius: 5px; }}
            QPushButton[role="secondary"]:hover {{ background: {secondary_hover}; }}
            QPushButton[role="secondary"]:disabled {{ color: #8b95a7; }}
            QLineEdit#folderInput {{ padding: 4px 6px; }}
            QSplitter::handle:vertical {{ background: palette(midlight); margin: 2px 0; }}
        """)

        input_panel = QWidget()
        input_layout = QVBoxLayout(input_panel)
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(10)
        folder_row = QHBoxLayout()
        folder_row.setSpacing(8)
        self.folder = QLineEdit(str(Path(__file__).resolve().parent))
        self.folder.setObjectName("folderInput")
        self.folder.setMaximumWidth(520)
        self.folder.setMinimumWidth(300)
        self.folder.setToolTip(self.folder.text())
        self.folder.textChanged.connect(self.folder.setToolTip)
        browse = QPushButton("Browse…")
        browse.setProperty("role", "secondary")
        browse.clicked.connect(self._browse)
        folder_row.addWidget(QLabel("Folder"))
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(browse)
        folder_row.addStretch(1)
        input_layout.addLayout(folder_row)

        self.minimum = QDoubleSpinBox()
        self.minimum.setRange(0.1, 36000)
        self.minimum.setDecimals(2)
        self.minimum.setValue(5)
        self.minimum.setToolTip("Shortest loop duration to search for, in seconds.")
        self.maximum = QDoubleSpinBox()
        self.maximum.setRange(0.1, 36000)
        self.maximum.setDecimals(2)
        self.maximum.setValue(30)
        self.maximum.setToolTip("Longest loop duration to search for, in seconds.")
        self.rate = QDoubleSpinBox()
        self.rate.setRange(0.25, 60)
        self.rate.setDecimals(2)
        self.rate.setValue(5)
        self.rate.setToolTip("Sampled frames per second for the first scan pass. Higher values take longer.")
        self.count = QSpinBox()
        self.count.setRange(1, 100)
        self.count.setValue(10)
        self.count.setToolTip("Maximum number of ranked candidates to report for each video.")
        self.parallel = QComboBox()
        self.parallel.setToolTip("How many video files to scan at once. Auto chooses a conservative count.")
        self.parallel.setMinimumContentsLength(6)
        self.parallel.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.parallel.setMinimumWidth(self.fontMetrics().horizontalAdvance("Auto") + 50)
        self.parallel.addItem("Auto", 0)
        for value in range(1, max(5, min(17, os.cpu_count() or 1))):
            self.parallel.addItem(str(value), value)
        self.min_visual = QDoubleSpinBox()
        self.min_visual.setToolTip("Minimum visual similarity between the loop endpoints (0 to 1). Higher values require a closer image match and may return fewer candidates.")
        self.min_motion = QDoubleSpinBox()
        self.min_motion.setToolTip("Minimum motion continuity across the loop seam (0 to 1). Higher values require smoother matching motion and may return fewer candidates.")
        for widget in (self.min_visual, self.min_motion):
            widget.setRange(0.0, 1.0)
            widget.setDecimals(3)
            widget.setSingleStep(0.005)
            widget.setValue(0.95)
        for widget in (self.minimum, self.maximum, self.rate, self.count,
                       self.min_visual, self.min_motion):
            widget.setAlignment(Qt.AlignmentFlag.AlignLeft)
            widget.setFixedWidth(210)

        preferences = QWidget()
        preferences.setFixedWidth(3 * 210 + 2 * 18)
        preferences_grid = QGridLayout(preferences)
        preferences_grid.setContentsMargins(0, 0, 0, 0)
        preferences_grid.setHorizontalSpacing(18)
        preferences_grid.setVerticalSpacing(5)
        for column in range(3):
            preferences_grid.setColumnMinimumWidth(column, 210)
        for index, (label, widget) in enumerate([
            ("Min duration (s)", self.minimum), ("Max duration (s)", self.maximum),
            ("Scan FPS", self.rate), ("Results / file", self.count),
            ("Min Visual", self.min_visual), ("Min Motion", self.min_motion)]):
            row, column = divmod(index, 3)
            preference_label = QLabel(label)
            preference_label.setToolTip(widget.toolTip())
            widget.lineEdit().setToolTip(widget.toolTip())
            preferences_grid.addWidget(preference_label, row * 2, column)
            preferences_grid.addWidget(widget, row * 2 + 1, column)
        preferences_row = QHBoxLayout()
        preferences_row.addWidget(preferences)
        preferences_row.addStretch()
        input_layout.addLayout(preferences_row)
        self.reset_preferences = QPushButton("Set defaults")
        self.reset_preferences.setProperty("role", "secondary")
        self.reset_preferences.setToolTip("Restore scan preferences: 5–30 seconds, 5 FPS, 10 results per file, 0.950 visual and motion scores, and Auto parallel files.")
        self.reset_preferences.clicked.connect(self._reset_preferences)

        controls = QHBoxLayout()
        self.start = QPushButton("Start scan")
        self.start.setProperty("role", "primary")
        self.cancel = QPushButton("Cancel")
        self.cancel.setProperty("role", "secondary")
        self.cancel.setEnabled(False)
        self.start.clicked.connect(self._start)
        self.cancel.clicked.connect(self._cancel)
        controls.addWidget(self.start)
        controls.addWidget(self.cancel)
        controls.addSpacing(16)
        parallel_label = QLabel("Parallel files")
        parallel_label.setToolTip(self.parallel.toolTip())
        controls.addWidget(parallel_label)
        controls.addWidget(self.parallel)
        controls.addWidget(self.reset_preferences)
        controls.addStretch()
        input_layout.addLayout(controls)
        self.overall = QLabel("Ready")
        input_layout.addWidget(self.overall)
        self.overall_progress = QProgressBar()
        self.overall_progress.setRange(0, 1000)
        self.overall_progress.setValue(0)
        self.overall_progress.setFormat("Overall progress: %p%")
        input_layout.addWidget(self.overall_progress)
        self.files = QTableWidget(0, 3)
        self.files.setHorizontalHeaderLabels(["File", "Stage", "Progress"])
        self._configure_table(self.files, [270, 480, 100])
        self.files.setMinimumHeight(95)
        input_layout.addWidget(self.files, 1)

        candidates_panel = QWidget()
        candidates_layout = QVBoxLayout(candidates_panel)
        candidates_layout.setContentsMargins(0, 0, 0, 0)
        candidates_layout.setSpacing(8)
        candidates_header = QHBoxLayout()
        candidates_header.addWidget(QLabel("Candidates"), 0, Qt.AlignmentFlag.AlignBottom)
        candidates_header.addStretch()
        self.load_results = QPushButton("Load Results from TXT")
        self.load_results.setProperty("role", "secondary")
        self.load_results.setToolTip("Load saved loop candidates from one or more .loops.txt report files.")
        self.load_results.clicked.connect(self._load_results_dialog)
        candidates_header.addWidget(self.load_results)
        self.preview_selected = QPushButton("Preview selected")
        self.preview_selected.setProperty("role", "secondary")
        self.preview_selected.setEnabled(False)
        self.preview_selected.clicked.connect(self._selected)
        candidates_header.addWidget(self.preview_selected)
        self.empty_state = QLabel("Candidates will appear here as files finish scanning, or load saved .loops.txt reports.")
        self.empty_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state.setStyleSheet("padding: 6px; color: palette(window-text);")
        self.empty_state.setWordWrap(True)
        candidates_layout.addWidget(self.empty_state)
        candidates_layout.addLayout(candidates_header)
        self.candidates = QTableWidget(0, 7)
        self.candidates.setMinimumHeight(90)
        self.candidates.setHorizontalHeaderLabels(["File", "Start", "End", "Duration", "Visual", "Motion", "Warnings"])
        self._configure_table(self.candidates, [220, 110, 110, 95, 80, 80, 280])
        self.candidates.itemSelectionChanged.connect(self._candidate_selection_changed)
        candidates_layout.addWidget(self.candidates, 1)

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setHandleWidth(8)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(input_panel)
        self.splitter.addWidget(candidates_panel)
        self.splitter.setSizes([380, 360])
        layout.addWidget(self.splitter, 1)
        self.preview_window = PreviewWindow(self.player, self)
        self.preview_window.replay.setProperty("role", "secondary")
        self.preview_window.pause.setProperty("role", "secondary")
        self.preview_status = self.preview_window.status
        self.video = self.preview_window.video
        self.preview_window.closed.connect(self._preview_closed)
        self.candidates.cellClicked.connect(lambda *_: self._selected())

    def _reset_preferences(self):
        self._restoring = True
        try:
            for widget, value in ((self.minimum, 5), (self.maximum, 30), (self.rate, 5),
                                  (self.count, 10), (self.min_visual, 0.95), (self.min_motion, 0.95)):
                widget.setValue(value)
            self.parallel.setCurrentIndex(self.parallel.findData(0))
        finally:
            self._restoring = False
        self._save_preferences()

    def _connect_preference_persistence(self):
        for widget in (self.minimum, self.maximum, self.rate, self.count,
                       self.min_visual, self.min_motion):
            widget.valueChanged.connect(self._save_preferences)
            widget.editingFinished.connect(self._save_preferences)
        self.parallel.currentIndexChanged.connect(self._save_preferences)
        self.folder.textChanged.connect(self._save_preferences)

    def _configure_table(self, table, widths):
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().setDefaultSectionSize(max(30, self.fontMetrics().height() + 12))
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        for column, width in enumerate(widths):
            table.setColumnWidth(column, width)
        header.sectionDoubleClicked.connect(table.resizeColumnToContents)

    def _candidate_selection_changed(self):
        has_selection = bool(self.candidates.selectionModel().selectedRows())
        self.preview_selected.setEnabled(has_selection)
        if has_selection:
            self._selected()

    def _restore_state(self):
        for key, widget in (("minimum", self.minimum), ("maximum", self.maximum),
                            ("rate", self.rate), ("count", self.count),
                            ("min_visual", self.min_visual), ("min_motion", self.min_motion)):
            saved = self.settings.value("preferences/" + key)
            if saved is not None:
                try:
                    value = float(saved)
                    widget.setValue(value if isinstance(widget, QDoubleSpinBox) else round(value))
                except (TypeError, ValueError):
                    pass
        parallel = self.settings.value("preferences/parallel")
        if parallel is not None:
            try:
                index = self.parallel.findData(round(float(parallel)))
                if index >= 0:
                    self.parallel.setCurrentIndex(index)
            except (TypeError, ValueError):
                pass
        folder = self.settings.value("preferences/folder")
        if folder:
            self.folder.setText(str(folder))
        geometry = self.settings.value("window/geometry")
        if geometry:
            self.restoreGeometry(geometry)
        splitter = self.settings.value("window/splitter")
        if splitter:
            self.splitter.restoreState(splitter)
        preview_geometry = self.settings.value("window/preview_geometry")
        if preview_geometry:
            self.preview_window.restoreGeometry(preview_geometry)
        for name, table in (("files", self.files), ("candidates", self.candidates)):
            state = self.settings.value("columns/" + name)
            if state:
                table.horizontalHeader().restoreState(state)
            widths = self.settings.value("columns/" + name + "_widths")
            if isinstance(widths, list) and len(widths) == table.columnCount():
                for column, width in enumerate(widths):
                    try:
                        table.setColumnWidth(column, int(width))
                    except (TypeError, ValueError):
                        pass

    def _save_preferences(self, *_):
        if self._restoring:
            return
        for key, widget in (("minimum", self.minimum), ("maximum", self.maximum),
                            ("rate", self.rate), ("count", self.count),
                            ("min_visual", self.min_visual), ("min_motion", self.min_motion)):
            self.settings.setValue("preferences/" + key, widget.value())
        self.settings.setValue("preferences/parallel", self.parallel.currentData())
        self.settings.setValue("preferences/folder", self.folder.text())
        self.settings.sync()

    def _save_state(self):
        for widget in (self.minimum, self.maximum, self.rate, self.count,
                       self.min_visual, self.min_motion):
            widget.interpretText()
        self._save_preferences()
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/splitter", self.splitter.saveState())
        self.settings.setValue("window/preview_geometry", self.preview_window.saveGeometry())
        self.settings.setValue("columns/files", self.files.horizontalHeader().saveState())
        self.settings.setValue("columns/candidates", self.candidates.horizontalHeader().saveState())
        for name, table in (("files", self.files), ("candidates", self.candidates)):
            self.settings.setValue("columns/" + name + "_widths",
                                   [table.columnWidth(i) for i in range(table.columnCount())])
        self.settings.sync()

    def _preview_closed(self):
        self.current_key = None

    def _browse(self):
        selected = QFileDialog.getExistingDirectory(self, "Select video folder", self.folder.text())
        if selected:
            self.folder.setText(selected)

    def _reset_preview_state(self):
        self.current_key = None
        for preview_worker in list(self.preview_workers.values()):
            preview_worker.cancel()
        self.preview_pending.clear()
        self.preview_window.close()
        self.file_origins.clear()

    def _insert_candidate_rows(self, insert_at: int, path: str, candidates: list[dict]):
        for offset, candidate in enumerate(candidates):
            row = insert_at + offset
            self.candidates.insertRow(row)
            values = [Path(path).name, timestamp(candidate["start"]), timestamp(candidate["end"]),
                      f"{candidate['end'] - candidate['start']:.3f}s", f"{candidate['visual']:.3f}",
                      f"{candidate['motion']:.3f}", ", ".join(candidate["warnings"])]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, (path, candidate))
                if column == 0:
                    tip = path
                elif column in (4, 5):
                    tip = f"{value} (combined: {candidate['score']:.3f})"
                else:
                    tip = value
                item.setToolTip(tip)
                self.candidates.setItem(row, column, item)
            self.empty_state.hide()

    def _load_results_dialog(self):
        if self.thread and self.thread.isRunning():
            return
        start_dir = self.folder.text().strip()
        if not start_dir or not Path(start_dir).is_dir():
            start_dir = str(Path.home())
        selected, _ = QFileDialog.getOpenFileNames(
            self,
            "Load Results from TXT",
            start_dir,
            "Text files (*.txt);;All files (*)",
        )
        if selected:
            self._load_report_files(sorted(selected))

    def _load_report_files(self, report_paths: list[str | Path], show_dialogs: bool = True):
        loaded: list[dict] = []
        errors: list[str] = []
        for report_path in report_paths:
            try:
                loaded.append(read_report(Path(report_path)))
            except Exception as exc:
                errors.append(f"{Path(report_path).name}: {exc}")
        if not loaded:
            if show_dialogs and errors:
                preview = "\n".join(errors[:10])
                if len(errors) > 10:
                    preview += f"\n…and {len(errors) - 10} more"
                QMessageBox.warning(self, "Load Results from TXT",
                                    "Could not load any valid report files:\n\n" + preview)
            return 0, errors

        self._reset_preview_state()
        self.candidates.setRowCount(0)
        self.preview_selected.setEnabled(False)
        self.files.setRowCount(len(loaded))
        self.row_by_path = {}
        self.file_progress = {}
        missing_videos: list[str] = []
        total_candidates = 0

        for row, entry in enumerate(loaded):
            path = entry["path"]
            report_name = Path(entry["report"]).name
            count = len(entry["results"])
            video_exists = Path(path).is_file()
            if not video_exists:
                missing_videos.append(f"{Path(path).name} (from {report_name})")
            self.file_origins[path] = _float_or(entry.get("info", {}).get("start_time"))
            if count == 0 and entry.get("reason"):
                stage = f"Loaded: 0 candidates ({entry['reason']}) — {report_name}"
            elif not video_exists:
                stage = f"Loaded: {count} candidates (video file missing); {report_name}"
            else:
                stage = f"Loaded: {count} candidates; {report_name}"
            self._file_row(row, path, stage, "100%")
            self.row_by_path.setdefault(path, row)
            self.file_progress[path] = 1.0
            self._insert_candidate_rows(self.candidates.rowCount(), path, entry["results"])
            total_candidates += count

        self.total = self.completed = len(loaded)
        self.overall_progress.setValue(1000)
        cand_word = "candidate" if total_candidates == 1 else "candidates"
        report_word = "report" if len(loaded) == 1 else "reports"
        self.overall.setText(f"Loaded {total_candidates} {cand_word} from {len(loaded)} {report_word}")
        if total_candidates == 0:
            self.empty_state.setText("No candidates found in the selected TXT reports.")
            self.empty_state.show()

        if show_dialogs and (errors or missing_videos):
            parts = []
            if errors:
                listed = "\n".join(errors[:8])
                if len(errors) > 8:
                    listed += f"\n…and {len(errors) - 8} more"
                parts.append("Skipped unreadable/invalid files:\n" + listed)
            if missing_videos:
                listed = "\n".join(missing_videos[:8])
                if len(missing_videos) > 8:
                    listed += f"\n…and {len(missing_videos) - 8} more"
                parts.append("Source video files were not found (preview unavailable):\n" + listed)
            QMessageBox.warning(self, "Load Results from TXT", "\n\n".join(parts))

        return total_candidates, errors

    def _start(self):
        for widget in (self.minimum, self.maximum, self.rate, self.count,
                       self.min_visual, self.min_motion):
            widget.interpretText()
        self._save_preferences()
        folder = Path(self.folder.text().strip())
        if not folder.is_dir():
            QMessageBox.warning(self, "Folder", "Select an existing folder.")
            return
        if self.maximum.value() < self.minimum.value():
            QMessageBox.warning(self, "Durations", "Maximum duration must be at least the minimum duration.")
            return
        try:
            tool("ffmpeg")
            tool("ffprobe")
        except RuntimeError as exc:
            QMessageBox.warning(self, "FFmpeg", str(exc))
            return
        paths = sorted(str(p) for p in folder.iterdir()
                       if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
        if not paths:
            exts = ", ".join(sorted(VIDEO_EXTENSIONS))
            QMessageBox.information(self, "No videos", f"No supported video files ({exts}) were found in that folder.")
            return
        self._reset_preview_state()
        self.candidates.setRowCount(0)
        self.preview_selected.setEnabled(False)
        self.empty_state.setText("Scanning files. Candidates will appear as each file finishes.")
        self.empty_state.show()
        self.files.setRowCount(len(paths))
        self.row_by_path = {path: row for row, path in enumerate(paths)}
        self.file_progress = {path: 0.0 for path in paths}
        self.overall_progress.setValue(0)
        for row, path in enumerate(paths):
            self._file_row(row, path, "Queued", "0%")
        self.total, self.completed = len(paths), 0
        self.overall.setText(f"0 / {self.total} files complete")
        manual = self.parallel.currentData()
        workers = manual or min(len(paths), 4, max(1, (os.cpu_count() or 2) // 2))
        threads_per_decoder = max(1, (os.cpu_count() or 2) // workers)
        settings = Settings(self.minimum.value(), self.maximum.value(), self.rate.value(),
                            self.count.value(), min(4, threads_per_decoder),
                            self.min_visual.value(), self.min_motion.value())
        self.runner = BatchRunner(paths, settings, workers)
        self.thread = QThread(self)
        self.runner.moveToThread(self.thread)
        self.thread.started.connect(self.runner.run)
        self.runner.progress.connect(self._progress)
        self.runner.finished_file.connect(self._finished_file)
        self.runner.finished.connect(self.thread.quit)
        self.thread.finished.connect(self._batch_done)
        self.start.setEnabled(False)
        self.load_results.setEnabled(False)
        self.cancel.setEnabled(True)
        self.thread.start()

    def _file_row(self, row, path, stage, percent):
        for col, value in enumerate((Path(path).name, stage, percent)):
            item = self.files.item(row, col)
            if item is None:
                item = QTableWidgetItem()
                self.files.setItem(row, col, item)
            item.setText(value)
            item.setToolTip(path if col == 0 else value)

    def _update_overall_progress(self):
        if self.total:
            self.overall_progress.setValue(round(1000 * sum(self.file_progress.values()) / self.total))

    def _progress(self, path, stage, fraction):
        row = self.row_by_path.get(path)
        if row is not None:
            clamped = min(1.0, max(0.0, fraction))
            self.file_progress[path] = max(self.file_progress[path], clamped)
            self._file_row(row, path, stage, f"{self.file_progress[path] * 100:.0f}%")
            self._update_overall_progress()

    def _finished_file(self, result):
        path = result["path"]
        self.completed += 1
        self.file_progress[path] = 1.0
        self._update_overall_progress()
        self.overall.setText(f"{self.completed} / {self.total} files complete")
        if result.get("cancelled"):
            stage = "Cancelled"
        elif result.get("error"):
            stage = "Error: " + result["error"]
        else:
            count = len(result["results"])
            report_name = Path(result["report"]).name
            if count == 0 and result.get("reason"):
                stage = f"Done: 0 candidates ({result['reason']}) — {report_name}"
            else:
                stage = f"Done: {count} candidates; {report_name}"
            self.file_origins[path] = _float_or(result.get("info", {}).get("start_time"))
            file_order = self.row_by_path.get(path, self.total)
            insert_at = self.candidates.rowCount()
            for existing_row in range(insert_at):
                existing_item = self.candidates.item(existing_row, 0)
                if existing_item is not None:
                    existing_path, _ = existing_item.data(Qt.ItemDataRole.UserRole)
                    if self.row_by_path.get(existing_path, self.total) > file_order:
                        insert_at = existing_row
                        break
            self._insert_candidate_rows(insert_at, path, result["results"])
        self._file_row(self.row_by_path[path], path, stage, "100%")

    def _cancel(self):
        self.cancel.setEnabled(False)
        self.overall.setText("Cancelling…")
        if self.runner:
            self.runner.cancel()

    def _batch_done(self):
        self.start.setEnabled(True)
        self.load_results.setEnabled(True)
        self.cancel.setEnabled(False)
        self.overall.setText(f"Finished: {self.completed} / {self.total} files")
        if not self.candidates.rowCount():
            self.empty_state.setText("No candidates available. Check file statuses; for completed scans, try lower score limits.")
            self.empty_state.show()
        if self.runner:
            self.runner.deleteLater()
        if self.thread:
            self.thread.deleteLater()
        self.thread = self.runner = None

    def _selected(self):
        row = self.candidates.currentRow()
        if row < 0:
            return
        item = self.candidates.item(row, 0)
        if item is None:
            return
        path, candidate = item.data(Qt.ItemDataRole.UserRole)
        key = f"{path}|{candidate['start']:.6f}|{candidate['end']:.6f}"
        if key == self.current_key and self.preview_window.isVisible():
            return
        self.current_key = key
        self.preview_window.reset()
        self.preview_window.loop_duration_ms = (candidate["end"] - candidate["start"]) * 1000.0
        self.preview_window.setWindowTitle(
            f"Loop preview — {Path(path).name} — {timestamp(candidate['start'])} to {timestamp(candidate['end'])}")
        self.preview_status.setText("Creating preview…")
        self.preview_window.show()
        self.preview_window.raise_()
        self.preview_window.activateWindow()
        if key in self.preview_cache:
            self._play(key, self.preview_cache[key])
            return
        if not Path(path).is_file():
            self.preview_status.setText("Preview failed: source video file was not found: " + path)
            return
        if key in self.preview_pending:
            self.preview_status.setText("Creating preview…")
            return
        self.preview_pending.add(key)
        self.preview_number += 1
        destination = Path(self.preview_dir.name) / f"preview-{self.preview_number}.mp4"
        runner = PreviewRunner(key, path, candidate["start"], candidate["end"], destination,
                               self.file_origins.get(path))
        thread = QThread(self)
        runner.moveToThread(thread)
        thread.started.connect(runner.run)
        runner.ready.connect(self._preview_ready)
        runner.failed.connect(self._preview_failed)
        runner.finished.connect(thread.quit)
        runner.finished.connect(runner.deleteLater)
        thread.finished.connect(lambda: self.preview_threads.remove(thread) if thread in self.preview_threads else None)
        thread.finished.connect(lambda: self.preview_workers.pop(thread, None))
        thread.finished.connect(thread.deleteLater)
        self.preview_threads.append(thread)
        self.preview_workers[thread] = runner
        self.preview_status.setText("Creating preview…")
        thread.start()

    def _preview_ready(self, key, path):
        self.preview_pending.discard(key)
        self.preview_cache[key] = path
        if key == self.current_key:
            self._play(key, path)

    def _preview_failed(self, key, error):
        self.preview_pending.discard(key)
        if key == self.current_key:
            self.preview_status.setText("Preview failed: " + error)

    def _play(self, key, path):
        if key != self.current_key:
            return
        self.preview_status.setText("Looping preview (audio excluded)")
        self.player.setSource(QUrl.fromLocalFile(path))
        self.preview_window.replay.setEnabled(True)
        self.player.play()

    def closeEvent(self, event):
        if self._closed:
            super().closeEvent(event)
            return
        if self.thread and self.thread.isRunning():
            self._cancel()
            event.ignore()
            QMessageBox.information(self, "Cancelling", "Wait for the current scan to stop, then close the window.")
            return
        for preview_worker in list(self.preview_workers.values()):
            preview_worker.cancel()
        for preview_thread in list(self.preview_threads):
            if preview_thread.isRunning():
                preview_thread.wait(3000)
        if any(thread.isRunning() for thread in self.preview_threads):
            event.ignore()
            message = "Wait for preview encoding to finish before closing."
            self.preview_status.setText(message)
            self.overall.setText(message)
            return
        self._save_state()
        self.player.stop()
        self.player.setSource(QUrl())
        self.preview_window.close()
        # Release the media backend synchronously before removing files on Windows.
        self.player.setVideoOutput(None)
        delete(self.player)
        self.preview_dir.cleanup()
        self._closed = True
        super().closeEvent(event)


def main():
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
