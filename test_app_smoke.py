"""Run manually with `python test_app_smoke.py` to exercise the desktop workflow."""

import os
import subprocess
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import QSettings, QTimer, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QAbstractItemView, QHeaderView

from app import MainWindow
from detector import tool


def main():
    with tempfile.TemporaryDirectory(prefix="loop-gui-test-") as temporary:
        folder = Path(temporary)
        source = folder / "sample.mp4"
        second = folder / "другий кліп.mkv"
        subprocess.run([tool("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi",
                        "-i", "testsrc2=size=96x64:rate=10:duration=8", "-c:v", "libx264",
                        str(source)], check=True)
        subprocess.run([tool("ffmpeg"), "-y", "-loglevel", "error", "-i", str(source),
                        "-c", "copy", str(second)], check=True)
        app = QApplication([])
        font_id = QFontDatabase.addApplicationFont(r"C:\Windows\Fonts\segoeui.ttf")
        if font_id >= 0:
            app.setFont(QFont(QFontDatabase.applicationFontFamilies(font_id)[0], 9))
        settings = QSettings(str(folder / "ui.ini"), QSettings.Format.IniFormat)
        window = MainWindow(settings)
        assert not settings.allKeys()
        window.folder.setText(str(folder))
        window.minimum.setValue(2)
        window.maximum.setValue(4)
        assert window.min_visual.value() == 0.95
        assert window.min_motion.value() == 0.95
        window.min_visual.setValue(0)
        window.min_motion.setValue(0)
        window.parallel.setCurrentIndex(window.parallel.findData(2))
        window.show()
        app.processEvents()
        assert window.preview_window.isWindow()
        assert not window.preview_window.isVisible()
        assert window.splitter.count() == 2
        assert window.folder.maximumWidth() <= 550
        assert window.folder.toolTip() == str(folder)
        assert not window.preview_selected.isEnabled()
        preferences = (window.minimum, window.maximum, window.rate, window.count,
                       window.min_visual, window.min_motion)
        assert len({widget.width() for widget in preferences}) == 1
        assert all(widget.toolTip() for widget in preferences)
        assert window.parallel.toolTip()
        assert all(widget.alignment() & Qt.AlignmentFlag.AlignLeft for widget in preferences)
        for table in (window.files, window.candidates):
            assert table.selectionBehavior() == QAbstractItemView.SelectionBehavior.SelectRows
            assert table.selectionMode() == QAbstractItemView.SelectionMode.SingleSelection
            assert table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
            assert table.alternatingRowColors()
            assert all(table.horizontalHeader().sectionResizeMode(i) == QHeaderView.ResizeMode.Interactive
                       for i in range(table.columnCount()))
        state = {"preview": False, "done": False}

        def _tick():
            if window.thread is None and window.completed == 2 and not state["done"]:
                state["done"] = True
                if window.candidates.rowCount():
                    orders = [
                        window.row_by_path[window.candidates.item(r, 0).data(Qt.ItemDataRole.UserRole)[0]]
                        for r in range(window.candidates.rowCount())
                    ]
                    assert orders == sorted(orders)
                    assert set(orders) == {0, 1}
                    window.candidates.selectRow(0)
                    assert window.preview_selected.isEnabled()
                    assert window.empty_state.isHidden()
                    assert window.preview_window.isVisible()  # Row selection also works from the keyboard.
                    window.preview_selected.click()
                else:
                    app.quit()
            if state["done"] and window.preview_cache and window.player.duration() > 0 and not window.preview_threads:
                preview = window.preview_window
                assert preview.isVisible()
                assert preview.loop_duration_ms > 0
                old_height = window.video.height()
                preview.resize(1100, 800)
                app.processEvents()
                assert window.video.height() > old_height
                duration = window.player.duration()
                assert window.player.loops() == -1
                assert abs(duration - 3 * preview.loop_duration_ms) <= 50
                preview._update_progress(round(preview.loop_duration_ms / 2))
                assert 495 <= preview.progress.value() <= 505
                preview._update_progress(round(preview.loop_duration_ms))
                assert preview.progress.value() <= 1
                preview._update_progress(duration)
                assert preview.progress.value() == 0
                assert f"/ {preview.loop_duration_ms / 1000:.2f} s" in preview.timing.text()
                assert preview.pause.isEnabled()
                preview.pause.click()
                app.processEvents()
                assert preview.pause.text() == "Resume"
                preview.pause.click()
                app.processEvents()
                assert preview.pause.text() == "Pause"
                preview._replay()
                preview.close()
                assert window.current_key is None
                assert window.player.source().isEmpty()
                window.preview_selected.click()
                assert preview.isVisible()
                window.splitter.setSizes([420, 300])
                state["split"] = window.splitter.sizes()
                window.files.setColumnWidth(1, 333)
                window.candidates.setColumnWidth(6, 244)
                assert window.files.columnWidth(1) == 333
                assert window.candidates.columnWidth(6) == 244
                window.files.setColumnWidth(0, 40)
                window.files.horizontalHeader().sectionDoubleClicked.emit(0)
                assert window.files.columnWidth(0) > 40
                state["preview"] = True
                app.quit()

        def tick():
            try:
                _tick()
            except Exception as exc:
                state["error"] = exc
                app.quit()

        timer = QTimer()
        timer.timeout.connect(tick)
        timer.start(100)
        QTimer.singleShot(30000, app.quit)
        QTimer.singleShot(0, window._start)
        app.exec()
        if "error" in state:
            raise state["error"]
        if window.thread:
            window._cancel()
            window.thread.wait(10000)
        print("completed", window.completed, "results", window.candidates.rowCount(),
              "preview", state["preview"])
        assert window.completed == 2
        assert window.candidates.rowCount() > 0
        assert state["preview"]
        assert len(list(folder.glob("*.loops.txt"))) == 2
        assert window.overall_progress.value() == 1000
        assert window.close()
        assert window.close()  # Windows media and temporary-file cleanup must be safe twice.
        assert settings.value("preferences/minimum", type=float) == 2.0
        restored = MainWindow(settings)
        assert restored.minimum.value() == 2
        assert restored.folder.text() == str(folder)
        assert restored.files.columnWidth(1) == 333, (restored.files.columnWidth(1), settings.value("columns/files"))
        assert restored.candidates.columnWidth(6) == 244, restored.candidates.columnWidth(6)
        restored.show()
        app.processEvents()
        restored_sizes = restored.splitter.sizes()
        saved_sizes = state["split"]
        assert abs(restored_sizes[0] / sum(restored_sizes) - saved_sizes[0] / sum(saved_sizes)) < 0.01
        restored.files.setRowCount(2)
        restored.row_by_path = {"a.mp4": 0, "b.mkv": 1}
        restored.file_progress = {"a.mp4": 0.0, "b.mkv": 0.0}
        restored.total, restored.completed = 2, 0
        sample_cand = {"start": 1.0, "end": 4.0, "visual": 0.99, "motion": 0.99, "score": 0.99, "warnings": []}
        restored._finished_file({"path": "b.mkv", "info": {}, "results": [sample_cand], "report": "b.mkv.loops.txt"})
        restored._finished_file({"path": "a.mp4", "info": {}, "results": [sample_cand], "report": "a.mp4.loops.txt"})
        assert [restored.candidates.item(r, 0).text() for r in range(restored.candidates.rowCount())] == ["a.mp4", "b.mkv"]
        assert restored.close()


if __name__ == "__main__":
    main()

