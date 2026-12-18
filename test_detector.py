import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from detector import Candidate, Settings, _appearance, _decode, _refine_pair, probe, read_report, scan, tool, write_report


def ffmpeg(*args):
    subprocess.run([tool("ffmpeg"), "-y", "-loglevel", "error", *map(str, args)],
                   check=True, capture_output=True)


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="loop-tests-")
        cls.root = Path(cls.temp.name)
        cls.base = cls.root / "source.mp4"
        cls.periodic = cls.root / "periodic.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=128x72:rate=10:duration=3",
               "-c:v", "libx264", "-qp", "0", cls.base)
        ffmpeg("-stream_loop", "3", "-i", cls.base, "-c:v", "libx264",
               "-qp", "0", cls.periodic)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_periodic_clip_duration_source_pts_and_report_preservation(self):
        settings = Settings(2.9, 3.1, 5, 5, min_visual=0, min_motion=0)
        info, results, reason = scan(self.periodic, settings)
        self.assertIsNone(reason)
        self.assertTrue(results)
        self.assertGreater(results[0].visual, 0.95)
        self.assertTrue(all(2.9 <= x.end - x.start <= 3.1 for x in results))
        frames = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
                                 str(self.periodic)], capture_output=True, text=True, check=True)
        source_times = [float(x["best_effort_timestamp_time"]) for x in json.loads(frames.stdout)["frames"]]
        for candidate in results:
            self.assertTrue(any(abs(candidate.start - t) < 1e-6 for t in source_times))
            self.assertTrue(any(abs(candidate.end - t) < 1e-6 for t in source_times))
        first = write_report(self.periodic, info, settings, results)
        second = write_report(self.periodic, info, settings, results)
        self.assertNotEqual(first, second)
        self.assertIn("start inclusive; end exclusive", first.read_text(encoding="utf-8"))
        strict_settings = Settings(2.9, 3.1, 5, 5)
        events = []
        strict_info, strict_results, strict_reason = scan(
            self.periodic, strict_settings, progress=lambda stage, frac: events.append((stage, frac))
        )
        self.assertTrue(strict_results)
        self.assertIsNone(strict_reason)
        self.assertTrue(all(item.visual >= 0.95 and item.motion >= 0.95
                            for item in strict_results))
        fractions = [frac for _, frac in events]
        self.assertTrue(fractions)
        self.assertLess(fractions[0], 0.1)
        self.assertEqual(fractions, sorted(fractions))
        strict_report = write_report(self.periodic, strict_info, strict_settings,
                                     strict_results, strict_reason).read_text(encoding="utf-8")
        self.assertIn("min_visual=0.950 min_motion=0.950", strict_report)

    def test_motion_direction_and_static_warning(self):
        def bar(x):
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            frame[5:27, x:x + 5] = 220
            return frame
        starts = [(0, bar(5)), (0.1, bar(9)), (0.2, bar(13))]
        forward = [(3, bar(5)), (3.1, bar(9)), (3.2, bar(13))]
        backward = [(3, bar(13)), (3.1, bar(9)), (3.2, bar(5))]
        settings = Settings(3, 3, 5, 1, min_visual=0, min_motion=0)
        good = _refine_pair(starts, forward, settings)
        bad = _refine_pair(starts, backward, settings)
        self.assertGreater(good.motion, bad.motion)
        self.assertGreater(good.score, bad.score)
        still = [(t, bar(9)) for t, _ in starts]
        still_end = [(t, bar(9)) for t, _ in forward]
        self.assertIn("mostly static", _refine_pair(still, still_end, settings).warnings)
        black_start = [(t, np.zeros((32, 32, 3), dtype=np.uint8)) for t, _ in starts]
        black_end = [(t, np.zeros((32, 32, 3), dtype=np.uint8)) for t, _ in forward]
        self.assertIn("near-black match", _refine_pair(black_start, black_end, settings).warnings)
        self.assertIn("weak visual match", _refine_pair(starts, black_end, settings).warnings)

        strict = Settings(3, 3, 5, 1)
        self.assertEqual((strict.min_visual, strict.min_motion), (0.95, 0.95))
        self.assertIsNotNone(_refine_pair(still, still_end, strict))
        self.assertIsNone(_refine_pair(starts, backward,
                        Settings(3, 3, 5, 1, min_visual=0, min_motion=0.985)))
        self.assertIsNone(_refine_pair(starts, black_end,
                        Settings(3, 3, 5, 1, min_visual=0.985, min_motion=0)))

    def test_variable_frame_rate_and_offset_timestamps(self):
        vfr = self.root / "variable.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=size=96x64:rate=30:duration=8",
               "-vf", "select=if(lt(t\\,4)\\,not(mod(n\\,3))\\,not(mod(n\\,2)))",
               "-fps_mode", "vfr", "-c:v", "libx264", vfr)
        info = probe(vfr)
        self.assertGreater(info["duration"], 7)
        observed = [t for t, _ in _decode(vfr, (96, 64),
                    "isnan(prev_selected_t)+gte(t-prev_selected_t\\,0.2)", 2, None)]
        frames = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                 "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
                                 str(vfr)], capture_output=True, text=True, check=True)
        source_times = [float(x["best_effort_timestamp_time"]) for x in json.loads(frames.stdout)["frames"]]
        self.assertTrue(observed)
        self.assertTrue(all(any(abs(t - source) < 1e-5 for source in source_times) for t in observed))
        offset = self.root / "offset.mp4"
        ffmpeg("-i", self.periodic, "-c", "copy", "-output_ts_offset", "10000", offset)
        offset_info, results, reason = scan(offset, Settings(2.9, 3.1, 5, 2))
        self.assertGreater(float(offset_info["start_time"]), 9990)
        self.assertTrue(results, reason)
        self.assertGreater(results[0].start, 9990)
        offset_frames = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
                                        str(offset)], capture_output=True, text=True, check=True)
        offset_times = [float(x["best_effort_timestamp_time"]) for x in json.loads(offset_frames.stdout)["frames"]]
        for candidate in results:
            self.assertTrue(any(abs(candidate.start - t) < 1e-5 for t in offset_times))
            self.assertTrue(any(abs(candidate.end - t) < 1e-5 for t in offset_times))

    def test_short_clip_and_cancellation(self):
        info, results, reason = scan(self.base, Settings(5, 30, 5, 10))
        self.assertEqual(results, [])
        self.assertIn("shorter", reason)
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            scan(self.periodic, Settings(), cancelled)

    def test_rotation_metadata_matches_decoded_shape(self):
        rotated = self.root / "rotated.mp4"
        ffmpeg("-display_rotation", "90", "-i", self.base, "-c", "copy", rotated)
        info = probe(rotated)
        self.assertEqual((info["width"], info["height"]), (72, 128))
        first = next(_decode(rotated, (72, 128), "eq(n\\,0)", 2, None))
        self.assertEqual(first[1].shape, (128, 72, 3))

    def test_oscillating_motion_and_localized_foreground_mismatch(self):
        pendulum = self.root / "pendulum.mp4"
        fg = ("color=c=0x203040:s=224x140:r=20:d=9[bg];"
              "color=c=white:s=28x44:r=20:d=9[box];"
              "[bg][box]overlay=x='98+65*sin(2*PI*t/4)':y=48")
        ffmpeg("-f", "lavfi", "-i", fg, "-c:v", "libx264", "-crf", "16", pendulum)
        _, half_results, _ = scan(pendulum, Settings(1.8, 2.2, 5, 5))
        self.assertEqual(half_results, [])
        _, full_results, reason = scan(pendulum, Settings(3.8, 4.2, 5, 5))
        self.assertIsNone(reason)
        self.assertTrue(full_results)
        self.assertAlmostEqual(full_results[0].end - full_results[0].start, 4.0, delta=0.1)

        base_img = np.full((128, 192, 3), 80, dtype=np.uint8)
        moved_fg = base_img.copy()
        base_img[20:52, 20:52] = 240
        moved_fg[20:52, 120:152] = 240
        self.assertLess(_appearance(base_img, moved_fg), 0.90)

    def test_settings_validation(self):
        with self.assertRaises(ValueError):
            Settings(min_duration=0)
        with self.assertRaises(ValueError):
            Settings(min_duration=10, max_duration=5)
        with self.assertRaises(ValueError):
            Settings(scan_rate=0)
        with self.assertRaises(ValueError):
            Settings(results_per_file=0)
        with self.assertRaises(ValueError):
            Settings(min_visual=1.2)

    def test_read_report_roundtrip_moved_folder_and_errors(self):
        with tempfile.TemporaryDirectory(prefix="loop-report-test-") as tmp:
            folder = Path(tmp)
            clip = folder / "sample clip.mp4"
            clip.write_bytes(b"placeholder")
            info = {
                "duration": 12.5,
                "width": 1920,
                "height": 1080,
                "codec": "h264",
                "rotation": 0,
                "avg_frame_rate": "30/1",
                "start_time": "10.250000",
            }
            settings = Settings(5, 30, 5, 10, min_visual=0.95, min_motion=0.95)
            candidates = [
                Candidate(10.5, 15.75, 0.991, 0.987, 0.989, []),
                Candidate(11.125, 17.5, 0.962, 0.955, 0.959, ["mostly static", "near-black match"]),
            ]
            report = write_report(clip, info, settings, candidates)
            parsed = read_report(report)
            self.assertEqual(Path(parsed["path"]), clip)
            self.assertEqual(parsed["info"]["start_time"], "10.250000")
            self.assertIsNone(parsed["reason"])
            self.assertEqual(len(parsed["results"]), 2)
            self.assertAlmostEqual(parsed["results"][0]["start"], 10.5, places=6)
            self.assertAlmostEqual(parsed["results"][0]["end"], 15.75, places=6)
            self.assertAlmostEqual(parsed["results"][0]["visual"], 0.991, places=3)
            self.assertAlmostEqual(parsed["results"][0]["motion"], 0.987, places=3)
            self.assertAlmostEqual(parsed["results"][0]["score"], 0.989, places=3)
            self.assertEqual(parsed["results"][0]["warnings"], [])
            self.assertEqual(parsed["results"][1]["warnings"], ["mostly static", "near-black match"])

            # Simulate moving the folder: Path header points to a dead location, sibling video exists.
            moved_report = folder / "sample clip.mp4.loops-moved.txt"
            moved_report.write_text(
                report.read_text(encoding="utf-8").replace(str(clip), str(folder / "missing_dir" / clip.name)),
                encoding="utf-8",
            )
            parsed_moved = read_report(moved_report)
            self.assertEqual(Path(parsed_moved["path"]), clip)

            # Zero-candidate report with reason.
            empty_report = write_report(clip, info, settings, [], reason="Video is shorter than the minimum loop duration.")
            parsed_empty = read_report(empty_report)
            self.assertEqual(parsed_empty["results"], [])
            self.assertIn("shorter", parsed_empty["reason"])

            # Invalid text file must be rejected.
            bogus = folder / "notes.txt"
            bogus.write_text("just some random notes\nnot a loop report\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_report(bogus)


if __name__ == "__main__":
    unittest.main()
