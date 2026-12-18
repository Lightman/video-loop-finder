"""FFmpeg-backed loop search. This module has no GUI dependency."""

from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np


TIME_BASE = re.compile(r"\bconfig in time_base:\s*(\d+)/(\d+)")
PTS_INT = re.compile(r"\bpts:\s*(-?\d+)")
PTS_TIME = re.compile(r"\bpts_time:([^\s]+)")
_REPORT_RANK = re.compile(
    r"^\s*\d+\.\s+(\d+):(\d{2}):(\d{2})\.(\d{3})\s*->\s*(\d+):(\d{2}):(\d{2})\.(\d{3})\b"
)
_REPORT_PTS = re.compile(
    r"^\s*source PTS:\s*start=([+-]?\d+(?:\.\d+)?)s\s+end=([+-]?\d+(?:\.\d+)?)s\s*$"
)
_REPORT_SCORES = re.compile(
    r"^\s*visual=([+-]?\d+(?:\.\d+)?)\s+motion=([+-]?\d+(?:\.\d+)?)\s+combined=([+-]?\d+(?:\.\d+)?)\s*$"
)
_REPORT_WARNINGS = re.compile(r"^\s*warnings:\s*(.*?)\s*$")
_REPORT_SUFFIX = re.compile(r"\.loops(?:-\d+)?\.txt$", re.IGNORECASE)
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
VIDEO_EXTENSIONS = frozenset({
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wmv", ".flv", ".ts", ".mts", ".m2ts",
})


@dataclass(frozen=True)
class Settings:
    min_duration: float = 5.0
    max_duration: float = 30.0
    scan_rate: float = 5.0
    results_per_file: int = 10
    decoder_threads: int = 2
    min_visual: float = 0.95
    min_motion: float = 0.95

    def __post_init__(self):
        if self.min_duration <= 0:
            raise ValueError("min_duration must be positive")
        if self.max_duration < self.min_duration:
            raise ValueError("max_duration must be at least min_duration")
        if self.scan_rate <= 0:
            raise ValueError("scan_rate must be positive")
        if self.results_per_file < 1:
            raise ValueError("results_per_file must be at least 1")
        if self.decoder_threads < 1:
            raise ValueError("decoder_threads must be at least 1")
        if not (0.0 <= self.min_visual <= 1.0 and 0.0 <= self.min_motion <= 1.0):
            raise ValueError("min_visual and min_motion must be between 0 and 1")


@dataclass
class Candidate:
    start: float
    end: float
    visual: float
    motion: float
    score: float
    warnings: list[str]


def tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"{name} was not found. Install FFmpeg and add its bin folder to PATH.")
    return path


def _float_or(value, default: float | None = None) -> float | None:
    if value in (None, "", "N/A", "unknown"):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def probe(path: Path) -> dict:
    command = [tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=codec_name,width,height,avg_frame_rate,duration,start_time:stream_tags=rotate:stream_side_data=rotation:format=duration",
               "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "ffprobe failed")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise ValueError("No video stream found")
    stream = streams[0]
    duration = _float_or(stream.get("duration")) or _float_or(data.get("format", {}).get("duration")) or 0.0
    if duration <= 0:
        raise ValueError("Video duration is missing or zero")
    rotation = _float_or(stream.get("tags", {}).get("rotate"), 0.0) or 0.0
    for item in stream.get("side_data_list", []):
        if "rotation" in item:
            rotation = _float_or(item.get("rotation"), rotation) or 0.0
    width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("Video dimensions are missing or invalid")
    if abs(round(rotation / 90)) % 2:
        width, height = height, width
    raw_start = stream.get("start_time")
    start_time = str(raw_start) if _float_or(raw_start) is not None else "unknown"
    return {"duration": duration, "width": width, "height": height,
            "rotation": rotation, "codec": stream.get("codec_name", "unknown"),
            "avg_frame_rate": stream.get("avg_frame_rate", "unknown"),
            "start_time": start_time}


def scaled_size(width: int, height: int, maximum: int) -> tuple[int, int]:
    factor = min(1.0, maximum / max(width, height))
    return max(2, round(width * factor / 2) * 2), max(2, round(height * factor / 2) * 2)


def _decode(path: Path, size: tuple[int, int], selection: str, threads: int,
            cancel, seek: float = 0.0):
    """Yield (original PTS, RGB frame); drain stderr concurrently to avoid deadlock."""
    width, height = size
    filters = f"select={selection},scale={width}:{height}:flags=bicubic,showinfo"
    seek_args = ["-ss", f"{seek:.6f}"] if seek > 0 else []
    command = [tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "info", "-copyts",
               *seek_args, "-threads", str(threads), "-i", str(path), "-map", "0:v:0", "-an",
               "-vf", filters, "-vsync", "0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    timestamps: queue.Queue[float] = queue.Queue()
    errors: list[str] = []

    def drain():
        time_base: float | None = None
        for raw in iter(process.stderr.readline, b""):
            line = raw.decode("utf-8", "replace")
            if "showinfo" in line:
                if time_base is None and "config in time_base:" in line:
                    tb_match = TIME_BASE.search(line)
                    if tb_match and int(tb_match.group(2)) > 0:
                        time_base = int(tb_match.group(1)) / int(tb_match.group(2))
                elif "pts_time:" in line:
                    pts_match = PTS_INT.search(line) if time_base is not None else None
                    if pts_match:
                        timestamps.put(int(pts_match.group(1)) * time_base)
                    else:
                        match = PTS_TIME.search(line)
                        if match:
                            try:
                                timestamps.put(float(match.group(1)))
                            except ValueError:
                                pass
            elif "Error" in line or "Invalid" in line:
                errors.append(line.strip())

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    frame_bytes = width * height * 3
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Cancelled")
            chunks = bytearray()
            while len(chunks) < frame_bytes:
                part = process.stdout.read(frame_bytes - len(chunks))
                if not part:
                    break
                chunks.extend(part)
            if not chunks:
                break
            if len(chunks) != frame_bytes:
                raise RuntimeError("Incomplete decoded frame")
            try:
                timestamp = timestamps.get(timeout=10)
            except queue.Empty as exc:
                raise RuntimeError("FFmpeg did not supply a frame timestamp") from exc
            frame = np.frombuffer(chunks, dtype=np.uint8).reshape(height, width, 3)
            yield timestamp, frame
        code = process.wait(timeout=10)
        if code:
            raise RuntimeError("FFmpeg decode failed: " + (errors[-1] if errors else str(code)))
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        reader.join(timeout=2)
        process.stdout.close()
        process.stderr.close()


def _grid_mean(arr: np.ndarray, grid: int) -> np.ndarray:
    h, w = arr.shape[:2]
    gy, gx = min(grid, h), min(grid, w)
    ys = np.linspace(0, h, gy + 1, dtype=int)
    xs = np.linspace(0, w, gx + 1, dtype=int)
    counts = np.outer(np.diff(ys), np.diff(xs)).astype(np.float32)
    sums = np.add.reduceat(np.add.reduceat(arr, ys[:-1], axis=0), xs[:-1], axis=1)
    return sums / (counts[:, :, None] if arr.ndim == 3 else counts)


def _descriptor(frame: np.ndarray) -> np.ndarray:
    # Spatial grid retains color layout, directional gradients, and local texture contrast.
    h, w, _ = frame.shape
    if h < 8 or w < 8:
        frame = np.repeat(np.repeat(frame, math.ceil(8 / h), axis=0), math.ceil(8 / w), axis=1)[:max(8, h), :max(8, w)]
    rgb = frame.astype(np.float32) * (1.0 / 255.0)
    gray = rgb @ LUMA_WEIGHTS
    gy, gx = np.gradient(gray)
    stacked = np.dstack((rgb, np.abs(gx) * 2.5, np.abs(gy) * 2.5, gray * gray))
    means = _grid_mean(stacked, 8)
    tile_luma = means[:, :, :3] @ LUMA_WEIGHTS
    tile_std = np.sqrt(np.maximum(0.0, means[:, :, 5] - tile_luma * tile_luma)) * 2.0
    features = np.dstack((means[:, :, :5], tile_std))
    return features.astype(np.float32, copy=False).ravel()


def _emit(progress, stage: str, value: float):
    if progress:
        progress(stage, min(1.0, max(0.0, value)))


def _coarse(times: np.ndarray, descriptors: np.ndarray, settings: Settings, cancel,
            progress) -> list[tuple[float, float, float]]:
    n = len(times)
    if n < 2:
        return []
    dim = descriptors.shape[1]
    changes = np.mean(np.abs(np.diff(descriptors, axis=0)), axis=1)
    activity = np.zeros(n, dtype=np.float32)
    activity[1:] = changes
    activity[:-1] = np.maximum(activity[:-1], changes)
    brightness = descriptors.reshape(n, 64, 6)[:, :, :3].mean(axis=(1, 2))
    penalty = (activity < 0.005).astype(np.float32) * 0.01
    penalty += (brightness < 0.08).astype(np.float32) * 0.02

    # Augment static appearance with outgoing/incoming temporal velocity so
    # oscillating scenes prefer matching motion direction over reverse passes.
    dt = np.diff(times).astype(np.float32)
    med_dt = float(np.median(dt)) if len(dt) else 0.2
    if med_dt <= 0:
        med_dt = 0.2
    step_scale = np.clip(med_dt / np.maximum(dt, 1e-4), 0.25, 4.0)[:, None]
    step_vel = (descriptors[1:] - descriptors[:-1]) * step_scale
    start_vel = np.empty_like(descriptors)
    start_vel[:-1] = step_vel
    start_vel[-1] = step_vel[-1]
    end_vel = np.empty_like(descriptors)
    end_vel[1:] = step_vel
    end_vel[0] = step_vel[0]

    vel_weight = np.float32(0.45)
    inv_dim = np.float32(1.0 / dim)
    start_aug = np.hstack((descriptors, start_vel * vel_weight))
    end_aug = np.hstack((descriptors, end_vel * vel_weight))
    start_norm = np.sum(start_aug * start_aug, axis=1) * inv_dim + penalty
    end_norm = np.sum(end_aug * end_aug, axis=1) * inv_dim + penalty

    # Limit memory independently of clip length and skip column ranges outside duration limits.
    shortlist: list[tuple[float, float, float]] = []
    block = 256
    for left in range(0, n, block):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Cancelled")
        right = min(left + block, n)
        col_start = int(np.searchsorted(times, times[left] + settings.min_duration - 1e-7, side="left"))
        col_end = int(np.searchsorted(times, times[right - 1] + settings.max_duration + 1e-7, side="right"))
        if col_start < col_end:
            sub_times = times[col_start:col_end]
            diff = sub_times[None, :] - times[left:right, None]
            valid = (diff >= settings.min_duration - 1e-7) & (diff <= settings.max_duration + 1e-7)
            if valid.any():
                width = col_end - col_start
                distances = np.empty((right - left, width), dtype=np.float32)
                for c0 in range(0, width, block):
                    c1 = min(c0 + block, width)
                    dots = start_aug[left:right] @ end_aug[col_start + c0:col_start + c1].T
                    distances[:, c0:c1] = np.maximum(
                        0.0,
                        start_norm[left:right, None] + end_norm[None, col_start + c0:col_start + c1] - (2.0 * inv_dim) * dots,
                    )
                distances[~valid] = np.inf
                picks_per_row = min(3, width)
                for row in range(right - left):
                    row_dist = distances[row]
                    if picks_per_row < width:
                        cols = np.argpartition(row_dist, picks_per_row - 1)[:picks_per_row]
                    else:
                        cols = range(width)
                    t_start = float(times[left + row])
                    for col in cols:
                        distance = float(row_dist[int(col)])
                        if math.isfinite(distance):
                            shortlist.append((distance, t_start, float(sub_times[int(col)])))
        _emit(progress, "Comparing sampled frames", 0.50 + 0.12 * (right / n))
    shortlist.sort()
    min_sep = max(0.4, 0.75 / settings.scan_rate)
    selected = []
    for item in shortlist:
        if not any(abs(item[1] - prev[1]) < min_sep and abs(item[2] - prev[2]) < min_sep for prev in selected):
            selected.append(item)
            if len(selected) == 100:
                break
    return selected


def _luma(frame: np.ndarray) -> np.ndarray:
    return (frame.astype(np.float32) * (1.0 / 255.0)) @ LUMA_WEIGHTS


def _ssim_tiles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    height, width = a.shape
    ny = max(2, round(height / 32)) if height >= 32 else 1
    nx = max(2, round(width / 32)) if width >= 32 else 1
    ys = np.linspace(0, height, ny + 1, dtype=int)
    xs = np.linspace(0, width, nx + 1, dtype=int)
    areas = np.outer(np.diff(ys), np.diff(xs)).astype(np.float32)
    stacked = np.dstack((a, b, a * a, b * b, a * b))
    means = np.add.reduceat(np.add.reduceat(stacked, ys[:-1], axis=0), xs[:-1], axis=1) / areas[:, :, None]
    ma, mb = means[:, :, 0], means[:, :, 1]
    va = np.maximum(0.0, means[:, :, 2] - ma * ma)
    vb = np.maximum(0.0, means[:, :, 3] - mb * mb)
    cov = means[:, :, 4] - ma * mb
    tiles = ((2.0 * ma * mb + 1e-4) * (2.0 * cov + 9e-4)) / ((ma * ma + mb * mb + 1e-4) * (va + vb + 9e-4))
    return np.clip(tiles, 0.0, 1.0)


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    tiles = _ssim_tiles(a, b)
    return float(0.75 * tiles.mean() + 0.25 * np.percentile(tiles, 10))


def _appearance(a: np.ndarray, b: np.ndarray, la: np.ndarray | None = None,
                lb: np.ndarray | None = None) -> float:
    if la is None:
        la = _luma(a)
    if lb is None:
        lb = _luma(b)
    ssim_score = _ssim(la, lb)
    fa = a.astype(np.float32) * (1.0 / 255.0)
    fb = b.astype(np.float32) * (1.0 / 255.0)
    rgb_diff = np.abs(fa - fb).mean(axis=2)
    ny = max(2, round(la.shape[0] / 32)) if la.shape[0] >= 32 else 1
    nx = max(2, round(la.shape[1] / 32)) if la.shape[1] >= 32 else 1
    ys = np.linspace(0, la.shape[0], ny + 1, dtype=int)
    xs = np.linspace(0, la.shape[1], nx + 1, dtype=int)
    areas = np.outer(np.diff(ys), np.diff(xs)).astype(np.float32)
    color_tiles = np.add.reduceat(np.add.reduceat(rgb_diff, ys[:-1], axis=0), xs[:-1], axis=1) / areas
    color_err = 0.6 * float(color_tiles.mean()) + 0.4 * float(np.percentile(color_tiles, 90))
    exposure_shift = float(np.mean(np.abs(fa.mean(axis=(0, 1)) - fb.mean(axis=(0, 1)))))
    color_score = float(np.clip(1.0 - color_err - 1.5 * max(0.0, exposure_shift - 0.008), 0.0, 1.0))
    return float(np.clip(0.78 * ssim_score + 0.22 * color_score, 0.0, 1.0))


def _assess_motion(si: int, ei: int, start_frames, end_frames,
                   s_luma: list[np.ndarray], e_luma: list[np.ndarray]) -> tuple[float, list[str]]:
    if ei <= 0 or si + 1 >= len(start_frames):
        return 0.5, ["motion assessment unavailable"]

    sl, el = s_luma[si], e_luma[ei]
    prev_end = e_luma[ei - 1]
    next_start = s_luma[si + 1]
    st, et = start_frames[si][0], end_frames[ei][0]
    dt_e_in = max(1e-4, float(et - end_frames[ei - 1][0]))
    dt_s_out = max(1e-4, float(start_frames[si + 1][0] - st))
    dt_ref = 0.5 * (dt_e_in + dt_s_out)

    e_in = (el - prev_end) * (dt_ref / dt_e_in)
    s_out = (next_start - sl) * (dt_ref / dt_s_out)
    seam_step = (sl - prev_end) * (dt_ref / dt_e_in)

    # Compare corresponding-phase motion where neighbor frames exist:
    # incoming step (t-1 -> t) at start vs end, and outgoing step (t -> t+1) at start vs end.
    activity = 0.5 * (float(np.mean(np.abs(s_out))) + float(np.mean(np.abs(e_in))))
    gs_out = _grid_mean(s_out, 8)
    ge_in = _grid_mean(e_in, 8)
    local_activity = 0.5 * (float(np.percentile(np.abs(gs_out), 95)) + float(np.percentile(np.abs(ge_in), 95)))
    is_active = activity >= 0.006 or local_activity >= 0.025

    phase_errors: list[float] = []
    phase_cosines: list[float] = []
    if si > 0:
        dt_s_in = max(1e-4, float(st - start_frames[si - 1][0]))
        s_in = (sl - s_luma[si - 1]) * (dt_ref / dt_s_in)
        s_in_mag = float(np.mean(np.abs(s_in)))
        e_in_mag = float(np.mean(np.abs(e_in)))
        # Ignore s_in if a hard scene cut occurred right before start (outside the loop).
        if s_in_mag <= max(0.08, 3.5 * max(e_in_mag, float(np.mean(np.abs(s_out))))):
            gs_in = _grid_mean(s_in, 8)
            diff_in = np.abs(gs_in - ge_in)
            pix_in = float(np.mean(np.abs(s_in - e_in)))
            phase_errors.append(0.6 * pix_in + 1.0 * float(diff_in.mean()) + 0.6 * float(np.percentile(diff_in, 95)))
            ns, ne = float(np.linalg.norm(gs_in)), float(np.linalg.norm(ge_in))
            if is_active and (ns > 1e-4 or ne > 1e-4):
                phase_cosines.append(float(np.sum(gs_in * ge_in)) / max(1e-6, ns * ne) if ns > 1e-4 and ne > 1e-4 else 0.0)

    if ei + 1 < len(end_frames):
        dt_e_out = max(1e-4, float(end_frames[ei + 1][0] - et))
        e_out = (e_luma[ei + 1] - el) * (dt_ref / dt_e_out)
        e_out_mag = float(np.mean(np.abs(e_out)))
        s_out_mag = float(np.mean(np.abs(s_out)))
        # Ignore e_out if a hard scene cut occurred right after the exclusive end frame.
        if e_out_mag <= max(0.08, 3.5 * max(s_out_mag, float(np.mean(np.abs(e_in))))):
            ge_out = _grid_mean(e_out, 8)
            diff_out = np.abs(gs_out - ge_out)
            pix_out = float(np.mean(np.abs(s_out - e_out)))
            phase_errors.append(0.6 * pix_out + 1.0 * float(diff_out.mean()) + 0.6 * float(np.percentile(diff_out, 95)))
            ns, ne = float(np.linalg.norm(gs_out)), float(np.linalg.norm(ge_out))
            if is_active and (ns > 1e-4 or ne > 1e-4):
                phase_cosines.append(float(np.sum(gs_out * ge_out)) / max(1e-6, ns * ne) if ns > 1e-4 and ne > 1e-4 else 0.0)

    # Always verify the actual played transition across the loop seam: E[-1] -> S[0] -> S[+1].
    c_seam = _grid_mean(seam_step, 4)
    c_e_in = _grid_mean(e_in, 4)
    c_s_out = _grid_mean(s_out, 4)
    seam_vs_in = np.abs(_grid_mean(seam_step, 8) - ge_in)
    if phase_errors:
        vel_err = float(np.mean(phase_errors)) + 0.4 * float(seam_vs_in.mean()) + 0.3 * float(np.percentile(seam_vs_in, 95))
    else:
        vel_err = 1.6 * float(np.mean(np.abs(c_seam - c_s_out))) + 0.6 * float(np.mean(np.abs(seam_step - s_out)))

    seam_mag = float(np.mean(np.abs(seam_step)))
    jump_excess = max(0.0, seam_mag - max(activity * 1.2, activity + 0.004))
    freeze_err = 0.0
    if is_active:
        local_seam = float(np.percentile(np.abs(_grid_mean(seam_step, 8)), 95))
        if activity > 0.012 and seam_mag < 0.45 * activity:
            freeze_err = 0.45 * activity - seam_mag
        elif local_activity > 0.03 and local_seam < 0.40 * local_activity:
            freeze_err = 0.35 * (0.40 * local_activity - local_seam)

    # Detect motion reversal/bounce across the seam (scale-invariant to moving object size).
    dir_penalty = 0.0
    if phase_cosines:
        dir_penalty += 0.35 * max(0.0, 0.92 - float(np.mean(phase_cosines)))
    warnings: list[str] = []
    if is_active:
        n_seam = float(np.linalg.norm(c_seam))
        n_out = float(np.linalg.norm(c_s_out))
        if n_seam > 1e-5 and n_out > 1e-5:
            prog_ratio = float(np.linalg.norm(c_seam + c_s_out)) / (n_seam + n_out)
            dir_penalty = max(dir_penalty, 1.4 * max(0.0, 0.48 - prog_ratio))
        n_in = float(np.linalg.norm(c_e_in))
        if n_in > 1e-5 and n_out > 1e-5:
            src_ratio = float(np.linalg.norm(c_e_in + c_s_out)) / (n_in + n_out)
            dir_penalty = max(dir_penalty, 1.4 * max(0.0, 0.48 - src_ratio))
    else:
        warnings.append("mostly static")

    motion = float(np.clip(1.0 - vel_err - 2.0 * jump_excess - 1.5 * freeze_err - dir_penalty, 0.0, 1.0))
    if motion < 0.5:
        warnings.append("motion discontinuity")
    return motion, warnings


def _refine_pair(start_frames, end_frames, settings: Settings,
                 s_bounds: tuple[int, int] | None = None,
                 e_bounds: tuple[int, int] | None = None) -> Candidate | None:
    if not start_frames or not end_frames:
        return None
    s_times = np.array([t for t, _ in start_frames], dtype=np.float64)
    e_times = np.array([t for t, _ in end_frames], dtype=np.float64)
    durations = e_times[None, :] - s_times[:, None]
    valid_dur = (durations >= settings.min_duration - 1e-7) & (durations <= settings.max_duration + 1e-7)
    if s_bounds is not None:
        valid_dur[:s_bounds[0], :] = False
        valid_dur[s_bounds[1]:, :] = False
    if e_bounds is not None:
        valid_dur[:, :e_bounds[0]] = False
        valid_dur[:, e_bounds[1]:] = False
    if not valid_dur.any():
        return None

    s_luma = [_luma(f) for _, f in start_frames]
    e_luma = [_luma(f) for _, f in end_frames]
    s_grid = np.stack([_grid_mean(f.astype(np.float32) * (1.0 / 255.0), 8).ravel() for _, f in start_frames])
    e_grid = np.stack([_grid_mean(f.astype(np.float32) * (1.0 / 255.0), 8).ravel() for _, f in end_frames])

    s_vel = np.zeros_like(s_grid)
    if len(start_frames) > 1:
        s_vel[:-1] = s_grid[1:] - s_grid[:-1]
        s_vel[-1] = s_vel[-2]
    e_vel = np.zeros_like(e_grid)
    if len(end_frames) > 1:
        e_vel[1:] = e_grid[1:] - e_grid[:-1]
        e_vel[0] = e_vel[1]

    s_feat = np.hstack((s_grid, 0.4 * s_vel))
    e_feat = np.hstack((e_grid, 0.4 * e_vel))
    cheap_mat = np.maximum(
        0.0,
        np.sum(s_feat * s_feat, axis=1)[:, None] + np.sum(e_feat * e_feat, axis=1)[None, :] - 2.0 * (s_feat @ e_feat.T),
    )
    cheap_mat[~valid_dur] = np.inf

    # SSIM is relatively expensive: inspect the best motion-aware matches,
    # distinct local alternatives, and neighboring timing options.
    valid_indices = np.argwhere(valid_dur)
    pairs = sorted((float(cheap_mat[int(si), int(ei)]), int(si), int(ei)) for si, ei in valid_indices)
    seeds: list[tuple[int, int]] = [(si, ei) for _, si, ei in pairs[:8]]
    for _, si, ei in pairs[8:]:
        if all(abs(si - psi) >= 3 or abs(ei - pei) >= 3 for psi, pei in seeds):
            seeds.append((si, ei))
            if len(seeds) >= 14:
                break
    chosen = set()
    for si, ei in seeds:
        for ds in (-1, 0, 1):
            for de in (-1, 0, 1):
                chosen.add((si + ds, ei + de))

    best = None
    for si, ei in sorted(chosen):
        if si < 0 or ei < 0 or si >= len(start_frames) or ei >= len(end_frames):
            continue
        if not valid_dur[si, ei]:
            continue
        st, sf = start_frames[si]
        et, ef = end_frames[ei]
        sl, el = s_luma[si], e_luma[ei]
        visual = _appearance(sf, ef, sl, el)
        brightness = min(float(sl.mean()), float(el.mean()))
        warnings = []
        if visual < 0.75:
            warnings.append("weak visual match")
        if brightness < 0.08:
            warnings.append("near-black match")
        motion, motion_warnings = _assess_motion(si, ei, start_frames, end_frames, s_luma, e_luma)
        warnings.extend(motion_warnings)
        if visual < settings.min_visual or motion < settings.min_motion:
            continue
        score = 0.7 * visual + 0.3 * motion
        if "mostly static" in warnings:
            score -= 0.12
        if "near-black match" in warnings:
            score -= 0.12
        candidate = Candidate(st, et, visual, motion, score, warnings)
        if best is None or candidate.score > best.score:
            best = candidate
    return best


def _slice_with_context(frames: list, times: np.ndarray, center: float, half_width: float):
    idx = np.flatnonzero(np.abs(times - center) <= half_width)
    if not len(idx):
        return [], None
    lo, hi = int(idx[0]), int(idx[-1])
    ctx_lo = lo - 1 if lo > 0 and times[lo] - times[lo - 1] <= 0.5 else lo
    ctx_hi = hi + 1 if hi + 1 < len(frames) and times[hi + 1] - times[hi] <= 0.5 else hi
    return frames[ctx_lo:ctx_hi + 1], (lo - ctx_lo, hi - ctx_lo + 1)


def _refine(path: Path, info: dict, shortlist, settings: Settings, cancel, progress,
            first_time: float, last_time: float):
    if not shortlist:
        return []
    radius = max(1 / settings.scan_rate, 0.1)
    windows = []
    for _, a, b in shortlist:
        for point in (a, b):
            windows.append((max(first_time - 1e-4, point - radius - 0.25),
                            min(last_time + radius + 0.25, point + radius + 0.25)))
    windows.sort()
    merged: list[tuple[float, float]] = []
    for start, end in windows:
        if merged and start <= merged[-1][1] + 0.001:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))

    # Split disjoint regions with large gaps so long videos seek instead of decoding unused spans,
    # and cap expression size per FFmpeg invocation.
    segments: list[list[tuple[float, float]]] = []
    for win in merged:
        if segments and win[0] - segments[-1][-1][1] <= 15.0 and len(segments[-1]) < 48:
            segments[-1].append(win)
        else:
            segments.append([win])

    origin_val = _float_or(info.get("start_time"))
    size = scaled_size(info["width"], info["height"], 384)
    total_span = max(1e-6, sum(seg[-1][1] - seg[0][0] for seg in segments))
    completed_span = 0.0
    last_emit = -1.0
    frames = []

    for seg in segments:
        seg_start, seg_end = seg[0][0], seg[-1][1]
        seek = max(0.0, seg_start - origin_val - 1.5) if origin_val is not None and (seg_start - origin_val) > 2.5 else 0.0
        terms = [f"between(t\\,{a:.6f}\\,{b:.6f})" for a, b in seg]
        terms.append(f"gt(t\\,{seg_end + 0.05:.6f})")
        expression = "+".join(terms)
        for ts, frame in _decode(path, size, expression, settings.decoder_threads, cancel, seek=seek):
            if ts > seg_end + 1e-3:
                break
            frames.append((ts, frame))
            frac = 0.62 + 0.26 * min(1.0, (completed_span + max(0.0, ts - seg_start)) / total_span)
            if frac - last_emit >= 0.005:
                last_emit = frac
                _emit(progress, "Refining candidates", frac)
        completed_span += seg_end - seg_start
        _emit(progress, "Refining candidates", 0.62 + 0.26 * min(1.0, completed_span / total_span))

    if not frames:
        return []
    times = np.array([t for t, _ in frames])
    results = []
    for index, (_, a, b) in enumerate(shortlist):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Cancelled")
        starts, s_bounds = _slice_with_context(frames, times, a, radius + 0.12)
        ends, e_bounds = _slice_with_context(frames, times, b, radius + 0.12)
        candidate = _refine_pair(starts, ends, settings, s_bounds, e_bounds) if starts and ends else None
        if candidate:
            results.append(candidate)
        _emit(progress, "Scoring candidates", 0.88 + 0.11 * ((index + 1) / len(shortlist)))
    results.sort(key=lambda c: (-c.score, c.start, c.end))
    distinct = []
    for candidate in results:
        if not any(abs(candidate.start - p.start) < 0.5 and abs(candidate.end - p.end) < 0.5 for p in distinct):
            distinct.append(candidate)
            if len(distinct) >= settings.results_per_file:
                break
    return distinct


def scan(path: Path, settings: Settings, cancel=None, progress=None):
    info = probe(path)
    _emit(progress, "Probing", 0.02)
    if info["duration"] < settings.min_duration:
        return info, [], "Video is shorter than the minimum loop duration."
    size = scaled_size(info["width"], info["height"], 256)
    expression = f"isnan(prev_selected_t)+gte(t-prev_selected_t\\,{1 / settings.scan_rate:.9f})"
    origin = _float_or(info.get("start_time"), 0.0) or 0.0
    times, descriptors = [], []
    last_emit = -1.0
    for ts, frame in _decode(path, size, expression, settings.decoder_threads, cancel):
        times.append(ts)
        descriptors.append(_descriptor(frame))
        frac = 0.02 + 0.48 * min(1.0, max(0.0, (ts - origin) / info["duration"]))
        if frac - last_emit >= 0.005:
            last_emit = frac
            _emit(progress, "Sampling frames", frac)
    if not times:
        return info, [], "No decodable frames were sampled."
    if times[-1] - times[0] < settings.min_duration - 1e-7:
        return info, [], "Decoded frame span is shorter than the minimum loop duration."
    shortlist = _coarse(np.asarray(times), np.stack(descriptors), settings, cancel, progress)
    results = _refine(path, info, shortlist, settings, cancel, progress, times[0], times[-1])
    reason = None if results else (
        f"No candidate met both minimum scores (visual {settings.min_visual:.3f}, "
        f"motion {settings.min_motion:.3f}) within the duration limits."
    )
    return info, results, reason


def timestamp(seconds: float) -> str:
    millis = round(seconds * 1000)
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}.{milliseconds:03}"


def report_path(source: Path) -> Path:
    base = source.with_name(source.name + ".loops.txt")
    if not base.exists():
        return base
    for index in range(2, 10000):
        candidate = source.with_name(f"{source.name}.loops-{index}.txt")
        if not candidate.exists():
            return candidate
    raise RuntimeError("Too many existing reports")


def write_report(source: Path, info: dict, settings: Settings, results: list[Candidate], reason=None) -> Path:
    destination = report_path(source)
    lines = [f"Source: {source.name}", f"Path: {source}",
             f"Duration: {info['duration']:.6f} s", f"Dimensions: {info['width']}x{info['height']}",
             f"Codec: {info['codec']}", f"Rotation: {info['rotation']} degrees",
             f"Average frame rate: {info['avg_frame_rate']}", f"Stream start time: {info['start_time']}",
             f"Settings: min={settings.min_duration:g}s max={settings.max_duration:g}s scan={settings.scan_rate:g}fps results={settings.results_per_file} min_visual={settings.min_visual:.3f} min_motion={settings.min_motion:.3f}",
             "Endpoint convention: start inclusive; end exclusive. End is a source frame whose image should match the start frame.",
             "Scores are heuristic values from 0 to 1; inspect the preview before editing.", ""]
    if reason:
        lines.append("No eligible candidate: " + reason)
    for rank, item in enumerate(results, 1):
        lines.extend([f"{rank}. {timestamp(item.start)} -> {timestamp(item.end)}  duration={item.end - item.start:.6f}s",
                      f"   source PTS: start={item.start:.6f}s end={item.end:.6f}s",
                      f"   visual={item.visual:.3f} motion={item.motion:.3f} combined={item.score:.3f}",
                      f"   warnings: {', '.join(item.warnings) if item.warnings else 'none'}"])
    with destination.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return destination


def _resolve_report_video(report: Path, source_name: str | None, header_path: str | None) -> Path:
    candidates: list[Path] = []
    if header_path:
        candidates.append(Path(header_path))
    if source_name:
        candidates.append(report.parent / source_name)
    derived = _REPORT_SUFFIX.sub("", report.name)
    if derived and derived != report.name:
        candidates.append(report.parent / derived)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if candidates:
        return candidates[0]
    raise ValueError(f"{report.name} does not specify a source video path.")


def read_report(report: Path) -> dict:
    report = Path(report)
    text = report.read_text(encoding="utf-8-sig")
    source_name: str | None = None
    header_path: str | None = None
    start_time: str | None = None
    reason: str | None = None
    recognized = False
    results: list[Candidate] = []
    current: dict | None = None

    def flush():
        nonlocal current
        if current is None:
            return
        start = current.get("start")
        end = current.get("end")
        visual = current.get("visual")
        motion = current.get("motion")
        score = current.get("score")
        if None in (start, end, visual, motion, score):
            raise ValueError(f"Incomplete candidate entry in {report.name}.")
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            raise ValueError(f"Invalid candidate timestamps in {report.name}.")
        results.append(Candidate(start, end, visual, motion, score, current.get("warnings", [])))
        current = None

    for line in text.splitlines():
        if current is None:
            if line.startswith("Source: "):
                source_name = line[len("Source: "):].strip()
                continue
            if line.startswith("Path: "):
                header_path = line[len("Path: "):].strip()
                recognized = True
                continue
            if line.startswith("Stream start time: "):
                start_time = line[len("Stream start time: "):].strip()
                continue
            if line.startswith("Endpoint convention: "):
                recognized = True
                continue
            if line.startswith("No eligible candidate: "):
                reason = line[len("No eligible candidate: "):].strip()
                recognized = True
                continue
        match = _REPORT_RANK.match(line)
        if match:
            flush()
            recognized = True
            sh, sm, ss, sms, eh, em, es, ems = map(int, match.groups())
            current = {
                "start": sh * 3600 + sm * 60 + ss + sms / 1000.0,
                "end": eh * 3600 + em * 60 + es + ems / 1000.0,
                "warnings": [],
            }
            continue
        if current is not None:
            match = _REPORT_PTS.match(line)
            if match:
                current["start"] = float(match.group(1))
                current["end"] = float(match.group(2))
                continue
            match = _REPORT_SCORES.match(line)
            if match:
                current["visual"] = float(match.group(1))
                current["motion"] = float(match.group(2))
                current["score"] = float(match.group(3))
                continue
            match = _REPORT_WARNINGS.match(line)
            if match:
                raw = match.group(1).strip()
                if not raw or raw.lower() == "none":
                    current["warnings"] = []
                else:
                    current["warnings"] = [item.strip() for item in raw.split(",") if item.strip()]
                continue
    flush()

    if not recognized:
        raise ValueError(f"{report.name} is not a Video Loop Finder report.")
    video_path = _resolve_report_video(report, source_name, header_path)
    return {
        "path": str(video_path),
        "info": {"start_time": start_time},
        "results": [asdict(item) for item in results],
        "report": str(report),
        "reason": reason,
    }


def worker(path: str, settings: Settings, cancel, progress_queue):
    source = Path(path)

    def progress(stage, fraction):
        progress_queue.put((path, stage, fraction))

    try:
        info, results, reason = scan(source, settings, cancel, progress)
        report = write_report(source, info, settings, results, reason)
        return {"path": path, "info": info, "results": [asdict(x) for x in results],
                "report": str(report), "reason": reason}
    except InterruptedError:
        return {"path": path, "cancelled": True}
    except Exception as exc:
        return {"path": path, "error": str(exc)}
