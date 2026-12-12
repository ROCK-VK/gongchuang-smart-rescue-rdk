"""Zero-load PC-side high-performance video recorder and snapshot manager.

Decouples video recording entirely from RDK to guarantee zero extra load,
zero voltage droop, and eliminate 30 FPS recording crash/reboot bugs.
"""

from __future__ import annotations

import datetime
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal


class VideoRecorder(QObject):
    recording_started = Signal(str)
    recording_progress = Signal(int, float)  # frames, elapsed_seconds
    recording_stopped = Signal(str, int, float)  # file_path, frames, duration
    snapshot_saved = Signal(str)
    error_occurred = Signal(str)

    def __init__(self):
        super().__init__()
        self._is_recording = False
        self._record_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=180)
        self._worker_thread: threading.Thread | None = None
        self._output_path: Path | None = None
        self._writer: cv2.VideoWriter | None = None
        self._start_time: float = 0.0
        self._frames_written: int = 0
        self._target_fps: float = 30.0

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def start_recording(self, output_dir: str | Path, fps: float = 30.0) -> str:
        if self._is_recording:
            return str(self._output_path)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._output_path = out_dir / f"usb_cam_{now_str}.mp4"
        self._target_fps = max(5.0, float(fps))

        # Clear any stale frames
        while not self._record_queue.empty():
            try:
                self._record_queue.get_nowait()
            except queue.Empty:
                break

        self._is_recording = True
        self._frames_written = 0
        self._start_time = time.monotonic()

        self._worker_thread = threading.Thread(
            target=self._recording_loop,
            name="VideoWriterWorker",
            daemon=True,
        )
        self._worker_thread.start()
        self.recording_started.emit(str(self._output_path))
        return str(self._output_path)

    def stop_recording(self) -> None:
        if not self._is_recording:
            return

        self._is_recording = False
        # Send poison pill to thread
        try:
            self._record_queue.put(None, timeout=0.5)
        except queue.Full:
            pass

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._worker_thread = None

    def push_frame(self, jpeg_bytes: bytes) -> None:
        if not self._is_recording:
            return
        try:
            self._record_queue.put_nowait(jpeg_bytes)
        except queue.Full:
            # Drop frame rather than blocking capture/UI
            pass

    def _recording_loop(self) -> None:
        writer: cv2.VideoWriter | None = None
        width, height = 1280, 720
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        try:
            writer = cv2.VideoWriter(
                str(self._output_path),
                fourcc,
                self._target_fps,
                (width, height),
            )
            if not writer.isOpened():
                # Fallback to MJPG AVI if mp4v fails
                alt_path = self._output_path.with_suffix(".avi")
                fourcc_alt = cv2.VideoWriter_fourcc(*"MJPG")
                writer = cv2.VideoWriter(str(alt_path), fourcc_alt, self._target_fps, (width, height))
                if writer.isOpened():
                    self._output_path = alt_path
                else:
                    raise RuntimeError("无法创建视频写入器 (mp4v / MJPG)")

            last_progress_emit = time.monotonic()

            while True:
                try:
                    item = self._record_queue.get(timeout=0.2)
                except queue.Empty:
                    if not self._is_recording:
                        break
                    continue

                if item is None:  # Poison pill
                    break

                # Decode JPEG frame to BGR matrix
                arr = np.frombuffer(item, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height))
                    writer.write(frame)
                    self._frames_written += 1

                now = time.monotonic()
                if now - last_progress_emit >= 0.5:
                    self.recording_progress.emit(self._frames_written, now - self._start_time)
                    last_progress_emit = now

        except Exception as exc:
            self.error_occurred.emit(f"录像写入错误: {exc}")
        finally:
            if writer is not None:
                writer.release()
            duration = max(0.01, time.monotonic() - self._start_time)
            self.recording_stopped.emit(str(self._output_path), self._frames_written, duration)

    def save_snapshot(self, jpeg_bytes: bytes, output_dir: str | Path) -> str:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        file_path = out_dir / f"snapshot_{now_str}.jpg"
        file_path.write_bytes(jpeg_bytes)
        self.snapshot_saved.emit(str(file_path))
        return str(file_path)
