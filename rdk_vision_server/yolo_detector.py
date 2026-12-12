#!/usr/bin/env python3
"""Run the deployed YOLO11n model on the newest USB camera frame."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import os
import signal
import threading
import time
from pathlib import Path


CLASS_NAMES = ("BLACK", "BLUE", "GREEN", "ORANGE", "SAFE_BLUE", "SAFE_RED", "Center", "MIDDLE", "Departure")
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
REG_MAX = 16
STOP = threading.Event()


@lru_cache(maxsize=3)
def _anchor_grid(grid: int):
    """Cache the model's fixed grid centers instead of rebuilding them per frame."""
    import numpy as np

    positions = np.arange(grid, dtype=np.float32) + 0.5
    return np.column_stack((np.tile(positions, grid), np.repeat(positions, grid)))


def write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def sigmoid(values):
    import numpy as np
    return 1.0 / (1.0 + np.exp(-values))


def prepare_input(image, timings=None):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    scale = min(INPUT_SIZE / height, INPUT_SIZE / width)
    resized_w = int(width * scale)
    resized_h = int(height * scale)
    resize_started = time.perf_counter_ns() if timings is not None else 0
    resized = cv2.resize(image, (resized_w, resized_h))
    pad_w = INPUT_SIZE - resized_w
    pad_h = INPUT_SIZE - resized_h
    left, right = pad_w // 2, pad_w - pad_w // 2
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    resized = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(127, 127, 127)
    )
    if timings is not None:
        timings["resize_letterbox_ms"] = (time.perf_counter_ns() - resize_started) / 1_000_000

    format_started = time.perf_counter_ns() if timings is not None else 0
    area = INPUT_SIZE * INPUT_SIZE
    planar = cv2.cvtColor(resized, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y = planar[:area]
    u = planar[area:area + area // 4]
    v = planar[area + area // 4:]
    uv = np.stack((u, v), axis=-1).reshape(-1)
    packed = np.concatenate((y, uv)).astype(np.uint8, copy=False)
    if timings is not None:
        timings["nv12_prepare_ms"] = (time.perf_counter_ns() - format_started) / 1_000_000
    return packed


class Nv12Preprocessor:
    """Resize/letterbox an NV12 camera frame into the model's packed NV12 input."""

    def __init__(self):
        import numpy as np

        area = INPUT_SIZE * INPUT_SIZE
        self.output = np.empty(area * 3 // 2, dtype=np.uint8)
        self.y_output = self.output[:area].reshape(INPUT_SIZE, INPUT_SIZE)
        self.uv_output = self.output[area:].reshape(INPUT_SIZE // 2, INPUT_SIZE)
        self._shape = None
        self._y_resized = None
        self._uv_resized = None

    def prepare(self, data, width: int, height: int, step: int, timings=None):
        import cv2
        import numpy as np

        started = time.perf_counter_ns() if timings is not None else 0
        if width <= 0 or height <= 0 or (width & 1) or (height & 1):
            raise ValueError(f"NV12 dimensions must be positive and even: {width}x{height}")
        if step < width or step & 1:
            raise ValueError(f"invalid NV12 row step {step} for width {width}")
        raw = np.frombuffer(data, dtype=np.uint8)
        required = step * height * 3 // 2
        if raw.size < required:
            raise ValueError(f"short NV12 buffer: {raw.size} bytes, expected at least {required}")

        y_source = raw[:step * height].reshape(height, step)[:, :width]
        uv_start = step * height
        uv_source = raw[uv_start:required].reshape(height // 2, step)[:, :width]
        uv_source = uv_source.reshape(height // 2, width // 2, 2)

        scale = min(INPUT_SIZE / height, INPUT_SIZE / width)
        resized_width = max(2, min(INPUT_SIZE, int(width * scale) & ~1))
        resized_height = max(2, min(INPUT_SIZE, int(height * scale) & ~1))
        shape = (height, width, resized_width, resized_height)
        if shape != self._shape:
            self._y_resized = np.empty((resized_height, resized_width), dtype=np.uint8)
            self._uv_resized = np.empty(
                (resized_height // 2, resized_width // 2, 2), dtype=np.uint8
            )
            # The letterbox margins stay unchanged for a fixed camera geometry.
            # Initialize them once per geometry instead of filling 614 KB on every frame.
            self.y_output.fill(127)
            self.uv_output.fill(128)
            self._shape = shape

        pad_left = (INPUT_SIZE - resized_width) // 2
        pad_top = (INPUT_SIZE - resized_height) // 2
        # NV12 chroma samples are shared by 2x2 luma pixels; align placement
        # to that grid while preserving the same centered letterbox geometry.
        pad_left &= ~1
        pad_top &= ~1
        y_target = self.y_output[
            pad_top:pad_top + resized_height,
            pad_left:pad_left + resized_width,
        ]
        uv_target = self.uv_output[
            pad_top // 2:(pad_top + resized_height) // 2,
            pad_left:pad_left + resized_width,
        ].reshape(resized_height // 2, resized_width // 2, 2)
        cv2.resize(y_source, (resized_width, resized_height), dst=self._y_resized)
        cv2.resize(
            uv_source,
            (resized_width // 2, resized_height // 2),
            dst=self._uv_resized,
        )
        y_target[:] = self._y_resized
        uv_target[:] = self._uv_resized
        if timings is not None:
            timings["nv12_prepare_ms"] = (time.perf_counter_ns() - started) / 1_000_000
        return self.output


def decode_outputs(output_tensors, image_width: int, image_height: int, conf: float, nms_iou: float, timings=None, *, apply_scene_rules=True, class_names=CLASS_NAMES):
    import cv2
    import numpy as np

    # The model has three YOLO11 classification/DFL head pairs. hrt_model_exec
    # reports the output shapes, and the RDK 3.4 pyeasy_dnn forward API returns
    # these six tensors as float32 buffers.
    decode_started = time.perf_counter_ns() if timings is not None else 0
    logit_threshold = math.log(conf / (1.0 - conf))
    weights = np.arange(REG_MAX, dtype=np.float32).reshape(1, 1, REG_MAX)
    candidates = []

    for level, stride in enumerate(STRIDES):
        class_output = output_tensors[level * 2]
        box_output = output_tensors[level * 2 + 1]
        classes = getattr(class_output, "buffer", class_output).reshape(-1, len(class_names))
        boxes = getattr(box_output, "buffer", box_output).reshape(-1, 4, REG_MAX)
        max_scores = classes.max(axis=1)
        valid = np.flatnonzero(max_scores >= logit_threshold)
        if not valid.size:
            continue

        class_ids = classes[valid].argmax(axis=1).astype(np.int32)
        scores = sigmoid(max_scores[valid]).astype(np.float32)
        selected = boxes[valid]
        exp = np.exp(selected - selected.max(axis=2, keepdims=True))
        # Normalize once per edge rather than dividing every DFL bin. This is
        # mathematically equivalent and avoids a large temporary probability tensor.
        denominator = exp.sum(axis=2)
        numerator = np.sum(exp * weights, axis=2)
        ltrb = numerator / np.maximum(denominator, 1e-9)

        grid = INPUT_SIZE // stride
        anchor = _anchor_grid(grid)[valid]
        xyxy = np.column_stack((anchor - ltrb[:, :2], anchor + ltrb[:, 2:])) * stride
        candidates.append((xyxy, scores, class_ids))

    if not candidates:
        if timings is not None:
            timings["dfl_decode_ms"] = (time.perf_counter_ns() - decode_started) / 1_000_000
            timings["nms_ms"] = 0.0
            timings["nms_candidates"] = 0
            timings["nms_kept"] = 0
        return []

    boxes = np.concatenate([item[0] for item in candidates], axis=0)
    scores = np.concatenate([item[1] for item in candidates], axis=0)
    class_ids = np.concatenate([item[2] for item in candidates], axis=0)
    if timings is not None:
        timings["dfl_decode_ms"] = (time.perf_counter_ns() - decode_started) / 1_000_000
        timings["nms_candidates"] = int(scores.size)
    nms_started = time.perf_counter_ns() if timings is not None else 0

    # OpenCV performs the class-wise NMS loop in C++; this keeps the same-class
    # suppression semantics without the per-candidate Python loop.
    kept = []
    for class_id in np.unique(class_ids):
        indices = np.flatnonzero(class_ids == class_id)
        class_boxes = boxes[indices]
        xywh = np.empty_like(class_boxes)
        xywh[:, :2] = class_boxes[:, :2]
        xywh[:, 2:] = class_boxes[:, 2:] - class_boxes[:, :2]
        class_keep = cv2.dnn.NMSBoxes(
            xywh.tolist(), scores[indices].tolist(), 0.0, float(nms_iou)
        )
        if class_keep is not None and len(class_keep):
            kept.extend(indices[np.asarray(class_keep, dtype=np.int32).reshape(-1)].tolist())
    kept.sort(key=lambda index: float(scores[index]), reverse=True)
    if timings is not None:
        timings["nms_ms"] = (time.perf_counter_ns() - nms_started) / 1_000_000
        timings["nms_kept"] = len(kept)

    scale = min(INPUT_SIZE / image_width, INPUT_SIZE / image_height)
    pad_x = (INPUT_SIZE - image_width * scale) / 2.0
    pad_y = (INPUT_SIZE - image_height * scale) / 2.0
    results = []
    for index in sorted(kept, key=lambda i: float(scores[i]), reverse=True):
        x1, y1, x2, y2 = boxes[index]
        x1 = float(np.clip((x1 - pad_x) / scale, 0, image_width))
        x2 = float(np.clip((x2 - pad_x) / scale, 0, image_width))
        y1 = float(np.clip((y1 - pad_y) / scale, 0, image_height))
        y2 = float(np.clip((y2 - pad_y) / scale, 0, image_height))
        class_id = int(class_ids[index])
        results.append({
            "class_id": class_id,
            "class_name": class_names[class_id],
            "confidence": float(scores[index]),
            "box": [x1, y1, x2, y2],
        })
    return filter_scene_rules(results) if apply_scene_rules else results


def split_inspection_detections(candidates, normal_conf):
    normal = filter_scene_rules([d for d in candidates if d['confidence'] >= normal_conf])
    inspection = [d for d in candidates if d['class_name'] in ('BLACK', 'BLUE', 'GREEN', 'ORANGE')
                  and d['confidence'] >= 0.4]
    return normal, inspection


def delivery_safe_detections(candidates):
    return [item for item in candidates
            if item["class_name"] in ("SAFE_RED", "SAFE_BLUE") and item["confidence"] >= 0.4]


def filter_scene_rules(detections: list[dict]) -> list[dict]:
    """Filter detections according to scene competition rules:
    1. At most one safe zone (SAFE_RED or SAFE_BLUE) per frame (highest confidence).
    2. At most one center landmark (Center) per frame (highest confidence).
    3. At most one middle isolation strip (MIDDLE) per frame (highest confidence).
    4. The center point of the MIDDLE box must fall strictly inside the YOLO box of a SAFE_RED or SAFE_BLUE,
       otherwise it is filtered out.
    """
    if not detections:
        return []

    safe_zones = sorted([d for d in detections if d["class_name"] in ("SAFE_RED", "SAFE_BLUE")], key=lambda d: d["confidence"], reverse=True)
    centers = sorted([d for d in detections if d["class_name"] == "Center"], key=lambda d: d["confidence"], reverse=True)
    middles = sorted([d for d in detections if d["class_name"] == "MIDDLE"], key=lambda d: d["confidence"], reverse=True)
    others = [d for d in detections if d["class_name"] not in ("SAFE_RED", "SAFE_BLUE", "Center", "MIDDLE")]

    selected_safe = None
    selected_middle = None
    selected_center = centers[0] if centers else None

    if safe_zones:
        # Check if any middle candidate's center is inside a safe zone
        for m in middles:
            b = m["box"]
            cx = (b[0] + b[2]) / 2.0
            cy = (b[1] + b[3]) / 2.0
            matching = [
                s for s in safe_zones
                if min(s["box"][0], s["box"][2]) <= cx <= max(s["box"][0], s["box"][2])
                and min(s["box"][1], s["box"][3]) <= cy <= max(s["box"][1], s["box"][3])
            ]
            if matching:
                selected_middle = m
                selected_safe = matching[0]
                break

        if selected_safe is None:
            selected_safe = safe_zones[0]

    filtered = list(others)
    if selected_safe is not None:
        filtered.append(selected_safe)
    if selected_center is not None:
        filtered.append(selected_center)
    if selected_middle is not None:
        filtered.append(selected_middle)

    filtered.sort(key=lambda d: d["confidence"], reverse=True)
    return filtered


class LatestJpeg:
    def __init__(self):
        self.condition = threading.Condition()
        self.data = None
        self.sequence = 0
        self.received_ns = 0
        self.callback_copy_ms = 0.0
        self.source_stamp_ns = 0
        self.width = 0
        self.height = 0
        self.step = 0
        self.encoding = ""

    def update(
        self, data: bytes, received_ns: int = 0,
        callback_copy_ms: float = 0.0, source_stamp_ns: int = 0,
        width: int = 0, height: int = 0, step: int = 0, encoding: str = "",
    ) -> None:
        with self.condition:
            self.data = data
            self.sequence += 1
            self.received_ns = received_ns
            self.callback_copy_ms = callback_copy_ms
            self.source_stamp_ns = source_stamp_ns
            self.width = width
            self.height = height
            self.step = step
            self.encoding = encoding
            self.condition.notify()

    def take_new(self, previous_sequence: int, timeout: float = 0.1):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != previous_sequence, timeout=timeout)
            if self.sequence == previous_sequence or self.data is None:
                return None, previous_sequence, 0, 0.0, 0, 0, 0, 0, ""
            return (
                self.data, self.sequence, self.received_ns, self.callback_copy_ms,
                self.source_stamp_ns, self.width, self.height, self.step, self.encoding,
            )


def latest_lab_frame(latest, input_format, expected_width, expected_height):
    """Match PC LAB: latest image with the latest detection ROIs.

    Inference may have taken several camera periods. The snapshot does not
    consume input or change the inference consumer's previous_sequence.
    """
    import cv2
    import numpy as np

    data, sequence, received_ns, _, _, width, height, step, encoding = latest.take_new(-1, timeout=0)
    if input_format == "nv12":
        if encoding.lower() != "nv12":
            raise ValueError(f"expected NV12 LAB image, got {encoding!r}")
        raw = np.frombuffer(data, dtype=np.uint8)
        rows = height + height // 2
        if width <= 0 or height <= 0 or step < width or raw.size < step * rows:
            raise ValueError("NV12 LAB buffer is shorter than its declared geometry")
        packed = raw[:step * rows].reshape(rows, step)[:, :width]
        frame = cv2.cvtColor(np.ascontiguousarray(packed), cv2.COLOR_YUV2BGR_NV12)
    else:
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (expected_height, expected_width):
        raise ValueError("latest LAB image and detection ROI dimensions differ")
    return frame, sequence, received_ns


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--class-names-json", help="explicit model-specific class names")
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-format", choices=("jpeg", "nv12"), default="jpeg")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--nms", type=float, default=0.7)
    parser.add_argument(
        "--max-fps", type=float, default=0.0,
        help="optional inference cap; 0 processes the newest available frame as fast as possible",
    )
    parser.add_argument("--profile", action="store_true", help="log per-stage latency and frame freshness")
    parser.add_argument("--profile-interval", type=float, default=5.0)
    args = parser.parse_args()
    from model_catalog import validate_class_names
    class_names = validate_class_names(json.loads(args.class_names_json)) if args.class_names_json else CLASS_NAMES
    output_path = Path(args.output)
    latest = LatestJpeg()
    state = {
        "enabled": True, "status": "starting", "camera": "usb_camera",
        "threshold": args.conf, "nms_iou": args.nms, "detections": [],
        "inference_sequence": 0, "class_names": list(class_names),
    }
    write_state(output_path, state)

    try:
        import cv2
        import numpy as np
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from sensor_msgs.msg import CompressedImage
        from sensor_msgs.msg import Image
        from hobot_dnn import pyeasy_dnn as dnn

        nv12_preprocessor = Nv12Preprocessor() if args.input_format == "nv12" else None

        class DetectorNode(Node):
            def __init__(self):
                super().__init__("rdk_vision_yolo_detector")
                qos = QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                    durability=DurabilityPolicy.VOLATILE,
                )
                message_type = Image if args.input_format == "nv12" else CompressedImage
                self.create_subscription(message_type, args.topic, self.on_image, qos)

            def on_image(self, message):
                callback_started = time.perf_counter_ns() if args.profile else 0
                received_ns = time.perf_counter_ns()
                if args.input_format == "nv12":
                    width = int(message.width)
                    height = int(message.height)
                    step = int(message.step)
                    encoding = str(message.encoding)
                else:
                    width = height = step = 0
                    encoding = "jpeg"
                stamp_ns = 0
                if args.profile:
                    stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
                latest.update(
                    message.data,
                    received_ns,
                    (received_ns - callback_started) / 1_000_000 if args.profile else 0.0,
                    stamp_ns,
                    width,
                    height,
                    step,
                    encoding,
                )

        if not Path(args.model).is_file():
            raise FileNotFoundError(f"YOLO model not found: {args.model}")
        models = dnn.load(args.model)
        if not models:
            raise RuntimeError("pyeasy_dnn loaded no models")
        model = models[0]
        rclpy.init(args=None)
        node = DetectorNode()
        spin_thread = threading.Thread(target=rclpy.spin, args=(node,), name="yolo-ros-spin", daemon=True)
        spin_thread.start()
        print(
            f"YOLO11n loaded; topic={args.topic}; format={args.input_format}; "
            f"conf={args.conf:.2f}; nms={args.nms:.2f}", flush=True
        )

        state.update({"status": "running", "model": args.model, "topic": args.topic})
        write_state(output_path, state)
        previous_sequence = 0
        last_inference = 0.0
        last_report = time.monotonic()
        inference_count = 0
        inference_sequence = 0
        profile_report_time = time.monotonic()
        profile_inference_count = 0
        profile_samples: dict[str, list[float]] = {}
        last_error = None
        state8_lab_mtime = -1
        state8_lab_config = {"enabled": False, "ranges": {}}
        while not STOP.is_set() and rclpy.ok():
            (
                data, sequence, received_ns, callback_copy_ms, source_stamp_ns,
                frame_width, frame_height, frame_step, frame_encoding,
            ) = latest.take_new(previous_sequence)
            if data is None:
                continue
            now = time.monotonic()
            if args.max_fps > 0.0 and now - last_inference < 1.0 / args.max_fps:
                # Consume this sequence; LatestJpeg keeps only the newest image
                # until the next allowed inference time instead of busy-spinning.
                previous_sequence = sequence
                remaining = 1.0 / args.max_fps - (now - last_inference)
                if remaining > 0.0:
                    time.sleep(min(remaining, 0.005))
                continue
            previous_sequence = sequence
            last_inference = now
            timings = None
            pipeline_started = 0
            try:
                pipeline_started = time.perf_counter_ns()
                timings = {} if args.profile else None
                if args.input_format == "nv12":
                    if frame_encoding.lower() != "nv12":
                        raise ValueError(f"expected NV12 image, got encoding={frame_encoding!r}")
                    image_width, image_height = frame_width, frame_height
                    input_data = nv12_preprocessor.prepare(
                        data, image_width, image_height, frame_step, timings
                    )
                else:
                    jpeg_started = time.perf_counter_ns() if timings is not None else 0
                    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None or frame.size == 0:
                        continue
                    image_height, image_width = frame.shape[:2]
                    if timings is not None:
                        timings["jpeg_decode_ms"] = (time.perf_counter_ns() - jpeg_started) / 1_000_000
                    input_data = prepare_input(frame, timings)
                forward_started = time.perf_counter_ns() if timings is not None else 0
                outputs = model.forward([input_data])
                if timings is not None:
                    timings["bpu_forward_ms"] = (time.perf_counter_ns() - forward_started) / 1_000_000
                    tensor_started = time.perf_counter_ns()
                    output_buffers = [getattr(tensor, "buffer", tensor) for tensor in outputs]
                    timings["output_tensor_access_ms"] = (time.perf_counter_ns() - tensor_started) / 1_000_000
                    post_started = time.perf_counter_ns()
                    candidates = decode_outputs(
                        output_buffers, image_width, image_height, min(args.conf, 0.4), args.nms, timings,
                        apply_scene_rules=False, class_names=class_names
                    )
                    timings["postprocess_ms"] = (time.perf_counter_ns() - post_started) / 1_000_000
                else:
                    candidates = decode_outputs(outputs, image_width, image_height, min(args.conf, 0.4), args.nms,
                                                apply_scene_rules=False, class_names=class_names)
                detections, inspection_detections = split_inspection_detections(candidates, args.conf)
                delivery_safe = delivery_safe_detections(candidates)
                detection_completed_ns = time.perf_counter_ns() if timings is not None else 0
                lab_config_path = Path("/run/rdk_vision_console/state8_lab_config.json")
                try:
                    lab_mtime = lab_config_path.stat().st_mtime_ns
                    if lab_mtime != state8_lab_mtime:
                        state8_lab_config = json.loads(lab_config_path.read_text(encoding="utf-8"))
                        state8_lab_mtime = lab_mtime
                except (OSError, ValueError):
                    state8_lab_config = {"enabled": False, "ranges": {}}
                    state8_lab_mtime = -1
                line_features = None
                if state8_lab_config.get("enabled"):
                    try:
                        frame_bgr, lab_sequence, lab_received_ns = latest_lab_frame(
                            latest, args.input_format, image_width, image_height
                        )
                        from state8_lab_features import extract_features
                        lab_detections = list(detections)
                        normal_zones = {item["class_name"] for item in detections}
                        lab_detections.extend(item for item in delivery_safe
                                              if item["class_name"] not in normal_zones)
                        _mask, line_features = extract_features(
                            frame_bgr,
                            lab_detections,
                            state8_lab_config.get("ranges", {}).get("purple", {}),
                            state8_lab_config.get("ranges", {}).get("black", {}),
                        )
                        line_features["sequence"] = inference_sequence + 1
                        line_features["camera_sequence"] = lab_sequence
                        line_features["configured_at"] = state8_lab_config.get("configured_at")
                        line_features["frame_received_monotonic"] = (
                            time.monotonic() - max(0, time.perf_counter_ns() - lab_received_ns) / 1e9
                        )
                    except Exception as feature_exc:
                        print(f"State8 LAB feature error: {type(feature_exc).__name__}: {feature_exc}", flush=True)
                        line_features = {"sequence": inference_sequence + 1,
                                         "purple_lower_edges": {}, "middle_black_line": {"valid": False}}
                now = time.monotonic()
                inference_sequence += 1
                state.update({
                    "status": "running", "updated_monotonic": now,
                    "frame_received_monotonic": now - max(0, time.perf_counter_ns() - received_ns) / 1e9,
                    "width": int(image_width), "height": int(image_height),
                    "detections": detections, "error": None,
                    "inspection_detections": inspection_detections, "inspection_threshold": 0.4,
                    "delivery_safe_detections": delivery_safe,
                    "inference_sequence": inference_sequence,
                })
                if line_features is None:
                    state.pop("line_features", None)
                else:
                    state["line_features"] = line_features
                inference_count += 1
                last_error = None
                if timings is not None:
                    timings["total_detection_ms"] = (detection_completed_ns - pipeline_started) / 1_000_000
                    timings["rx_to_inference_ms"] = max(0.0, (pipeline_started - received_ns) / 1_000_000)
                    timings["callback_copy_ms"] = callback_copy_ms
                    profile_inference_count += 1
                if now - last_report >= 5.0:
                    print(f"inference_fps={inference_count / (now - last_report):.2f} detections={len(detections)}", flush=True)
                    inference_count = 0
                    last_report = now
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                print(f"YOLO inference error: {last_error}", flush=True)
                state.update({"status": "error", "error": last_error, "updated_monotonic": time.monotonic(), "detections": [],
                              "inspection_detections": [], "delivery_safe_detections": []})
                time.sleep(0.2)
            write_started = time.perf_counter_ns() if timings is not None else 0
            write_state(output_path, state)
            if timings is not None:
                completed_ns = time.perf_counter_ns()
                timings["result_write_ms"] = (completed_ns - write_started) / 1_000_000
                timings["rx_to_result_ms"] = max(0.0, (completed_ns - received_ns) / 1_000_000)
                if source_stamp_ns > 0:
                    source_age_ms = (time.time_ns() - source_stamp_ns) / 1_000_000
                    timings["source_header_age_ms"] = source_age_ms if -1000.0 <= source_age_ms <= 60000.0 else None
                else:
                    timings["source_header_age_ms"] = None
                for name, value in timings.items():
                    if value is not None:
                        profile_samples.setdefault(name, []).append(float(value))
                if now - profile_report_time >= max(args.profile_interval, 1.0):
                    def summarize(values):
                        ordered = sorted(values)
                        if not ordered:
                            return "n/a"
                        mean = sum(ordered) / len(ordered)
                        p50 = ordered[int(0.50 * (len(ordered) - 1))]
                        p90 = ordered[int(0.90 * (len(ordered) - 1))]
                        return f"{mean:.2f}/{p50:.2f}/{p90:.2f}/{ordered[-1]:.2f}"

                    parts = " ".join(
                        f"{name}[avg/p50/p90/max]={summarize(values)}"
                        for name, values in profile_samples.items()
                    )
                    elapsed = now - profile_report_time
                    print(
                        f"PROFILE interval={elapsed:.1f}s fresh_fps={profile_inference_count / elapsed:.2f} {parts}",
                        flush=True,
                    )
                    profile_samples.clear()
                    profile_inference_count = 0
                    profile_report_time = now

        node.destroy_node()
        rclpy.shutdown()
        write_state(output_path, {**state, "status": "stopped", "detections": [], "updated_monotonic": time.monotonic()})
        return 0
    except Exception as exc:
        state.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "detections": [], "updated_monotonic": time.monotonic()})
        write_state(output_path, state)
        print(state["error"], flush=True)
        return 1


def request_stop(_signum, _frame):
    STOP.set()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    raise SystemExit(main())
