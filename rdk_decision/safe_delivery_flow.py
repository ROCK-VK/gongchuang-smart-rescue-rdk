"""绿色物块送物资区：纯状态机，不直接发送命令。"""
import json
import math
from dataclasses import dataclass, fields
try:
    from .green_flow import GreenFlow, HEADING_ALIGNMENT_DEADBAND_DEG, VisualPID, alignment_wz, fine_alignment_speed
    from .motion_geometry import field_delta_to_body, field_delta_to_velocity
    from .target_safety import SAFE_CLASSES, detection_capture_monotonic, valid_box
    from .roi_check import inspection_violation, vote_single_green_timed
except ImportError:
    from green_flow import GreenFlow, HEADING_ALIGNMENT_DEADBAND_DEG, VisualPID, alignment_wz, fine_alignment_speed
    from motion_geometry import field_delta_to_body, field_delta_to_velocity
    from target_safety import SAFE_CLASSES, detection_capture_monotonic, valid_box
    from roi_check import inspection_violation, vote_single_green_timed


# Midpoint from field center (1500, 1500) to the selected SAFE rectangle center (mm, milli-degrees).
SQUARE_RELOCALIZE_POSES = {'SAFE_RED': (1500, 2160, 90000), 'SAFE_BLUE': (1500, 840, 270000)}
SQUARE_RELOCALIZE_CONFIRM_S = 2.0


def square_relocalization_pose(flow, before, decision):
    if (before == 'SQUARE' and flow.vision_correction_enabled and decision == 'stop'
            and flow.phase in ('SHIFT', 'GREEN_RECHECK')):
        return SQUARE_RELOCALIZE_POSES.get(flow.zone)
    return None


def square_relocalized_odom(odom, pose):
    if not odom or odom.get('flags', 0) & 5 != 5:
        return False
    x, y, yaw = pose
    yaw_delta = (odom['yaw_mdeg'] - yaw + 180000) % 360000 - 180000
    return abs(odom['x_mm'] - x) <= 25 and abs(odom['y_mm'] - y) <= 25 and abs(yaw_delta) <= 3000


@dataclass(frozen=True)
class DeliveryPIDTuning:
    aim_kp: float = 1.2
    aim_ki: float = 0.18
    aim_kd: float = 0.09
    square_yaw_kp: float = 0.35
    square_yaw_ki: float = 0.10
    square_yaw_kd: float = 0.045
    square_lateral_kp: float = 4.0
    square_lateral_ki: float = 0.5
    square_lateral_kd: float = 0.22
    square_min_yaw_dps: float = 0.8
    square_black_deadband_deg: float = 4.0
    approach_reaim_px: float = 95.0
    approach_deadband_px: float = 75.0

    @classmethod
    def read(cls, path, *, zone=None):
        """Load a partial profile for a new delivery; reject a malformed profile as a unit."""
        defaults = cls()
        try:
            with path.open(encoding='utf-8-sig') as stream:
                values = json.load(stream)
        except FileNotFoundError:
            return defaults, None
        except (OSError, ValueError) as error:
            return defaults, str(error)
        default_values = {item.name: getattr(defaults, item.name) for item in fields(defaults)}
        if not isinstance(values, dict):
            return defaults, '未知或无效的安全区 PID 参数'
        zone_overrides = values.pop('zone_overrides', {})
        if not isinstance(zone_overrides, dict) or not zone_overrides.keys() <= SAFE_CLASSES:
            return defaults, '安全区 PID 分区配置无效'
        profiles = {}
        for scope, profile in ((None, values), *zone_overrides.items()):
            if not isinstance(profile, dict) or not profile.keys() <= default_values.keys():
                return defaults, '未知或无效的安全区 PID 参数'
            for name, value in profile.items():
                reference = default_values[name]
                lower = reference * 0.25 if name.endswith(('_kp', '_dps', '_deg', '_px')) else 0.0
                upper = reference * 3.0
                if type(value) not in (int, float) or not lower <= value <= upper:
                    return defaults, f'{name} 超出范围 [{lower:g}, {upper:g}]'
            tuning = cls(**(values | profile))
            if tuning.approach_deadband_px >= tuning.approach_reaim_px:
                return defaults, '逼近退出纠偏阈值必须小于启动阈值'
            profiles[scope] = tuning
        return profiles.get(zone, profiles[None]), None


@dataclass(frozen=True)
class DeliveryObservation:
    odom_ok: bool
    x: float = 0.0
    y: float = 0.0
    yaw_deg: float = 0.0  # 场地航向逆时针为正
    vision_ok: bool = False
    visible: bool = False
    sequence: object = None
    x1: float = 0.0   # 安全区框，归一化
    x2: float = 0.0
    cy: float = 0.0
    bottom: float = 0.0 # 检测框下沿，归一化
    middle_x: float | None = None  # 与安全区同帧匹配的隔栏中心
    safe_top_fraction: float | None = None  # 安全区框上沿 / 画面高
    middle_top_fraction: float | None = None  # 关联MIDDLE框上沿 / 画面高
    line_feature_sequence: object = None
    purple_edge_valid: bool = False
    purple_edge_angle_deg: float = 0.0
    purple_edge_center_x: float | None = None
    middle_black_valid: bool = False
    middle_black_angle_deg: float = 0.0
    middle_black_center_x: float | None = None
    safe_black_valid: bool = False
    safe_black_angle_deg: float = 0.0
    safe_black_center_x: float | None = None
    safe_box_area_fraction: float = 0.0  # 所选己方安全区框与画面相交面积 / 画面面积
    middle_y: float | None = None  # 同帧关联己方安全区的MIDDLE框中心 / 画面高
    middle_confidence: float | None = None
    detection_age_ms: float | None = None
    line_age_ms: float | None = None
    push_safe_box_present: bool | None = None
    inspection_frame: tuple | None = None
    inspection_camera_state: int | None = None
    safe_box_candidates: int | None = None
    safe_heading_ok: bool = True
    odom_anchored: bool = True


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def safe_zone_for_heading(yaw_deg):
    """Use an anchored map heading. Exactly sideways admits neither zone."""
    if yaw_deg is None or not math.isfinite(yaw_deg):
        return None
    yaw = yaw_deg % 360.0
    if 0.0 < yaw < 180.0:
        return 'SAFE_RED'
    if 180.0 < yaw < 360.0:
        return 'SAFE_BLUE'
    return None


def heading_filtered_detections(data, zone):
    """Keep the matching standard-confidence SAFE even if the scene filter picked its rival."""
    detections = [item for item in data.get('detections', [])
                  if isinstance(item, dict) and (item.get('class_name') not in SAFE_CLASSES
                                                or item.get('class_name') == zone)]
    if zone is None or any(item.get('class_name') == zone for item in detections):
        return detections
    threshold = data.get('threshold', .5)
    candidate = max((item for item in data.get('delivery_safe_detections', [])
                     if isinstance(item, dict) and item.get('class_name') == zone
                     and isinstance(item.get('confidence'), (int, float))
                     and item['confidence'] >= threshold and valid_box(item) is not None),
                    key=lambda item: item['confidence'], default=None)
    if candidate is not None:
        detections.append(candidate)
    return detections


VISION_ALIGNMENT_MODES = ("PURPLE_EDGE", "MIDDLE_BLACK", "FUSED")


class SafeDeliveryFlow:
    LATERAL_SHIFT_MM = {'MATERIAL': 120.0, 'CASUALTY': 110.0}
    CENTER_TOLERANCE_MM = 80.0
    CENTER_VISUAL_MAX_FRAME_AGE_MS = 350.0
    CENTER_VISUAL_LOSS_STILL_S = 1.0
    CENTER_VISUAL_STILL_DISTANCE_MM = 20.0
    CENTER_VISUAL_STILL_YAW_DEG = 2.0
    CENTER_VISUAL_AREA_FRACTION = 0.08
    CENTER_SAFE_TOP_FRACTION = 0.17  # SAFE box top measured down from the image top.
    SHIFT_MIN_SPEED_MM_S = 120
    ALIGN_PX = 140.625
    MATERIAL_MIDDLE_FRACTION = 0.70  # 从物资侧左外沿向 MIDDLE 中心取点
    FINAL_ALIGN_BOX_FRACTION = 0.50  # 无有效MIDDLE时，最后对准安全区YOLO框中心
    NEAR_LINE = 0.60  # 安全区框下沿进入画面下 40%；独立于找绿停车线
    PRE_PUSH_BACKOFF_MM = 50
    GREEN_REJECT_BACKOFF_MM = 100
    RECOVERY_BACKOFF_MAX_SPEED_MM_S = 200
    APPROACH_SPEED_MM_S = 500
    APPROACH_BLIND_MAX_S = .50
    APPROACH_BLIND_MAX_MM = 200.0
    APPROACH_BLIND_MAX_HEADING_DEG = 8.0
    APPROACH_REFERENCE_MAX_AGE_S = .65
    PUSH_SPEED_MM_S = 250
    MAX_PUSH_SPEED_MM_S = 32767
    PUSH_SAFE_TOP_STOP_FRACTION = 0.44
    PUSH_STOP_FRAMES = 2
    PUSH_LOST_FRAMES = 3
    PUSH_LOSS_NEAR_LINE_FRACTION = 0.38
    PUSH_LOSS_MIN_FORWARD_MM = 50.0
    PUSH_PREDICTION_MAX_AGE_S = 0.30
    PUSH_FIT_WINDOW_S = 0.35
    PUSH_FIT_MAX_ERROR = 0.012
    PUSH_LOSS_WAIT_S = 0.5
    PUSH_RECOVERY_TIMEOUT_S = 5.0
    PUSH_RECOVERY_MOVES_MM = {'PUSH_RECOVERY_BACKOFF': 300, 'PUSH_RECOVERY_CLEAR': 100}
    PUSH_RECOVERY_PACKED_NEXT = {
        'PUSH_RECOVERY_BACKOFF': 'PUSH_RECOVERY_TURN',
        'PUSH_RECOVERY_OPEN': 'PUSH_RECOVERY_CLEAR',
        'PUSH_RECOVERY_CLEAR': 'PUSH_RECOVERY_FINAL_CLOSE',
        'PUSH_RECOVERY_FINAL_CLOSE': 'PUSH_RECOVERY_DONE',
    }
    DETECTION_MAX_AGE_S = 0.75
    LAB_MAX_AGE_S = 0.30
    REVERSE_DURATION_S = 1.0  # 原0.5秒加倍；同一后退速度下退出距离加倍，再旋转
    EXIT_TURN_DEG = 90.0
    SQUARE_MIDDLE_CENTER_DEADBAND_PX = 10.0
    SQUARE_MIDDLE_ANGLE_DEADBAND_DEG = 4.0
    SQUARE_NEAR_LEVEL_MARGIN_DEG = 0.5
    SQUARE_NEAR_LEVEL_HOLD_S = 1.5
    SQUARE_STILL_RECOVERY_S = 5.0
    SQUARE_NEAR_LEVEL_FRAME_GAP_S = 0.40
    SQUARE_NEAR_LEVEL_MAX_TRANSLATION_MM = 8.0
    SQUARE_NEAR_LEVEL_MAX_YAW_DEG = 1.0
    SQUARE_PURPLE_CENTER_DEADBAND_PX = 48.0
    SQUARE_PURPLE_ANGLE_DEADBAND_DEG = 7.5
    SQUARE_SPEED_MULTIPLIER = 1.25
    SQUARE_STABLE_FRAMES = 3
    SQUARE_MIDDLE_STABLE_FRAMES = 4
    SQUARE_FEATURE_TIMEOUT_S = 0.8
    SQUARE_FUSED_CENTER_ENTRY_PX = 14.0
    SQUARE_FUSED_CENTER_EXIT_PX = 18.0
    SQUARE_FUSED_SETTLE_S = 0.20
    # Image feedback can lag chassis motion, so use a separate centering curve.
    SQUARE_CENTER_KP = 0.35  # protocol 0.1 deg/s per pixel outside deadband
    SQUARE_CENTER_MAX_WZ = 120
    SQUARE_FINE_CENTER_MIN_WZ = 8
    SQUARE_MIN_LATERAL_MM_S = 25
    SQUARE_MIN_YAW_DDEG_S = 10
    SQUARE_OSCILLATION_MAX_GAP_S = 1.5
    SQUARE_STEP_RECOVERY_S = 2.0
    SAFE_ALIGNMENT_PHASES = ('ZONE_ALIGN', 'SQUARE', 'ALIGN', 'APPROACH', 'FINAL_ALIGN')
    SAFE_ALIGNMENT_CONFIDENCE = .4
    FAULT_RECOVERY_TIMEOUT_S = 15.0
    FAULT_STOP_ACK_TIMEOUT_S = 2.0
    FAULT_RECOVERY_MAX_SPEED_MM_S = 250
    FAULT_RECOVERY_STEPS = frozenset(('CENTER', 'CENTER_APPROACH', 'HEADING', 'HOME_HEADING',
                                      'FACE', 'ZONE_ALIGN', 'SQUARE', 'ALIGN', 'APPROACH',
                                      'FINAL_ALIGN', 'SHIFT', 'SAFE_REACQUIRE'))
    CENTER_RECOVERY_SWEEP_DEG = 35.0
    FAULT_RECOVERY_SLOW_STEP_S = 15.0
    SQUARE_STEP_CENTERING_PX = 90.0
    SQUARE_STEP_CENTERING_MAX_WZ = 240
    SQUARE_PARALLEL_MAX_CENTER_ERROR_PX = 360.0
    SQUARE_PARALLEL_FULL_STRAFE_PX = 140.0
    SQUARE_PARALLEL_CENTER_PRIORITY_PX = 100.0
    SQUARE_RECENTER_ENTER_PX = 180.0
    SQUARE_RECENTER_EXIT_PX = 140.0
    SQUARE_PARALLEL_COMPENSATION_SHARE = .65
    SQUARE_STRAFE_YAW_COMPENSATION = .9
    HEADING_TOLERANCE_DEG = HEADING_ALIGNMENT_DEADBAND_DEG
    ZONE_CENTER_STABLE_FRAMES = 2

    def __init__(self, zone, now, target_type='MATERIAL', center_target=(1500.0, 1500.0),
                 center_tolerance_mm=None, lateral_shift_mm=None,
                 vision_alignment_mode=None, vision_correction_enabled=True,
                 start_with_heading=False, square_step_only=False, vision_pid=False, pid_tuning=None,
                 parallel_square=False, held_green_count=0, recheck_first_green=False, *, push_speed_mm_s=None):
        if zone not in ('SAFE_RED','SAFE_BLUE'):
            raise ValueError('安全区无效')
        self.zone=zone;self.phase='HOME_HEADING' if start_with_heading else 'CENTER';self.started=now
        self.center_first = None if start_with_heading else False
        self.recheck_first_green = recheck_first_green
        self.push_speed_mm_s = self.PUSH_SPEED_MM_S if push_speed_mm_s is None else push_speed_mm_s
        self.green_recheck_frames = []
        self.green_recheck_sequence = None
        self.green_recheck_result = None
        self.green_recheck_start = None
        self.drop_turn_started = None
        self.target_type=target_type  # 'MATERIAL' (物资：绿/黑，左侧) 或 'CASUALTY' (伤员：橙，右侧)
        self.release_after_push = target_type == 'MATERIAL' and held_green_count < 2
        self.center_target_x, self.center_target_y = map(float, center_target)
        self.center_tolerance_mm = (self.CENTER_TOLERANCE_MM if center_tolerance_mm is None
                                    else max(1.0, float(center_tolerance_mm)))
        self.lateral_shift_mm = (self.LATERAL_SHIFT_MM[target_type] if lateral_shift_mm is None
                                 else max(0.0, float(lateral_shift_mm)))
        self.vision_alignment_mode = vision_alignment_mode if vision_alignment_mode in VISION_ALIGNMENT_MODES else None
        self.vision_correction_enabled = bool(vision_correction_enabled)
        self.square_step_only = bool(square_step_only)
        self.parallel_square = bool(parallel_square)
        tuning = pid_tuning if pid_tuning is not None else DeliveryPIDTuning()
        self.approach_reaim_px = tuning.approach_reaim_px
        self.approach_deadband_px = tuning.approach_deadband_px
        self.aim_pid = VisualPID(tuning.aim_kp, tuning.aim_ki, tuning.aim_kd) if vision_pid else None
        self.square_yaw_pid = (VisualPID(tuning.square_yaw_kp, tuning.square_yaw_ki, tuning.square_yaw_kd)
                               if vision_pid else None)
        self.square_lateral_pid = (VisualPID(tuning.square_lateral_kp, tuning.square_lateral_ki,
                                             tuning.square_lateral_kd) if vision_pid else None)
        self.square_pid_min_wz = round(10.0 * tuning.square_min_yaw_dps)
        self.square_black_angle_deadband = (tuning.square_black_deadband_deg if vision_pid
                                            else self.SQUARE_MIDDLE_ANGLE_DEADBAND_DEG)
        self.aim_pid_context = None
        self.last_seq=None;self.stable=0;self.correcting=False;self.error_frames=0
        self.deadline=0.0;self.push_start=None
        self.reverse_started=None;self.turn_last_yaw=None;self.turn_clockwise=0.0
        self.search_direction=None;self.last_target_error=0.0
        self.final_origin=None;self.final_turning=False
        self.target_missing_since=None
        self.middle_count=0;self.middle_last_x=None;self.middle_wait_started=None
        self.aim_fraction=None;self.aim_source=None
        self.shift_start_x=None;self.shift_start_y=None;self.shift_start_yaw=None
        self.square_started=None;self.square_last_seq=None;self.square_stable=0
        self.square_feature_source=None
        self.square_center_settle_until=None
        self.square_near_level_window = None
        self.square_stop_sent=False
        self.square_recenter_only = False
        self._reset_square_oscillation()
        self.odom_waiting=False
        self.approach_shift_complete = False
        self.approach_safe_sample = None
        self.approach_top_rate_per_mm = 0.0
        self.approach_loss_origin = None
        self.approach_loss_stopped = False
        self.approach_loss_status = None
        self.home_heading_done=False
        self.center_vision_en_route = False
        self.center_vision_fallback = False
        self.center_vision_still = None
        self.center_vision_aim = None
        self.zone_center_stable=0;self.zone_center_last_seq=None
        self.push_after_release_at = None
        self.push_origin = None
        self.push_last_safe_top = None
        self.push_loss_until = None
        self.push_loss_last_sequence = None
        self.push_lost_since = None
        self.push_missing_frames = 0
        self.push_top_samples = []
        self.push_top_sequence = None
        self.push_projection = None
        self.push_last_sequence = None
        self.push_safe_streak = 0
        self.safe_lock_box = None
        self.last_detection_stamp = None
        self.current_safe_box = None
        self.safe_box_candidates = 0
        self.safe_reacquire_since = None
        self.fault_recovery_enabled = False
        self.fault_recovery_count = 0
        self.square_relocalize_rejected = False
        self.fault_recovery_started = None
        self.fault_recovery_stop_at = None
        self.square_still_window = None
        self.fault_watch_phase = None
        self.fault_watch_since = None
        self.safe_reacquire_last_frame = None
        self.safe_return_arrived = False

    def _reset_square_oscillation(self):
        self.square_osc_source = None
        self.square_osc_sign = 0
        self.square_osc_reversals = 0
        self.square_osc_last_reversal = None
        self.square_osc_last_seen = None
        self.square_osc_last_wz = 0
        self.square_osc_until = None
        self.square_osc_wz = 0
        self.square_osc_duration = 0.0

    @staticmethod
    def _square_axis_velocity(speed, minimum, limit):
        if not speed or limit < minimum:
            return 0
        magnitude = min(limit, max(minimum, abs(speed)))
        return magnitude if speed > 0 else -magnitude

    def green_recheck_camera_sent(self, now, *, down, settle_s, vote_s=0.0):
        if down:
            self.green_recheck_start = now + settle_s
            self.deadline = self.green_recheck_start + vote_s
        else:
            self.phase = 'GREEN_RECHECK_UP'
            self.deadline = now + settle_s

    def start_push_after_release(self, now):
        self.push_after_release_at = now
        self.phase = 'PUSH'

    def _square_near_level_ready(self, now, obs, fresh, eligible):
        if not eligible:
            self.square_near_level_window = None
            return False
        window = self.square_near_level_window
        if window is not None:
            started, last_frame, x, y, yaw = window
            if (now - last_frame > self.SQUARE_NEAR_LEVEL_FRAME_GAP_S
                    or math.hypot(obs.x - x, obs.y - y) > self.SQUARE_NEAR_LEVEL_MAX_TRANSLATION_MM
                    or abs(wrap(obs.yaw_deg - yaw)) > self.SQUARE_NEAR_LEVEL_MAX_YAW_DEG):
                self.square_near_level_window = None
                window = None
        if not fresh:
            return False
        if window is None:
            self.square_near_level_window = (now, now, obs.x, obs.y, obs.yaw_deg)
            return False
        self.square_near_level_window = (started, now, x, y, yaw)
        return now - started >= self.SQUARE_NEAR_LEVEL_HOLD_S

    @staticmethod
    def box_area_fraction(box, width, height):
        try:
            x1, y1, x2, y2 = map(float, box)
            width, height = float(width), float(height)
            if (not all(math.isfinite(v) for v in (x1, y1, x2, y2, width, height))
                    or width <= 0 or height <= 0 or x2 <= x1 or y2 <= y1):
                return 0.0
            w = max(0.0, min(width, x2) - max(0.0, x1))
            h = max(0.0, min(height, y2) - max(0.0, y1))
            return (w * h) / (width * height)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def detection_geometry(box, detections, width, height, *, include_middle_confidence=False):
        """Return associated MIDDLE center Y and the two independent top edges."""
        def valid(raw):
            try:
                values = tuple(map(float, raw))
                return (values if len(values) == 4 and all(math.isfinite(v) for v in values)
                        and values[2] > values[0] and values[3] > values[1] else None)
            except (TypeError, ValueError):
                return None

        if not all(math.isfinite(v) and v > 0 for v in (width, height)):
            return (None, None, None, None) if include_middle_confidence else (None, None, None)
        zone = valid(box)
        middle_y = None
        middle_confidence = None
        middle_tops = []
        for detection in detections:
            if not isinstance(detection, dict) or detection.get('class_name') != 'MIDDLE':
                continue
            middle = valid(detection.get('box'))
            if middle is None:
                continue
            cx, cy = (middle[0] + middle[2]) / 2, (middle[1] + middle[3]) / 2
            if zone is not None and not zone[0] <= cx <= zone[2]:
                continue
            if 0 <= middle[1] / height <= 1:
                middle_tops.append(middle[1] / height)
            if (zone is not None
                    and zone[0] < cx < zone[2] and zone[1] <= cy <= zone[3]
                    and 0 <= cy / height <= 1):
                if middle_y is None:
                    middle_y = cy / height
                confidence = detection.get('confidence')
                if (isinstance(confidence, (int, float)) and 0.0 <= confidence <= 1.0
                        and (middle_confidence is None or confidence > middle_confidence)):
                    middle_confidence = float(confidence)
        safe_top = zone[1] / height if zone is not None and 0 <= zone[1] / height <= 1 else None
        geometry = middle_y, safe_top, max(middle_tops) if middle_tops else None
        return (*geometry, middle_confidence) if include_middle_confidence else geometry

    def observe_vision(self, data, result_age_s, *, odom_ok, x, y, yaw_deg, lab_ready_at=0.0,
                       inspection_frame=None, inspection_camera_state=None, heading_anchored=True):
        """Read boxes and LAB features from one published detector result."""
        heading_zone = safe_zone_for_heading(yaw_deg) if odom_ok and heading_anchored else None
        heading_ok = heading_zone == self.zone
        pose = dict(odom_ok=odom_ok, x=x, y=y, yaw_deg=yaw_deg, inspection_frame=inspection_frame,
                    inspection_camera_state=inspection_camera_state, safe_heading_ok=heading_ok,
                    odom_anchored=heading_anchored)
        sequence = data.get('inference_sequence')
        capture = detection_capture_monotonic(data)
        if (data.get('status') != 'running' or sequence is None or not capture
                or (data.get('width'), data.get('height')) != (1280, 720)):
            return DeliveryObservation(**pose), None
        updated = float(data['updated_monotonic'])
        age = result_age_s + updated - capture
        if not (0 <= result_age_s and 0 <= age <= self.DETECTION_MAX_AGE_S):
            return DeliveryObservation(**pose), None

        width, height = 1280, 720
        detections = heading_filtered_detections(data, heading_zone)
        phase = self.phase.removeprefix('WAIT_')
        alignment = phase in self.SAFE_ALIGNMENT_PHASES
        safe_detections = data.get('delivery_safe_detections', detections) if alignment else detections
        stamp = (sequence, capture, alignment, heading_ok)
        if stamp != self.last_detection_stamp:
            candidates = [box for item in safe_detections if isinstance(item, dict)
                          and item.get('class_name') == self.zone
                          and (not alignment or (isinstance(item.get('confidence', 1.0), (int, float))
                                                 and item.get('confidence', 1.0) >= self.SAFE_ALIGNMENT_CONFIDENCE))
                          if (box := valid_box(item)) is not None]
            self.safe_box_candidates = len(candidates)
            primary = next((box for item in detections if isinstance(item, dict)
                            and item.get('class_name') == self.zone
                            and (box := valid_box(item)) in candidates), None)
            box = primary if primary is not None else max(candidates, key=lambda item: item[3], default=None)
            old_box = self.safe_lock_box
            if candidates and old_box is not None and not (self.square_step_only and len(candidates) == 1):
                def displacement(item):
                    return math.hypot((item[0] + item[2] - old_box[0] - old_box[2]) / 2,
                                      (item[1] + item[3] - old_box[1] - old_box[3]) / 2)

                box = min(candidates, key=displacement)
                if displacement(box) > width * .22:
                    box = None
            self.last_detection_stamp = stamp
            self.current_safe_box = box
            if heading_ok and self.phase not in ('HOME_HEADING', 'WAIT_CENTER', 'CENTER'):
                self.safe_lock_box = box
        box = self.current_safe_box if heading_ok else None

        push = self.phase in ('PUSH', 'PUSH_LOSS_WAIT')
        geometry_box = box
        if push and heading_ok and geometry_box is None:
            geometry_box = max((candidate for item in detections
                                if isinstance(item, dict) and item.get('class_name') == self.zone
                                if (candidate := valid_box(item)) is not None),
                               key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
        middle_y, safe_top, middle_top, middle_confidence = self.detection_geometry(
            geometry_box, detections, width, height, include_middle_confidence=True)
        middle_x = None
        if box is not None:
            for item in detections:
                if not isinstance(item, dict) or item.get('class_name') != 'MIDDLE':
                    continue
                middle = valid_box(item)
                if middle is not None:
                    mx, my = (middle[0] + middle[2]) * .5, (middle[1] + middle[3]) * .5
                    if box[0] < mx < box[2] and box[1] <= my <= box[3]:
                        middle_x = mx / width
                        break

        features = data.get('line_features')
        line_age = None
        if isinstance(features, dict) and features.get('sequence') == sequence:
            try:
                taken = float(features['frame_received_monotonic'])
                camera_sequence = features.get('camera_sequence')
                frame_age = result_age_s + updated - taken
                same_profile = not lab_ready_at or features.get('configured_at') == lab_ready_at
                if (same_profile and camera_sequence is not None and lab_ready_at <= taken <= updated
                        and 0 <= frame_age <= self.LAB_MAX_AGE_S):
                    line_age = frame_age
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
        if line_age is None:
            features = {}

        def line(key):
            groups = features.get(key)
            feature = groups.get(self.zone) if isinstance(groups, dict) else None
            if isinstance(feature, dict) and feature.get('valid'):
                try:
                    angle = float(feature['angle_deg'])
                    center = float(feature['center_x'])
                    if math.isfinite(angle) and 0 <= center <= 1:
                        return True, angle, center
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
            return False, 0.0, None

        purple, purple_angle, purple_center = line('purple_lower_edges')
        black, black_angle, black_center = line('middle_black_lines')
        safe_black, safe_black_angle, safe_black_center = line('safe_black_lines')
        return DeliveryObservation(
            **pose, vision_ok=True, visible=box is not None, sequence=sequence,
            x1=box[0] / width if box else 0.0, x2=box[2] / width if box else 0.0,
            cy=(box[1] + box[3]) * .5 / height if box else 0.0,
            bottom=box[3] / height if box else 0.0,
            middle_x=middle_x, middle_y=middle_y if box else None,
            middle_confidence=middle_confidence if box else None,
            safe_top_fraction=safe_top, middle_top_fraction=middle_top,
            push_safe_box_present=geometry_box is not None, safe_box_candidates=self.safe_box_candidates,
            safe_box_area_fraction=self.box_area_fraction(box, width, height) if box else 0.0,
            line_feature_sequence=features.get('camera_sequence'),
            purple_edge_valid=purple, purple_edge_angle_deg=purple_angle, purple_edge_center_x=purple_center,
            middle_black_valid=black, middle_black_angle_deg=black_angle, middle_black_center_x=black_center,
            safe_black_valid=safe_black, safe_black_angle_deg=safe_black_angle,
            safe_black_center_x=safe_black_center, detection_age_ms=round(age * 1000, 1),
            line_age_ms=round(line_age * 1000, 1) if line_age is not None else None,
        ), box

    def push_recovery_packed_completed(self):
        self.phase = self.PUSH_RECOVERY_PACKED_NEXT[self.phase]

    def _wait_for_push_safe(self, now, message, out):
        if self.push_lost_since is None:
            self.push_lost_since = now
        if now - self.push_lost_since >= self.PUSH_RECOVERY_TIMEOUT_S:
            self.phase = 'PUSH_RECOVERY_BACKOFF'
            self.turn_last_yaw = self.drop_turn_started = None
            self.turn_clockwise = 0.0
            return out('stop', '推进时安全区连续5秒不可用，确认停车后直接退回')
        return out('wait', message)

    def _push_loss_count(self, obs):
        if not obs.vision_ok or obs.sequence is None:
            self.push_loss_last_sequence = None
            self.push_missing_frames = 0
            return 0
        sequence = str(obs.sequence)
        previous = self.push_loss_last_sequence
        if sequence != previous:
            self.push_loss_last_sequence = sequence
            present = obs.push_safe_box_present
            if present is None:
                present = obs.visible or obs.safe_top_fraction is not None
            if present:
                self.push_missing_frames = 0
            elif (previous is not None and previous.isdecimal() and sequence.isdecimal()
                  and int(sequence) != int(previous) + 1):
                self.push_missing_frames = 1
            else:
                self.push_missing_frames += 1
        return self.push_missing_frames

    def _push_projection(self, now, obs, top_valid):
        """Fit recent SAFE measurements in capture time, then project to this control tick."""
        samples = self.push_top_samples
        if not obs.vision_ok:
            samples.clear()
            return None
        age_ms = obs.detection_age_ms
        sequence = str(obs.sequence)
        if top_valid and sequence != self.push_top_sequence:
            self.push_top_sequence = sequence
            if age_ms is None or not math.isfinite(age_ms) or age_ms < 0:
                samples.clear()
                return None
            captured = now - age_ms / 1000.0
            if samples and captured <= samples[-1][0]:
                samples.clear()
            samples.append((captured, obs.safe_top_fraction))
            while len(samples) > 3 or captured - samples[0][0] > self.PUSH_FIT_WINDOW_S:
                samples.pop(0)
        if len(samples) != 3:
            return None
        (t0, y0), (t1, y1), (t2, y2) = samples
        age = now - t2
        if not (0 <= age <= self.PUSH_PREDICTION_MAX_AGE_S and t2 - t0 >= .06
                and y0 < y1 < y2):
            return None
        rate = (y2 - y0) / (t2 - t0)
        residual = y1 - (y0 + rate * (t1 - t0))
        # A jump in the box edge can mimic motion. Fit only if both intervals
        # support a smooth rise and the middle sample stays near the line.
        if abs(residual) > min(self.PUSH_FIT_MAX_ERROR, (y2 - y0) * .25):
            return None
        filtered = y2 + residual / 3
        return {
            'filtered_top_fraction': filtered,
            'predicted_top_fraction': min(1.0, filtered + rate * age),
            'top_rate_fraction_s': rate,
            'projection_age_ms': round(age * 1000, 1),
        }

    def _push_progress(self, obs):
        frame = str(obs.sequence) if obs.vision_ok and obs.sequence is not None else None
        value = obs.safe_top_fraction
        top_valid = frame is not None and value is not None and math.isfinite(value) and 0.0 <= value <= 1.0
        threshold = self.PUSH_SAFE_TOP_STOP_FRACTION
        if not top_valid:
            self.push_safe_streak = 0
        elif frame != self.push_last_sequence:
            self.push_safe_streak = self.push_safe_streak + 1 if value >= threshold else 0
        self.push_last_sequence = frame
        progress = (f'安全区上沿 {value*100:.1f}% / {threshold*100:.1f}% '
                    f'（连续 {self.push_safe_streak}/{self.PUSH_STOP_FRAMES} 帧）' if top_valid else '')
        return top_valid, progress

    def _update_aim_middle(self, obs, fresh):
        valid = (obs.middle_x is not None and math.isfinite(obs.middle_x)
                 and 0 <= obs.x1 < obs.middle_x < obs.x2 <= 1)
        if fresh:
            if valid:
                if self.middle_last_x is None or abs(obs.middle_x - self.middle_last_x) <= .04:
                    self.middle_count += 1
                else:
                    self.middle_count = 1
                self.middle_last_x = obs.middle_x
            else:
                self.middle_count = 0
                self.middle_last_x = None
                self.middle_wait_started = None
        return valid

    def _compute_aim(self, obs, use_middle, *, approaching=False, final_alignment=False):
        is_casualty = self.target_type == 'CASUALTY'
        use_material_inner_point = not is_casualty and (approaching or final_alignment)
        middle_fraction = self.MATERIAL_MIDDLE_FRACTION if use_material_inner_point else 0.50
        box_fraction = self.FINAL_ALIGN_BOX_FRACTION if final_alignment and not is_casualty else 0.40
        if is_casualty:
            source = 'MIDDLE与右边沿中点' if use_middle else '安全区右40%'
            fraction = (obs.x2 + (obs.middle_x - obs.x2) * middle_fraction
                        if use_middle else obs.x2 - (obs.x2 - obs.x1) * box_fraction)
        else:
            source = ((f'左边沿向MIDDLE的{middle_fraction:.0%}点'
                       if use_material_inner_point else 'MIDDLE与左边沿中点')
                      if use_middle else ('安全区左50%（框中心）' if final_alignment else '安全区左40%'))
            fraction = (obs.x1 + (obs.middle_x - obs.x1) * middle_fraction
                        if use_middle else obs.x1 + (obs.x2 - obs.x1) * box_fraction)
        return source, fraction

    def _square_still_recovery_enabled(self):
        return self.fault_recovery_enabled and self.vision_correction_enabled and not self.square_step_only

    def _square_still_recovery(self, now, obs):
        # Measure displacement from one pose for the whole window, not just between frames.
        if (self.phase != 'SQUARE' or not self._square_still_recovery_enabled()
                or not self.fault_return_pose_ok(obs)):
            self.square_still_window = None
            return None
        window = self.square_still_window
        if window is not None:
            started, last_sample, x, y, yaw = window
            if (now - last_sample <= self.SQUARE_NEAR_LEVEL_FRAME_GAP_S
                    and math.hypot(obs.x - x, obs.y - y) <= self.SQUARE_NEAR_LEVEL_MAX_TRANSLATION_MM
                    and abs(wrap(obs.yaw_deg - yaw)) <= self.SQUARE_NEAR_LEVEL_MAX_YAW_DEG):
                self.square_still_window = (started, now, x, y, yaw)
                if now - started >= self.SQUARE_STILL_RECOVERY_S:
                    reason = f'视觉方正期间车身连续 {self.SQUARE_STILL_RECOVERY_S:g} 秒近乎静止'
                    return 'recover', 0, 0, 0, reason
                return None
        self.square_still_window = (now, now, obs.x, obs.y, obs.yaw_deg)
        return None

    def step(self, now, obs, forward_speed, lateral_speed, angular, *, diagonal_speed=None):
        phase = self.phase
        result = self._step(now, obs, forward_speed, lateral_speed, angular, diagonal_speed)
        # A successful square changes phase and takes priority over the watchdog.
        still_recovery = self._square_still_recovery(now, obs)
        if still_recovery is not None:
            result = still_recovery
        if (self.recheck_first_green and result[0] == 'stop' and self.phase in ('SHIFT', 'WAIT_APPROACH')
                and phase in ('WAIT_SQUARE', 'SQUARE', 'ZONE_ALIGN', 'ALIGN')):
            self.recheck_first_green = False
            self.phase = 'GREEN_RECHECK'
            result = ('stop', 0, 0, 0, '安全区校正完成，停车后低头复检首趟单绿块')
        if self.aim_pid is not None and (not obs.vision_ok or not obs.visible
                or result[0] != 'velocity' or phase != self.phase):
            self.aim_pid.reset()
            self.square_yaw_pid.reset()
            self.square_lateral_pid.reset()
        return result

    def _remember_approach_safe(self, now, obs, *, after_shift):
        top, age = obs.safe_top_fraction, obs.detection_age_ms
        if (not obs.vision_ok or not obs.visible or obs.sequence is None
                or top is None or not 0 <= top < obs.bottom <= 1
                or age is None or not 0 <= age <= 1000 * self.APPROACH_REFERENCE_MAX_AGE_S):
            return
        last = self.approach_safe_sample
        captured = now - age / 1000.0
        if last is not None and (obs.sequence == last[0] or captured <= last[1]):
            return
        if after_shift and last is not None and last[6]:
            advance, _ = field_delta_to_body(obs.x - last[2], obs.y - last[3], last[4])
            if advance >= 20.0 and captured - last[1] <= .35:
                rate = (top - last[5]) / advance
                # A moving box can jump with partial occlusion. Discard implausible slopes.
                self.approach_top_rate_per_mm = rate if 0 <= rate <= .002 else 0.0
        self.approach_safe_sample = (obs.sequence, captured, obs.x, obs.y, obs.yaw_deg,
                                     top, after_shift, obs.bottom)

    def _approach_without_safe(self, now, obs, odom_valid, out):
        if self.approach_loss_stopped:
            return out('wait', '逼近已停车，等待安全区新画面')
        sample = self.approach_safe_sample
        if self.approach_loss_origin is None:
            self.approach_loss_origin = (now, obs.x, obs.y)
        lost_at, x, y = self.approach_loss_origin
        distance = math.hypot(obs.x - x, obs.y - y) if odom_valid else None
        projected_top = None
        reason = None
        if not (obs.vision_ok and obs.safe_heading_ok and odom_valid and obs.odom_anchored):
            reason = '视觉或里程计不可用'
        elif sample is None or not 0 <= now - sample[1] <= self.APPROACH_REFERENCE_MAX_AGE_S:
            reason = '近期没有可用的安全区上沿'
        elif now - lost_at >= self.APPROACH_BLIND_MAX_S or distance >= self.APPROACH_BLIND_MAX_MM:
            reason = '达到丢框续行上限'
        elif abs(wrap(obs.yaw_deg - sample[4])) > self.APPROACH_BLIND_MAX_HEADING_DEG:
            reason = '航向变化过大'
        else:
            advance, _ = field_delta_to_body(obs.x - sample[2], obs.y - sample[3], sample[4])
            projected_top = min(1.0, sample[5] + self.approach_top_rate_per_mm * max(0.0, advance))
            projected_bottom = projected_top + (sample[7] - sample[5])
            if projected_bottom >= self.NEAR_LINE:
                reason = '预计已到逼近停车线'
        self.approach_loss_status = {
            'state': 'stopped' if reason else 'straight',
            'last_top': sample[5] if sample else None,
            'estimated_top': projected_top,
            'distance_mm': distance,
            'reason': reason,
        }
        if reason:
            self.approach_loss_stopped = True
            return out('stop', f'{reason}，停车等待安全区重新识别')
        return out('velocity', f'安全区短暂丢框，沿横移后航向直行，预计上沿 {projected_top:.1%}',
                   vx=self.APPROACH_SPEED_MM_S)

    def _begin_safe_reacquire(self, now):
        self.approach_shift_complete = False
        self.approach_safe_sample = None
        self.approach_top_rate_per_mm = 0.0
        self.approach_loss_origin = None
        self.approach_loss_stopped = False
        self.approach_loss_status = None
        self.phase = 'SAFE_REACQUIRE'
        self.safe_reacquire_since = now
        self.safe_reacquire_last_frame = None
        self.safe_return_arrived = False
        self.safe_lock_box = self.current_safe_box = self.last_detection_stamp = None
        self.stable = self.error_frames = self.middle_count = self.square_stable = self.zone_center_stable = 0
        self.correcting = False
        self.middle_last_x = self.middle_wait_started = self.aim_fraction = self.aim_source = None
        self.square_near_level_window = self.square_center_settle_until = self.square_feature_source = None
        self.square_started = self.square_last_seq = self.zone_center_last_seq = None
        self.square_stop_sent = False
        self.square_recenter_only = False
        self.shift_start_x = self.shift_start_y = self.shift_start_yaw = None
        self._reset_square_oscillation()

    @staticmethod
    def fault_return_pose_ok(obs):
        return (obs.odom_ok and obs.odom_anchored
                and math.isfinite(obs.yaw_deg)
                and 0.0 <= obs.x <= 3000.0 and 0.0 <= obs.y <= 3000.0)

    def can_retry_held_delivery(self):
        return (self.fault_recovery_enabled
                and self.phase.removeprefix('WAIT_') in self.FAULT_RECOVERY_STEPS)

    def fault_resume_checkpoint(self, held, *, release_inflight=False):
        """Choose where to resume without assuming a failed release succeeded."""
        phase = self.phase.removeprefix('WAIT_')
        if phase in ('POST_STOP', 'REVERSE', 'EXIT_TURN', 'DONE'):
            return 'next_round'
        if held and not release_inflight and (self.can_retry_held_delivery()
                or phase in ('RELEASE', 'GREEN_REJECT_OPEN', 'FAULT_RETURN')
                or (self.release_after_push and phase in ('PUSH', 'PUSH_LOSS_WAIT', 'RELEASE_AFTER_PUSH'))):
            return 'delivery'
        return 'search'

    def resume_delivery_at_fault_center(self, now):
        self.begin_fault_return(now)
        self.fault_recovery_stop_at = None
        self.center_first = True
        self.phase = 'WAIT_HEADING'
        self.deadline = now
        self.search_direction = self.target_missing_since = None

    def begin_fault_return(self, now):
        self._begin_safe_reacquire(now)
        self.square_still_window = None
        # Start a fresh run-in after every recovery, without carrying the stale visual approach state.
        self.center_vision_en_route = self.center_vision_fallback = False
        self.center_vision_still = self.center_vision_aim = None
        self.phase = 'FAULT_RETURN'
        self.fault_recovery_count += 1
        self.fault_recovery_started = now
        self.fault_recovery_stop_at = now
        self.fault_watch_phase = None
        self.fault_watch_since = None
        self.aim_pid_context = None
        if self.aim_pid is not None:
            self.aim_pid.reset()
            self.square_yaw_pid.reset()
            self.square_lateral_pid.reset()

    def _fault_return_step(self, now, obs, forward_speed, lateral_speed, diagonal_speed, out):
        if not self.fault_return_pose_ok(obs):
            return out('fault', '回中心期间里程计失效或未锚定，停止恢复')
        if now - self.fault_recovery_started >= self.FAULT_RECOVERY_TIMEOUT_S:
            return out('fault', '故障后里程计回中心超时，停止恢复')
        remaining, vx, vy = self.odom_fault_return_velocity(
            self.zone, obs.x, obs.y, obs.yaw_deg, forward_speed, lateral_speed, diagonal_speed)
        if remaining <= self.center_tolerance_mm:
            self.fault_recovery_stop_at = now
            self.center_first = True
            self.phase = 'WAIT_HEADING'
            self.deadline = now
            self.search_direction = self.target_missing_since = None
            return out('stop', '已回己方半场中心，停稳后重新面向安全区并继续送原物块')
        if not vx and not vy:
            return out('fault', '回中心速度不可用，停止恢复')
        return out('velocity', f'故障恢复：仅用里程计回己方中心，剩余 {remaining:.0f} mm', vx, vy)

    @classmethod
    def odom_fault_return_velocity(cls, zone, x, y, yaw, forward_speed, lateral_speed, diagonal_speed):
        dx = 1500.0 - x
        dy = (2250.0 if zone == 'SAFE_RED' else 750.0) - y
        limit = cls.FAULT_RECOVERY_MAX_SPEED_MM_S
        vx, vy = field_delta_to_velocity(dx, dy, yaw, min(limit, forward_speed), min(limit, lateral_speed),
                                         diagonal_limit=min(limit, diagonal_speed if diagonal_speed is not None else limit))
        return math.hypot(dx, dy), vx, vy

    def _center_vision_available(self, obs):
        return (obs.vision_ok and obs.visible and obs.safe_heading_ok and obs.sequence is not None
                and 0 <= obs.x1 < obs.x2 <= 1.0
                and obs.detection_age_ms is not None
                and 0 <= obs.detection_age_ms <= self.CENTER_VISUAL_MAX_FRAME_AGE_MS)

    def _center_vision_drive(self, now, obs, forward_speed, angular, out):
        if obs.middle_x is not None and obs.x1 < obs.middle_x < obs.x2:
            source, fraction = 'MIDDLE', obs.middle_x
        else:
            source, fraction = 'SAFE_CENTER', (obs.x1 + obs.x2) / 2.0
        self.center_vision_aim = (source, fraction)
        error = fraction * 1280.0 - 640.0
        wz = self._aim_wz(now, obs.sequence, error, angular, source, self.approach_deadband_px)
        vx = forward_speed if abs(error) <= self.ALIGN_PX else 0
        label = 'MIDDLE' if source == 'MIDDLE' else '安全区框中心'
        return out('velocity', f'瞄准{label}前往方正停车点，横向偏差 {error:+.0f}px', vx=vx, wz=wz)

    def _center_vision_loss(self, now, obs, out):
        self.center_vision_aim = None
        if self.center_vision_still is None:
            self.center_vision_still = (now, obs.x, obs.y, obs.yaw_deg)
            return out('stop', '回中心途中丢失己方安全区，停车复判')
        since, x, y, yaw = self.center_vision_still
        if (math.hypot(obs.x - x, obs.y - y) >= self.CENTER_VISUAL_STILL_DISTANCE_MM
                or abs(wrap(obs.yaw_deg - yaw)) >= self.CENTER_VISUAL_STILL_YAW_DEG):
            self.center_vision_still = (now, obs.x, obs.y, obs.yaw_deg)
        elif now - since >= self.CENTER_VISUAL_LOSS_STILL_S:
            self.center_vision_en_route = False
            self.center_vision_fallback = True
            self.center_vision_still = None
            self.safe_lock_box = self.current_safe_box = self.last_detection_stamp = None
            self.search_direction = self.target_missing_since = None
            self.phase = 'WAIT_CENTER'
            self.deadline = now
            return out('stop', '安全区丢失且车身近乎静止约1秒，恢复里程计回己方中心')
        return out('wait', '等待安全区重新出现，或车身静止满1秒后恢复里程计')

    def _safe_handoff_ready(self, obs):
        area, top = obs.safe_box_area_fraction, obs.safe_top_fraction
        return (obs.vision_ok and obs.visible and obs.safe_heading_ok and obs.sequence is not None
                and isinstance(area, (int, float)) and self.CENTER_VISUAL_AREA_FRACTION <= area <= 1.0
                and isinstance(top, (int, float)) and self.CENTER_SAFE_TOP_FRACTION <= top <= 1.0)

    def _safe_reacquire_step(self, now, obs, forward_speed, lateral_speed, out, diagonal_speed=None):
        age_ms = obs.detection_age_ms
        if (self._safe_handoff_ready(obs) and age_ms is not None
                and 0 <= age_ms <= (now - self.safe_reacquire_since) * 1000):
            center = (obs.x1 + obs.x2) / 2
            last = self.safe_reacquire_last_frame
            if last is not None and obs.sequence != last[0] and abs(center - last[1]) <= .10:
                self.phase = ('WAIT_SQUARE' if self.vision_correction_enabled and self.vision_alignment_mode
                              else 'WAIT_FACE')
                self.deadline = now
                self.search_direction = None
                self.target_missing_since = None
                return out('stop', '安全区重新满足视觉接管条件，停车后重新对准')
            self.safe_reacquire_last_frame = (obs.sequence, center)
        else:
            self.safe_reacquire_last_frame = None

        y = 2250.0 if self.zone == 'SAFE_RED' else 750.0
        dx, dy = 1500.0 - obs.x, y - obs.y
        remaining = math.hypot(dx, dy)
        if self.safe_return_arrived:
            return out('wait', '己方中心：原地等待安全区重新满足视觉接管条件')
        if remaining <= self.CENTER_TOLERANCE_MM:
            self.safe_return_arrived = True
            return out('stop', '已回到己方半场中心，停车等待安全区视觉接管')
        vx, vy = field_delta_to_velocity(dx, dy, obs.yaw_deg, forward_speed, lateral_speed,
                                         diagonal_limit=diagonal_speed)
        return out('velocity', f'安全区丢失，里程计回己方中心 (1500, {y:.0f})，剩余 {remaining:.0f} mm', vx, vy)

    def _aim_wz(self, now, sequence, error, angular, source, deadband=None):
        deadband = self.ALIGN_PX if deadband is None else deadband
        if self.aim_pid is None:
            return alignment_wz(error, angular, deadband)
        context = self.phase, source
        if self.aim_pid_context != context:
            self.aim_pid.reset()
            self.aim_pid_context = context
        return self.aim_pid.step(now, sequence, error, deadband, angular, minimum=12)

    def _step(self, now, obs, forward_speed, lateral_speed, angular, diagonal_speed=None):
        def out(kind,text,vx=0,vy=0,wz=0): return kind,vx,vy,wz,text
        phase_for_odom = self.phase.removeprefix('WAIT_')
        if self.phase == 'FAULT_RETURN':
            return self._fault_return_step(now, obs, forward_speed, lateral_speed, diagonal_speed, out)
        if self.fault_recovery_enabled and phase_for_odom in self.FAULT_RECOVERY_STEPS:
            if self.fault_watch_phase != phase_for_odom:
                self.fault_watch_phase = phase_for_odom
                self.fault_watch_since = now
            # A short occlusion still uses the existing loss/reacquire behavior.
            elif now - self.fault_watch_since >= (4.0 if phase_for_odom == 'SAFE_REACQUIRE'
                                                        else self.FAULT_RECOVERY_SLOW_STEP_S):
                reason = f'送区步骤 {phase_for_odom} 超时'
                return out('recover', reason)
        else:
            self.fault_watch_phase = self.fault_watch_since = None
        odom_required = phase_for_odom in ('CENTER', 'CENTER_APPROACH', 'HEADING', 'HOME_HEADING', 'SHIFT', 'REVERSE',
                                          'EXIT_TURN', 'GREEN_REJECT_TURN', 'PUSH_RECOVERY_TURN')
        odom_valid = (obs.odom_ok and all(math.isfinite(v) for v in (obs.x, obs.y, obs.yaw_deg)))
        if phase_for_odom == 'SAFE_REACQUIRE':
            odom_required = True
            odom_valid = odom_valid and obs.odom_anchored
        if phase_for_odom == 'APPROACH' and obs.bottom >= self.NEAR_LINE:
            odom_required = True
        if self.phase == 'RELOCALIZE':
            odom_required = True
        if odom_required and not odom_valid:
            self.center_vision_still = None
            if not self.odom_waiting:
                self.odom_waiting = True
                return out('stop', '里程计暂时无效：只停车一次，保留当前步骤等待新数据')
            return out('wait', '里程计暂时无效：当前步骤保留，收到新里程计后自动继续')
        self.odom_waiting = False
        if self.phase.startswith('WAIT_'):
            if now<self.deadline:return out('wait','等待底盘稳定')
            self.phase=self.phase[5:];self.stable=0;self.last_seq=obs.sequence
        if self.phase == 'SAFE_REACQUIRE':
            return self._safe_reacquire_step(now, obs, forward_speed, lateral_speed, out, diagonal_speed)
        if self.phase == 'APPROACH' and self.approach_shift_complete:
            if not obs.vision_ok or not obs.visible:
                return self._approach_without_safe(now, obs, odom_valid, out)
            if self.approach_loss_origin is not None:
                # Restart correction with this visual result, not errors from before the loss.
                self.approach_loss_origin = None
                self.approach_loss_stopped = False
                self.approach_loss_status = {'state': 'vision_resumed'}
                self.approach_top_rate_per_mm = 0.0
                self.stable = self.error_frames = 0
                self.correcting = False
                self.last_seq = None
            if odom_valid:
                self._remember_approach_safe(now, obs, after_shift=True)
        guarded = (self.phase in self.SAFE_ALIGNMENT_PHASES
                   and (self.phase != 'SQUARE' or (self.vision_correction_enabled and not self.square_step_only
                                                    and not self._square_still_recovery_enabled())))
        if guarded:
            if not obs.vision_ok or not obs.visible:
                self._begin_safe_reacquire(now)
                return out('stop', '所选安全区丢失，停车后改用里程计回己方中心')
        if self.phase == 'HOME_HEADING' and self.center_first is None:
            self.center_first = (0.0 <= obs.y <= 750.0 if self.zone == 'SAFE_BLUE' else 2250.0 <= obs.y <= 3000.0)
            if self.center_first:
                self.phase = 'CENTER'
        if self.phase in ('CENTER', 'CENTER_APPROACH') and not self.center_vision_fallback:
            visible = self._center_vision_available(obs)
            if self.phase == 'CENTER' and visible:
                self.phase = 'CENTER_APPROACH'
                self.center_vision_en_route = True
            if self.phase == 'CENTER_APPROACH' and visible and self._safe_handoff_ready(obs):
                area, top = obs.safe_box_area_fraction, obs.safe_top_fraction
                self.phase = ('WAIT_SQUARE' if self.vision_correction_enabled and self.vision_alignment_mode
                              else 'WAIT_FACE')
                self.deadline = now
                self.search_direction = None
                self.target_missing_since = None
                self.center_vision_still = self.center_vision_aim = None
                return out('stop', f'所选安全区占屏 {area*100:.2f}%，上沿 {top*100:.2f}%，停车确认后进入视觉校正')
        if self.phase == 'CENTER':
            dx, dy = self.center_target_x - obs.x, self.center_target_y - obs.y
            distance = math.hypot(dx, dy)
            if distance <= self.center_tolerance_mm:
                face_after_center = self.center_first or self.center_vision_fallback
                self.phase = 'WAIT_HEADING' if face_after_center else 'WAIT_CENTER_APPROACH'
                self.deadline = now
                self.search_direction = None
                if face_after_center:
                    return out('stop', f'已平移到己方半场中心附近，误差 {distance:.0f} mm，停稳后按航向面向安全区')
                self.target_missing_since = None
                return out('stop', f'已到里程计目标点附近，误差 {distance:.0f} mm，'
                                   '停稳后朝所选安全区居中并前进到视觉接管线')
            vx, vy = field_delta_to_velocity(dx, dy, obs.yaw_deg, forward_speed, lateral_speed,
                                             diagonal_limit=diagonal_speed)
            return out('velocity', f'里程计回目标点 ({self.center_target_x:.0f}, {self.center_target_y:.0f})，'
                                   f'剩余 {distance:.0f} mm', vx, vy)
        if self.phase == 'CENTER_APPROACH':
            if self.center_vision_en_route:
                if not self._center_vision_available(obs):
                    return self._center_vision_loss(now, obs, out)
                self.center_vision_still = None
                return self._center_vision_drive(now, obs, forward_speed, angular, out)
            if not obs.vision_ok:
                if self.target_missing_since is None:
                    self.target_missing_since = now
                    return out('stop', '安全区视觉暂时无效，停车等待新画面')
                return out('wait', '等待安全区有效新画面')
            if not self._center_vision_available(obs):
                if self.target_missing_since is None:
                    self.target_missing_since = now
                    return out('stop', '所选安全区暂未识别，先停车复判')
                if now - self.target_missing_since < .5:
                    return out('wait', '停车等待所选安全区重新识别')
                target_yaw = 90.0 if self.zone == 'SAFE_RED' else 270.0
                error = wrap(obs.yaw_deg - target_yaw)
                if self.fault_recovery_count and abs(error) >= self.CENTER_RECOVERY_SWEEP_DEG:
                    self.search_direction = 1 if error > 0 else -1
                elif self.search_direction is None:
                    self.search_direction = 1 if error > 0 else -1
                return out('velocity', '旋转寻找所选安全区，待框达标后视觉接管',
                           wz=self.search_direction * angular)
            self.target_missing_since = None
            self.search_direction = None
            return self._center_vision_drive(now, obs, forward_speed, angular, out)
        if self.phase in ('HOME_HEADING', 'HEADING'):
            home_heading = self.phase == 'HOME_HEADING'
            target_yaw=90.0 if self.zone=='SAFE_RED' else 270.0
            error=wrap(target_yaw-obs.yaw_deg)
            zone_name='红' if self.zone=='SAFE_RED' else '蓝'
            if abs(error)<=self.HEADING_TOLERANCE_DEG:
                self.home_heading_done=self.home_heading_done or home_heading
                self.phase = ('WAIT_CENTER' if home_heading else
                              'WAIT_CENTER_APPROACH' if self.center_first and not self.center_vision_fallback
                              else 'WAIT_FACE')
                self.deadline=now
                self.search_direction=None
                next_step='平移到己方中心' if home_heading else '视觉居中安全区'
                return out('stop',f'航向已对准己方{zone_name}安全区（目标 {target_yaw:.0f}°，误差 {error:+.1f}°）；停稳后{next_step}')
            magnitude=min(max(0,int(angular)),max(30,round(abs(error)*20.0)))
            if abs(error)<=30.0:
                magnitude=fine_alignment_speed(magnitude * 0.75, max(0, int(angular)))
            # 0x11 wz 顺时针为正，与场地航向误差的正方向相反。
            wz=-magnitude if error>0 else magnitude
            return out('velocity',f'按里程计航向转向己方{zone_name}安全区：当前 {obs.yaw_deg:.1f}° / 目标 {target_yaw:.0f}° / 误差 {error:+.1f}°',wz=wz)
        if self.phase=='FACE':
            if obs.vision_ok and obs.visible:
                self.search_direction=None
                self.phase='ZONE_ALIGN' if self.vision_alignment_mode else 'ALIGN'
                self.target_missing_since=None
                if self.phase == 'ZONE_ALIGN':
                    self.zone_center_stable=0;self.zone_center_last_seq=obs.sequence
            else:
                target=270 if self.zone=='SAFE_RED' else 90
                err=wrap(target-obs.yaw_deg)
                if self.search_direction is None:
                    self.search_direction=(1 if err>5 else -1)
                wz=self.search_direction*angular
                return out('velocity',f'朝所选区转向并搜索（航向误差 {err:+.1f}°）',wz=wz)
        if self.phase == 'ZONE_ALIGN':
            zone_center_error=((obs.x1+obs.x2)/2.0)*1280.0-640.0
            fresh=(obs.sequence is not None and str(obs.sequence)!=str(self.zone_center_last_seq))
            if fresh:
                self.zone_center_last_seq=obs.sequence
            self.last_target_error=zone_center_error
            if abs(zone_center_error)<=self.ALIGN_PX:
                if fresh:
                    self.zone_center_stable+=1
                if self.zone_center_stable>=self.ZONE_CENTER_STABLE_FRAMES:
                    if self.vision_correction_enabled:
                        self.phase='WAIT_SQUARE';self.deadline=now
                        self.square_started=None;self.square_last_seq=None;self.square_stable=0
                        self.square_feature_source=None
                        self.square_stop_sent=False
                        return out('stop',f'安全区中心连续{self.ZONE_CENTER_STABLE_FRAMES}帧对准画面中心；停稳后开始视觉方正校正')
                    self.phase='SHIFT'
                    direction_str='向右' if self.target_type=='CASUALTY' else '向左'
                    return out('stop',f'安全区中心已居中；视觉方正校正已关闭，跳过第3步并开始{direction_str}横移 {self.lateral_shift_mm/10:.0f} cm')
                return out('velocity',f'视觉对准安全区中心：偏差 {zone_center_error:+.0f}px，稳定确认 {self.zone_center_stable}/{self.ZONE_CENTER_STABLE_FRAMES}')
            self.zone_center_stable=0
            return out('velocity',f'视觉对准安全区中心：偏差 {zone_center_error:+.0f}px',
                       wz=self._aim_wz(now, obs.sequence, zone_center_error, angular, 'SAFE_CENTER'))
        if self.phase == 'SQUARE':
            if not self.vision_correction_enabled:
                self.square_near_level_window = None
                self.phase='SHIFT'
                return out('stop','视觉方正校正已关闭，跳过第3步并继续横移')
            if not obs.vision_ok or not obs.visible:
                self.square_near_level_window = None
                self._reset_square_oscillation()
                self.square_stable=0
                self.square_center_settle_until=None
                self.square_feature_source = None
                if self.target_missing_since is None:
                    self.target_missing_since=now
                    return out('stop', '第4步：所选安全区不在画面内，停车等待重新识别')
                if (not self._square_still_recovery_enabled()
                        and now - self.target_missing_since >= self.SQUARE_STEP_RECOVERY_S):
                    return out('fault', '第4步未完成：未重新识别到所选安全区，请先用第3步对准')
                return out('wait', '第4步：停车等待所选安全区重新进入画面')
            self.target_missing_since=None
            black_available = (
                obs.middle_black_valid and math.isfinite(obs.middle_black_angle_deg)
                and isinstance(obs.middle_black_center_x, (int, float))
                and math.isfinite(obs.middle_black_center_x)
            )
            mode = self.vision_alignment_mode
            source = mode
            if mode == 'FUSED':
                if black_available:
                    source = 'MIDDLE_BLACK'
                elif (obs.safe_black_valid and math.isfinite(obs.safe_black_angle_deg)
                      and isinstance(obs.safe_black_center_x, (int, float))
                      and math.isfinite(obs.safe_black_center_x)):
                    source = 'SAFE_BLACK'
                else:
                    source = 'PURPLE_EDGE'
            if source == 'PURPLE_EDGE':
                angle = obs.purple_edge_angle_deg
                center_x = obs.purple_edge_center_x
                feature_valid = (obs.purple_edge_valid and math.isfinite(angle)
                                 and isinstance(center_x, (int, float)) and math.isfinite(center_x))
                algorithm_name = '紫色安全区弧线'
                offset_angle = angle
                center_deadband = self.SQUARE_PURPLE_CENTER_DEADBAND_PX
                angle_deadband = self.SQUARE_PURPLE_ANGLE_DEADBAND_DEG
                steering_deadband = 20.0
                stable_frames = self.SQUARE_STABLE_FRAMES
                min_strafe_speed = 24
            else:
                safe_black = source == 'SAFE_BLACK'
                angle = obs.safe_black_angle_deg if safe_black else obs.middle_black_angle_deg
                center_x = obs.safe_black_center_x if safe_black else obs.middle_black_center_x
                feature_valid = safe_black or black_available
                algorithm_name = '安全区框内黑色中线' if safe_black else 'MIDDLE 内连续黑线'
                offset_angle = -angle
                center_deadband = self.SQUARE_MIDDLE_CENTER_DEADBAND_PX
                angle_deadband = self.square_black_angle_deadband
                steering_deadband = center_deadband
                stable_frames = self.SQUARE_MIDDLE_STABLE_FRAMES
                min_strafe_speed = 12
            if obs.line_feature_sequence is None or not feature_valid:
                # An absent LAB frame supplies no evidence about alignment.
                # Pause the confirmation; only a measured miss can reset it.
                self.square_near_level_window = None
                self._reset_square_oscillation()
                self.square_feature_source = None
                if mode == 'FUSED':
                    algorithm_name = 'MIDDLE 黑线、安全区黑色中线或紫色弧线'
                if self.square_started is None:
                    self.square_started=now
                if self.square_step_only:
                    if now - self.square_started >= self.SQUARE_STEP_RECOVERY_S:
                        return out('fault', f'第4步未完成：没有可用的{algorithm_name}，请检查画面或 LAB 阈值')
                    center = obs.middle_x if obs.middle_x is not None else (obs.x1 + obs.x2) / 2
                    if 0.0 < center < 1.0:
                        error = center * 1280.0 - 640.0
                        angular_limit = min(angular, self.SQUARE_STEP_CENTERING_MAX_WZ)
                        wz = self._aim_wz(now, obs.sequence, error, angular_limit,
                                          'SAFE_FALLBACK', self.SQUARE_STEP_CENTERING_PX)
                        wz = self._square_axis_velocity(wz, self.SQUARE_MIN_YAW_DDEG_S, angular_limit)
                        if wz:
                            self.square_stop_sent = False
                            return out('velocity', f'第4步：向所选安全区低速居中，等待{algorithm_name}恢复', wz=wz)
                    if not self.square_stop_sent:
                        self.square_stop_sent = True
                        return out('stop', f'第4步：停车等待{algorithm_name}恢复')
                    return out('wait', f'第4步：等待{algorithm_name}恢复')
                if self._square_still_recovery_enabled():
                    if not self.square_stop_sent:
                        self.square_stop_sent = True
                        return out('stop', f'方正参考线暂时丢失，先停车等待{algorithm_name}')
                    return out('wait', f'停车等待{algorithm_name}恢复或触发回中心')
                if now-self.square_started>=self.SQUARE_FEATURE_TIMEOUT_S:
                    # Keep the delivery flow moving with the already-centered
                    # YOLO box instead of leaving the chassis parked forever.
                    self.vision_alignment_mode=None
                    self.phase='ALIGN'
                    self.last_seq=None
                    self.stable=0;self.error_frames=0;self.correcting=False
                    self.aim_fraction=None;self.aim_source=None
                    self.target_missing_since=None
                    return out('stop',f'{algorithm_name} {self.SQUARE_FEATURE_TIMEOUT_S:.1f}秒未识别，切回安全区框视觉对准并继续流程')
                if not self.square_stop_sent:
                    self.square_stop_sent=True
                    return out('stop',f'等待{algorithm_name}同帧识别，先停车（可在视觉EXE调整LAB阈值）')
                return out('wait',f'等待{algorithm_name}识别（{now-self.square_started:.1f}/{self.SQUARE_FEATURE_TIMEOUT_S:.1f}秒）')
            self.square_stop_sent=False
            self.square_started=None
            # A valid reference change alone must not restart confirmation.
            # Keep the count and existing stop-settle deadline; invalid features
            # or out-of-tolerance geometry still reset them in their own branches.
            if self.square_yaw_pid is not None and source != self.square_feature_source:
                self.square_yaw_pid.reset()
                self.square_lateral_pid.reset()
            self.square_feature_source = source
            center_error=float(center_x)*1280.0-640.0
            fresh = obs.line_feature_sequence != self.square_last_seq
            if fresh:
                self.square_last_seq = obs.line_feature_sequence
            if self.square_osc_until is not None:
                self.square_near_level_window = None
                if not odom_valid or int(angular) <= 0:
                    self._reset_square_oscillation()
                    return out('stop', '方正摆动保护中断：等待有效里程计和非零旋转速度')
                if now >= self.square_osc_until:
                    duration = self.square_osc_duration
                    self._reset_square_oscillation()
                    self.phase = 'SHIFT'
                    return out('stop', f'方正摆动保护：半周期转向{duration:.3f}秒完成，按已对准停车，继续原横移流程')
                wz = self._square_axis_velocity(self.square_osc_wz, self.SQUARE_MIN_YAW_DDEG_S, int(angular))
                return out('velocity', f'方正摆动保护：朝触发时目标方向转向，剩余{self.square_osc_until-now:.3f}秒',
                           wz=wz)
            if fresh:
                # Count actual target-side crossings, not rate sign changes
                # caused by angle/strafe coupling. Source changes are not motion.
                if (source != self.square_osc_source or self.square_osc_last_seen is None
                        or now-self.square_osc_last_seen > self.SQUARE_OSCILLATION_MAX_GAP_S
                        or (self.square_osc_last_reversal is not None
                            and now-self.square_osc_last_reversal > self.SQUARE_OSCILLATION_MAX_GAP_S)):
                    self._reset_square_oscillation()
                    self.square_osc_source = source
                self.square_osc_last_seen = now
                side = (1 if center_error > center_deadband else
                        -1 if center_error < -center_deadband else 0)
                if side and self.square_osc_sign and side != self.square_osc_sign:
                    self.square_osc_reversals += 1
                    previous = self.square_osc_last_reversal
                    self.square_osc_last_reversal = now
                    if (self.square_osc_reversals >= 3 and previous is not None
                            and self.square_osc_last_wz and angular >= self.SQUARE_MIN_YAW_DDEG_S and odom_valid):
                        self.square_osc_duration = (now-previous)*.5
                        self.square_osc_until = now+self.square_osc_duration
                        self.square_osc_wz = self._square_axis_velocity(
                            side * abs(self.square_osc_last_wz), self.SQUARE_MIN_YAW_DDEG_S, int(angular))
                        return out('velocity', f'方正摆动保护：目标左右换边{self.square_osc_reversals}次，'
                                   f'朝当前目标转上一换向间隔一半{self.square_osc_duration:.3f}秒后按对准处理',
                                   wz=self.square_osc_wz)
                if side:
                    self.square_osc_sign = side
            centered = abs(center_error) <= center_deadband
            level = abs(angle) <= angle_deadband
            fine_black = mode == 'FUSED' and source in ('MIDDLE_BLACK', 'SAFE_BLACK')
            near_level_limit = min(self.SQUARE_MIDDLE_ANGLE_DEADBAND_DEG,
                                   angle_deadband + self.SQUARE_NEAR_LEVEL_MARGIN_DEG)
            near_center_limit = self.SQUARE_FUSED_CENTER_ENTRY_PX if fine_black else center_deadband
            near_level = (source == 'MIDDLE_BLACK' and odom_valid and near_level_limit > angle_deadband
                          and abs(angle) <= near_level_limit and abs(center_error) <= near_center_limit)
            if self._square_near_level_ready(now, obs, fresh, near_level):
                self.square_near_level_window = None
                self.phase = 'SHIFT'
                direction = '向右' if self.target_type == 'CASUALTY' else '向左'
                return out('stop', f'{algorithm_name}已居中，偏角 {angle:+.1f}°，'
                                   f'车身连续 {self.SQUARE_NEAR_LEVEL_HOLD_S:.1f} 秒近乎静止，'
                                   f'视为方正，开始{direction}横移 {self.lateral_shift_mm/10:.0f} cm')
            if fine_black:
                settling = self.square_center_settle_until is not None
                center_limit = (self.SQUARE_FUSED_CENTER_EXIT_PX if settling
                                else self.SQUARE_FUSED_CENTER_ENTRY_PX)
                centered = abs(center_error) <= center_limit
                if settling and now < self.square_center_settle_until:
                    return out('wait', f'方正校正已停车，等待姿态稳定：{algorithm_name}')
                if centered and level and not settling:
                    self.square_center_settle_until = now + self.SQUARE_FUSED_SETTLE_S
                    return out('stop', f'进入方正确认，先停车：{algorithm_name}')
            if centered and level:
                if fresh:
                    self.square_stable+=1
                if self.square_stable >= stable_frames:
                    if not odom_valid:
                        return out('wait', '视觉已方正，等待有效里程计后横移')
                    self.phase='SHIFT'
                    direction_str='向右' if self.target_type=='CASUALTY' else '向左'
                    return out('stop',f'{algorithm_name}连续{stable_frames}帧居中且平直，开始{direction_str}横移 {self.lateral_shift_mm/10:.0f} cm')
                return out('wait' if fine_black else 'velocity',
                           f'确认{algorithm_name}：偏角 {angle:+.1f}°，中心偏差 {center_error:+.0f}px')
            self.square_stable=0
            self.square_center_settle_until=None
            # Cancel the viewing angle by strafing. Turn in the opposite direction
            # to keep the visual reference centered as its bearing changes.
            lateral_limit = min(max(0, int(lateral_speed)), 225)
            angular_limit = min(max(0, int(angular)), 450)
            residual = max(0.0, abs(center_error) - steering_deadband)
            center_speed = residual * self.SQUARE_CENTER_KP
            if source in ('MIDDLE_BLACK', 'SAFE_BLACK') and level and residual > 0:
                center_speed = max(center_speed, self.SQUARE_FINE_CENTER_MIN_WZ)
            center_turn = round(math.copysign(
                min(angular_limit, self.SQUARE_CENTER_MAX_WZ,
                    center_speed), center_error))
            if self.square_yaw_pid is not None:
                frame = obs.line_feature_sequence
                center_turn = self.square_yaw_pid.step(
                    now, frame, center_error if not centered else 0.0, steering_deadband,
                    min(angular_limit, self.SQUARE_CENTER_MAX_WZ),
                    minimum=self.square_pid_min_wz)
            center_distance = abs(center_error)
            if self.parallel_square:
                self.square_recenter_only = (center_distance > self.SQUARE_RECENTER_EXIT_PX
                    if self.square_recenter_only else center_distance >= self.SQUARE_RECENTER_ENTER_PX)
                if self.square_recenter_only:
                    # Do not let lateral compensation cancel the turn while the line is far off center.
                    if self.square_lateral_pid is not None:
                        self.square_lateral_pid.reset()
                    wz = self._square_axis_velocity(center_turn, self.SQUARE_MIN_YAW_DDEG_S, angular_limit)
                    if fresh and wz:
                        self.square_osc_last_wz = wz
                    self.last_target_error = center_error
                    return out('velocity', f'{algorithm_name}先转向居中：偏角 {angle:+.1f}°，'
                               f'中心偏差 {center_error:+.0f}px', wz=wz)
            if self.parallel_square:
                outer = self.SQUARE_PARALLEL_MAX_CENTER_ERROR_PX
                inner = self.SQUARE_PARALLEL_FULL_STRAFE_PX
                visibility = max(0.0, min(1.0, (outer - center_distance) / (outer - inner)))
            else:
                visibility = max(0.0, min(1.0, (220.0 - center_distance) / 140.0))
            strafe_cap = round(lateral_limit * visibility) if angular_limit else 0
            if (self.parallel_square and center_distance > self.SQUARE_PARALLEL_CENTER_PRIORITY_PX
                    and center_error * offset_angle < 0):
                # Reserve yaw authority to recover a badly off-center target.
                compensation_budget = abs(center_turn) * self.SQUARE_PARALLEL_COMPENSATION_SHARE
                strafe_cap = min(strafe_cap, int(compensation_budget / self.SQUARE_STRAFE_YAW_COMPENSATION))
            vy = 0
            if self.square_lateral_pid is not None:
                vy = self.square_lateral_pid.step(
                    now, frame, -offset_angle, angle_deadband, strafe_cap, minimum=min_strafe_speed)
            elif not level and angular_limit and lateral_limit:
                residual = abs(offset_angle) - angle_deadband
                speed = min(lateral_limit, round(max(min_strafe_speed, residual * 3.0) * self.SQUARE_SPEED_MULTIPLIER))
                if abs(offset_angle) <= 30.0:
                    speed = fine_alignment_speed(speed, lateral_limit)
                speed = min(strafe_cap, round(speed * visibility))
                vy = speed if offset_angle < 0 else -speed
            wz = max(-angular_limit, min(angular_limit,
                     center_turn - round(vy * self.SQUARE_STRAFE_YAW_COMPENSATION)))
            raw_velocity = vy, wz
            vy = self._square_axis_velocity(vy, self.SQUARE_MIN_LATERAL_MM_S, strafe_cap)
            wz = self._square_axis_velocity(wz, self.SQUARE_MIN_YAW_DDEG_S, angular_limit)
            if fresh and wz:
                self.square_osc_last_wz = wz
            self.last_target_error = center_error
            note = '，方正最低速度限幅' if (vy, wz) != raw_velocity else ''
            return out('velocity', f'{algorithm_name}校正：偏角 {angle:+.1f}°，中心偏差 {center_error:+.0f}px{note}',
                       vy=vy, wz=wz)
        if self.phase == 'FINAL_ALIGN':
            fresh = obs.sequence is not None and obs.sequence != self.last_seq
            if fresh:
                self.last_seq = obs.sequence
            middle_valid = self._update_aim_middle(obs, fresh)
            if middle_valid and self.middle_count < 2:
                if self.middle_wait_started is None:
                    self.middle_wait_started = now
                if now - self.middle_wait_started < .3:
                    self.stable = 0
                    self.aim_fraction = None
                    self.aim_source = 'checking'
                    return out('velocity', '正在确认 MIDDLE 检测')
            use_middle = middle_valid and self.middle_count >= 2
            source, aim_fraction = self._compute_aim(obs, use_middle, final_alignment=True)
            if source != self.aim_source:
                self.stable = 0
            self.aim_source, self.aim_fraction = source, aim_fraction
            error = aim_fraction * 1280 - 640

            if abs(error) <= self.ALIGN_PX:
                if fresh:
                    self.stable += 1
                if self.stable >= 2:
                    self.phase = 'WAIT_PUSH' if self.release_after_push else 'WAIT_RELEASE'
                    self.deadline = now
                    return out('stop', f'安全区对准完成（{source}，偏差 {error:+.0f}px）')
                return out('velocity', f'正在确认安全区对准（{source}，偏差 {error:+.0f}px）')
            self.stable = 0
            wz = self._aim_wz(now, obs.sequence, error, angular, source)
            return out('velocity', f'最终微调对准（{source}，偏差 {error:+.0f}px）', wz=wz)
        if self.phase in ('ALIGN','APPROACH'):
            fresh=obs.sequence is not None and obs.sequence!=self.last_seq
            if fresh:self.last_seq=obs.sequence
            middle_valid = self._update_aim_middle(obs, fresh)
            if self.phase == 'ALIGN' and middle_valid and self.middle_count < 2:
                if self.middle_wait_started is None:
                    self.middle_wait_started=now
                if now-self.middle_wait_started < .3:
                    self.aim_fraction=None;self.aim_source='checking'
                    return out('velocity','正在确认 MIDDLE 检测')
            use_middle=middle_valid and self.middle_count >= 2
            source, aim_fraction = self._compute_aim(obs, use_middle, approaching=self.phase == 'APPROACH')
            error=aim_fraction*1280-640
            if source != self.aim_source:
                self.error_frames=0;self.correcting=False;self.stable=0
            self.aim_source=source;self.aim_fraction=aim_fraction
            self.last_target_error=error
            if self.phase in ('ALIGN','FINAL_ALIGN'):
                if abs(error)<=self.ALIGN_PX:
                    if self.phase=='ALIGN':
                        if fresh:self.stable+=1
                        if self.stable < 2:
                            return out('velocity',f'正在确认{source}初次对准（{self.stable}/2帧）')
                        if self.lateral_shift_mm <= 0.0:
                            self.phase = 'WAIT_APPROACH'
                            self.deadline = now
                            return out('stop', f'{source}对准完成，不再额外横移，准备视觉逼近')
                        # 中心对准安全区后，按物资/伤员方向执行配置的横移距离。
                        self.phase = 'SHIFT'
                        direction_str = '向右' if self.target_type == 'CASUALTY' else '向左'
                        return out('stop', f'{source} 初次对准完成，开始{direction_str}平移 {self.lateral_shift_mm/10:.0f} cm（速度60%）')
                    if fresh:self.stable+=1
                    if self.stable>=2:
                        self.correcting=False;self.error_frames=0
                        self.phase = 'WAIT_PUSH' if self.release_after_push else 'WAIT_RELEASE'
                        self.deadline=now
                        return out('stop',f'{source}对准完成（偏差 {error:+.0f}px）')
                    return out('velocity',f'正在确认{source}对准')
                self.stable=0
                wz=self._aim_wz(now, obs.sequence, error, angular, source)
                return out('velocity',f'对准 {source}，偏差 {error:+.0f}px',wz=wz)
            line=self.NEAR_LINE
            if fresh:
                self.stable=self.stable+1 if obs.bottom>=line else 0
                self.error_frames = self.error_frames + 1 if abs(error) > self.approach_reaim_px else 0
            if self.stable>=1:
                self.phase='WAIT_FINAL_ALIGN';self.deadline=now
                return out('stop',f'安全区下沿停车线 {line*100:.1f}% 已到，重新对准')
            if self.error_frames >= 2:
                self.correcting = True
            if abs(error) <= self.approach_deadband_px:
                self.correcting = False
            wz = 0
            if self.correcting:
                wz = self._aim_wz(now, obs.sequence, error, angular, source, self.approach_deadband_px)
            elif self.aim_pid is not None:
                self.aim_pid.reset()
            return out('velocity',f'接近安全区（{source}）：框下沿 {obs.bottom*100:.1f}% / {line*100:.1f}%',
                       vx=self.APPROACH_SPEED_MM_S,wz=wz)
        if self.phase == 'SHIFT':
            self._remember_approach_safe(now, obs, after_shift=False)
            if self.shift_start_x is None:
                self.shift_start_x, self.shift_start_y = obs.x, obs.y
                self.shift_start_yaw = obs.yaw_deg
            dx, dy = obs.x - self.shift_start_x, obs.y - self.shift_start_y
            _, lat = field_delta_to_body(dx, dy, self.shift_start_yaw)
            is_casualty = self.target_type == 'CASUALTY'
            direction = 1 if is_casualty else -1
            label = '向右平移至伤员区通道' if is_casualty else '向左平移至物资区通道'
            progress = direction * lat
            remaining = self.lateral_shift_mm - progress
            if remaining <= 0:
                self.approach_shift_complete = True
                self.phase = 'WAIT_APPROACH'
                self.deadline = now
                return out('stop', f'{label}完成（横移 {progress:.0f} mm），准备逼近')
            # Taper the short move without dropping into the chassis deadband.
            speed_limit = max(1, round(lateral_speed))
            speed_floor = min(speed_limit, self.SHIFT_MIN_SPEED_MM_S)
            cruise_speed = max(speed_floor, round(speed_limit * .6))
            speed = min(cruise_speed, max(speed_floor, round(remaining * 2.5)))
            return out('velocity', f'{label}（已横移 {max(0, progress):.0f} / {self.lateral_shift_mm:.0f} mm）',
                       vy=direction * speed)
        if self.phase == 'GREEN_RECHECK':
            if self.green_recheck_start is None:
                return out('green_camera_down', '首趟单绿块复检：低头取新画面')
            if self.green_recheck_result is not None:
                return out('green_camera_up', '首趟单绿块复检完成，准备抬头')
            if obs.inspection_camera_state not in (1, 2) or now < self.green_recheck_start:
                return out('wait', '等待低头指令反馈和新画面')
            if obs.inspection_frame:
                captured, sequence, counts = obs.inspection_frame
                if (sequence is not None and sequence != self.green_recheck_sequence
                        and captured >= self.green_recheck_start and 0 <= now - captured <= .75):
                    self.green_recheck_frames.append(counts)
                    self.green_recheck_sequence = sequence
                    violation = inspection_violation([counts], single_green=True)
                    if violation is not None:
                        self.green_recheck_result = violation
            if self.green_recheck_result is None and now >= self.deadline and len(self.green_recheck_frames) >= 3:
                self.green_recheck_result = vote_single_green_timed(self.green_recheck_frames)
            if self.green_recheck_result is not None:
                return out('green_camera_up', '首趟单绿块复检完成，准备抬头')
            return out('wait', f'首趟单绿块复检采样 {len(self.green_recheck_frames)} 帧')
        if self.phase == 'GREEN_RECHECK_UP':
            if obs.inspection_camera_state not in (1, 2) or now < self.deadline:
                return out('wait', '等待抬头指令反馈')
            self.safe_lock_box = self.current_safe_box = self.last_detection_stamp = None
            if self.green_recheck_result[0] == '单绿块':
                self.phase = 'SHIFT' if self.lateral_shift_mm > 0 else 'WAIT_APPROACH'
                self.deadline = now
                return out('wait', '复检确认单绿块，继续送区')
            self.phase = 'GREEN_REJECT_TURN'
            return out('wait', '复检结果不是单绿块，准备掉头放下')
        if self.phase in ('GREEN_REJECT_TURN', 'PUSH_RECOVERY_TURN'):
            recovering_push = self.phase == 'PUSH_RECOVERY_TURN'
            label = '推进丢框退回后' if recovering_push else '复检后'
            if angular <= 0:
                return out('fault', f'{label}掉头速度为零，送区已停车')
            if self.drop_turn_started is None:
                self.drop_turn_started = now
            if now - self.drop_turn_started >= max(10.0, 6.0 + 1800.0 / angular):
                return out('fault', f'{label}掉头超时，送区已停车')
            if self.turn_last_yaw is not None:
                self.turn_clockwise += wrap(self.turn_last_yaw - obs.yaw_deg)
            self.turn_last_yaw = obs.yaw_deg
            remaining = 180.0 - self.turn_clockwise
            if remaining <= 2.0:
                self.phase = 'PUSH_RECOVERY_OPEN' if recovering_push else 'GREEN_REJECT_OPEN'
                claw = '大张爪' if recovering_push else '小张爪'
                return out('stop', f'{label}掉头 {self.turn_clockwise:.1f}°，停车后{claw}')
            wz = min(angular, max(45, round(remaining * angular / max(5.0, angular * .015))))
            return out('velocity', f'{label}顺时针掉头，剩余 {remaining:.1f}°', wz=wz)
        if self.phase == 'GREEN_REJECT_OPEN':
            return out('green_reject_open', '掉头停车已确认，准备小张爪')
        if self.phase == 'GREEN_REJECT_BACKOFF':
            speed = min(forward_speed, self.RECOVERY_BACKOFF_MAX_SPEED_MM_S)
            if speed <= 0:
                return out('fault', '复检后退速度为零，送区已停车')
            return out('green_reject_backoff', '小张爪完成，定距后退10 cm', vx=-speed)
        if self.phase == 'GREEN_REJECT_DONE':
            return out('retry_green', '放下物块并后退完成，继续首趟找单绿块')
        if self.phase in self.PUSH_RECOVERY_PACKED_NEXT:
            distance = self.PUSH_RECOVERY_MOVES_MM.get(self.phase)
            if distance is not None:
                speed = min(forward_speed, self.RECOVERY_BACKOFF_MAX_SPEED_MM_S)
                if speed <= 0:
                    return out('fault', '推进丢框后退速度为零，送区已停车')
                return out('push_recovery_move', f'推进丢框恢复：定距后退 {distance // 10} cm', vx=-speed)
            claw = '大张爪' if self.phase == 'PUSH_RECOVERY_OPEN' else '合爪'
            return out('push_recovery_action', f'推进丢框恢复：{claw}')
        if self.phase == 'PUSH_RECOVERY_DONE':
            return out('retry_delivery_search', '推进丢框恢复完成，重新执行本趟找块')
        if self.phase in ('PUSH', 'PUSH_LOSS_WAIT'):
            if not obs.safe_heading_ok:
                self.push_top_samples.clear()
                self.push_projection = self.push_last_safe_top = self.push_loss_last_sequence = None
                self.push_safe_streak = self.push_missing_frames = 0
                if self.phase == 'PUSH':
                    self.phase = 'PUSH_LOSS_WAIT'
                    self.push_loss_until = now + self.PUSH_LOSS_WAIT_S
                    self.push_lost_since = now
                    return out('stop', '航向不支持所选安全区，停止推进')
                return self._wait_for_push_safe(now, '等待有效航向与所选安全区一致', out)
            if self.push_after_release_at is not None:
                age_ms = obs.detection_age_ms
                if (not obs.vision_ok or obs.sequence is None or age_ms is None or not math.isfinite(age_ms)
                        or not 0 <= age_ms <= 1000 * (now - self.push_after_release_at)):
                    return out('wait', '等待推进前最后一个动作完成后采集的新画面')
                self.push_after_release_at = None
            top_valid, progress = self._push_progress(obs)
            missing_frames = self._push_loss_count(obs)
            threshold = self.PUSH_SAFE_TOP_STOP_FRACTION
            speed = self.push_speed_mm_s
            moving = self.phase == 'PUSH'
            if top_valid:
                self.push_last_safe_top = obs.safe_top_fraction
                self.push_lost_since = None
            advance_mm = None
            if odom_valid and self.push_origin is not None:
                x, y, yaw = self.push_origin
                advance_mm = field_delta_to_body(obs.x - x, obs.y - y, yaw)[0]
            near_line = (self.push_last_safe_top is not None
                         and self.push_last_safe_top >= self.PUSH_LOSS_NEAR_LINE_FRACTION
                         and advance_mm is not None and advance_mm >= self.PUSH_LOSS_MIN_FORWARD_MM)
            self.push_projection = self._push_projection(now, obs, top_valid) if moving else None
            if not moving:
                self.push_top_samples.clear()
            delivered = 'WAIT_RELEASE_AFTER_PUSH' if self.release_after_push else 'POST_STOP'

            if self.push_projection is not None:
                predicted = self.push_projection['predicted_top_fraction']
                projection_text = f'估算当前SAFE上沿 {predicted*100:.1f}%'
                if predicted >= threshold:
                    self.phase = delivered
                    return out('stop', f'{projection_text}，达到 {threshold*100:.1f}% 停车线')
                if not top_valid and missing_frames < self.PUSH_LOST_FRAMES:
                    return out('velocity', f'SAFE暂时丢框，{projection_text}，短时继续前推', vx=speed)
            if missing_frames >= self.PUSH_LOST_FRAMES and near_line:
                self.phase = delivered
                return out('stop', f'接近停车线且已前推 {advance_mm:.0f} mm，连续{missing_frames}帧丢框，按已推进处理')
            if self.push_safe_streak >= self.PUSH_STOP_FRAMES:
                self.phase = delivered
                return out('stop', f'{progress}，达到推进停车线，停车')
            if moving:
                if top_valid and obs.safe_top_fraction < threshold:
                    if odom_valid and self.push_origin is None:
                        self.push_origin = (obs.x, obs.y, obs.yaw_deg)
                    return out('velocity', f'视觉前推：{progress}，速度 {speed} mm/s', vx=speed)
                self.phase = 'PUSH_LOSS_WAIT'
                self.push_loss_until = now + self.PUSH_LOSS_WAIT_S
                if top_valid:
                    return out('stop', f'{progress}，首帧达到停车线，先停车再复判')
                self.push_lost_since = now
                return out('stop', '前推时安全区短暂丢失，先停车复判')
            if not top_valid:
                message = ('连续丢失SAFE且推进证据不足，停车等待重新检测'
                           if missing_frames >= self.PUSH_LOST_FRAMES
                           else f'等待新画面，安全区丢框 {missing_frames}/{self.PUSH_LOST_FRAMES} 帧')
                return self._wait_for_push_safe(now, message, out)
            if self.push_safe_streak:
                return out('wait', f'停车复判：{progress}，等待第二帧到线')
            if now < self.push_loss_until:
                return out('wait', '停车复判中，等待底盘稳定')
            self.phase = 'PUSH'
            if odom_valid and self.push_origin is None:
                self.push_origin = (obs.x, obs.y, obs.yaw_deg)
            return out('velocity', f'停车复判确认尚未到线（{progress}），继续前推', vx=speed)
        if self.phase=='POST_STOP':
            return out('post_wait','推入完成，等待新鲜电控空闲回执')
        if self.phase == 'PRE_PUSH_BACKOFF':
            speed = min(forward_speed, self.RECOVERY_BACKOFF_MAX_SPEED_MM_S)
            if speed <= 0:
                return out('fault', '推进前的定距后退速度不可用')
            return out('pre_push_backoff', '大张爪完成，定距后退 5 cm', vx=-speed)
        if self.phase == 'RELEASE':
            return out('release', f'先大张爪释放物块，后退 5 cm 再视觉前推，以所选SAFE上沿{self.PUSH_SAFE_TOP_STOP_FRACTION*100:.1f}%为停车线')
        if self.phase == 'RELEASE_AFTER_PUSH':
            return out('release', '物资已推到停车线，等待张爪完成后退出安全区')
        if self.phase=='REVERSE':
            if self.reverse_started is None:
                self.reverse_started=now
            if now-self.reverse_started < self.REVERSE_DURATION_S:
                return out('velocity',f'倒车 {self.REVERSE_DURATION_S:g} 秒',vx=-forward_speed)
            self.phase='EXIT_TURN';self.turn_last_yaw=obs.yaw_deg
        if self.phase=='EXIT_TURN':
            if self.turn_last_yaw is not None:
                self.turn_clockwise += wrap(self.turn_last_yaw-obs.yaw_deg)
            self.turn_last_yaw=obs.yaw_deg
            if self.turn_clockwise >= self.EXIT_TURN_DEG:
                self.phase='DONE'
                return out('stop',f'顺时针转向 {self.turn_clockwise:.1f}°，送区结束')
            return out('velocity',f'顺时针转向 {self.turn_clockwise:.1f}° / {self.EXIT_TURN_DEG:g}°',wz=angular)
        if self.phase=='DONE':return out('done','送物资区流程完成')
        return out('fault','状态异常，已停止')
