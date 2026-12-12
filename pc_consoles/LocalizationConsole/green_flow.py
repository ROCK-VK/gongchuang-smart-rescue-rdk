"""状态 2 找绿块：纯状态机；不联网、不发送控制命令。阈值须现场标定。"""
from dataclasses import dataclass
import math


HEADING_ALIGNMENT_DEADBAND_DEG = 9.375
FINE_ALIGNMENT_SPEED_MULTIPLIER = 1.5
DEPARTURE_ALIGNMENT_PX = 70.0
GROUP_ALIGNMENT_PX = 22.0  # At 1280 px, aim at the batch center before opening wide.
ORANGE_TURN_TOLERANCE_DEG = 2.0
BLOCK_TARGET_CLASSES = {
    'GREEN': ('GREEN',),
    'ORANGE': ('ORANGE',),
    'BLACK': ('BLACK',),
    'MATERIAL': ('GREEN', 'BLACK'),
    'ANY': ('GREEN', 'ORANGE'),
}
BLOCK_TARGET_LABELS = {'GREEN': '绿块', 'ORANGE': '橙色块', 'BLACK': '黑块', 'ANY': '绿块或橙块',
                       'MATERIAL': '绿块或黑块'}


def block_target_classes(mode, allow_black=False):
    return ('GREEN', 'BLACK', 'ORANGE') if mode == 'ANY' and allow_black else BLOCK_TARGET_CLASSES[mode]


def block_target_label(mode, allow_black=False):
    return '绿块、黑块或橙块' if mode == 'ANY' and allow_black else BLOCK_TARGET_LABELS[mode]


def competition_search_mode(completed_deliveries: int, allow_black: bool, *, material_only=False) -> str:
    if completed_deliveries == 0:
        return 'GREEN'
    if material_only:
        return 'MATERIAL'
    if completed_deliveries <= 3:
        return 'ORANGE'
    return 'BLACK' if completed_deliveries == 4 and allow_black else 'ANY'


def competition_search_after_lap(mode: str, completed_deliveries: int, allow_black: bool) -> str:
    if mode == 'ORANGE' and completed_deliveries in (2, 3):
        return 'BLACK' if allow_black else 'ANY'
    if mode == 'BLACK':
        return 'ANY'
    return mode


class SearchLap:
    """Measure signed chassis yaw around one spot, independent of YOLO locks."""

    MAX_RADIUS_MM = 100.0
    MAX_SAMPLE_GAP_S = 0.5

    def __init__(self):
        self.reset()

    def reset(self):
        self.origin = self.last_yaw = self.last_at = None
        self.swept_deg = 0.0

    def observe(self, now, at, odom):
        if odom is None or not odom.get('valid') or not 0 <= now - at <= self.MAX_SAMPLE_GAP_S:
            self.reset()
            return 0.0
        try:
            x, y, yaw = (float(odom[k]) for k in ('x_mm', 'y_mm', 'yaw_deg'))
        except (KeyError, TypeError, ValueError):
            self.reset()
            return 0.0
        if not all(map(math.isfinite, (x, y, yaw))):
            self.reset()
            return 0.0
        if (self.last_at is None or not 0 <= at - self.last_at <= self.MAX_SAMPLE_GAP_S
                or math.hypot(x - self.origin[0], y - self.origin[1]) > self.MAX_RADIUS_MM):
            self.reset()
            self.origin = (x, y)
        if self.last_at != at:
            if self.last_yaw is not None:
                self.swept_deg += (yaw - self.last_yaw + 180.0) % 360.0 - 180.0
            self.last_at, self.last_yaw = at, yaw
        return self.swept_deg


class OrangeCaptureTurn:
    def __init__(self, now: float, start_yaw: float, angular_limit: int):
        self.target_yaw = start_yaw + 30.0
        self.speed_limit = max(1, int(angular_limit))
        self.deadline = now + max(12.0, 6.0 + 600.0 / self.speed_limit)
        self.direction = 1
        self.corrections = 0
        self.idle_confirmed_at = None

    def error(self, yaw: float) -> float:
        return (self.target_yaw - yaw + 180.0) % 360.0 - 180.0

    def velocity(self, yaw: float) -> int:
        remaining = self.error(yaw)
        if remaining * self.direction <= 1.0:
            return 0
        # ODOM yaw increases to the left. 0x11 angular velocity is clockwise-positive.
        braking_band = max(5.0, self.speed_limit / 10.0 * .15)
        magnitude = min(self.speed_limit, max(45, round(abs(remaining) / braking_band * self.speed_limit)))
        return -self.direction * magnitude

    def correct_after_stop(self, now: float, yaw: float) -> bool:
        error = self.error(yaw)
        if now > self.deadline or self.corrections >= 3 or abs(error) > 15.0:
            return False
        self.corrections += 1
        self.direction = 1 if error > 0 else -1
        self.idle_confirmed_at = None
        return True


class SearchEscapeTurn(OrangeCaptureTurn):
    """Clockwise 90 degree search escape, followed by a confirmed stop."""
    def __init__(self, now: float, start_yaw: float, angular_limit: int):
        super().__init__(now, start_yaw, angular_limit)
        self.target_yaw = start_yaw - 90.0
        self.direction = -1
        self.deadline = now + max(15.0, 6.0 + 1800.0 / self.speed_limit)


class SearchOscillationGuard:
    """Require fresh intermittent filtering and repeated pure-turn reversals."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.started = self.last_event = None
        self.last_filtered_at = self.last_reversal_at = None
        self.last_seq = None
        self.last_sign = 0
        self.reversals = self.filter_changes = 0
        self.last_filtered = None
        self.saw_filtered = self.saw_visible = False

    def observe(self, now, obs, result):
        kind, vx, vy, wz, _ = result
        if not obs.healthy or vx or vy or kind in ('measure', 'fault', 'done'):
            self.reset()
            return False
        if obs.sequence is None or obs.sequence == self.last_seq:
            return False
        self.last_seq = obs.sequence
        if ((self.last_event is not None and now - self.last_event > 1.5)
                or (self.last_filtered_at is not None and now - self.last_filtered_at > 1.5)
                or (self.started is not None and now - (self.last_reversal_at
                    if self.last_reversal_at is not None else self.started) > 1.5)):
            self.reset()
            self.last_seq = obs.sequence
        if obs.safe_filtered or obs.visible:
            self.last_event = now
        if obs.safe_filtered:
            self.last_filtered_at = now
        if self.started is None:
            if not obs.safe_filtered:
                return False
            self.started = now
        self.saw_filtered |= obs.safe_filtered
        self.saw_visible |= obs.visible
        if self.last_filtered is not None and self.last_filtered != obs.safe_filtered:
            self.filter_changes += 1
        self.last_filtered = obs.safe_filtered
        sign = (wz > 0) - (wz < 0)
        if sign:
            if self.last_sign and sign != self.last_sign:
                self.reversals += 1
                self.last_reversal_at = now
            self.last_sign = sign
        if now - self.started >= 5.0 and self.reversals >= 3 and self.filter_changes >= 2 and self.saw_visible:
            self.reset()
            return True
        return False


def fine_alignment_speed(speed: float, limit: int) -> int:
    """Boost small-error corrections within the configured speed limit."""
    return min(limit, round(speed * FINE_ALIGNMENT_SPEED_MULTIPLIER))


def alignment_wz(error_x: float, angular: int, deadband_px: float = 0.0) -> int:
    """低增益比例转向；返回协议的 0.1 度/秒，允许在调用端指定像素死区。"""
    limit = max(0, int(angular))
    residual = max(0.0, abs(float(error_x)) - max(0.0, float(deadband_px)))
    if limit == 0 or residual == 0.0:
        return 0
    # Raise both the proportional gain and minimum rate: the old 0.4 deg/s
    # minimum made fine alignment take too long. The shared deadband still
    # prevents oscillation once the target is centered.
    magnitude = min(limit, max(30, round(residual * 2.0)))
    # Keep broad corrections at full rate; soften the fine-adjustment band.
    if residual <= 100.0:
        magnitude = fine_alignment_speed(magnitude * 0.75, limit)
    return magnitude if error_x > 0 else -magnitude


@dataclass(frozen=True)
class GreenObservation:
    healthy: bool
    visible: bool
    sequence: object = None
    error_x: float = 0.0
    y_fraction: float = 0.0
    group: bool = False
    safe_filtered: bool = False


class VisualPID:
    # Output units are supplied by the caller: 0.1 deg/s or mm/s.
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.reset()

    def reset(self):
        self.frame = None
        self.time = None
        self.error = 0.0
        self.integral = 0.0
        self.derivative = 0.0
        self.output = 0.0

    def step(self, now, frame, error, deadband, limit, minimum=0):
        limit = max(0, int(limit))
        if frame is None or not math.isfinite(error) or abs(error) <= deadband or not limit:
            self.reset()
            return 0
        if frame == self.frame:
            return round(max(-limit, min(limit, self.output)))
        dt = now - self.time if self.time is not None else 0.0
        if not 0.015 <= dt <= 0.35 or self.error * error < 0:
            self.reset()
            dt = 0.0
        residual = math.copysign(abs(error) - deadband, error)
        if dt:
            slope = (residual - self.error) / dt
            weight = dt / (0.15 + dt)
            self.derivative += weight * (slope - self.derivative)
        pd = self.kp * residual + self.kd * self.derivative
        bound = limit * 0.15 / self.ki if self.ki else 0.0
        integral = max(-bound, min(bound, self.integral + residual * dt))
        if abs(pd + self.ki * integral) <= limit:
            self.integral = integral
        # While approaching the deadband, allow the derivative to brake all
        # the way to zero without commanding a reverse into the prior error.
        command = pd + self.ki * self.integral
        if self.derivative * error >= 0 and command * error > 0:
            command = math.copysign(max(abs(command), minimum), error)
        self.output = max(-limit, min(limit, command)) if command * error > 0 else 0.0
        self.frame, self.time, self.error = frame, now, residual
        return round(self.output)


class GreenFlow:
    # 目前仅为联调初值，必须依照相机/底盘/机构实测调整。
    ALIGN_PX = 50.0
    REAIM_PX = 70.0
    APPROACH_REAIM_EXIT_PX = 40.0
    APPROACH_PID_DEADBAND_PX = 35.0
    APPROACH_PID_GAINS = (1.9, 0.12, 0.07)
    APPROACH_MAX_WZ = 400  # 40 deg/s in 0x11 units
    PARK_FRACTION = 0.70  # 目标框下沿到达画面高度70%时进入停车流程
    SETTLE_S = 0.0  # 停车线后下一控制周期直接进入二次对准
    VISION_LOSS_HOLD_S = 0.5

    def __init__(self, now: float, *, vision_pid=False, target_mode='GREEN', allow_black=False):
        self.phase = 'SEARCH'
        self.target_label = block_target_label(target_mode, allow_black)
        self.deadline = now
        self.started = now
        self.last_seq = None
        self.aligned = 0
        self.near = 0
        self.error_frames = 0
        self.correcting = False
        self._vision_paused = False
        self._vision_lost_since = None
        self._target_lost_since = None
        self.search_oscillation = SearchOscillationGuard()
        self.parked_for_capture = False
        self.aim_pid = VisualPID(1.5, 0.25, 0.09) if vision_pid else None
        self.approach_pid = VisualPID(*self.APPROACH_PID_GAINS) if vision_pid else None

    def _aim_wz(self, now, obs, angular, deadband):
        if self.aim_pid is None:
            return alignment_wz(obs.error_x, angular, deadband)
        return self.aim_pid.step(now, obs.sequence, obs.error_x, deadband, angular, minimum=12)

    def step(self, now: float, obs: GreenObservation, forward_speed: int,
             lateral_speed: int, angular: int):
        phase = self.phase
        result = self._step(now, obs, forward_speed, lateral_speed, angular)
        if self.aim_pid is not None and (not obs.healthy or not obs.visible
                or phase != self.phase or result[0] != 'velocity'
                or abs(obs.error_x) <= (GROUP_ALIGNMENT_PX if obs.group else self.ALIGN_PX)):
            self.aim_pid.reset()
        if self.approach_pid is not None and (obs.group or not obs.healthy or not obs.visible
                or phase != 'APPROACH' or self.phase != 'APPROACH' or not self.correcting):
            self.approach_pid.reset()
        if not self.parked_for_capture and self.search_oscillation.observe(now, obs, result):
            return 'escape', 0, 0, 0, '安全区滤波目标反复摆动超过5秒，顺时针转90°并抬头后继续找块'
        return result

    def _step(self, now: float, obs: GreenObservation, forward_speed: int,
             lateral_speed: int, angular: int):
        """返回 (动作, vx, vy, wz, 状态文字)，动作 stop/velocity/wait/done/fault。"""
        def result(action, text, vx=0, wz=0):
            return action, vx, 0, wz, text

        if not obs.healthy:
            if not self._vision_paused:
                self._vision_paused = True
                self._vision_lost_since = now
                self.phase = 'VISION_PAUSED'
                self.aligned = self.near = self.error_frames = 0
                self.correcting = False
                self._target_lost_since = None
                return result('stop', '视觉数据暂时过期：流程保留并安全暂停，等待自动恢复')
            missing_for = now - self._vision_lost_since
            if missing_for < self.VISION_LOSS_HOLD_S:
                return result('wait', f'视觉数据仍不可用：停车复判中（{missing_for:.1f}/{self.VISION_LOSS_HOLD_S:.1f}秒）')
            if self.parked_for_capture:
                return result('wait', '停车后二次找块等待新画面')
            self.phase = 'SEARCH'
            return result('velocity', '视觉持续丢失超过0.5秒：保留流程并原地旋转搜索', wz=angular)
        if self._vision_paused:
            # Do not reuse a stale target or approach phase after an outage.
            # Fresh detections will either be aligned or trigger a new search turn.
            self._vision_paused = False
            self._vision_lost_since = None
            self.phase = 'SEARCH'
            self.aligned = self.near = self.error_frames = 0
            self.correcting = False
            self.last_seq = None
            self._target_lost_since = None
        if self._target_lost_since is not None and obs.visible:
            self.phase = 'SEARCH'
            self._target_lost_since = None
            self.aligned = self.near = self.error_frames = 0
            self.correcting = False
        if self.phase in ('WAIT_SEARCH', 'WAIT_ALIGN', 'WAIT_APPROACH', 'WAIT_FINAL_ALIGN'):
            if now < self.deadline:
                return result('wait', '停车等待稳定')
            self.phase = {'WAIT_SEARCH': 'SEARCH', 'WAIT_ALIGN': 'ALIGN',
                          'WAIT_APPROACH': 'APPROACH', 'WAIT_FINAL_ALIGN': 'FINAL_ALIGN'}[self.phase]
            self.last_seq = obs.sequence
        if self.phase == 'SEARCH':
            if obs.visible:
                self.phase = 'FINAL_ALIGN' if self.parked_for_capture else 'ALIGN'
            else:
                return result('velocity', f'正在旋转搜索{self.target_label}', wz=angular)
        if not obs.visible:
            self.aligned = self.near = self.error_frames = 0
            self.correcting = False
            if self._target_lost_since is None:
                self._target_lost_since = now
                return result('stop', '已锁目标暂时丢失：流程保留，停车复判0.5秒')
            missing_for = now - self._target_lost_since
            if missing_for < self.VISION_LOSS_HOLD_S:
                return result('wait', f'目标丢失复判中（{missing_for:.1f}/0.5秒）')
            self.phase = 'SEARCH'
            self._target_lost_since = None
            return result('velocity', '目标确认丢失：保留流程并旋转重新搜索', wz=angular)
        fresh = obs.sequence is not None and obs.sequence != self.last_seq
        align_px = GROUP_ALIGNMENT_PX if obs.group else self.ALIGN_PX
        if fresh:
            self.last_seq = obs.sequence
        if self.phase in ('ALIGN', 'FINAL_ALIGN'):
            if abs(obs.error_x) <= align_px:
                if self.phase == 'ALIGN':
                    if obs.y_fraction >= self.PARK_FRACTION:
                        self.parked_for_capture = True
                        self.phase = 'WAIT_FINAL_ALIGN'; self.deadline = now + self.SETTLE_S
                        return result('stop', '目标已到停车线，停车后二次对准')
                    self.phase = 'APPROACH'
                    self.aligned = 0
                    return result('velocity', '已锁定并对准，连续前进', vx=forward_speed)
                if fresh: self.aligned += 1
                if self.aligned >= 2:
                    if self.phase == 'FINAL_ALIGN':
                        self.phase = 'MEASURE'
                        return result('stop', '停车后重新对准完成，等待底盘稳定并测距')
                return result('velocity', '对准范围内，等待连续确认', wz=0)
            self.aligned = 0
            wz = self._aim_wz(now, obs, angular, align_px)
            return result('velocity', f'正在对准，横向误差 {obs.error_x:+.0f}px', wz=wz)
        if self.phase == 'APPROACH':
            if fresh:
                self.near = self.near + 1 if obs.y_fraction >= self.PARK_FRACTION else 0
                reaim_px = align_px if obs.group else self.REAIM_PX
                self.error_frames = self.error_frames + 1 if abs(obs.error_x) > reaim_px else 0
            progress = f'目标下沿 {obs.y_fraction * 100:.1f}% / 停车线 {self.PARK_FRACTION * 100:.1f}%'
            if self.near >= 1:
                self.aligned = 0
                self.parked_for_capture = True
                self.phase = 'WAIT_FINAL_ALIGN'; self.deadline = now + self.SETTLE_S
                return result('stop', f'已到停车线，正在停车；{progress}')
            if self.error_frames >= 2:
                self.correcting = True
            exit_px = align_px if obs.group else self.APPROACH_REAIM_EXIT_PX
            if self.correcting and abs(obs.error_x) <= exit_px:
                self.correcting = False
            wz = 0
            if self.correcting:
                if obs.group:
                    wz = self._aim_wz(now, obs, angular, align_px)
                else:
                    limit = min(angular, self.APPROACH_MAX_WZ)
                    deadband = self.APPROACH_PID_DEADBAND_PX
                    wz = (self.approach_pid.step(now, obs.sequence, obs.error_x, deadband, limit, minimum=18)
                          if self.approach_pid is not None else alignment_wz(obs.error_x, limit, deadband))
            return result('velocity', f'前进中{"，转向修正" if self.correcting else ""}；{progress}', vx=forward_speed, wz=wz)
        if self.phase == 'MEASURE':
            return result('measure', '等待测距并抓捕')
        return result('fault', '状态异常，已停止')
